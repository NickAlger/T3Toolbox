# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""Sampling with boundary data: closing vectors per base point and per sample, open legs, and pieces of a chain
(docs/boundary_legs.md, "Sampling").

Expected values come from ``np.einsum`` on the dense tensor with its boundary legs as axes, ``X[C, a, i0, ..., b]``
(``to_dense('open', 'open')``), sampled and then contracted with the closing vectors, written out here. Boundary legs are
above 1 and differ at the two ends; mode sizes and ranks all differ; ``d = 1, 2, 4``; stacks ``C``, ``K`` and ``W``.
The uniform tensors are sums whose end masks have gaps, padded wider than their ranks, with junk in the padding.

The tests across a cut pin what composing pieces means: a value of the whole equals the product of the pieces' open
values (their transfer matrices), and equals a piece sampled with the other piece's outgoing ``mu`` or ``nu`` as its
boundary vector, one per sample; the blocks of each piece's cores, in rounds; and a tangent's value as the top-right
block of the product of the pieces' block transfer matrices.
"""
import string
import unittest

import numpy as np

from _uniform_legs import at_slots, on_slots

import t3toolbox.tucker_tensor_train as t3
import t3toolbox.uniform_tucker_tensor_train as ut3
import t3toolbox.manifold as t3m
import t3toolbox.corewise_vectors as cv
import t3toolbox.backend.algebra.ut3_masking as ut3_masking
import t3toolbox.backend.sampling.sampling_variables as sv

UT3 = ut3.UniformTuckerTensorTrain
PV = ut3.PackedVectors

# (shape, tucker ranks, tt ranks): the two legs above 1 and different
STRUCTURES = (
    ((5,), (3,), (2, 3)),
    ((5, 6), (3, 4), (2, 4, 3)),
    ((4, 5, 6, 3), (3, 2, 4, 2), (2, 3, 4, 3, 3)),
)
W = (3,)


def sampled(kind, X, ww, n_stack):
    """The open value of a dense tensor ``X = S+(r0,)+N+(rd,)`` (``S`` a stack of ``n_stack`` axes): ``W+S+(r0, rd)``
    for apply, and for probe a tuple over the modes of ``W+S+(r0, N_i, rd)``."""
    d = X.ndim - n_stack - 2
    modes = string.ascii_lowercase[2:2 + d]
    stack = string.ascii_uppercase[:n_stack]
    x = stack + 'a' + modes + 'b'
    if kind == 'apply':
        return np.einsum(','.join([x] + ['w' + m for m in modes]) + '->w' + stack + 'ab', X, *ww)
    if d == 1:                                      # no other mode: the tensor, the same for every sample
        return (np.broadcast_to(X, W + X.shape),)
    return tuple(np.einsum(','.join([x] + ['w' + m for j, m in enumerate(modes) if j != i]) + '->w' + stack + 'a'
                           + modes[i] + 'b', X, *[w for j, w in enumerate(ww) if j != i]) for i in range(d))


def placed(vector, n_C, n_K):
    """A closing vector, ``(r,)`` or ``W+C+(r,)``, as the stacks ``W+K+C`` of a value read it."""
    lead = vector.shape[:-1]
    if len(lead) == n_C + len(W):                   # one per sample: W, then K, then C
        return vector.reshape(W + (1,) * n_K + lead[len(W):] + vector.shape[-1:])
    return vector.reshape((1,) * (len(W) + n_K + n_C - len(lead)) + vector.shape)


def closed(Z, left, right, n_C, n_K, n_edge):
    """A sampled open value ``Z = W+K+C+(r0,)+E+(rd,)`` (``E`` the ``n_edge`` own axes) closed with its vectors;
    ``None`` keeps the leg."""
    n_lead = len(W) + n_K + n_C
    if right is not None:
        v = placed(right, n_C, n_K)
        Z = (Z * v.reshape(v.shape[:-1] + (1,) * (1 + n_edge) + v.shape[-1:])).sum(axis=-1)
    if left is not None:
        v = placed(left, n_C, n_K)
        Z = (Z * v.reshape(v.shape + (1,) * (Z.ndim - n_lead - 1))).sum(axis=n_lead)
    return Z


def truth(kind, X, ww, left, right, n_C, n_K=0):
    """What sampling ``X = K+C+(r0,)+N+(rd,)`` with these boundary arguments is: the open value closed with its
    vectors ('ones' at the leg's size)."""
    Z = sampled(kind, X, ww, n_K + n_C)
    vector = lambda v, size: v if not isinstance(v, str) else (None if v == 'open' else np.ones(size))
    left, right = vector(left, X.shape[n_K + n_C]), vector(right, X.shape[-1])
    if kind == 'apply':
        return closed(Z, left, right, n_C, n_K, 0)
    return tuple(closed(z, left, right, n_C, n_K, 1) for z in Z)


def one_hot(index, shape):
    return [np.eye(N)[i] for N, i in zip(shape, index)]


class _Case(unittest.TestCase):

    def setUp(self):
        np.random.seed(0)
        self.rng = np.random.default_rng(0)

    def t3(self, shape, tucker_ranks, tt_ranks, stack=()):
        tucker = tuple(self.rng.standard_normal(stack + (n, N)) for n, N in zip(tucker_ranks, shape))
        tt = tuple(self.rng.standard_normal(stack + (tt_ranks[i], tucker_ranks[i], tt_ranks[i + 1]))
                   for i in range(len(shape)))
        return t3.TuckerTensorTrain(tucker, tt)

    def gappy(self, shape, tucker_ranks, tt_ranks, stack=()):
        """A uniform sum x.direct_sum(y) padded wider than its ranks: both end masks have gaps; junk in the padding."""
        x = self.t3(shape, tucker_ranks, tt_ranks, stack)
        y = self.t3(shape, tucker_ranks, tuple(r + 1 for r in tt_ranks), stack)
        u = UT3.from_t3(x, r=max(tt_ranks) + 2, N=max(shape) + 1).direct_sum(UT3.from_t3(y, N=max(shape) + 1))
        assert all(not np.array_equal(u.masks.tt_edge_mask[e], np.sort(u.masks.tt_edge_mask[e], -1)[..., ::-1])
                   for e in (0, -1))
        tkm, ttm = u.masks.data
        d = len(shape)
        mode = (np.arange(u.N) < np.array(shape)[:, None]).reshape((d,) + (1,) * len(stack) + (u.N,))
        real_tk = tkm[..., :, None] & mode[..., None, :]
        real_tt = ttm[:-1][..., :, None, None] & tkm[..., None, :, None] & ttm[1:][..., None, None, :]
        junk = lambda a, real: np.where(real, a, 1e3 * self.rng.standard_normal(a.shape))
        return UT3(junk(u.tucker_supercore, real_tk), junk(u.tt_supercore, real_tt), shape, u.masks), x.direct_sum(y)

    def boundaries(self, r0, rd, stack):
        """Each kind of argument on each side: ones, a vector for all, one per base point (repeated over the samples), one
        per sample, open."""
        n = self.rng.standard_normal
        repeated = lambda a: np.broadcast_to(a, W + a.shape)
        lefts = ('ones', n(r0), repeated(n(stack + (r0,))), n(W + stack + (r0,)), 'open')
        rights = ('ones', n(rd), repeated(n(stack + (rd,))), n(W + stack + (rd,)), 'open')
        return [(a, b) for a in lefts for b in rights]

    def assertClose(self, a, b, tol=1e-10):
        a, b = np.asarray(a), np.asarray(b)
        self.assertEqual(a.shape, b.shape)
        self.assertLessEqual(np.max(np.abs(a - b)), tol * max(1.0, np.max(np.abs(b))))


class TestValues(_Case):
    """Every sampling method with closing vectors and open legs, against the dense tensor with its legs as axes."""

    def test_the_tensor(self):
        for structure in STRUCTURES:
            for stack in ((), (2,)):
                x = self.t3(*structure, stack=stack)
                X = x.to_dense(left_boundary='open', right_boundary='open')
                ww = [self.rng.standard_normal(W + (N,)) for N in x.shape]
                index = tuple(self.rng.integers(0, N, size=W) for N in x.shape)
                for lb, rb in self.boundaries(x.tt_ranks[0], x.tt_ranks[-1], stack):
                    with self.subTest(d=len(x.shape), stack=stack, left=np.shape(lb), right=np.shape(rb)):
                        args = dict(incoming_left=lb, incoming_right=rb)
                        self.assertClose(x.apply(ww, **args), truth('apply', X, ww, lb, rb, len(stack)))
                        self.assertClose(x.entries(index, **args),
                                         truth('apply', X, one_hot(index, x.shape), lb, rb, len(stack)))
                        for z, z_ in zip(x.probe(ww, **args), truth('probe', X, ww, lb, rb, len(stack))):
                            self.assertClose(z, z_)

    def test_the_uniform_tensor(self):
        for structure in STRUCTURES[1:]:
            for stack in ((), (2,)):
                u, x = self.gappy(*structure, stack=stack)
                X = x.to_dense(left_boundary='open', right_boundary='open')
                ww = [self.rng.standard_normal(W + (N,)) for N in x.shape]
                pw = PV.pack(ww, N=u.N)
                index = tuple(self.rng.integers(0, N, size=W) for N in x.shape)
                r0, rd = int(np.ravel(u.tt_ranks[0])[0]), int(np.ravel(u.tt_ranks[-1])[0])
                ends = u.masks.tt_edge_mask[0], u.masks.tt_edge_mask[-1]
                for lb, rb in self.boundaries(r0, rd, stack):
                    with self.subTest(d=len(x.shape), stack=stack, left=np.shape(lb), right=np.shape(rb)):
                        args = dict(incoming_left=on_slots(lb, ends[0]), incoming_right=on_slots(rb, ends[1]))

                        def real(z):                                                  # an open leg at its real slots
                            z = at_slots(z, ends[1], -1, len(W)) if isinstance(rb, str) and rb == 'open' else z
                            return at_slots(z, ends[0], len(W) + len(stack), len(W)) if isinstance(lb, str) and lb == 'open' else z
                        self.assertClose(real(u.apply(pw, **args)), truth('apply', X, ww, lb, rb, len(stack)))
                        self.assertClose(real(u.entries(np.asarray(index), **args)),
                                         truth('apply', X, one_hot(index, x.shape), lb, rb, len(stack)))
                        if isinstance(rb, str) and rb == 'open':                      # a PackedVectors keeps the edge last: refused
                            with self.assertRaisesRegex(ValueError, 'PackedVectors keeps the mode edge last'):
                                u.probe(pw, **args)
                            continue
                        for z, z_ in zip(u.probe(pw, **args).unpack(), truth('probe', X, ww, lb, rb, len(stack))):
                            self.assertClose(real(z), z_)

    def test_tangents_at_frames_of_open_tensors(self):
        """A tangent's legs are rL[0] and rR[d]; one frame's far size at bond d shrinks below the leg."""
        legs = dict(incoming_left='open', incoming_right='open')
        structures = STRUCTURES + (((5, 6, 7), (3, 4, 1), (2, 3, 2, 5)),)     # left_ranks[3] = 2 < right_ranks[3] = 5
        for structure in structures:
            x = self.t3(*structure)
            p = t3m.MANIFOLD.base_point(x)
            v = t3m.MANIFOLD.randn(p.frame, tangent_stack_shape=(2,), entrywise=True)           # K = (2,)
            X = v.to_dense('open', 'open')
            ww = [self.rng.standard_normal(W + (N,)) for N in x.shape]
            index = tuple(self.rng.integers(0, N, size=W) for N in x.shape)
            r0, rd = p.frame.left_ranks[0], p.frame.right_ranks[-1]
            for lb, rb in [('open', 'open'), (self.rng.standard_normal(W + (r0,)), 'open'),
                           ('ones', self.rng.standard_normal(rd)), ('open', self.rng.standard_normal(W + (rd,)))]:
                with self.subTest(structure=structure, left=np.shape(lb), right=np.shape(rb)):
                    args = dict(incoming_left=lb, incoming_right=rb)
                    self.assertClose(v.apply(ww, **args), truth('apply', X, ww, lb, rb, 0, 1))
                    self.assertClose(v.entries(index, **args),
                                     truth('apply', X, one_hot(index, x.shape), lb, rb, 0, 1))
                    for z, z_ in zip(v.probe(ww, **args), truth('probe', X, ww, lb, rb, 0, 1)):
                        self.assertClose(z, z_)
            u = t3m.MANIFOLD.base_point(UT3.from_t3(x))                          # the uniform twin
            uv = t3m.MANIFOLD.randn(u.frame, tangent_stack_shape=(2,), entrywise=True)
            Xu = uv.to_dense('open', 'open')
            lb = self.rng.standard_normal(W + (u.frame.rL,))
            self.assertClose(uv.apply(PV.pack(ww, N=u.frame.N), incoming_left=lb, incoming_right='open'),
                             truth('apply', Xu, ww, lb, 'open', 0, 1))
            self.assertClose(uv.probe(PV.pack(ww, N=u.frame.N), incoming_left='open').unpack()[0],
                             truth('probe', Xu, ww, 'open', 'ones', 0, 1)[0])

    def test_the_outgoing_messages(self):
        """What a T3 sends with given boundary vectors: the dense left and right sides, one per sample. And what arrives."""
        x = self.t3(*STRUCTURES[2], stack=(2,))
        ww = [self.rng.standard_normal(W + (N,)) for N in x.shape]
        lb, rb = self.rng.standard_normal(W + (2, 2)), self.rng.standard_normal((2, 3))
        mu, nu, right, left = sv.sampling_variables('apply', x.data, ww, ('mu', 'nu', 'outgoing_right', 'outgoing_left'),
                                                    incoming_left=lb, incoming_right=np.broadcast_to(rb, W + rb.shape))
        X = x.to_dense(left_boundary='open', right_boundary='open')
        Z = sampled('apply', X, ww, 1)                                                  # W + C + (r0, rd)
        self.assertClose(right.plain, np.einsum('wca,wcab->wcb', lb, Z))
        self.assertEqual(tuple(right.parts[1:] + left.parts[1:]), (None,) * 6)
        self.assertClose(left.plain, np.einsum('wcab,cb->wca', Z, rb))
        self.assertClose(mu[0], lb)
        self.assertClose(nu[-1], np.broadcast_to(rb, W + rb.shape))


class TestEveryVariable(_Case):
    """Every variable of the engine, with closing vectors per sample and with open legs, against the dense reference
    (which shares no code with it: an open leg there is a letter that one operand of the subnetwork carries)."""

    def test_against_the_reference(self):
        import t3toolbox.backend.reference.sampling_definitions as sdef
        import t3toolbox.backend.algebra.fv_operations as fv_operations
        n = self.rng.standard_normal
        N, nD, nU, rL, rR = (4, 5), (2, 3), (3, 2), (2, 3, 4), (3, 2, 3)
        D = [n((nD[i], N[i])) for i in range(2)]
        U = [n((rL[i], nU[i], rR[i + 1])) for i in range(2)]
        L = [n((rL[i], nD[i], rL[i + 1])) for i in range(2)]
        R = [n((rR[i], nD[i], rR[i + 1])) for i in range(2)]
        frame, centers = (D, U, L, R), ([n((nU[i], N[i])) for i in range(2)], [n((rL[i], nD[i], rR[i + 1]))
                                                                                for i in range(2)])
        G = fv_operations.fv_point_cores(frame, centers)[1]
        coordinates = ([n((nU[i], N[i])) for i in range(2)], [n((rL[i], nD[i], rR[i + 1])) for i in range(2)])
        core_directions = ([n(B.shape) for B in D], [n(g.shape) for g in G])
        ww = [n(W + (N_,)) for N_ in N]
        line = [np.stack([w, n(w.shape)]) for w in ww]                 # the input jets of ww + s pp
        index = tuple(self.rng.integers(0, N_, size=W) for N_ in N)
        flat = lambda t: [a for item in t for a in flat(item)] if isinstance(t, (tuple, list)) else [np.asarray(t)]
        for kind, sample, order in (('probe', ww, ()), ('probe', line, (2,)), ('apply', ww, ()), ('apply', line, (2,)),
                                    ('entries', index, ())):
            names = [name for name in sv._names(kind, '_manifold') if name not in ('w', 'JtJp', 'JtJp_seed')]
            for lb, rb in (('open', 'open'), (n(W + (2,)), 'open'), ('open', n(W + (3,)))):
                args = dict(centers=centers, incoming_left=lb, incoming_right=rb, order=order)
                (z,) = sv.sampling_variables(kind, frame, sample, ('z',), **args)
                y = tuple(n(a.shape) for a in z) if kind == 'probe' else n(z.shape)
                for directions in (dict(coordinates=coordinates), dict(core_directions=core_directions)):
                    wanted = []
                    for name in names:                      # the names this call can compute (the reference's
                        if name in ('Jp', 'Jp_norm_sq') and 'coordinates' not in directions:    # Jp is the frame's)
                            continue
                        try:
                            sv.computed_names(kind, frame, sample, (name,), y=y, **args, **directions)
                            wanted.append(name)
                        except ValueError:
                            pass
                    values = sv.sampling_variables(kind, frame, sample, wanted, y=y, **args, **directions)
                    for name, value in zip(wanted, values):
                        with self.subTest(kind=kind, order=order, name=name, left=np.shape(lb), right=np.shape(rb)):
                            ref = getattr(sdef, name)(kind, frame, sample, y=y, **args, **directions)
                            for a, b in zip(flat(value), flat(ref)):
                                self.assertClose(a, b, 1e-9)

    def test_the_docs_page_states_the_legs(self):
        """The table of ``docs/sampling_variables.md``, "Boundary data", is the engine's rule (``_carried``)."""
        import os
        import re
        page = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, 'docs',
                                 'sampling_variables.md')).read()
        table = page[page.index('| Variables | Legs they carry |'):].split('\n\n')[0].splitlines()[2:]
        words = {'both': {'L', 'R'}, 'left': {'L'}, 'right': {'R'}, 'neither': set()}
        seen = set()
        for row in table:
            names_cell, legs_cell = [cell.strip() for cell in row.strip().strip('|').split('|')]
            legs = words[legs_cell.split(':')[0].strip()]
            for name in re.findall(r'`([^`]+)`', names_cell):
                for kind in ('probe', 'apply'):
                    if name in sv._names(kind, '_manifold'):
                        with self.subTest(name=name, kind=kind):
                            self.assertEqual(set(sv._carried(name, kind)), legs)
                seen.add(name)
        public = set(sv._names('probe', '_manifold')) - {'w'}
        self.assertEqual(public - seen, set())                     # every public name has a row


class TestTransposes(_Case):
    """Each transpose is the adjoint of its value with the same boundary data; a seed carries the open legs."""

    def cases(self, r0, rd):
        n = self.rng.standard_normal
        return [('open', 'open'), (n(W + (r0,)), 'open'), ('open', n(rd)), (n(r0), n(W + (rd,)))]

    def test_the_corewise_transposes(self):
        for structure in STRUCTURES:
            x = self.t3(*structure)
            ww = [self.rng.standard_normal(W + (N,)) for N in x.shape]
            index = tuple(self.rng.integers(0, N, size=W) for N in x.shape)
            v = cv.T3CorewiseTangent(tuple(tuple(self.rng.standard_normal(c.shape) for c in cores)
                                           for cores in x.data))
            for lb, rb in self.cases(x.tt_ranks[0], x.tt_ranks[-1]):
                args = dict(incoming_left=lb, incoming_right=rb)
                for kind in ('apply', 'entries', 'probe'):
                    with self.subTest(d=len(x.shape), kind=kind, left=np.shape(lb), right=np.shape(rb)):
                        sample = index if kind == 'entries' else ww
                        Jv = getattr(x, kind + '_corewise_tangent')(sample, v, **args)
                        c = (tuple(self.rng.standard_normal(z.shape) for z in Jv) if kind == 'probe'
                             else self.rng.standard_normal(Jv.shape))
                        g = getattr(x, kind + '_corewise_transpose')(sample, c, **args)
                        lhs = sum(np.sum(a * b) for a, b in zip(c, Jv)) if kind == 'probe' else np.sum(c * Jv)
                        self.assertClose(g.pair(v), lhs)
                        # and against the dense derivative: the tensor is linear in each core, so its derivative is
                        # the sum over the cores of the tensor with that core replaced by its direction
                        dX = sum(t3.TuckerTensorTrain(*(tuple(B[i] if (part, i) == (p, j) else A[i]
                                                              for i in range(len(A)))
                                                        for part, (A, B) in enumerate(zip(x.data, v.data))))
                                 .to_dense(left_boundary='open', right_boundary='open')
                                 for p in (0, 1) for j in range(len(x.shape)))
                        sample_ww = one_hot(index, x.shape) if kind == 'entries' else ww
                        dense = truth('probe' if kind == 'probe' else 'apply', dX, sample_ww, lb, rb, 0)
                        for a, b in zip(Jv, dense) if kind == 'probe' else ((Jv, dense),):
                            self.assertClose(a, b)

    def test_the_blocks_per_sample(self):
        """With ``sum_over_samples=False`` the blocks of sample ``w`` are the transpose of that sample alone: the open
        legs are contracted within each sample, never kept or read at one slot."""
        x = self.t3(*STRUCTURES[1], stack=(2,))
        u = UT3.from_t3(x)
        ww = [self.rng.standard_normal(W + (N,)) for N in x.shape]
        legs = dict(incoming_left='open', incoming_right='open')
        for kind in ('apply', 'probe'):
            z = getattr(x, kind)(ww, **legs)
            c = (tuple(self.rng.standard_normal(a.shape) for a in z) if kind == 'probe'
                 else self.rng.standard_normal(z.shape))
            each = getattr(x, kind + '_corewise_transpose')(ww, c, sum_over_samples=False, **legs)
            for w in range(W[0]):
                with self.subTest(kind=kind, sample=w):
                    one = getattr(x, kind + '_corewise_transpose')(
                        [a[w:w + 1] for a in ww], tuple(a[w:w + 1] for a in c) if kind == 'probe' else c[w:w + 1],
                        **legs)
                    for got, expected in zip(each.data[0] + each.data[1], one.data[0] + one.data[1]):
                        self.assertClose(got[w], expected)
        c = self.rng.standard_normal(W + (2, u.r, u.r))                 # the uniform layer: W + C + (r, r)
        each = u.apply_corewise_transpose(PV.pack(ww, N=u.N), c, sum_over_samples=False, **legs)
        whole = u.apply_corewise_transpose(PV.pack(ww, N=u.N), c, **legs)
        real = lambda pair: ut3_masking.ut3_apply_masks((*pair, u.shape), u.masks.data)[:2]
        summed = tuple(a.sum(axis=1) for a in each.data[:2])            # (d,) + W + C + ...: W after the mode axis
        for got, expected in zip(real(summed), real(whole.data[:2])):
            self.assertClose(got, expected)

    def test_the_corewise_hessians(self):
        """The Hessian of ``<c, z(x)>`` applied to ``v`` is the derivative of the transpose along ``v``, a polynomial
        of degree ``2d - 1 = 3`` in the step: the five-point central difference is exact for it, to rounding."""
        x = self.t3(*STRUCTURES[1])
        ww = [self.rng.standard_normal(W + (N,)) for N in x.shape]
        v = cv.T3CorewiseTangent(tuple(tuple(self.rng.standard_normal(c.shape) for c in cores) for cores in x.data))
        moved = lambda s: t3.TuckerTensorTrain(*(tuple(a + s * b for a, b in zip(A, B))
                                                 for A, B in zip(x.data, v.data)))
        for lb, rb in self.cases(x.tt_ranks[0], x.tt_ranks[-1]):
            args = dict(incoming_left=lb, incoming_right=rb)
            for kind in ('apply', 'probe'):
                with self.subTest(kind=kind, left=np.shape(lb), right=np.shape(rb)):
                    z = getattr(x, kind)(ww, **args)
                    c = (tuple(self.rng.standard_normal(a.shape) for a in z) if kind == 'probe'
                         else self.rng.standard_normal(z.shape))
                    Kv = getattr(x, kind + '_corewise_hessian')(ww, c, v, **args)
                    at = lambda s: (lambda g: g.data[0] + g.data[1])(
                        getattr(moved(s), kind + '_corewise_transpose')(ww, c, **args))
                    for got, p1, m1, p2, m2 in zip(Kv.data[0] + Kv.data[1], at(0.5), at(-0.5), at(1.0), at(-1.0)):
                        self.assertClose(got, (8 * (p1 - m1) - (p2 - m2)) / 6, 1e-9)

    def test_the_uniform_transposes(self):
        u, x = self.gappy(*STRUCTURES[1])
        ww = [self.rng.standard_normal(W + (N,)) for N in x.shape]
        pw = PV.pack(ww, N=u.N)
        g0 = u.apply_corewise_transpose(pw, np.ones(W))
        v = cv.UT3CorewiseTangent(tuple(self.rng.standard_normal(a.shape) for a in g0.data[:2]), u.shape, u.masks)
        for lb, rb in self.cases(u.r, u.r):
            args = dict(incoming_left=lb, incoming_right=rb)
            with self.subTest(left=np.shape(lb), right=np.shape(rb)):
                Jv = u.apply_corewise_tangent(pw, v, **args)
                c = self.rng.standard_normal(Jv.shape)
                self.assertClose(u.apply_corewise_transpose(pw, c, **args).pair(v), np.sum(c * Jv))
                if not (isinstance(rb, str) and rb == 'open'):                          # a probe's right leg cannot be open in a PackedVectors
                    Jv = u.probe_corewise_tangent(pw, v, **args)
                    c = PV(self.rng.standard_normal(Jv.array.shape), u.shape)
                    self.assertClose(u.probe_corewise_transpose(pw, c, **args).pair(v),
                                     sum(np.sum(a * b) for a, b in zip(c.unpack(), Jv.unpack())))
        legs = dict(incoming_left='open', incoming_right='open')
        frame = t3m.MANIFOLD.base_point(u).frame
        t = t3m.MANIFOLD.randn(frame, entrywise=True)
        for lb, rb in self.cases(frame.rL, frame.rR):
            args = dict(incoming_left=lb, incoming_right=rb)
            with self.subTest(frame=True, left=np.shape(lb), right=np.shape(rb)):
                Jt = t.apply(pw, **args)
                c = self.rng.standard_normal(Jt.shape)
                self.assertClose(frame.apply_transpose(pw, c, **args).pair(t), np.sum(c * Jt))

    def test_the_frame_transposes_and_the_dense_adjoint(self):
        legs = dict(incoming_left='open', incoming_right='open')
        for structure in STRUCTURES:
            x = self.t3(*structure)
            frame = t3m.MANIFOLD.base_point(x).frame
            ww = [self.rng.standard_normal(W + (N,)) for N in x.shape]
            index = tuple(self.rng.integers(0, N, size=W) for N in x.shape)
            v = t3m.MANIFOLD.randn(frame, entrywise=True)
            X = v.to_dense('open', 'open')
            for lb, rb in self.cases(frame.left_ranks[0], frame.right_ranks[-1]):
                args = dict(incoming_left=lb, incoming_right=rb)
                for kind in ('apply', 'entries', 'probe'):
                    with self.subTest(d=len(x.shape), kind=kind, left=np.shape(lb), right=np.shape(rb)):
                        sample = index if kind == 'entries' else ww
                        dense = truth('probe' if kind == 'probe' else 'apply', X,
                                      one_hot(index, x.shape) if kind == 'entries' else ww, lb, rb, 0)
                        c = (tuple(self.rng.standard_normal(z.shape) for z in dense) if kind == 'probe'
                             else self.rng.standard_normal(dense.shape))              # the value's shape, legs too
                        g = getattr(frame, kind + '_transpose')(sample, c, **args)
                        lhs = (sum(np.sum(a * b) for a, b in zip(c, dense)) if kind == 'probe'
                               else np.sum(c * dense))
                        self.assertClose(g.pair(v), lhs)                      # <J^T c, v> = <c, dense J v>
                        self.assertEqual([a.shape for a in g.coordinates[0] + g.coordinates[1]],
                                         [a.shape for a in v.coordinates[0] + v.coordinates[1]])

    def test_f_and_the_blocks_have_their_usual_shapes(self):
        x = self.t3(*STRUCTURES[1], stack=(2,))
        ww = [self.rng.standard_normal(W + (N,)) for N in x.shape]
        legs = dict(incoming_left='open', incoming_right='open')
        for kind in ('apply', 'probe'):
            with self.subTest(kind=kind):
                zero = lambda z: tuple(np.zeros_like(a) for a in z) if kind == 'probe' else np.zeros_like(z)
                (z,) = sv.sampling_variables(kind, x.data, ww, ('z',), **legs)
                f, g = sv.sampling_variables(kind, x.data, ww, ('f', 'g'), y=zero(z), **legs)
                (z1,) = sv.sampling_variables(kind, x.data, ww, ('z',))
                f1, g1 = sv.sampling_variables(kind, x.data, ww, ('f', 'g'), y=zero(z1))
                self.assertEqual(f.shape, f1.shape)
                self.assertEqual([a.shape for a in g[0] + g[1]], [a.shape for a in g1[0] + g1[1]])
                squares = (sum(np.sum(a ** 2, axis=(0, 2, 3, 4)) for a in z) if kind == 'probe'
                           else np.sum(z ** 2, axis=(0, 2, 3)))
                self.assertClose(f, squares / 2)                                    # f sums over the legs too


class TestRaises(_Case):

    def test_a_wrong_vector_or_string(self):
        x = self.t3(*STRUCTURES[1], stack=(2,))
        u = UT3.from_t3(x)
        ww = [self.rng.standard_normal(W + (N,)) for N in x.shape]
        for bad in (np.ones(3), np.ones((4, 2)), np.ones(W + (3, 2)), np.ones((2, 3, 2))):
            with self.subTest(shape=bad.shape):
                with self.assertRaisesRegex(ValueError, r'^TuckerTensorTrain\.apply: incoming_left (has shape|and )'):
                    x.apply(ww, incoming_left=bad)
                with self.assertRaisesRegex(ValueError, r'^(UniformTuckerTensorTrain\.apply: incoming_left (has shape|and )|'
                                                        r'UniformTuckerTensorTrain\.apply: self\.masks\.tt_edge_mask and incoming_left disagree|'
                                                        r'sampling_variables: incoming_left has shape)'):
                    u.apply(PV.pack(ww, N=u.N), incoming_left=bad)     # the real leg: its mask, or the engine's
        with self.assertRaisesRegex(TypeError, r"^TuckerTensorTrain\.probe: incoming_right must be one of: .*; got 'zeros'"):
            x.probe(ww, incoming_right='zeros')
        with self.assertRaisesRegex(TypeError, r'^TuckerTensorTrain\.apply: incoming_right must be one of: .*BoundaryMessage; got a list'):
            x.apply(ww, incoming_right=[1.0, 2.0, 3.0])

    def test_a_held_chain_with_an_open_leg(self):
        x = self.t3(*STRUCTURES[1])
        ww = [self.rng.standard_normal(W + (N,)) for N in x.shape]
        (mu,) = sv.sampling_variables('apply', x.data, ww, ('mu',))
        with self.assertRaisesRegex(ValueError, 'holds only variables of the type of z'):
            sv.sampling_variables('apply', x.data, ww, ('z',), held=sv.HeldVariables(mu=mu), incoming_left='open')
        (z,) = sv.sampling_variables('apply', x.data, ww, ('z',), incoming_left='open')
        with self.assertRaisesRegex(ValueError, 'the held Jp has shape'):                 # the legs are in its shape
            sv.sampling_variables('apply', x.data, ww, ('JtJp',), held=sv.HeldVariables(Jp=z[:, :1]),
                                  incoming_left='open')


class TestAcrossACut(_Case):
    """Two pieces reproduce the whole (docs/boundary_legs.md, "Sampling"; docs/contributor/boundary_internals.md)."""

    def pieces(self):
        x = self.t3(*STRUCTURES[2])
        return x, x.segment(0, 2), x.segment(2, 4)

    def test_a_value_is_the_product_of_the_pieces_and_a_piece_in_its_environment(self):
        x, a, b = self.pieces()
        ww = [self.rng.standard_normal(W + (N,)) for N in x.shape]
        index = tuple(self.rng.integers(0, N, size=W) for N in x.shape)
        lam, rho = self.rng.standard_normal(W + (2,)), self.rng.standard_normal(W + (3,))
        for kind, sample in (('apply', ww), ('entries', index)):
            with self.subTest(kind=kind):
                whole = getattr(x, kind)(sample, incoming_left=lam, incoming_right=rho)
                open_ = dict(incoming_left='open', incoming_right='open')
                Ta, Tb = getattr(a, kind)(sample[:2], **open_), getattr(b, kind)(sample[2:], **open_)
                self.assertClose(whole, np.einsum('wa,wak,wkb,wb->w', lam, Ta, Tb, rho))
                (mu,) = sv.sampling_variables(kind, a.data, sample[:2], ('outgoing_right',), incoming_left=lam)
                self.assertClose(whole, getattr(b, kind)(sample[2:], incoming_left=mu, incoming_right=rho))
                (nu,) = sv.sampling_variables(kind, b.data, sample[2:], ('outgoing_left',), incoming_right=rho)
                self.assertClose(whole, getattr(a, kind)(sample[:2], incoming_left=lam, incoming_right=nu))

    def test_the_blocks_of_g_in_rounds(self):
        """Round 1: the plain chains across the cut; round 2: the value and the seed; round 3: each piece's transpose
        with the other's outgoing message as its boundary vector. The blocks are the whole's."""
        x, a, b = self.pieces()
        ww = [self.rng.standard_normal(W + (N,)) for N in x.shape]
        lam, rho = self.rng.standard_normal(W + (2,)), self.rng.standard_normal(3)
        y = self.rng.standard_normal(W)
        whole = x.apply_corewise_transpose(ww, x.apply(ww, incoming_left=lam, incoming_right=rho) - y,
                                           incoming_left=lam, incoming_right=rho)
        (mu,) = sv.sampling_variables('apply', a.data, ww[:2], ('outgoing_right',), incoming_left=lam)   # round 1
        (nu,) = sv.sampling_variables('apply', b.data, ww[2:], ('outgoing_left',), incoming_right=rho)
        c = b.apply(ww[2:], incoming_left=mu, incoming_right=rho) - y                         # round 2
        ga = a.apply_corewise_transpose(ww[:2], c, incoming_left=lam, incoming_right=nu)          # round 3
        gb = b.apply_corewise_transpose(ww[2:], c, incoming_left=mu, incoming_right=rho)
        for got, expected in zip(ga.data[0] + gb.data[0] + ga.data[1] + gb.data[1], whole.data[0] + whole.data[1]):
            self.assertClose(got, expected)

    def test_a_tangent_is_the_top_right_block_of_the_block_transfer_matrices(self):
        legs = dict(incoming_left='open', incoming_right='open')
        x = self.t3(*STRUCTURES[2])
        frame = t3m.MANIFOLD.base_point(x).frame
        v = t3m.MANIFOLD.randn(frame, entrywise=True)                   # varies in both pieces
        ww = [self.rng.standard_normal(W + (N,)) for N in x.shape]
        whole = v.apply(ww, **legs)

        def blocks(piece, sample):                                      # [[T_L, T_dot], [0, T_R]], one per sample
            D, U, L, R = piece.frame.data
            TL = t3.TuckerTensorTrain(D, L).apply(sample, **legs)
            TR = t3.TuckerTensorTrain(D, R).apply(sample, **legs)
            Td = piece.apply(sample, **legs)
            top = np.concatenate([TL, Td], axis=-1)
            bottom = np.concatenate([np.zeros(TR.shape[:-1] + (TL.shape[-1],)), TR], axis=-1)
            return np.concatenate([top, bottom], axis=-2), TL.shape[-2], TR.shape[-1]

        M1, rL0, _ = blocks(v.segment(0, 2), ww[:2])
        M2, _, rRd = blocks(v.segment(2, 4), ww[2:])
        product = np.einsum('wij,wjk->wik', M1, M2)
        self.assertClose(whole, product[:, :rL0, -rRd:])

    def test_on_the_uniform_layer(self):
        x, _, _ = self.pieces()
        u = UT3.from_t3(x, r=6, N=8)
        a, b = u.segment(0, 2), u.segment(2, 4)
        ww = [self.rng.standard_normal(W + (N,)) for N in x.shape]
        lam, rho = self.rng.standard_normal(W + (6,)), self.rng.standard_normal(W + (6,))
        whole = u.apply(PV.pack(ww, N=8), incoming_left=lam, incoming_right=rho)
        open_ = dict(incoming_left='open', incoming_right='open')
        Ta, Tb = a.apply(PV.pack(ww[:2], N=8), **open_), b.apply(PV.pack(ww[2:], N=8), **open_)
        self.assertClose(whole, np.einsum('wa,wak,wkb,wb->w', lam, Ta, Tb, rho))
        (message,) = sv.sampling_variables('apply', a.supercores, PV.pack(ww[:2], N=8).array, ('outgoing_right',),
                                                 incoming_left=lam)
        self.assertClose(whole, b.apply(PV.pack(ww[2:], N=8), incoming_left=message, incoming_right=rho))
        # the blocks of g in rounds: the chains across the cut, the seed, each piece's transpose
        (back,) = sv.sampling_variables('apply', b.supercores, PV.pack(ww[2:], N=8).array, ('outgoing_left',),
                                              incoming_right=rho)
        c = whole - self.rng.standard_normal(W)
        g = u.apply_corewise_transpose(PV.pack(ww, N=8), c, incoming_left=lam, incoming_right=rho)
        ga = a.apply_corewise_transpose(PV.pack(ww[:2], N=8), c, incoming_left=lam, incoming_right=back)
        gb = b.apply_corewise_transpose(PV.pack(ww[2:], N=8), c, incoming_left=message, incoming_right=rho)
        real = lambda pair: ut3_masking.ut3_apply_masks((*pair, u.shape), u.masks.data)[:2]
        for got, expected in zip(real(tuple(np.concatenate(parts) for parts in zip(ga.data[:2], gb.data[:2]))), real(g.data[:2])):
            self.assertClose(got, expected)
        # a tangent at a uniform frame, cut in two
        legs = dict(incoming_left='open', incoming_right='open')
        frame = t3m.MANIFOLD.base_point(u).frame
        v = t3m.MANIFOLD.randn(frame, entrywise=True)
        T = v.apply(PV.pack(ww, N=8), **legs)

        def blocks(piece, sample):
            D, U, L, R, shape, masks = piece.frame.data
            left, right = masks[2], masks[3]
            TL = UT3(D, L, shape, ut3.UT3Masks(masks[0], left)).apply(sample, **legs)
            TR = UT3(D, R, shape, ut3.UT3Masks(masks[0], right)).apply(sample, **legs)
            Td = piece.apply(sample, **legs)
            top = np.concatenate([TL, Td], axis=-1)
            bottom = np.concatenate([np.zeros(TR.shape[:-1] + (TL.shape[-1],)), TR], axis=-1)
            return np.concatenate([top, bottom], axis=-2), TL.shape[-2], TR.shape[-1]

        M1, rL0, _ = blocks(v.segment(0, 2), PV.pack(ww[:2], N=8))
        M2, _, rRd = blocks(v.segment(2, 4), PV.pack(ww[2:], N=8))
        self.assertClose(T, np.einsum('wij,wjk->wik', M1, M2)[:, :rL0, -rRd:])


if __name__ == '__main__':
    unittest.main()
