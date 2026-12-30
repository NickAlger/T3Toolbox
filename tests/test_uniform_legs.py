# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""A uniform function that keeps the boundary legs leaves them exactly as they were: slot ``k`` of a leg is component ``k`` of what
the caller joins to it, so the end masks and the slots do not move, wide and with gaps as they may be.

And a uniform leg is as wide as the padding: a closing vector and a part of a message have one entry for each slot, and an open leg is
an axis of that length, read at its real slots.

Tensors are compared slot for slot. The expected one is the ragged library's result for the T3 cut out by the masks, put back
into those slots."""
import re
import unittest

import numpy as np

import _frames_as_data as frames_as_data
from _masking_caller import inner_product_derivative, masked_sampling_variables, tangent_chain
import t3toolbox.fitting as fitting
import t3toolbox.manifold as t3m
import t3toolbox.optimizers as opt
import t3toolbox.safety as safety
import t3toolbox.tangent_vectors as bvf
import t3toolbox.tucker_tensor_train as t3
import t3toolbox.uniform_tangent_vectors as ubv
import t3toolbox.uniform_tucker_tensor_train as ut3
import t3toolbox.backend.algebra.fv_operations as fv_operations
import t3toolbox.backend.algebra.t3_operations as t3_operations
import t3toolbox.backend.algebra.ut3_linalg as ut3_linalg
import t3toolbox.backend.algebra.ut3_masking as ut3_masking
import t3toolbox.backend.algebra.ufv_masking as ufv_masking
import t3toolbox.backend.algebra.ufv_operations as ufv_operations
import t3toolbox.backend.algebra.utv_operations as utv_operations
import t3toolbox.backend.optimization.fitting as bfit
import t3toolbox.backend.sampling.sampling_variables as sv
import t3toolbox.backend.sampling.ut3_sampling as ut3_sampling
from t3toolbox.backend.base.common import jax_available

WIDTHS = (5, 6)                       # (n, r)
OPEN = ('open', 'open')
bits = lambda *rows: np.array(rows, dtype=bool)

# the end masks: one row for each stack element
WIDE = bits([1, 0, 1, 1, 0, 0]), bits([0, 1, 0, 0, 1, 0])
WIDE_STACK = bits([1, 0, 1, 1, 0, 0], [0, 0, 0, 1, 0, 1]), bits([0, 1, 0, 0, 1, 0], [1, 1, 0, 0, 0, 1])
UNEVEN_STACK = bits([1, 0, 1, 1, 0, 0], [0, 0, 0, 0, 1, 0]), bits([0, 1, 0, 0, 0, 0], [1, 1, 0, 0, 0, 1])    # legs of different sizes
ONE_SLOT = bits([0, 0, 0, 1, 0, 0]), bits([0, 0, 0, 0, 0, 1])

# name: shape, Tucker ranks, interior TT ranks, end masks, sharing labels that fit
CASES = {
    'wide':         ((6, 5, 6), (3, 4, 3),                 (4, 5),           WIDE,       (0, 1, 0)),
    'stacked':      ((6, 5, 6), ((3, 2), (4, 3), (3, 2)),  ((4, 2), (5, 3)), WIDE_STACK, (0, 1, 0)),
    'uneven stack': ((6, 5, 6), ((3, 2), (4, 3), (3, 2)),  ((4, 2), (5, 3)), UNEVEN_STACK, (0, 1, 0)),
    'one slot':     ((6, 5, 6), (3, 4, 3),                 (3, 3),           ONE_SLOT,   (0, 1, 0)),
    'one mode':     ((6,),      (4,),                      (),               WIDE,       (0,)),
    'two modes':    ((6, 6),    (5, 5),                    (4,),             WIDE,       (0, 0)),
}


def uniform(name, tied):
    """The case's uniform T3: gaps in every mask, the end masks as given, junk in the padding."""
    shape, tucker_ranks, bonds, (left, right), sharing = CASES[name]
    rng, (n, r), d, N = np.random.default_rng(sorted(CASES).index(name)), WIDTHS, len(shape), 7
    C = (len(left),) if len(left) > 1 else ()

    def mask(ranks, width):
        out = np.zeros((len(ranks),) + C + (width,), dtype=bool)
        for at in np.ndindex(out.shape[:-1]):
            out[at][rng.permutation(width)[:np.asarray(ranks)[at]]] = True
        return out
    tkm = mask(tucker_ranks, n)
    ttm = np.concatenate([left.reshape((1,) + C + (r,)), mask(bonds, r).reshape((d - 1,) + C + (r,)), right.reshape((1,) + C + (r,))])
    tk, tt = rng.standard_normal((d,) + C + (n, N)), rng.standard_normal((d,) + C + (r, n, r))
    for i in range(d):
        j = sharing.index(sharing[i])
        tkm[i] = tkm[j]
        if tied:
            tk[i] = tk[j]
    return ut3.UniformTuckerTensorTrain(tk, tt, shape, ut3.UT3Masks(tkm, ttm))


def slots(u, c):
    """The real slots of every Tucker edge and bond of the stack element ``c``."""
    return tuple([np.flatnonzero(m[(slice(None),) + c][i]) for i in range(len(m))] for m in u.masks.data)


def cut_out(u, c):
    """The ragged T3 of the stack element ``c``: the real slots, in their order."""
    kn, kr = slots(u, c)
    at = lambda sc, i: np.asarray(sc)[(i,) + c]
    return t3.TuckerTensorTrain(
        tuple(at(u.tucker_supercore, i)[np.ix_(kn[i], np.arange(N))] for i, N in enumerate(u.shape)),
        tuple(at(u.tt_supercore, i)[np.ix_(kr[i], kn[i], kr[i + 1])] for i in range(u.d)))


def dense(x):
    """The tensor of a ragged T3 with its legs as axes, by plain contractions."""
    T = np.eye(x.tt_ranks[0])
    for B, G in zip(*x.data):
        T = np.einsum('...a,abc,bn->...nc', T, G, B)
    return T


def on_the_legs(T, left, right):
    """A tensor whose legs list the real slots, put into those slots of legs as wide as the masks."""
    out = np.zeros((len(left),) + T.shape[1:-1] + (len(right),))
    out[np.ix_(left, *(range(N) for N in T.shape[1:-1]), right)] = T
    return out


def read(T, left, right):
    """A tensor ``C+(r,)+shape+(r,)`` with the legs of a uniform T3 as axes, read through their masks ``C+(r,)``: zero at the other slots."""
    left = left.reshape(left.shape + (1,) * (T.ndim - left.ndim))
    right = right.reshape(right.shape[:-1] + (1,) * (T.ndim - right.ndim) + right.shape[-1:])
    return np.where(left & right, T, 0.0)


def with_ends(u, left, right):
    """``u`` with other end masks: the same cores."""
    tkm, ttm = u.masks.data
    return ut3.UniformTuckerTensorTrain(*u.supercores, u.shape, ut3.UT3Masks(tkm, np.concatenate([left[None], ttm[1:-1], right[None]])))


def scales(x):
    return [1.0 + np.arange(N) for N in x.shape]


CAPS = dict(max_tucker_ranks=2, max_tt_ranks=2)
METHODS = {     # name: (the uniform function, the ragged one, whether it takes sharing)
    'apply_masks':          (lambda x, s: x.apply_masks(),                      lambda x, s: x, False),
    'a multiple':           (lambda x, s: 2.5 * x,                              lambda x, s: 2.5 * x, False),
    'the negative':         (lambda x, s: -x,                                   lambda x, s: -1.0 * x, False),
    'unscale_modes':        (lambda x, s: x.unscale_modes(ut3.PackedVectors.pack(scales(x), N=x.N)), lambda x, s: x.unscale_modes(scales(x)), False),
    'widened, narrowed':    (lambda x, s: x.widened(n=x.n + 1, r=x.r + 2).narrowed(r=x.r), lambda x, s: x, False),
    'squash_tails, open':   (lambda x, s: x.squash_tails('open', 'open'),       lambda x, s: x, False),
    'corewise base_point':  (lambda x, s: t3m.COREWISE.base_point(x),           lambda x, s: x, False),
    'corewise retract':     (lambda x, s: t3m.COREWISE.retract(x, 0.0 * t3m.COREWISE.randn(x)), lambda x, s: x, False),
    'down_orthogonalize':   (lambda x, s: x.down_orthogonalize_tucker_cores(),  lambda x, s: x, False),
    'up_orthogonalize':     (lambda x, s: x.up_orthogonalize_tt_cores(),        lambda x, s: x, False),
    'left_orthogonalize':   (lambda x, s: x.left_orthogonalize_tt_cores(),      lambda x, s: x, False),
    'right_orthogonalize':  (lambda x, s: x.right_orthogonalize_tt_cores(),     lambda x, s: x, False),
    't3svd':                (lambda x, s: x.t3svd(sharing=s)[0],                lambda x, s: x, True),
    't3svd, capped':        (lambda x, s: x.t3svd(sharing=s, **CAPS)[0],        lambda x, s: x.t3svd(sharing=s, **CAPS)[0], True),
    't3svd, orthogonal in': (lambda x, s: x.down_orthogonalize_tucker_cores().right_orthogonalize_tt_cores().t3svd(
                                 assume_orthogonal=True, **CAPS)[0],            lambda x, s: x.t3svd(**CAPS)[0], False),
    'adjust, to the left':  (lambda x, s: x.rank_adjustment_sweep('right_to_left', sharing=s), lambda x, s: x, True),
    'adjust, to the right': (lambda x, s: x.rank_adjustment_sweep('left_to_right', sharing=s), lambda x, s: x, True),
    'base_point':           (lambda x, s: (t3m.MANIFOLD if s is None else t3m.shared(t3m.MANIFOLD, s)).base_point(x).to_ut3(),
                             lambda x, s: x, True),
    'base point of a t3svd': (lambda x, s: ubv.ut3svd_orthogonal_representations(x, sharing=s, **CAPS)[0].to_ut3(),
                              lambda x, s: x.t3svd(sharing=s, **CAPS)[0], True),
}


class TestLegsStay(unittest.TestCase):
    def assert_on_the_same_legs(self, y, end_masks, expected, tol=1e-10):
        """``y`` has these end masks, and its tensors, slot for slot, are the ``expected`` ones, whose legs list the real slots."""
        ttm = y.masks.tt_edge_mask
        for got, want in zip((ttm[0], ttm[-1]), end_masks):
            np.testing.assert_array_equal(got, np.broadcast_to(want, got.shape))
        left, right = (np.asarray(m) for m in (ttm[0], ttm[-1]))
        for c, T in expected:
            W = on_the_legs(T, left[c], right[c])
            Y = on_the_legs(dense(cut_out(y, c)), left[c], right[c])
            self.assertLessEqual(np.linalg.norm(Y - W), tol * np.linalg.norm(W))

    def cases(self, takes_sharing=True):
        for name in CASES:
            for sharing in (None, CASES[name][-1]) if takes_sharing else (None,):
                with self.subTest(case=name, sharing=sharing):
                    yield name, uniform(name, tied=sharing is not None), sharing

    def test_a_t3_in_a_t3_out(self):
        for method, (function, ragged, takes_sharing) in METHODS.items():
            with self.subTest(method=method):
                for _, x, sharing in self.cases(takes_sharing):
                    y = function(x, sharing)
                    self.assert_on_the_same_legs(y, x.masks.tt_edge_mask[[0, -1]],
                                                 [(c, dense(ragged(cut_out(x, c), sharing))) for c in np.ndindex(x.stack_shape)])

    def test_the_frame(self):
        """The tensor's legs are ``left[0]`` and ``right[d]``."""
        for _, x, sharing in self.cases():
            p = t3m.MANIFOLD.base_point(x)
            np.testing.assert_array_equal(p.frame.masks.frame_left_mask[0], x.masks.tt_edge_mask[0])
            np.testing.assert_array_equal(p.frame.masks.frame_right_mask[-1], x.masks.tt_edge_mask[-1])
            self.assertTrue(np.all(p.frame.is_orthogonal()))

    def test_uniform_minimal(self):
        for sharing in (None, (0, 1, 0)):
            for ranks in ((3, 3), (6, 6)):                       # with minimal ranks, and with wasted ones
                with self.subTest(sharing=sharing, ranks=ranks):
                    x = uniform('one slot', tied=sharing is not None)
                    if ranks == (6, 6):
                        x = ut3.UniformTuckerTensorTrain(x.tucker_supercore, x.tt_supercore, x.shape, ut3.UT3Masks(
                            x.masks.tucker_edge_mask, np.stack([x.masks.tt_edge_mask[0], *np.ones((2, 6), bool), x.masks.tt_edge_mask[-1]])))
                    y = ut3._from_data(bfit.uniform_minimal(x.data, sharing))
                    self.assertTrue(np.all(y.has_minimal_ranks(sharing)))
                    self.assert_on_the_same_legs(y, x.masks.tt_edge_mask[[0, -1]], [((), dense(cut_out(x, ())))])

    def test_retract(self):
        """Against the ragged retraction, and against the truncation of the T3 with ``d + 2`` modes whose first and last modes
        are the legs: the legs are axes of what is truncated, and no closing enters."""
        for name, x, sharing in self.cases():
            geometry = t3m.MANIFOLD if sharing is None else t3m.shared(t3m.MANIFOLD, sharing)
            p = geometry.base_point(x)
            for K in ((), (2,)):
                np.random.seed(0)
                with self.subTest(K=K), safety.unsafe():    # at full Tucker rank v's Tucker part is rounding, which reads as untied
                    v = geometry.randn(p.frame if sharing is None else p, K)
                    y = geometry.retract(p, v)
                    self.assertEqual(y.r, x.r)
                    expected = []
                    for k in np.ndindex(K):
                        for c in np.ndindex(x.stack_shape):
                            at = p.unstack()[c[0]] if c else p
                            w = v.unstack_frame()[c[0]] if c else v
                            w = w.unstack_tangents()[k[0]] if k else w
                            q, w = at.to_t3basepoint(), w.to_t3tangent()
                            expected.append((k + c, dense(geometry.retract(q, w))))
                            if sharing is None:
                                expected.append((k + c, legs_as_modes_truncation(q, w)))
                    self.assert_on_the_same_legs(y, x.masks.tt_edge_mask[[0, -1]], expected, tol=1e-8)


W = (3,)                             # the samples


def real(b, mask, c, n_lead=0):
    """What a uniform boundary argument, or an axis of a seed for an open leg, is for the ragged T3 of the element ``c``: the entries at
    the real slots, in ascending order. ``n_lead`` axes stand before ``C``."""
    if isinstance(b, str):
        return b
    b = b if b.ndim == 1 else b[(slice(None),) * n_lead + c]
    return b[..., np.flatnonzero(mask[c])]


class TestALegIsAsWideAsThePadding(unittest.TestCase):
    """Every function that takes a leg, at wide gappy end masks: it is the ragged function on the T3 cut out, whose legs list the real
    slots in ascending order, element by element of a stack whose legs may have different numbers of them."""
    NAMES = 'wide', 'stacked', 'uneven stack', 'one mode'

    def setUp(self):
        self.rng = np.random.default_rng(0)

    def assert_close(self, got, want, tol=1e-10):
        got, want = np.asarray(got), np.asarray(want)
        self.assertEqual(got.shape, want.shape)
        self.assertLessEqual(np.linalg.norm(got - want), tol * (np.linalg.norm(want) + 1e-300))

    def arguments(self, C, lead=()):
        """Pairs of boundary arguments: words, one vector for all, one for each element (and sample)."""
        n, r = self.rng.standard_normal, WIDTHS[1]
        return [('ones', 'ones'), ('open', 'open'), (n(r), 'open'), ('open', n(lead + C + (r,))), (n(lead + C + (r,)), n(r))]

    def other_junk(self, b, mask):
        """``b`` with other entries at the slots that are not real."""
        if isinstance(b, str):
            return b
        free = ~mask if b.ndim > 1 else ~mask.reshape(-1, mask.shape[-1]).any(axis=0)          # one vector for all: real in none
        return np.where(free, 1e3 * self.rng.standard_normal(b.shape), b)

    def check(self, f, ragged, x, ends, lead=(), stack_axis=0, n_edge=0, tol=1e-10):
        """``f(left, right)`` against ``ragged(c, left, right)`` for each element. A result has ``stack_axis`` axes, ``C``, an open left
        leg, its own ``n_edge`` axes, an open right leg."""
        C = x.stack_shape
        for left, right in self.arguments(C, lead):
            with self.subTest(left=np.shape(left) or left, right=np.shape(right) or right):
                got, again = f(left, right), f(self.other_junk(left, ends[0]), self.other_junk(right, ends[1]))
                for c in np.ndindex(C):
                    want = ragged(c, real(left, ends[0], c, len(lead)), real(right, ends[1], c, len(lead)))
                    at_c = []
                    for T in (got, again):
                        T = np.asarray(T)[(slice(None),) * stack_axis + c]
                        for b, mask, axis in ((right, ends[1][c], -1), (left, ends[0][c], stack_axis)):
                            if isinstance(b, str) and b == 'open':                              # an axis as wide as the leg, read at its real slots
                                self.assertEqual(T.shape[axis], len(mask))
                                T = np.compress(mask, T, axis=axis)
                        at_c.append(T)
                    self.assert_close(at_c[0], want, tol)
                    np.testing.assert_array_equal(*at_c)
        for wrong in (WIDTHS[1] - 1, WIDTHS[1] + 1, int(ends[0].sum(axis=-1).flat[0])):
            with self.assertRaises(ValueError):
                f(np.ones(wrong), 'ones')
            with self.assertRaises(ValueError):
                f('ones', np.ones(wrong))

    def cases(self):
        for name in self.NAMES:
            with self.subTest(case=name):
                x = uniform(name, tied=False)
                yield x, x.masks.tt_edge_mask[[0, -1]]

    def test_dense_and_norm(self):
        for x, ends in self.cases():
            self.check(x.to_dense, lambda c, *b: cut_out(x, c).to_dense(*b), x, ends)
            self.check(lambda *b: x.squash_tails(*b).to_dense(*(b_ if isinstance(b_, str) else 'ones' for b_ in b)),
                       lambda c, *b: cut_out(x, c).to_dense(*b), x, ends)
            for f in (lambda *b: x.norm(*b), lambda *b: x.norm(*b, use_orthogonalization=False)):
                def check(left, right):
                    got, want = f(left, right), x.to_dense(left, right)
                    self.assert_close(got, np.sqrt(np.sum(want ** 2, axis=tuple(range(len(x.stack_shape), want.ndim)))))
                for left, right in self.arguments(x.stack_shape):
                    check(left, right)

    def test_squash_tails_leaves_slot_0(self):
        for x, ends in self.cases():
            y = x.squash_tails('open', np.ones(x.r)).masks.tt_edge_mask
            np.testing.assert_array_equal(y[0], ends[0])
            np.testing.assert_array_equal(y[-1], np.broadcast_to(np.arange(x.r) == 0, ends[1].shape))

    def test_inner(self):
        """Slot ``k`` of one operand's leg with slot ``k`` of the other's. Two open legs have the same real slots; at a closed end, and with a
        matrix between the legs, each operand has its own."""
        letters = {'open': np.eye(6), 'ones': np.ones((6, 6))}
        for x, ends in self.cases():
            C = x.stack_shape
            tt = self.rng.standard_normal(x.tt_supercore.shape)
            M = self.rng.standard_normal(C + (6, 6))
            for left, right in (('open', 'ones'), ('ones', 'open'), ('open', 'open'), (M, 'ones'), ('open', M), (M, M)):
                open_ = [isinstance(b, str) and b == 'open' for b in (left, right)]
                y = with_ends(ut3.UniformTuckerTensorTrain(x.tucker_supercore, tt, x.shape, x.masks),
                              ends[0] if open_[0] else np.roll(ends[0], 1, axis=-1), ends[1] if open_[1] else ~ends[1])
                L, R = (np.broadcast_to(letters[b] if isinstance(b, str) else b, C + (6, 6)) for b in (left, right))
                want = []
                for c in np.ndindex(C):
                    X, Y = (on_the_legs(dense(cut_out(u, c)), u.masks.tt_edge_mask[0][c], u.masks.tt_edge_mask[-1][c]).reshape(6, -1, 6)
                            for u in (x, y))
                    want.append(np.einsum('aib,cid,ac,bd->', X, Y, L[c], R[c]))
                for orth in (True, False):
                    np.testing.assert_allclose(x.inner(y, left, right, use_orthogonalization=orth), np.reshape(want, C), atol=1e-8)

    def test_a_projection_meets_the_frame_slot_by_slot(self):
        """Against the ragged projection of the dense tensor. The tensor is padded as much as the frame, or more."""
        for x, ends in self.cases():
            frame, C = t3m.MANIFOLD.base_point(x).frame, x.stack_shape
            z = ut3.UniformTuckerTensorTrain(x.tucker_supercore, self.rng.standard_normal(x.tt_supercore.shape), x.shape, x.masks)
            q = t3m.MANIFOLD.base_point(z).frame

            def check(v, at_frame, Z):
                for c in np.ndindex(C):
                    left, right = (np.flatnonzero(m[c]) for m in ends)
                    ragged = (at_frame.unstack()[c[0]] if c else at_frame).to_t3frame()
                    want = t3m.MANIFOLD.project_ambient(ragged, Z[c][left][..., right], left_boundary='open', right_boundary='open').to_dense(*OPEN)
                    self.assert_close(read(v.to_dense(*OPEN)[c], ends[0][c], ends[1][c]), on_the_legs(want, ends[0][c], ends[1][c]), 1e-9)
            for y in (z, z.widened(n=z.n + 1, r=z.r + 2)):
                v = t3m.MANIFOLD.project_ambient(frame, y)
                check(v, frame, z.to_dense(*OPEN))
            check(t3m.MANIFOLD.transport(v, q), q, v.to_dense(*OPEN))              # the tangent's chain is twice as wide

    def samples(self, x):
        ww = [self.rng.standard_normal(W + (N,)) for N in x.shape]
        return ww, ut3.PackedVectors.pack(ww, N=x.N), tuple(self.rng.integers(0, N, W) for N in x.shape)

    def test_sampling(self):
        incoming = lambda b: dict(incoming_left=b[0], incoming_right=b[1])
        for x, ends in self.cases():
            ww, pw, index = self.samples(x)
            self.check(lambda *b: x.apply(pw, **incoming(b)), lambda c, *b: cut_out(x, c).apply(ww, **incoming(b)), x, ends, W, 1)
            self.check(lambda *b: x.entries(np.stack(index), **incoming(b)),
                       lambda c, *b: cut_out(x, c).entries(index, **incoming(b)), x, ends, W, 1)
            for i, N in enumerate(x.shape):
                self.check(lambda *b: np.moveaxis(np.moveaxis(ut3_sampling.ut3_probe(x.apply_masks().supercores, pw.array, **incoming(b))[i], -1 - (str(b[1]) == 'open'), 0)[:N],
                                                  0, -1 - (str(b[1]) == 'open')),
                           lambda c, *b: cut_out(x, c).probe(ww, **incoming(b))[i], x, ends, W, 1)

    def test_transposes(self):
        """The seed of a transpose has the open legs as axes, ``r`` wide; its entries at slots that are not real are not read."""
        for x, ends in self.cases():
            C = x.stack_shape
            ww, pw, _ = self.samples(x)
            for left, right in self.arguments(C, W):
                with self.subTest(left=np.shape(left) or left, right=np.shape(right) or right):
                    n_open = [isinstance(b, str) and b == 'open' for b in (left, right)]
                    seed = self.rng.standard_normal(W + C + (6,) * sum(n_open))
                    g = x.apply_corewise_transpose(pw, seed, incoming_left=left, incoming_right=right)
                    for c in np.ndindex(C):
                        s = seed[(slice(None),) + c]
                        if n_open[1]:
                            s = s[..., np.flatnonzero(ends[1][c])]
                        if n_open[0]:
                            s = s[:, np.flatnonzero(ends[0][c])]
                        want = cut_out(x, c).apply_corewise_transpose(ww, s, incoming_left=real(left, ends[0], c, 1),
                                                                      incoming_right=real(right, ends[1], c, 1))
                        kn, kr = slots(x, c)
                        for i, N in enumerate(x.shape):
                            B, G = (np.asarray(a)[(i,) + c] for a in g.data[:2])
                            self.assert_close(B[np.ix_(kn[i], np.arange(N))], want.data[0][i])
                            self.assert_close(G[np.ix_(kr[i], kn[i], kr[i + 1])], want.data[1][i])

    def test_tangents(self):
        for x, ends in self.cases():
            np.random.seed(0)
            v = t3m.MANIFOLD.randn(t3m.MANIFOLD.base_point(x).frame, (2,), entrywise=True)                    # K = (2,)
            ww, pw, _ = self.samples(x)
            at = lambda c: bvf.T3Tangent.stack_tangents((v.unstack_frame()[c[0]] if c else v).to_t3tangent())
            incoming = lambda b: dict(incoming_left=b[0], incoming_right=b[1])
            self.check(v.to_dense, lambda c, *b: at(c).to_dense(*b), x, ends, stack_axis=1)
            self.check(lambda *b: v.squash_tails(*b).to_dense(*(b_ if isinstance(b_, str) else 'ones' for b_ in b)),
                       lambda c, *b: at(c).to_dense(*b), x, ends, stack_axis=1)
            self.check(lambda *b: v.apply(pw, **incoming(b)), lambda c, *b: at(c).apply(ww, **incoming(b)), x, ends, W, 2)

    def test_messages(self):
        """The parts of a message at a frame, one in each basis, are as wide as the two bases' legs, and so is what goes out."""
        for x, ends in self.cases():
            np.random.seed(0)
            C, K = x.stack_shape, (2,)
            v = t3m.MANIFOLD.randn(t3m.MANIFOLD.base_point(x).frame, K, entrywise=True)
            ww, pw, _ = self.samples(x)
            masks, n = v.frame.masks, self.rng.standard_normal
            left, right = np.asarray(masks.frame_left_mask), np.asarray(masks.frame_right_mask)
            parts = dict(incoming_left=((n(W + C + (6,)), left[0]), (n(W + K + C + (6,)), right[0])),
                         incoming_right=((n(W + C + (6,)), right[-1]), (n(W + K + C + (6,)), left[-1])))
            want = ('Jp', 'outgoing_left', 'outgoing_right')
            ask = lambda at, sample, **messages: masked_sampling_variables('apply', at.frame.data, sample, want, coordinates=at.coordinates, **messages)
            Jp, to_left, to_right = ask(v, pw.array, **{k: sv.BoundaryMessage(a, b) for k, ((a, _), (b, _)) in parts.items()})
            junk = {k: sv.BoundaryMessage(*(self.other_junk(a, m) for a, m in p)) for k, p in parts.items()}
            np.testing.assert_array_equal(Jp, ask(v, pw.array, **junk)[0])
            for c in np.ndindex(C):
                at = bvf.T3Tangent.stack_tangents((v.unstack_frame()[c[0]] if c else v).to_t3tangent())
                Jp_, to_left_, to_right_ = ask(at, ww, **{k: sv.BoundaryMessage(real(a, ma, c, 1), real(b, mb, c, 2))
                                                          for k, ((a, ma), (b, mb)) in parts.items()})
                self.assert_close(Jp[(slice(None),) * 2 + c], Jp_)
                for got, ragged, (plain, dot) in ((to_left, to_left_, (right[0], left[0])), (to_right, to_right_, (left[-1], right[-1]))):
                    self.assertEqual((got.plain.shape[-1], got.dot.shape[-1]), (6, 6))
                    self.assert_close(got.plain[(slice(None),) + c][..., plain[c]], ragged.plain)
                    self.assert_close(got.dot[(slice(None),) * 2 + c][..., dot[c]], ragged.dot)
            for side, ((a, _), (b, _)) in parts.items():
                for wrong in (sv.BoundaryMessage(a[..., :5], b), sv.BoundaryMessage(a, b[..., :5])):
                    with self.assertRaisesRegex(ValueError, "padded width"):
                        ask(v, pw.array, **{side: wrong})

    def test_the_data_of_an_open_leg(self):
        """They are as wide as the leg. The engine reads them at every slot, so whoever has masks gives data that are zero at the slots that are
        not real, where ``z`` is zero."""
        for x, ends in self.cases():
            ww, pw, _ = self.samples(x)
            y = self.rng.standard_normal(W + x.stack_shape + (6, 6)) * ends[0][..., :, None] * ends[1][..., None, :]
            f, = masked_sampling_variables('apply', x.data, pw.array, ('f',), y=y, incoming_left='open', incoming_right='open')
            self.assert_close(f, 0.5 * np.sum((x.apply(pw, incoming_left='open', incoming_right='open') - y) ** 2, axis=(0, -2, -1)))

    def test_compiled(self):
        if not jax_available:
            self.skipTest('no jax')
        import jax
        x = uniform('uneven stack', tied=False)
        a, b = self.rng.standard_normal((2, 6)), self.rng.standard_normal(6)
        _, pw, _ = self.samples(x)
        jx, jw = x.to_jax(), ut3.PackedVectors(jax.numpy.asarray(pw.array), pw.mode_sizes)
        for f in (lambda u, w, a, b: u.to_dense(a, b), lambda u, w, a, b: u.to_dense('open', b), lambda u, w, a, b: u.norm(a, 'open'),
                  lambda u, w, a, b: u.inner(u, a[:, :, None] * a[:, None, :], 'open'),
                  lambda u, w, a, b: u.apply(w, incoming_left=b, incoming_right='open')):
            np.testing.assert_allclose(jax.jit(f)(jx, jw, a, b), f(x, pw, a, b), rtol=1e-4, atol=1e-3)


def power_of_2_size(blocks):
    """The largest power of 2 that is at most the largest absolute entry of the blocks; 1 where they are zero."""
    largest = max((np.max(np.abs(b)) for b in blocks if b.size), default=0.0)
    return 1.0 if largest == 0 else 2.0 ** np.floor(np.log2(largest))


class TestTheChainOfATangent(unittest.TestCase):
    """``utv_to_ut3`` and ``pushforward``: a two-block chain, ``[[L, H], [0, R]]`` at every site, with both blocks on the two legs as well, closed by ``(a, 0)`` and ``(0, b)``, and joined to an object on the point's legs by ``(I, 0)`` and ``(0, I)``.

    The expected tensors are the ragged ones, of the vector cut out by the masks, put back into the slots of the point's legs."""
    def cases(self):
        """The geometry, a point, its base point and a vector."""
        for name in CASES:
            for sharing, K in ((None, ()), (None, (2,)), (CASES[name][-1], ()), (CASES[name][-1], (2,))):
                np.random.seed(0)
                x = uniform(name, tied=sharing is not None)
                geometry = t3m.MANIFOLD if sharing is None else t3m.shared(t3m.MANIFOLD, sharing)
                with self.subTest(case=name, sharing=sharing, K=K), safety.unsafe():    # rounding can read as untied: see test_retract
                    p = geometry.base_point(x)
                    v = geometry.randn(p.frame if sharing is None else p, K)
                    yield geometry, x, p, v

    def ragged(self, x, p, v):
        """``(k + c, c, p, v)`` for each element: the point's and the vector's, cut out to ragged."""
        for c in np.ndindex(x.stack_shape):
            q, w = (p.unstack()[c[0]], v.unstack_frame()[c[0]]) if c else (p, v)
            for k in np.ndindex(v.tangent_stack_shape):
                yield k + c, c, q.to_t3basepoint(), (w.unstack_tangents()[k[0]] if k else w).to_t3tangent()

    def chains(self, geometry, x, p, v):
        """The chains of ``v``, of ``p + v`` and of a corewise vector: ``(what, the chain, its closing vectors as a
        function of the point's, the ragged tensors by k + c, the width of the first block)``."""
        companion = {} if geometry is t3m.MANIFOLD else dict(shared_data=geometry.shared_frame_data(p))
        shifted = utv_operations._add_point_coordinates(p.centers, v.coordinates)
        elements, frame = list(self.ragged(x, p, v)), p.frame.data
        V = {e: w.to_dense(*OPEN) for e, _, _, w in elements}
        shifted_V = {e: V[e] + dense(q.to_t3()) for e, _, q, _ in elements}
        for what, u, tensors in (('v', v.coordinates, V), ('p + v', shifted, shifted_V)):
            yield (what, ut3._from_data(tangent_chain(frame, u, **companion)),
                   lambda *ab, u=u: utv_operations.utv_to_ut3_boundaries(frame[:4], u, *ab), tensors, p.frame.rL)
        if geometry is t3m.MANIFOLD:
            yield 'to_ut3', v.to_ut3(), v.to_ut3_boundaries, V, p.frame.rL
            w = t3m.COREWISE.randn(x, v.tangent_stack_shape)
            entries = lambda e: tuple(np.asarray(a)[(slice(None),) + e] for a in w.coordinates)
            ragged = {}
            for e, c, _, _ in elements:
                kn, kr = slots(x, c)
                dB, dG = entries(e)
                directions = (tuple(dB[i][np.ix_(kn[i], np.arange(N))] for i, N in enumerate(x.shape)),
                              tuple(dG[i][np.ix_(kr[i], kn[i], kr[i + 1])] for i in range(x.d)))
                blocks = dense(t3.TuckerTensorTrain(*t3_operations.t3_pushforward(cut_out(x, c).data, directions)))
                ragged[e] = blocks[:len(kr[0]), ..., len(kr[-1]):]                      # the point's own legs
            yield ('pushforward', x.pushforward(w), lambda *ab: x.pushforward_boundaries(w, *ab), ragged, x.r)

    def assert_close(self, got, want, tol=1e-9):
        self.assertEqual(np.shape(got), np.shape(want))
        self.assertLessEqual(np.linalg.norm(got - want), tol * np.linalg.norm(want))

    def element(self, x, e):
        """The part ``c`` of an index ``k + c``."""
        return e[len(e) - len(x.stack_shape):]

    def on_the_points_legs(self, x, W, c):
        return on_the_legs(W, *(m[c] for m in x.masks.tt_edge_mask[[0, -1]]))

    def read(self, x, T, c):
        return read(T, *(m[c] for m in x.masks.tt_edge_mask[[0, -1]]))

    def test_every_site_is_one_block_core(self):
        """The end sites included: read through ``[left | right]`` on every bond, against blocks written out site by site."""
        for geometry, x, p, v in self.cases():
            if geometry is not t3m.MANIFOLD:
                continue
            z = v.to_ut3()
            D, U, L, R, _, (mD, mU, mL, mR) = p.frame.data
            V, H = v.coordinates
            for e, c, _, w in self.ragged(x, p, v):
                size = power_of_2_size([np.asarray(a) for store in w.coordinates for a in store])
                for i in range(x.d):
                    at = lambda a, j=i: np.asarray(a)[(j,) + (e if a is V or a is H else c)].astype(float)
                    l, l1, r, r1, n, u = at(mL), at(mL, i + 1), at(mR), at(mR, i + 1), at(mD), at(mU)
                    core = lambda A, a, m, b: a[:, None, None] * A * m[:, None] * b
                    rL, rR, nD, nU = len(l), len(r), len(n), len(u)
                    want = np.zeros((rL + rR, nD + nU, rL + rR))
                    s, s1 = (size if 0 < k < x.d else 1.0 for k in (i, i + 1))                  # bond k is in the basis diag(I, s_k I)
                    want[:rL, :nD, :rL], want[:rL, :nD, rL:] = core(at(L), l, n, l1), core(at(H), l, n, r1) / s1
                    want[rL:, :nD, rL:], want[:rL, nD:, rL:] = core(at(R), r, n, r1) * s / s1, core(at(U), l, u, r1) * size / s1
                    left, right = np.concatenate([l, r]), np.concatenate([l1, r1])
                    got = core(np.asarray(z.tt_supercore)[(i,) + e], left, np.concatenate([n, u]), right)
                    np.testing.assert_allclose(got, want, rtol=1e-14, atol=0)
                    tucker = np.concatenate([n[:, None] * at(D), u[:, None] * at(V) / size])[:, :x.shape[i]]
                    got = np.concatenate([n, u])[:, None] * np.asarray(z.tucker_supercore)[(i,) + e][:, :x.shape[i]]
                    np.testing.assert_allclose(got, tucker, rtol=1e-14, atol=0)

    def test_the_masks(self):
        for case in self.cases():
            x, p = case[1:3]
            for what, y, _, _, k in self.chains(*case):
                with self.subTest(what):
                    left, right = ((x.masks.tt_edge_mask,) * 2 if what == 'pushforward' else
                                   (p.frame.masks.frame_left_mask, p.frame.masks.frame_right_mask))
                    masks = np.concatenate([left, right], axis=-1)
                    self.assertEqual((y.r, left.shape[-1]), (masks.shape[-1], k))
                    np.testing.assert_array_equal(y.masks.tt_edge_mask, np.broadcast_to(
                        masks.reshape(masks.shape[:1] + (1,) * len(case[3].tangent_stack_shape) + masks.shape[1:]), y.masks.tt_edge_mask.shape))

    def test_closed_by_the_points_vectors(self):
        """``(a, 0)`` and ``(0, b)``: one vector for all, one for each point of a stack, and ones."""
        for case in self.cases():
            x = case[1]
            for what, y, boundaries, want, k in self.chains(*case):
                for S in ((), x.stack_shape):
                    with self.subTest(what, vectors=S):
                        a, b = np.random.randn(*S, x.r), np.random.randn(*S, x.r)
                        left, right = boundaries(a, b)
                        self.assertEqual((left.shape, right.shape), (y.stack_shape + (y.r,),) * 2)
                        self.assertFalse(left[..., k:].any() or right[..., :k].any())
                        closed, ones = y.to_dense(left, right), y.to_dense(*boundaries())
                        for e, W in want.items():
                            c = self.element(x, e)
                            W = self.on_the_points_legs(x, W, c)
                            A, B = (u[c] if S else u for u in (a, b))
                            self.assert_close(closed[e], np.einsum('a,a...b,b->...', A, W, B))
                            self.assert_close(ones[e], W.sum(axis=(0, -1)))

    def test_joined_to_the_points_legs(self):
        """``(I, 0)`` and ``(0, I)``: row ``k`` closes the chain where the environment is slot ``k``."""
        for case in self.cases():
            x = case[1]
            for what, y, boundaries, want, k in self.chains(*case):
                with self.subTest(what):
                    left, right = boundaries(*OPEN)
                    self.assertEqual((left.shape, right.shape), (y.stack_shape + (x.r, y.r),) * 2)
                    raw = y.to_dense(*OPEN)
                    for e, W in want.items():
                        c = self.element(x, e)
                        W = self.on_the_points_legs(x, W, c)
                        self.assert_close(self.read(x, np.einsum('ka,a...b,lb->k...l', left[e], raw[e], right[e]), c), W)
                        self.assert_close(self.read(x, raw[e][:x.r, ..., k:][..., :x.r], c), W)    # the right leg is in the second block
            v = case[3]
            if case[0] is t3m.MANIFOLD:
                for e, _, _, w in self.ragged(x, case[2], v):
                    c = self.element(x, e)
                    self.assert_close(self.read(x, v.to_dense(*OPEN)[e], c), self.on_the_points_legs(x, w.to_dense(*OPEN), c))

    def test_cut_in_two(self):
        """``([a, 0] M ... M)(M ... M [0; b])``: each piece is closed at its own end as the whole is, and meets the other with both blocks."""
        for case in self.cases():
            x = case[1]
            for what, y, boundaries, want, _ in self.chains(*case):
                a, b = np.random.randn(x.r), np.random.randn(x.r)
                left, right = boundaries(a, b)
                for i in range(1, y.d):
                    with self.subTest(what, bond=i):
                        first, second = y.segment(0, i), y.segment(i, y.d)
                        X, Y = first.to_dense(left, 'open'), second.to_dense('open', right)
                        for e, W in want.items():
                            W = self.on_the_points_legs(x, W, self.element(x, e))
                            self.assert_close(np.tensordot(X[e], Y[e], axes=1), np.einsum('a,a...b,b->...', a, W, b))
                        z = ut3.UniformTuckerTensorTrain.concatenate([first, second])
                        for got, whole in zip(z.supercores + z.masks.data, y.supercores + y.masks.data):
                            np.testing.assert_array_equal(got, whole)

    def test_a_frame_with_more_legs_on_one_side(self):
        """``rL != rR`` in width and in the size of the end legs, at ranks that are not minimal, which no frame of a point has: the blocks
        are of two widths, and the leg of each side is its own."""
        rng = np.random.default_rng(0)
        shape, d, N, (nD, nU, rL, rR) = (4, 5, 6), 3, 7, (5, 4, 6, 3)
        for C, K in (((), ()), ((), (2,)), ((2,), ()), ((2,), (3,))):
            with self.subTest(C=C, K=K):
                mask = lambda length, width, count: np.reshape([np.isin(np.arange(width), rng.permutation(width)[:count])
                                                                for _ in range(length * int(np.prod(C, dtype=int)))], (length,) + C + (width,))
                masks = mask(d, nD, 4), mask(d, nU, 3), mask(d + 1, rL, 4), mask(d + 1, rR, 2)
                frame = tuple(rng.standard_normal((d,) + C + s) for s in ((nD, N), (rL, nU, rR), (rL, nD, rL), (rR, nD, rR))) + (shape, masks)
                v = ubv.UT3Tangent(ubv._frame_of(frame), tuple(rng.standard_normal((d,) + K + C + s) for s in ((nU, N), (rL, nD, rR))))
                self.assertNotEqual(int(np.max(v.frame.left_ranks[-1])), int(np.max(v.frame.right_ranks[-1])))
                a, b = rng.standard_normal(rL), rng.standard_normal(rR)
                left, right = v.to_ut3_boundaries(a, b)
                y = v.to_ut3()
                T = y.to_dense(left, right)
                E_left, E_right = v.to_ut3_boundaries(*OPEN)
                np.testing.assert_allclose(np.einsum('k,...ka->...a', a, E_left), left, atol=1e-15)
                np.testing.assert_allclose(np.einsum('k,...ka->...a', b, E_right), right, atol=1e-15)
                mode = lambda i: np.arange(N)[:shape[i]]
                for e in np.ndindex(K + C):
                    c = e[len(K):]
                    m = [np.asarray(q)[(slice(None),) + c].astype(float) for q in masks]
                    D, U, L, R = (np.asarray(f)[(slice(None),) + c] for f in frame[:4])
                    V, H = (np.asarray(q)[(slice(None),) + e] for q in v.coordinates)
                    want = 0.0                             # the 2d terms, each site by its definition, the masks as diagonal matrices
                    for i in range(d):
                        for varied in ('V', 'H'):
                            t = a * m[2][0]
                            for j in range(d):
                                basis = m[0][j][:, None] * D[j][:, mode(j)]
                                if j < i:
                                    t = np.einsum('...a,anb,nN,b->...Nb', t, L[j], basis, m[2][j + 1])
                                elif j > i:
                                    t = np.einsum('...a,anb,nN,b->...Nb', t, R[j], basis, m[3][j + 1])
                                elif varied == 'H':
                                    t = np.einsum('...a,anb,nN,b->...Nb', t, H[j], basis, m[3][j + 1])
                                else:
                                    t = np.einsum('...a,anb,nN,b->...Nb', t, U[j], m[1][j][:, None] * V[j][:, mode(j)], m[3][j + 1])
                            want = want + t @ b
                    for got in (T, v.to_dense(a, b)):
                        self.assert_close(got[e], want)
                    for i in range(1, d):
                        self.assert_close(np.tensordot(y.segment(0, i).to_dense(left, 'open')[e], y.segment(i, d).to_dense('open', right)[e], axes=1), want)

    def test_projected_onto_the_points_frame(self):
        """The chain of ``p + v``, attached by ``(I, 0)`` and ``(0, I)``, gives back the coordinates of ``p`` plus those of ``v``."""
        for geometry, x, p, v in self.cases():
            shared_data = None if geometry is t3m.MANIFOLD else geometry.shared_frame_data(p)
            shifted = utv_operations._add_point_coordinates(p.centers, v.coordinates)
            chain = tangent_chain(p.frame.data, shifted, shared_data=shared_data)
            left, right = utv_operations.utv_to_ut3_boundaries(p.frame.supercores, shifted, *OPEN)
            got = utv_operations.utv_project_ut3_onto_tangent_space(p.frame.supercores, chain[:2], p.frame.shape, p.frame.masks.data, chain[3], shared_data=shared_data, left_boundary=left, right_boundary=right)
            self.assertLessEqual(np.max((ubv.UT3Tangent(p.frame, got) - ubv.UT3Tangent(p.frame, shifted)).coordinate_norm()),
                                 1e-9 * np.max(ubv.UT3Tangent(p.frame, shifted).coordinate_norm()))
            if geometry is t3m.MANIFOLD:                          # J v is a tangent vector of the point: the projection keeps it
                w = t3m.COREWISE.randn(x)
                Jv, (left, right) = x.pushforward(w), x.pushforward_boundaries(w, *OPEN)
                kept = geometry.project_ambient(p.frame, Jv, left_boundary=left, right_boundary=right)
                self.assert_close(*(np.einsum('...ka,...a%sb,...lb->...k%sl' % (2 * ('ijm'[:x.d],)), *z)
                                    for z in ((E[0], y.to_dense(*OPEN), E[1]) for y, E in ((kept.to_ut3(), kept.to_ut3_boundaries(*OPEN)), (Jv, (left, right))))))

    def test_transported(self):
        """At another point on the same legs, against the ragged transport, and the ragged projection of the ragged ``J v``."""
        for geometry, x, p, v in self.cases():
            y = ut3.UniformTuckerTensorTrain(x.tucker_supercore, np.random.randn(*x.tt_supercore.shape), x.shape, x.masks)
            q = geometry.base_point(y)
            unshared = geometry is t3m.MANIFOLD
            moved = geometry.transport(v, q.frame if unshared else q)
            pairs = [(moved, {e: w for e, _, _, w in self.ragged(x, p, v)}, geometry.transport)]
            if unshared:
                chain, boundaries, tensors = [case[1:4] for case in self.chains(geometry, x, p, v) if case[0] == 'pushforward'][0]
                left, right = boundaries(*OPEN)
                pairs.append((geometry.project_ambient(q.frame, chain, left_boundary=left, right_boundary=right), tensors,
                              lambda T, at: geometry.project_ambient(at, T, left_boundary='open', right_boundary='open')))
            for got, sources, f in pairs:
                for e, c, at, _ in self.ragged(x, q, v):
                    want = f(sources[e], at.frame if unshared else at).to_dense(*OPEN)
                    self.assert_close(self.read(x, got.to_dense(*OPEN)[e], c), self.on_the_points_legs(x, want, c))


def _leaves(tree):
    return [leaf for sub in tree for leaf in _leaves(sub)] if isinstance(tree, (tuple, list)) else [tree]


def relerr(got, want):
    return np.linalg.norm(got - want) / np.linalg.norm(want)


class TestCutting(unittest.TestCase):
    """An operation on chains, done on the two pieces of a cut chain and joined, is the operation on the whole; and what an operation
    does to the legs it does to the closing vectors. The direct sum is in ``test_uniform_direct_sum``."""
    # these leave the tensor as it is, legs included, so on the pieces, whose legs are the cut bond, they leave the whole as it is
    KEEP_THE_TENSOR = ('apply_masks', 'down_orthogonalize', 'up_orthogonalize', 'left_orthogonalize', 'right_orthogonalize', 't3svd',
                       'adjust, to the left', 'adjust, to the right', 'base_point', 'widened, narrowed')

    def cuts(self, names=('wide', 'stacked', 'uneven stack', 'two modes')):
        for name in names:
            x = uniform(name, tied=False)
            for cut in range(1, x.d):
                with self.subTest(case=name, cut=cut):
                    yield x, x.segment(0, cut), x.segment(cut, x.d)

    def open_tensor(self, u):
        """The tensor of ``u`` with its legs as axes, by plain contractions of what the masks mark; zero off the real slots."""
        C, masks = u.stack_shape, u.masks.tt_edge_mask
        return np.reshape([on_the_legs(dense(cut_out(u, c)), masks[0][c], masks[-1][c]) for c in np.ndindex(C)], C + (u.r,) + u.shape + (u.r,))

    def assert_joined(self, pieces, want, ends):
        y = ut3.UniformTuckerTensorTrain.concatenate(pieces)
        np.testing.assert_array_equal(y.masks.tt_edge_mask[[0, -1]], ends)
        self.assertLessEqual(relerr(self.open_tensor(y), want), 1e-10)
        self.assertLessEqual(relerr(read(y.to_dense(*OPEN), *ends), want), 1e-10)
        return y

    def test_what_keeps_the_tensor(self):
        for method in self.KEEP_THE_TENSOR:
            f = METHODS[method][0]
            with self.subTest(method):
                for x, first, second in self.cuts():
                    self.assert_joined([f(first, None), f(second, None)], self.open_tensor(x), x.masks.tt_edge_mask[[0, -1]])

    def test_a_multiple(self):
        """A number on one piece is the number on the whole, one for each element of a stack too."""
        for x, first, second in self.cuts():
            for s in (2.5, 1.0 + np.arange(np.prod(x.stack_shape, dtype=int)).reshape(x.stack_shape)):
                want = np.reshape(s, np.shape(s) + (1,) * (x.d + 2)) * self.open_tensor(x)
                for pieces in ([s * first, second], [first, s * second]):
                    self.assert_joined(pieces, want, x.masks.tt_edge_mask[[0, -1]])

    def test_the_masking(self):
        for x, first, second in self.cuts():
            y = ut3.UniformTuckerTensorTrain.concatenate([first.apply_masks(), second.apply_masks()])
            for got, want in zip(y.apply_masks().supercores + y.masks.data, x.apply_masks().supercores + x.masks.data):
                np.testing.assert_array_equal(got, want)

    def test_reverse(self):
        """The pieces are joined in the other order, and the closing vectors change places."""
        rng = np.random.default_rng(0)
        for x, first, second in self.cuts():
            s = len(x.stack_shape)
            backwards = lambda T: T.transpose(tuple(range(s)) + tuple(reversed(range(s, T.ndim))))
            self.assert_joined([second.reverse(), first.reverse()], backwards(self.open_tensor(x)), x.masks.tt_edge_mask[[-1, 0]])
            a, b = rng.standard_normal((2,) + x.stack_shape + (x.r,))
            self.assertLessEqual(relerr(backwards(x.reverse().to_dense(b, a)), x.to_dense(a, b)), 1e-12)

    def test_widened(self):
        """Zero slots are appended to the legs, and anything to the closing vectors."""
        rng = np.random.default_rng(0)
        for x, first, second in self.cuts():
            pad = lambda m: np.pad(m, [(0, 0)] * (m.ndim - 1) + [(0, 2)])
            want = np.pad(self.open_tensor(x), [(0, 0)] * len(x.stack_shape) + [(0, 2)] + [(0, 0)] * x.d + [(0, 2)])
            for pieces in ([first.widened(r=x.r + 2), second.widened(r=x.r + 2)], [first.widened(r=x.r + 2), second]):
                self.assert_joined(pieces, want, pad(x.masks.tt_edge_mask[[0, -1]]))
            a, b = rng.standard_normal((2,) + x.stack_shape + (x.r + 2,))
            self.assertLessEqual(relerr(x.widened(r=x.r + 2).to_dense(a, b), x.to_dense(a[..., :-2], b[..., :-2])), 1e-12)

    def with_first_masks(self, u, *rows):
        """``u`` with other masks on its first bond, a T3's one or a frame's left and right ones: the same cores."""
        if isinstance(u, ut3.UniformTuckerTensorTrain):
            tkm, ttm = u.masks.data
            return ut3.UniformTuckerTensorTrain(*u.supercores, u.shape, ut3.UT3Masks(tkm, np.concatenate([rows[0][None], ttm[1:]])))
        *stores, (dm, um, lm, rm) = u.data
        return ubv.UT3Frame(*stores, ubv.UT3FrameMasks(dm, um, np.concatenate([rows[0][None], lm[1:]]), np.concatenate([rows[1][None], rm[1:]])))

    def other_masks(self, mask):
        """Masks unlike this one, one of them with as many real slots."""
        return {'other slots': np.roll(mask, 1, axis=-1), 'fewer': mask & (np.cumsum(mask, axis=-1) > 1), 'more': np.ones_like(mask), 'none in common': ~mask}

    def test_a_seam_whose_masks_differ_is_refused(self):
        """Slot ``k`` of one leg meets slot ``k`` of the other, so the same slots have to be real in both. The message names the bond, counted
        in the whole chain, and the slots."""
        for x, first, second in self.cuts():
            mask = np.asarray(second.masks.tt_edge_mask[0])
            for what, other in self.other_masks(mask).items():
                with self.subTest(what):
                    differ = np.flatnonzero((mask != other).any(axis=tuple(range(mask.ndim - 1)))).tolist()
                    with self.assertRaises(ValueError) as raised:
                        ut3.UniformTuckerTensorTrain.concatenate([first, self.with_first_masks(second, other)])
                    self.assertIn('at bond %d: the right leg of piece 0 and the left leg of piece 1 do not fit' % first.d, str(raised.exception))
                    self.assertIn('differ at slots %s' % differ, str(raised.exception))
        x = uniform('wide', tied=False)                                                           # at the second of two seams
        with self.assertRaisesRegex(ValueError, 'at bond 2: the right leg of piece 1 and the left leg of piece 2 do not fit'):
            last = x.segment(2, 3)
            ut3.UniformTuckerTensorTrain.concatenate([x.segment(0, 1), x.segment(1, 2), self.with_first_masks(last, ~last.masks.tt_edge_mask[0])])

    def test_a_seam_whose_masks_agree(self):
        """With gaps, and at two padded widths, the slots past a piece's own being not real: the arrays and the masks are the whole's."""
        with_gaps = 0
        for x, first, second in self.cuts():
            seam = first.masks.tt_edge_mask[-1]
            with_gaps += np.any(seam[..., 1:] & ~seam[..., :-1])
            wide = x.widened(r=x.r + 2)
            for pieces, whole in (([first, second], x), ([first, second.widened(r=x.r + 2)], wide), ([first.widened(r=x.r + 2), second], wide)):
                y = ut3.UniformTuckerTensorTrain.concatenate(pieces)
                for got, want in zip(y.supercores + y.masks.data, whole.supercores + whole.masks.data):
                    np.testing.assert_array_equal(got, want)
            late = np.concatenate([second.widened(r=x.r + 2).masks.tt_edge_mask[0][..., :-1], np.ones(x.stack_shape + (1,), bool)], axis=-1)
            with self.assertRaisesRegex(ValueError, r'differ at slots \[%d\]' % (x.r + 1)):       # a real slot past the other's width
                ut3.UniformTuckerTensorTrain.concatenate([first, self.with_first_masks(second.widened(r=x.r + 2), late)])
        self.assertGreaterEqual(with_gaps, 3)

    def test_a_seam_of_frames(self):
        """In the left basis and in the right one, for frames and what stands at them; the pieces of one frame, with gaps, join into it."""
        for x, _, _ in self.cuts(('wide', 'stacked')):
            p = t3m.MANIFOLD.base_point(x)
            v = t3m.MANIFOLD.randn(p.frame, (2,))
            D, U, L, R, shape, masks = p.frame.data
            gaps = lambda a, axis: np.flip(np.asarray(a), axis)                                   # a gauge: every edge's slots in the other order
            frame = ubv.UT3Frame(gaps(D, -2), gaps(U, (-3, -2, -1)), gaps(L, (-3, -2, -1)), gaps(R, (-3, -2, -1)), shape,
                                 ubv.UT3FrameMasks(*(np.flip(m, -1) for m in masks)))
            V, H = v.coordinates
            Vc, Hc = p.centers
            stands = [frame, ubv.UT3BasePoint(frame, (gaps(Vc, -2), gaps(Hc, (-3, -2, -1)))), ubv.UT3Tangent(frame, (gaps(V, -2), gaps(H, (-3, -2, -1))))]
            left, right = (m[1] for m in frame.masks.data[2:])
            for u in stands:
                first, second = u.segment(0, 1), u.segment(1)
                whole = type(u).concatenate([first, second])
                for got, want in zip(_leaves(whole.data), _leaves(u.data)):
                    np.testing.assert_array_equal(got, want)
                for which, rows in ((which, (m, right) if which == 'left' else (left, m))
                                    for which, mask in (('left', left), ('right', right)) for m in self.other_masks(mask).values()):
                    with self.subTest(type(u).__name__, basis=which):
                        moved = self.with_first_masks(second if u is frame else second.frame, *rows)
                        piece = moved if u is frame else type(u)(moved, second.data[1])
                        with self.assertRaisesRegex(ValueError, 'at bond 1: the {0} mask of piece 0 and the {0} mask of piece 1 do not fit: their real slots differ at slots'.format(which)):
                            type(u).concatenate([first, piece])


def legs_as_modes_truncation(p, v):
    """``p + v`` truncated to ``p``'s ranks by the T3-SVD of the T3 whose first and last modes are the legs, with the identity
    for their cores: a tensor whose first and last axes are the legs."""
    z = (p.as_tangent() + v).to_t3()
    left, right = v.to_t3_boundaries(*OPEN)                                       # onto the point's own legs
    z = t3.TuckerTensorTrain(z.tucker_cores, (np.einsum('pa,anb->pnb', left, z.tt_cores[0]),) + z.tt_cores[1:])
    z = t3.TuckerTensorTrain(z.tucker_cores, z.tt_cores[:-1] + (np.einsum('anb,qb->anq', z.tt_cores[-1], right),))
    k, l = z.tt_ranks[0], z.tt_ranks[-1]
    extended = t3.TuckerTensorTrain((np.eye(k),) + z.tucker_cores + (np.eye(l),),
                                    (np.eye(k)[None],) + z.tt_cores + (np.eye(l)[..., None],))
    tucker, tt = p.frame.down_ranks, tuple(p.frame.left_ranks[:-1]) + (p.frame.right_ranks[-1],)
    return extended.t3svd(max_tucker_ranks=(k,) + tuple(tucker) + (l,), max_tt_ranks=(1,) + tt + (1,))[0].to_dense()


def with_a_slot_in_front(frame):
    """The uniform frame with a slot of junk put in front of every edge but the tensor's two legs, which get one behind."""
    D, U, L, R, shape, (mD, mU, mL, mR) = frame
    d = len(shape)
    grow = lambda a, axis, legs: np.stack([np.insert(a[i], 0 if i not in legs else a.shape[axis], 7.0, axis=axis) for i in range(len(a))])
    first, last = (0,), (d - 1,)                         # the core whose left bond is left[0]; whose right bond is right[d]
    U, L, R = grow(U, -3, first), grow(L, -3, first), grow(R, -3, ())
    U, L, R = grow(U, -1, last), grow(L, -1, ()), grow(R, -1, last)
    return (grow(D, -2, ()), *(grow(A, -2, ()) for A in (U, L, R)), shape,
            tuple(grow(m.astype(float), -1, legs) == 1 for m, legs in ((mD, ()), (mU, ()), (mL, (0,)), (mR, (d,)))))


def paired(y, cores):
    """``y``'s cores with arrays of their shapes, entry with entry, for each element of the stack."""
    s = len(y.stack_shape)
    return sum(np.sum(a * b, axis=(0,) + tuple(range(1 + s, a.ndim))) for a, b in zip(y.apply_masks().supercores, cores))


class TestWhereTwoLegsMeet(unittest.TestCase):
    """Wherever a leg of one object is joined to a leg of another, slot ``k`` to slot ``k``, the same slots must be real in both, at any
    two widths. The seams of ``concatenate`` are in ``TestCutting``."""
    M, SHARED = t3m.MANIFOLD, t3m.shared(t3m.MANIFOLD, (0, 1, 0))
    AS_AXES = dict(left_boundary='open', right_boundary='open')
    OF_TWO_T3S = lambda side: 'the %s leg of x and the %s leg of y do not fit' % (side, side)
    TWO_FRAMES = lambda side: '%s of the tangent\'s frame and %s of the frame do not fit' % ((dict(left='left[0]', right='right[d]')[side],) * 2)
    AT_A_FRAME = lambda side: 'the %s leg of the T3 and %s of the frame do not fit' % (side, dict(left='left[0]', right='right[d]')[side])

    # name: (f(x, y), its error at one side,
    #        the same of one element of the stack, from the ragged x and the tensors X, Y with the real slots of the legs as axes)
    SITES = {
        'inner':              (lambda x, y: x.inner(y, *OPEN), OF_TWO_T3S, lambda x, X, Y: np.sum(X * Y)),
        'inner, the zipper':  (lambda x, y: x.inner(y, *OPEN, use_orthogonalization=False), OF_TWO_T3S, lambda x, X, Y: np.sum(X * Y)),
        # <x, Phi(y)> is linear in each of the 2d cores of y, so y with the gradient is 2d of it, and y with the Hessian of y 2d (2d - 1)
        'its gradient':       (lambda x, y: paired(y, inner_product_derivative(x.data, y.data, None, *OPEN)),
                               OF_TWO_T3S, lambda x, X, Y: 2 * x.d * np.sum(X * Y)),
        'its Hessian':        (lambda x, y: paired(y, inner_product_derivative(x.data, y.data, y.supercores, *OPEN)),
                               OF_TWO_T3S, lambda x, X, Y: 2 * x.d * (2 * x.d - 1) * np.sum(X * Y)),
        'the difference':     (lambda x, y: ut3_linalg._ut3_difference_norm(*ut3_linalg._masked_to_meet(x.data, y.data, *OPEN, 'f')[:2], x.shape), OF_TWO_T3S, lambda x, X, Y: np.linalg.norm(X - Y)),
        'allclose':           (lambda x, y: x.allclose(y, *(0.0, 1e9) + OPEN), OF_TWO_T3S, lambda x, X, Y: 1.0),
        'project_ambient':    (lambda x, y, M=M: M.project_ambient(M.base_point(x).frame, y), AT_A_FRAME,
                               lambda x, X, Y, M=M, legs=AS_AXES: M.project_ambient(M.base_point(x).frame, Y, **legs)),
        'project_ambient, shared': (lambda x, y, S=SHARED: S.project_ambient(S.base_point(x), y), AT_A_FRAME,
                               lambda x, X, Y, S=SHARED, legs=AS_AXES: S.project_ambient(S.base_point(x), Y, **legs)),
        # y is a tangent vector at itself
        'transport':          (lambda x, y, M=M: M.transport(M.project_ambient(M.base_point(y).frame, y), M.base_point(x).frame), TWO_FRAMES,
                               lambda x, X, Y, M=M, legs=AS_AXES: M.project_ambient(M.base_point(x).frame, Y, **legs)),
    }

    def pairs(self):
        """Two T3s on the same legs, at different interior ranks and Tucker widths."""
        for name in ('wide', 'stacked', 'uneven stack'):
            x, rng = uniform(name, tied=True), np.random.default_rng(1)
            tkm, ttm = (np.array(m) for m in x.masks.data)
            ttm[1:-1] &= np.cumsum(ttm[1:-1], axis=-1) > 1                                        # one slot fewer on each bond
            y = ut3.UniformTuckerTensorTrain(rng.standard_normal(x.tucker_supercore.shape), rng.standard_normal(x.tt_supercore.shape), x.shape,
                                             ut3.UT3Masks(np.roll(tkm, 1, axis=-1), ttm)).widened(n=x.n + 1)
            yield name, x, y

    def cases(self):
        for name, x, y in self.pairs():
            for site, (f, error, ragged) in self.SITES.items():
                with self.subTest(site, case=name):
                    yield x, y, f, error, ragged

    def value(self, out, masks):
        """A number for each element, or a tangent vector's tensor with its legs as axes, on the slots of the unwidened leg, read through its masks."""
        r = WIDTHS[1]
        if not isinstance(out, ubv.UT3Tangent):
            return np.asarray(out, dtype=float)
        T = np.moveaxis(out.to_dense(*OPEN), len(out.stack_shape), 0)
        return read(np.moveaxis(T[:r, ..., :r], 0, len(out.stack_shape)), masks[0], masks[-1])

    def test_the_same_slots(self):
        """The value is the ragged one, and does not depend on the two widths."""
        for x, y, f, _, ragged in self.cases():
            masks = x.masks.tt_edge_mask
            got = self.value(f(x, y), masks)
            for c in np.ndindex(x.stack_shape):
                want = ragged(cut_out(x, c), dense(cut_out(x, c)), dense(cut_out(y, c)))
                if isinstance(want, bvf.T3Tangent):
                    want = on_the_legs(want.to_dense(*OPEN), masks[0][c], masks[-1][c])
                self.assertLessEqual(relerr(got[c], want), 1e-9)
            for a, b in ((x.widened(r=x.r + 2), y), (x, y.widened(r=y.r + 3))):
                self.assertLessEqual(relerr(self.value(f(a, b), masks), got), 1e-9)

    def test_other_slots_are_refused(self):
        """As many real slots elsewhere, and a real slot past the other's width, in either operand and at either end."""
        for x, y, f, error, _ in self.cases():
            for end, side in ((0, 'left'), (-1, 'right')):
                def moved(u, mask):
                    ends = list(u.masks.tt_edge_mask[[0, -1]])
                    ends[end] = mask
                    return with_ends(u, *ends)
                mask = x.masks.tt_edge_mask[end]
                rolled = np.roll(mask, 1, axis=-1)
                late = np.concatenate([mask, np.ones(mask.shape[:-1] + (1,), dtype=bool)], axis=-1)
                np.testing.assert_array_equal(rolled.sum(axis=-1), mask.sum(axis=-1))
                for a, b, slots_ in ((x, moved(y, rolled), np.flatnonzero((mask != rolled).reshape(-1, x.r).any(axis=0))),
                                     (moved(x, rolled), y, np.flatnonzero((mask != rolled).reshape(-1, x.r).any(axis=0))),
                                     (x, moved(y.widened(r=x.r + 1), late), [x.r]), (moved(x.widened(r=x.r + 1), late), y, [x.r])):
                    with self.assertRaises(ValueError) as raised:
                        f(a, b)
                    self.assertIn(error(side), str(raised.exception))
                    self.assertIn('differ at slots %s' % list(map(int, slots_)), str(raised.exception))

    def test_what_fits(self):
        """A slot that is not stored is not real; and over a stack, two legs fit where they do in every element."""
        fits = lambda x, y: ut3_masking.ut3_require_same_slots(bits(*x), bits(*y), 'one', 'the other', 'f')
        one = [[1, 0, 1]], [[1, 0, 1, 0, 0]]
        fits(*one)
        fits(*one[::-1])
        fits(one[0] * 2, one[1] * 2)
        for x, y, slots_ in ((one[0], [[1, 0, 0, 0, 1]], [2, 4]), (one[0], [[1, 0, 1, 0, 1]], [4]), ([[1, 0, 1, 0, 1]], one[0], [4]),
                             ([[1, 1, 1]], [[1, 1]], [2]), ([[1, 0, 0, 1, 0]], [[1, 1, 0, 0, 0]], [1, 3]), (one[0] * 2, [[1, 0, 1], [1, 1, 0]], [1, 2])):
            with self.assertRaisesRegex(ValueError, re.escape('f: one and the other do not fit: their real slots differ at slots %s' % slots_)):
                fits(x, y)

    def test_a_closed_leg_meets_nothing(self):
        """A closing vector has no mask, so the slots of a leg that is closed are not compared with the other operand's."""
        _, x, y = next(self.pairs())
        left, right = y.masks.tt_edge_mask[[0, -1]]
        z = with_ends(y, np.roll(left, 1), right)
        X, Z = dense(cut_out(x, ())).sum(axis=0), dense(cut_out(z, ())).sum(axis=0)                # the left legs closed with ones
        self.assertAlmostEqual(float(x.inner(z, 'ones', 'open')) / np.sum(X * Z), 1.0, places=9)

    def test_a_matrix_beside_an_open_leg(self):
        """At two widths the matrix grows with the legs, by zeros; one of the wrong shape is refused by the legs' own widths."""
        _, x, y = next(self.pairs())
        y = y.widened(r=y.r + 2)
        M = np.random.default_rng(2).standard_normal((x.r, y.r))
        X, Y = x.to_dense(*OPEN), y.to_dense(*OPEN)
        for stable in (True, False):
            self.assertAlmostEqual(float(x.inner(y, M, 'open', use_orthogonalization=stable)) / np.einsum('aijkc,ab,bijkc->', X, M, Y[..., :x.r]), 1.0, places=9)
            with self.assertRaisesRegex(ValueError, re.escape('left_boundary has shape %s, where the legs are %d and %d slots wide' % ((x.r, x.r), x.r, y.r))):
                x.inner(y, M[:, :x.r], 'open', use_orthogonalization=stable)

    def test_the_t3_of_a_tangent(self):
        """The legs of the chain of a tangent have a second block, past the frame's slots: refused as it is, and attached by
        ``(I, 0)`` and ``(0, I)`` it is the tangent."""
        for name in ('wide', 'stacked', 'one slot'):
            x = uniform(name, tied=False)
            for u in (x, x.squash_tails()):
                with self.subTest(name, legs=u.tt_ranks[[0, -1]].tolist()):
                    frame = self.M.base_point(u).frame
                    v = self.M.randn(frame)
                    with self.assertRaisesRegex(ValueError, r'the left leg of the T3 and left\[0\] of the frame do not fit.*to_ut3_boundaries'):
                        self.M.project_ambient(frame, v.to_ut3())
                    left, right = v.to_ut3_boundaries('open', 'open')
                    self.assertTrue(np.all(self.M.project_ambient(frame, v.to_ut3(), left_boundary=left, right_boundary=right).allclose(v)))
                    with self.assertRaisesRegex(ValueError, 'for a dense z'):                            # a vector closes, it does not attach
                        self.M.project_ambient(frame, v.to_ut3(), left_boundary=np.ones(v.to_ut3().r))
                    with self.assertRaisesRegex(ValueError, r'left_boundary has shape .* it is the matrix from left\[0\] of the frame'):
                        self.M.project_ambient(frame, v.to_ut3(), left_boundary=left[..., 1:, :], right_boundary=right)


class TestFramesAreCompactedAroundTheLegs(unittest.TestCase):
    def assert_compacted(self, frame, old, widths):
        """The legs' masks are the old ones, padded or cut; every other mask is a prefix, the outer legs of the end cores included."""
        _, _, left, right = (np.asarray(m) for m in frame[5])
        for row, old_row in ((left[0], old[5][2][0]), (right[-1], old[5][3][-1])):
            k = min(row.shape[-1], old_row.shape[-1])
            np.testing.assert_array_equal(row[..., :k], old_row[..., :k])
            self.assertFalse(row[..., k:].any() or old_row[..., k:].any())
        for m in (*frame[5][:2], left[1:], right[:-1]):
            self.assertFalse(np.any(m[..., 1:] & ~m[..., :-1]))
        self.assertEqual([m.shape[-1] for m in frame[5]], list(widths))

    def test_compact_frame(self):
        """A frame with padding in front of every other edge, compacted: its legs stay, and the point, whose centers are placed
        there, is the old one slot for slot."""
        for name, widths in (('wide', (5, 5, 6, 6)), ('wide', (7, 8, 9, 6)), ('wide', (6, 5, 6, 5)), ('stacked', (5, 5, 6, 6))):
            with self.subTest(case=name, widths=widths):
                x = uniform(name, tied=False)
                p = t3m.MANIFOLD.base_point(x)
                old_masks = ufv_masking.ufv_coordinate_masks(p.frame.masks.data)
                wide = with_a_slot_in_front(p.frame.data)
                frame = frames_as_data.ufv_compact_frame(wide, widths)
                self.assert_compacted(frame, p.frame.data, widths)
                for f in (wide, frame):
                    centers = frames_as_data.ufv_augmented_centers(p.centers, old_masks, f)
                    y = ut3._from_cores_and_masks(ufv_operations.ufv_point_cores(f[:4], centers), f[4], ufv_masking.ufv_point_cores_masks(f[5]))
                    for c in np.ndindex(x.stack_shape):
                        ends = [m[c] for m in (y.masks.tt_edge_mask[0], y.masks.tt_edge_mask[-1])]
                        w = max(len(m) for m in ends)
                        x_ends = [np.pad(m[c], (0, w - 6)) for m in (x.masks.tt_edge_mask[0], x.masks.tt_edge_mask[-1])]
                        Y, X = on_the_legs(dense(cut_out(y, c)), *ends), on_the_legs(dense(cut_out(x, c)), *x_ends)
                        self.assertLessEqual(np.linalg.norm(Y - X), 1e-10 * np.linalg.norm(X))

    def test_a_leg_is_not_cut(self):
        frame = t3m.MANIFOLD.base_point(uniform('wide', tied=False)).frame.data                  # last real slots 3 and 4
        for widths, side in (((5, 5, 3, 6), 'left'), ((5, 5, 6, 4), 'right')):
            with self.assertRaisesRegex(ValueError, 'real'):
                frames_as_data.ufv_compact_frame(frame, widths)
        x = uniform('one slot', tied=False)
        frame = t3m.MANIFOLD.base_point(x.t3svd(max_tt_ranks=2)[0]).frame.data                   # slots 3 and 5, ranks at most 2
        for widths, message in (((5, 5, 3, 6), 'left boundary leg exceeds its level width 3: slot 3'),
                                ((5, 5, 6, 5), 'right boundary leg exceeds its level width 5: slot 5')):
            with self.assertRaisesRegex(ValueError, message):
                frames_as_data.ufv_compact_frame(frame, widths)

    def test_the_aligned_frame(self):
        """The loop returns the masks of what it compacted: from an old point whose one slot is not the first."""
        old = t3m.MANIFOLD.base_point(uniform('one slot', tied=False).t3svd(**CAPS)[0]).frame
        rng = np.random.default_rng(0)
        project = lambda frame, hint: tuple(rng.standard_normal(s) for s in ufv_operations.ufv_coordinate_shapes(frame[:4]))
        for max_passes in (0, 4):
            frame, _ = frames_as_data.ufv_aligned_augmented_frame(
                old.data, (3, 3, 3), (1, 3, 3, 1), None, project, (5, 5, 6, 6), max_passes=max_passes)
            self.assert_compacted(frame, old.data, (5, 5, 6, 6))
            self.assertTrue(ubv.UT3Frame(*frame[:5], ubv.UT3FrameMasks(*frame[5])).is_orthogonal())


def one_slot_legs(gaps, slots_at=(2, 3), ranks=(3, 4, 3), bonds=(3, 3)):
    """A uniform T3 with one real slot at each end, at ``slots_at``; the interior masks prefixes or with gaps; junk in the padding."""
    rng, (n, r), shape = np.random.default_rng(3), (5, 4), (6, 5, 6)

    def mask(count, width):
        return np.isin(np.arange(width), rng.permutation(width)[:count] if gaps else np.arange(count))
    leg = lambda k: np.arange(r) == k
    masks = ut3.UT3Masks(np.stack([mask(k, n) for k in ranks]),
                         np.stack([leg(slots_at[0]), *(mask(k, r) for k in bonds), leg(slots_at[1])]))
    return ut3.UniformTuckerTensorTrain(rng.standard_normal((3, n, 7)), rng.standard_normal((3, r, n, r)), shape, masks)


def ends(x):
    return x.masks.tt_edge_mask[[0, -1]]


class TestAFitLeavesTheSlotOfALeg(unittest.TestCase):
    """The optimizers work at one real slot at each end. Which slot it is does not matter, and the fitted point has it there."""
    def setUp(self):
        rng = np.random.default_rng(0)
        self.ww = [rng.standard_normal((90, N)) for N in (6, 5, 6)]
        np.random.seed(1)
        y = t3.TuckerTensorTrain.randn((6, 5, 6), (3, 4, 3), (1, 3, 3, 1)).apply(self.ww)
        self.batch = fitting.ApplyBatch((), self.ww, y / np.linalg.norm(y)).pack(N=7)

    def assert_same_tensor(self, a, b, tol):
        A, B = np.asarray(a.to_dense()), np.asarray(b.to_dense())
        self.assertLessEqual(np.linalg.norm(A - B), tol * np.linalg.norm(B))

    def fits(self):
        shared = t3m.shared(t3m.MANIFOLD, (0, 1, 2))
        draw = lambda: dict(rng=np.random.default_rng(5), batch_size=30, max_iter=4)
        return {
            'newton_cg':             lambda x, **k: opt.newton_cg(t3m.MANIFOLD, self.batch, x, max_newton=3, **k),
            'newton_cg, exact':      lambda x, **k: opt.newton_cg(t3m.MANIFOLD, self.batch, x, max_newton=3, hessian='exact', **k),
            'newton_cg, shared':     lambda x, **k: opt.newton_cg(shared, self.batch, x, max_newton=3, **k),
            'newton_cg, corewise':   lambda x, **k: opt.newton_cg(t3m.COREWISE, self.batch, x, max_newton=2, **k),
            'gradient_descent':      lambda x: opt.gradient_descent(t3m.MANIFOLD, self.batch, x, n_iter=4),
            'mc_sgd':                lambda x, **k: opt.mc_sgd(t3m.MANIFOLD, self.batch, x, **draw(), **k),
            'adam':                  lambda x, **k: opt.adam(t3m.COREWISE, self.batch, x, **draw(), **k),
        }

    def test_every_optimizer(self):
        """Against the fit from the same point with its legs in slot 0."""
        for gaps in (False, True):
            x = one_slot_legs(gaps)
            x0 = x.squash_tails()
            self.assertTrue(ends(x0)[:, 0].all())
            self.assert_same_tensor(x0, x, 1e-12)
            for name, fit in self.fits().items():
                with self.subTest(optimizer=name, gaps=gaps):
                    y, y0 = fit(x)[0], fit(x0)[0]
                    self.assert_same_tensor(y, y0, 1e-6)
                    self.assertGreater(np.linalg.norm(y.to_dense() - x.to_dense()), 1e-3 * np.linalg.norm(x.to_dense()))   # it moved
                    np.testing.assert_array_equal(ends(y), ends(x))

    def test_compiled(self):
        if not jax_available:
            self.skipTest('no jax')
        x = one_slot_legs(True)
        for name in ('newton_cg', 'adam'):
            with self.subTest(optimizer=name):
                fit = self.fits()[name]
                y = fit(x, use_jit=True)[0]
                self.assert_same_tensor(y, fit(x.squash_tails(), use_jit=True)[0], 1e-2)            # float32
                np.testing.assert_array_equal(ends(y), ends(x))

    def test_a_given_base_point_is_on_the_legs_of_its_point(self):
        """``local_model`` takes a base point with the point's real slot on each leg, here not slot 0, at any width; and refuses one that is the
        same tensor closed with ones with a leg in another slot, also in unsafe mode."""
        x = one_slot_legs(True)                                           # its legs are in the slots 2 and 3
        model = lambda y: fitting.local_model(t3m.MANIFOLD, self.batch, x, base_point=t3m.MANIFOLD.base_point(y))
        want = float(fitting.local_model(t3m.MANIFOLD, self.batch, x).objective_value)
        for y in (x, x.widened(r=x.r + 2)):
            np.testing.assert_allclose(float(model(y).objective_value), want, rtol=1e-10)
        for slots_at, leg in (((1, 3), 'left'), ((2, 0), 'right')):
            y = with_ends(x, *(np.arange(x.r) == k for k in slots_at))
            tt = np.array(y.tt_supercore)
            tt[0, slots_at[0]], tt[-1, ..., slots_at[1]] = x.tt_supercore[0, 2], x.tt_supercore[-1, ..., 3]
            y = ut3.UniformTuckerTensorTrain(y.tucker_supercore, tt, y.shape, y.masks)
            self.assert_same_tensor(y, x, 1e-12)
            with self.subTest(leg=leg):
                message = r"local_model: .* of the base point's frame and the %s leg of the point do not fit" % leg
                with self.assertRaisesRegex(ValueError, message):
                    model(y)
                with safety.unsafe(), self.assertRaisesRegex(ValueError, message):
                    model(y)

    def test_the_frame_at_the_zero_tensor(self):
        """Its real blocks are the ragged one's, on the template's own slots, legs of any size."""
        points = [one_slot_legs(False)] + [uniform(name, tied=False).t3svd()[0] for name in ('wide', 'one slot', 'one mode', 'two modes')]
        for x in points:
            with self.subTest(ranks=str(x.tt_ranks), d=x.d):
                frame = t3m.MANIFOLD.base_point(x).frame
                z = ubv._frame_of((*ufv_operations.ufv_zero_point_frame(frame.supercores, frame.shape, frame.masks.data), *frame.data[4:]))
                for a, b in zip(z.masks.data, frame.masks.data):
                    np.testing.assert_array_equal(a, b)
                self.assertTrue(np.all(z.is_orthogonal()))
                for got, want in zip(z.to_t3frame().data, fv_operations.fv_zero_point_frame(frame.to_t3frame().data)):
                    for a, b in zip(got, want):
                        np.testing.assert_allclose(a, b, atol=1e-13)

    def test_the_empty_frame(self):
        """The frame of a zero tensor of rank 0 has the legs of that tensor, for each element of a stack; augmented, it keeps them."""
        left, right = bits([0, 0, 1, 0, 0], [0, 1, 0, 0, 0]), bits([0, 0, 0, 1, 0], [1, 0, 0, 0, 0])
        frame = frames_as_data.ufv_empty_frame((6, 5, 6), 7, (2,), legs=(left, right))
        self.assertEqual([m.shape[-1] for m in frame[5]], [0, 0, 5, 5])                     # the widths of the masks given
        out, _ = frames_as_data.ufv_augmented_frame(frame, (3, 4, 3), (1, 3, 3, 1), tucker_block=4, tt_block=3)
        for f in (frame, out):
            for got, want in ((f[5][2][0], left), (f[5][3][-1], right)):
                k = min(got.shape[-1], want.shape[-1])
                np.testing.assert_array_equal(got[:, :k], want[:, :k])
                self.assertEqual([int(m.sum()) for m in got], [1, 1])
        self.assertTrue(np.all(ubv._frame_of(out).is_orthogonal()))

    def test_an_augmented_start(self):
        """From a point and from the zero tensor: the start has the end masks of ``x_old``, and is the start from slot 0."""
        for name, x in (('prefix', one_slot_legs(False, ranks=(2, 2, 2), bonds=(2, 2))),
                        ('gaps', one_slot_legs(True, ranks=(2, 2, 2), bonds=(2, 2))),
                        ('zero', one_slot_legs(False, ranks=(0, 0, 0), bonds=(0, 0)))):
            for max_passes in (0, 4):
                with self.subTest(x_old=name, max_passes=max_passes):
                    start = lambda y: fitting.augmented_start(t3m.MANIFOLD, self.batch, y, (3, 4, 3), (1, 3, 3, 1), max_passes=max_passes)[0]
                    p, p0 = start(x), start(x.squash_tails())
                    np.testing.assert_array_equal(p.frame.masks.frame_left_mask[0], ends(x)[0])
                    np.testing.assert_array_equal(p.frame.masks.frame_right_mask[-1], ends(x)[1])
                    self.assertTrue(p.frame.is_orthogonal())
                    self.assertLessEqual(np.linalg.norm(p.to_ut3().to_dense() - x.to_dense()), 1e-10)
                    y, y0 = (opt.newton_cg(t3m.MANIFOLD, self.batch, q.to_ut3(), start_base_point=q, max_newton=3)[0] for q in (p, p0))
                    self.assert_same_tensor(y, y0, 1e-6)
                    np.testing.assert_array_equal(ends(y), ends(x))


if __name__ == '__main__':
    unittest.main()
