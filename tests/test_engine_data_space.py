# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""The engine on data-space objects of the type of ``z`` (the data-metric arc, M2 part 2; the two weights, K1 part 2).

``y`` has ``z``'s shape but that each ``C`` axis may be 1; the full weight ``z``'s shape but that each ``W`` and
``C`` axis may be 1; neither carries the stack of directions ``K``; the block weight is one number per block,
``(d,) + F``, ``F`` or ``()``. The matrices of ``test_sampling_variables``, ``_stacks`` and ``_uniform`` check the
values against the reference module (part 1, pinned against brute force) and the unstacked engine; here are the named
oracles of the plan, each independent of the engine's weighting:

0. **Against the reference, over the weight patterns** (`TestAgainstTheReference`): on the reference's problems
   (``small``, where at the curve ``F = W = N_1 = (3,)``; ``tails``, ``W = (2, 2)``; ``W = ()``; since K1's part 2
   ``coinciding``, every size 3 at the curve, where a misplaced weight cannot fail by shape), the three kinds and
   four jet cases, the weight per entry, per sample, per slot, one per mode, and on the edge and the first jet axis
   (since K1's part 1 a block weight or a full weight, as the class says), and a block and a full weight together,
   ``y`` full or constant in ``W``, a stack of two directions ``K``: ``f``, ``r``, ``w_tilde``, ``g`` and, element by
   element of ``K``, ``Jp``, ``Jp_norm_sq``, ``JtJp`` and ``Kp``. Since K1's part 2 the engine gets the same pair.

1. **The structural check** (`TestTheCheck`): every other form raises (K1's table, cell by cell: a size-1 ``W`` in
   ``y``; a size-1 jet axis, edge or mode count in ``y`` or the full weight; the stack ``K``; the modes of a probe
   object disagreeing, naming ``np.broadcast_to``; a block weight of another shape, the plan's E3b coincidence
   included, or a sequence, a ``TypeError``); in particular a ``y`` without ``C`` on a stacked model with ``W`` of the
   size of ``C``, which plain ``z - y`` would right-align along ``C`` with no error. The legal forms pass.
2. **A sample with a full weight of 0 is the batch without it** (`TestAZeroWeightDeletesASample`): ``f``, ``g``,
   ``Jp_norm_sq`` and ``JtJp`` equal those of the batch with that sample deleted, the sample's residual being nonzero
   (its deletion is visible: with weight 1 it changes ``f``); three kinds, ragged and uniform. **A block weight of 0
   deletes the block** (`TestAZeroBlockDeletesTheBlock`): the reference with a full weight of 0 on that block's
   entries, and the unweighted block sums of the others.
3. **Per-element stacked data are separate fits** (`TestStackedDataAreSeparateFits`): on a stack ``C = (2,)``, ``y``
   and the full weight different per element, and one block weight, give, element by element, the unstacked call at
   that element's data.
4. **The uniform layout** (`TestTheUniformEdgeOfOne`): an edge of 1 (every mode's, or mixed) and modes whose size-1
   stack axes disagree are refused on both layouts; a packed ``y`` and full weight with finite junk in their padding
   give the ragged values (both weights given); and a full weight whose padding is too large to square is masked
   before it is squared.
5. **The laws on the engine** (`TestTheLaws`): the jet law and the input law (``tests/_typing_laws.py``) on ``f``,
   ``g``, ``r``, ``w_tilde``, ``Jp``, ``Jp_norm_sq``, ``JtJp`` and ``Kp``, with the full weight moved by its own law.
6. **A held seed is not weighted** (`TestAHeldSeedIsNotWeighted`): ``JtJp`` from a held ``JtJp_seed = flip(c)`` is
   the same with a full weight of 2 and a block weight as with none, and is the reference's ``J^T c``; its ``K`` is
   read off the seed; a held ``w_tilde``, or a second-order transpose's ``c``, with a ``K`` is refused.

Garbage in the padding is finite garbage (the masks multiply; a NaN survives ``0 * NaN``, the house rule of
``docs/contributor/testing_strategy.md``). numpy only.
"""
import os
import sys
import unittest

import numpy as np

import t3toolbox.tucker_tensor_train as t3
import t3toolbox.uniform_tucker_tensor_train as ut3
import t3toolbox.manifold as t3m
import t3toolbox.backend.algebra.ufv_conversions as ufv_conversions
import t3toolbox.backend.sampling.packing as packing
import t3toolbox.backend.sampling.sampling_variables as sv
import t3toolbox.backend.reference.sampling_definitions as sdef
from t3toolbox.backend.sampling.jets import affine_jet

from _typing_laws import JetLaw, InputLaw, assert_law

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_sampling_definitions as defs        # the reference's problems and jet matrix (part 1)

SHAPE, TUCKER, TT = (4, 5, 6), (2, 3, 2), (1, 2, 2, 1)
d = len(SHAPE)
TOL = 1e-11


def leaves(value):
    if value is None:
        return []
    if isinstance(value, (tuple, list)):
        return [leaf for item in value for leaf in leaves(item)]
    return [np.asarray(value)]


def close(test, a, b, tol=TOL):
    a, b = leaves(a), leaves(b)
    test.assertEqual(len(a), len(b))
    for u, v in zip(a, b):
        test.assertEqual(u.shape, v.shape)
        test.assertLessEqual(float(np.linalg.norm(u - v)), tol * max(float(np.linalg.norm(v)), 1.0))


def sample_of(rng, kind, order, W):
    if kind == 'entries':
        return tuple(rng.integers(0, n, size=W) for n in SHAPE)
    ww = [rng.standard_normal(W + (n,)) for n in SHAPE]
    if not order:
        return ww
    return list(affine_jet(ww, *([rng.standard_normal(W + (n,)) for n in SHAPE] for _ in order)))


def z_shapes(kind, order, W, C=()):
    F = tuple(n + 1 for n in order)
    if kind == 'probe':
        return [F + W + C + (n,) for n in SHAPE]
    return [F + W + C] if kind == 'apply' else [W + C]


def of_kind(kind, arrays):
    return list(arrays) if kind == 'probe' else arrays[0]


def coinciding():
    """Every size the same at the curve ``(2,)``: ``F = W = (3,)``, ``d = 3 = n + 1``, ``N = (3, 3, 3)``; a weight on
    a wrong axis fails by value, not by shape."""
    return defs.Problem(8, (3, 3, 3), (2, 3, 2), (3, 2, 3), (1, 2, 3, 1), (1, 3, 2, 1), (3,))


class TestAgainstTheReference(unittest.TestCase):
    """The weight patterns of M2, as the reference reads them since K1's part 1: a weight per mode and slot is a
    block weight; per entry, or with size-1 sample axes, a full weight; a full weight with a structural axis of 1 (the
    slots, the edge) and a ``y`` constant in ``W`` are written out (``np.broadcast_to``: the same values). Since K1's
    part 2 the engine gets the same pair as the reference: the block weight (drawn at random, so no two slots of a jet
    axis are equal: a weight applied after the flip would show) and the full weight."""

    PATTERNS = ('per entry', 'per sample, written out', 'per slot: a block weight', 'one per mode: a block weight',
                'edge and first jet axis, written out', 'with W of 1', 'a block and a full weight')
    PLAIN, WITH_K = ('f', 'r', 'w_tilde', 'g', 'r_block_norm_sq'), ('Jp', 'Jp_norm_sq', 'JtJp', 'Kp')

    @staticmethod
    def full_axes(pattern, kind, m, n_W, ndim):
        """The axes on which a full weight of ``pattern`` is drawn with ``z``'s size (every other axis is 1)."""
        if pattern == 'per entry':
            return set(range(ndim))
        if pattern == 'per sample, written out':
            return set(range(m, m + n_W))
        if pattern in ('with W of 1', 'a block and a full weight'):
            return set(range(ndim)) - set(range(m, m + n_W))
        return ({ndim - 1} if kind == 'probe' else set()) | ({0} if m else set())

    def weights(self, rng, pattern, kind, case, P, shapes):
        """The keywords ``block_weight``, ``full_weight`` of the pattern, the same for the reference and the
        engine."""
        m, n_W, lead = case.m, len(P.W), ((P.d,) if kind == 'probe' else ())
        block = full = None
        if pattern == 'one per mode: a block weight':
            block = np.broadcast_to((0.5 + rng.random(lead)).reshape(lead + (1,) * m), lead + case.box)
        elif pattern in ('per slot: a block weight', 'a block and a full weight'):
            block = 0.5 + rng.random(lead + case.box)
        if pattern not in ('per slot: a block weight', 'one per mode: a block weight'):
            axes = self.full_axes(pattern, kind, m, n_W, len(shapes[0]))
            drawn = [0.5 + rng.random(tuple(n if a in axes else 1 for a, n in enumerate(sh))) for sh in shapes]
            keep_W_of_1 = pattern in ('with W of 1', 'a block and a full weight')
            full = drawn if keep_W_of_1 else [np.broadcast_to(w, sh) for w, sh in zip(drawn, shapes)]
        return dict(block_weight=block, full_weight=None if full is None else of_kind(kind, full))

    @staticmethod
    def at_k(name, value, k, lead):
        """Element ``k`` of the stack of directions: after the ``lead`` axes (jets and ``W``) of ``Jp``, first for
        ``Jp_norm_sq`` and the blocks of ``JtJp`` and ``Kp``."""
        if name == 'Jp_norm_sq':
            return np.asarray(value)[k]
        if name in ('JtJp', 'Kp'):
            return tuple(tuple(block[k] for block in family) for family in value)
        return [np.take(array, k, axis=lead) for array in leaves(value)]

    def test_the_engine_is_the_reference(self):
        problems = (defs.PROBLEMS[0], defs.PROBLEMS[1], defs.PROBLEMS[3],     # small, tails (W = (2, 2)), W = ()
                    ('coinciding', coinciding))                                # every size 3 at the curve
        jet_cases = (defs.NO_JETS, defs.LINE_3, defs.PLANE, defs.CURVE)
        count = 0
        for labels, P, kind, case in defs.cases(problems=problems, jet_cases=jet_cases):
            rng = np.random.default_rng(100 + count)
            sample = P.sample(kind, case)
            m, n_W = case.m, len(P.W)
            V2 = [np.stack([V, rng.standard_normal(V.shape)]) for V in P.V]               # K = (2,)
            H2 = [np.stack([H, rng.standard_normal(H.shape)]) for H in P.H]
            D2 = [np.stack([B, rng.standard_normal(B.shape)]) for B in P.D_dot]
            L2 = [np.stack([G, rng.standard_normal(G.shape)]) for G in P.G_dot]
            shapes = [np.shape(a) for a in leaves(sdef.z(kind, P.frame, sample, None, case.order, centers=P.centers))]
            for j, pattern in enumerate(self.PATTERNS):
                count += 1
                y_constant = j % 2 == 1                     # alternately: the data constant in W, written out
                y_axes = set(range(len(shapes[0]))) - (set(range(m, m + n_W)) if y_constant else set())
                y = [np.broadcast_to(rng.standard_normal(tuple(n if a in y_axes else 1 for a, n in enumerate(sh))), sh)
                     for sh in shapes]
                y_arg = of_kind(kind, y)
                reference = self.weights(rng, pattern, kind, case, P, shapes)
                with self.subTest(pattern=pattern, y_constant_in_W=y_constant, **labels):
                    got = dict(zip(self.PLAIN + self.WITH_K, sv.sampling_variables(
                        kind, P.frame, sample, self.PLAIN + self.WITH_K, order=case.order, y=y_arg, **reference,
                        coordinates=(V2, H2), core_directions=(D2, L2), centers=P.centers)))
                    arguments = dict(y=y_arg, centers=P.centers, **reference)
                    for name in self.PLAIN:
                        expected = getattr(sdef, name)(kind, P.frame, sample, None, case.order, **arguments)
                        for a, b in zip(leaves(got[name]), leaves(expected)):
                            self.assertLessEqual(defs.relative_error(a, b), defs.TOL, name)
                    for k in range(2):
                        directions = dict(coordinates=([V[k] for V in V2], [H[k] for H in H2]),
                                          core_directions=([B[k] for B in D2], [G[k] for G in L2]))
                        for name in self.WITH_K:
                            expected = getattr(sdef, name)(kind, P.frame, sample, None, case.order, **arguments,
                                                           **directions)
                            for a, b in zip(leaves(self.at_k(name, got[name], k, m + n_W)), leaves(expected)):
                                self.assertLessEqual(defs.relative_error(a, b), defs.TOL, (name, k))


class TestTheCheck(unittest.TestCase):

    def setUp(self):
        np.random.seed(0)
        self.rng = np.random.default_rng(0)
        self.x = t3.TuckerTensorTrain.randn(SHAPE, TUCKER, TT, stack_shape=(2,))
        base = t3m.MANIFOLD.base_point(self.x)
        self.frame, self.centers = base.frame.data, base.centers

    def call(self, kind, sample, **arguments):
        return sv.sampling_variables(kind, self.frame, sample, ('f',), **arguments, centers=self.centers)

    def test_a_y_without_C_on_a_stack_raises_where_plain_broadcasting_would_not(self):
        """``W = C = (2,)`` with no jets: a ``y`` of shape ``W + (N_i,)`` against ``z``'s ``W + C + (N_i,)``. Plain
        ``z - y`` right-aligns it, reading ``y``'s sample axis along ``C``, with no error (shown); the check raises."""
        W = (2,)
        for kind in ('probe', 'apply', 'entries'):
            with self.subTest(kind=kind):
                sample = sample_of(self.rng, kind, (), W)
                y = of_kind(kind, [self.rng.standard_normal(W + ((n,) if kind == 'probe' else ())) for n in
                                   (SHAPE if kind == 'probe' else (0,))])
                z_shape = z_shapes(kind, (), W, (2,))[0]
                self.assertEqual(np.broadcast_shapes(z_shape, np.shape(leaves(y)[0])), z_shape)   # silent
                with self.assertRaises(ValueError):
                    self.call(kind, sample, y=y)
                shared = of_kind(kind, [np.expand_dims(a, axis=len(W)) for a in leaves(y)])     # size-1 C: legal
                self.call(kind, sample, y=shared)

    def test_other_forms_raise(self):
        """The table of K1's part 2 (the note's section 4.2), cell by cell, on a stack ``C = (2,)``: ``y`` exact but
        that each ``C`` axis may be 1; the full weight exact but that each ``W`` and ``C`` axis may be 1; a size-1
        mode count, jet axis or edge is refused in both, and so is a stack of directions ``K``."""
        W, order = (3,), (2,)
        F, C = (3,), (2,)
        for kind in ('probe', 'apply', 'entries'):
            o = () if kind == 'entries' else order
            Fk = () if kind == 'entries' else F
            sample = sample_of(self.rng, kind, o, W)
            shapes = z_shapes(kind, o, W, C)
            exact = lambda: of_kind(kind, [self.rng.standard_normal(s) for s in shapes])
            m, n_W = len(Fk), len(W)
            def with_ones(axes):                        # every array of z's shape, size 1 on the given axes
                return of_kind(kind, [0.5 + self.rng.random(tuple(1 if a in axes else n for a, n in enumerate(s)))
                                      for s in shapes])
            W_axes, C_axes = set(range(m, m + n_W)), set(range(m + n_W, m + n_W + len(C)))
            last = len(shapes[0]) - 1
            good_y = {'exact': exact(), 'C of 1': with_ones(C_axes)}
            bad_y = {'W of 1': with_ones(W_axes), 'W and C of 1': with_ones(W_axes | C_axes),
                     'with a stack of directions K': of_kind(kind, [np.expand_dims(a, m + n_W) for a in
                                                                    leaves(exact())])}
            good_full = {'exact': exact(), 'W of 1': with_ones(W_axes), 'C of 1': with_ones(C_axes),
                         'W and C of 1': with_ones(W_axes | C_axes)}
            bad_full = {'with a stack of directions K': of_kind(kind, [np.expand_dims(a, m + n_W) for a in
                                                                       leaves(exact())]),
                        'an axis neither 1 nor its size': of_kind(kind, [np.ones(s[:-1] + (s[-1] + 1,))
                                                                         for s in shapes])}
            if kind != 'entries':
                bad_y['a jet axis of 1'] = bad_full['a jet axis of 1'] = with_ones({0})
            if kind == 'probe':
                bad_y['an edge of 1'] = bad_full['an edge of 1'] = with_ones({last})
                bad_y['d - 1 arrays'] = bad_full['d - 1 arrays'] = exact()[:d - 1]
                bad_y['a packed mode axis of 1'] = bad_full['a packed mode axis of 1'] = np.ones((1,) + shapes[0])
                good_y['a tuple'], good_full['a tuple'] = tuple(exact()), tuple(exact())
            else:
                bad_y['a tuple'] = bad_full['a tuple'] = (exact(),)
            y = exact()
            for label, value in good_y.items():
                with self.subTest(kind=kind, y=label):
                    self.call(kind, sample, order=o, y=value)
            wrong_container = ('a tuple', 'a packed mode axis of 1')        # E4b, E4: a TypeError
            for label, value in bad_y.items():
                with self.subTest(kind=kind, y=label):
                    with self.assertRaises(TypeError if label in wrong_container else ValueError):
                        self.call(kind, sample, order=o, y=value)
            for label, value in good_full.items():
                with self.subTest(kind=kind, full_weight=label):
                    self.call(kind, sample, order=o, y=y, full_weight=value)
            for label, value in bad_full.items():
                with self.subTest(kind=kind, full_weight=label):
                    with self.assertRaises(TypeError if label in wrong_container else ValueError):
                        self.call(kind, sample, order=o, y=y, full_weight=value)
        with self.subTest(y='larger than z where z is 1'):           # a one-sample batch, a y of three samples
            one = sample_of(self.rng, 'apply', (), (1,))
            with self.assertRaises(ValueError):
                self.call('apply', one, y=self.rng.standard_normal((3, 2)))

    def test_the_modes_of_a_probe_object_agree_in_everything_but_the_edge(self):
        """The ``d`` arrays of a probe ``y`` have one pattern of size-1 ``C`` axes, those of a full weight one pattern
        of size-1 ``W`` and ``C`` axes; each mode alone is legal. Refused, naming ``np.broadcast_to``. The dense
        reference has no such rule (it reads mode by mode), so this is tested as a refusal on its own (K1's ruling
        39)."""
        W, order, F, C = (3,), (2,), (3,), (2,)
        sample = sample_of(self.rng, 'probe', order, W)
        y = [self.rng.standard_normal(F + W + C + (n,)) for n in SHAPE]
        mixed_y = [self.rng.standard_normal(F + W + ((1,) if i == 1 else C) + (n,)) for i, n in enumerate(SHAPE)]
        mixed_W = [0.5 + self.rng.random(F + ((1,) if i == 2 else W) + C + (n,)) for i, n in enumerate(SHAPE)]
        mixed_C = [0.5 + self.rng.random(F + W + ((1,) if i == 0 else C) + (n,)) for i, n in enumerate(SHAPE)]
        for label, arguments in (('y, C of 1 in mode 1 only', dict(y=mixed_y)),
                                 ('full weight, W of 1 in mode 2 only', dict(y=y, full_weight=mixed_W)),
                                 ('full weight, C of 1 in mode 0 only', dict(y=y, full_weight=mixed_C))):
            with self.subTest(case=label):
                with self.assertRaisesRegex(ValueError, 'np.broadcast_to'):
                    self.call('probe', sample, order=order, **arguments)
        for i in range(d):                                          # each mode's pattern, in every mode, is legal
            C_y, WC_W, WC_C = (np.shape(mixed_y[i])[len(F) + len(W):-1], np.shape(mixed_W[i])[len(F):-1],
                               np.shape(mixed_C[i])[len(F):-1])
            with self.subTest(case='the pattern of mode %d in every mode' % i):
                self.call('probe', sample, order=order, y=[self.rng.standard_normal(F + W + C_y + (n,)) for n in SHAPE])
                self.call('probe', sample, order=order, y=y,
                          full_weight=[0.5 + self.rng.random(F + WC_W + (n,)) for n in SHAPE])
                self.call('probe', sample, order=order, y=y,
                          full_weight=[0.5 + self.rng.random(F + WC_C + (n,)) for n in SHAPE])

    def test_the_block_weight_has_the_block_shape_exactly(self):
        """``(d,) + F`` (probe), ``F`` (apply), ``()`` (entries; a Python number too), one array on both layouts; a
        tuple or a list is a ``TypeError``. The plan's E3b coincidence: at ``order = (n,)`` with ``d = n + 1`` a
        ``(d,)`` table is a legal apply block weight (one per slot) and is refused for probe."""
        W, order, F = (3,), (2,), (3,)
        self.assertEqual(F, (d,))                                   # the coincidence
        rows = {'probe': (d,) + F, 'apply': F, 'entries': ()}
        for kind in ('probe', 'apply', 'entries'):
            o = () if kind == 'entries' else order
            sample = sample_of(self.rng, kind, o, W)
            y = of_kind(kind, [self.rng.standard_normal(s) for s in z_shapes(kind, o, W, (2,))])
            block = 0.5 + self.rng.random(rows[kind])
            with self.subTest(kind=kind, block_weight='exact'):
                self.call(kind, sample, order=o, y=y, block_weight=block)
            bad = {'the old placed form, (1,) on W, C and the edge': block.reshape(
                       block.shape + (1,) * (len(W) + 1 + (kind == 'probe'))),
                   'one axis more': np.expand_dims(block, -1)}
            if kind != 'entries':
                bad['one slot more'] = 0.5 + self.rng.random(rows[kind][:-1] + (rows[kind][-1] + 1,))
            if kind == 'probe':
                bad['the E3b coincidence: a (d,) table'] = 0.5 + self.rng.random((d,))
                bad['a row F only'] = 0.5 + self.rng.random(F)
            for label, value in bad.items():
                with self.subTest(kind=kind, block_weight=label):
                    with self.assertRaises(ValueError):
                        self.call(kind, sample, order=o, y=y, block_weight=value)
            for label, value in (('a tuple', tuple(np.atleast_1d(block))), ('a list', list(np.atleast_1d(block)))):
                with self.subTest(kind=kind, block_weight=label):
                    with self.assertRaises(TypeError):
                        self.call(kind, sample, order=o, y=y, block_weight=value)
        with self.subTest(kind='entries', block_weight='a Python number'):
            sample = sample_of(self.rng, 'entries', (), W)
            self.call('entries', sample, y=self.rng.standard_normal(W + (2,)), block_weight=0.5)
        with self.subTest(kind='apply', block_weight='the E3b coincidence: a (d,) table is one per slot'):
            sample = sample_of(self.rng, 'apply', order, W)
            self.call('apply', sample, order=order, y=self.rng.standard_normal(F + W + (2,)),
                      block_weight=0.5 + self.rng.random((d,)))

    def test_a_packed_object_has_the_edge_N(self):
        """On the uniform layout a packed probe ``y`` or full weight has the edge ``N`` (since K1's part 2: an edge of
        1 is refused, as a size-1 structural axis)."""
        ux = ut3.UniformTuckerTensorTrain.from_t3(self.x)
        frame, (Vc_sc, Hc_sc) = ufv_conversions.ut3_orthogonal_representations(ux.data)
        centers = (Vc_sc, Hc_sc)
        N = max(SHAPE)
        W = (3,)
        sample = packing.pack_vectors(sample_of(self.rng, 'probe', (), W), N=N)
        y_N = self.rng.standard_normal((d,) + W + (2,) + (N,))
        for edge, raises in ((1, True), (N, False), (N - 1, True)):
            for name in ('y', 'full_weight'):
                with self.subTest(edge=edge, object=name):
                    value = self.rng.standard_normal((d,) + W + (2,) + (edge,))
                    arguments = dict(y=value) if name == 'y' else dict(y=y_N, full_weight=value)
                    if raises:
                        with self.assertRaises(ValueError):
                            sv.sampling_variables('probe', frame, sample, ('f',), **arguments, centers=centers)
                    else:
                        sv.sampling_variables('probe', frame, sample, ('f',), **arguments, centers=centers)


class TestAZeroWeightDeletesASample(unittest.TestCase):

    def test_f_g_and_the_gauss_newton_terms(self):
        rng = np.random.default_rng(1)
        np.random.seed(1)
        x = t3.TuckerTensorTrain.randn(SHAPE, TUCKER, TT)
        base = t3m.MANIFOLD.base_point(x)
        frame, centers, coordinates = base.frame.data, base.centers, None
        V = [rng.standard_normal(np.shape(U)[-2:-1] + (n,)) for U, n in zip(frame[1], SHAPE)]
        H = [rng.standard_normal(np.shape(L)[:-1] + np.shape(R)[-1:]) for L, R in zip(frame[2], frame[3])]
        ux = ut3.UniformTuckerTensorTrain.from_t3(x)
        ufr, (Vc_sc, Hc_sc) = ufv_conversions.ut3_orthogonal_representations(ux.data)
        names = ('f', 'g', 'Jp_norm_sq', 'JtJp')
        W, drop = (5,), 2
        keep = [j for j in range(W[0]) if j != drop]
        for kind in ('probe', 'apply', 'entries'):
            for order in (((), (2,)) if kind != 'entries' else ((),)):
                m = len(order)
                sample = sample_of(rng, kind, order, W)
                y = of_kind(kind, [rng.standard_normal(s) for s in z_shapes(kind, order, W)])
                per_sample = [np.broadcast_to(0.5 + rng.random(tuple(n if a == m else 1 for a, n in enumerate(s))), s)
                              for s in z_shapes(kind, order, W)]     # a full weight per sample, written out on F, edge
                zeroed = [w.copy() for w in per_sample]
                for w in zeroed:
                    w[(slice(None),) * m + (drop,)] = 0.0
                take = lambda v, axis: np.take(np.asarray(v), keep, axis=axis)
                sample_without = (tuple(take(sample, 1)) if kind == 'entries' else [take(w, m) for w in sample])
                y_without = of_kind(kind, [take(a, m) for a in leaves(y)])
                weight_without = of_kind(kind, [take(w, m) for w in per_sample])
                layouts = [('ragged', frame, centers, (V, H), lambda v, len_P=0: v)]
                if kind == 'probe':
                    pad = ufr[0].shape[-1]
                    Vu = np.stack([np.pad(v, ((0, ufr[1].shape[-2] - v.shape[0]), (0, pad - v.shape[1]))) for v in V])
                    Hu = np.stack([np.pad(h, [(0, a - b) for a, b in zip(ufr[2].shape[1:], h.shape)]) for h in H])
                    layouts.append(('uniform', ufr, (Vc_sc, Hc_sc), (Vu, Hu),          # the uniform calls take the packed form
                                    lambda v, len_P=0: packing.pack_vectors(v, N=pad, len_P=len_P)))
                for layout, fr, cen, direction, pk in layouts:
                    with self.subTest(kind=kind, order=repr(order), layout=layout):
                        got = sv.sampling_variables(kind, fr, pk(sample, m), names, order=order, y=pk(y),
                                                    full_weight=pk(of_kind(kind, zeroed)), coordinates=direction,
                                                    centers=cen)
                        without = sv.sampling_variables(kind, fr, pk(sample_without, m), names, order=order,
                                                        y=pk(y_without), full_weight=pk(weight_without),
                                                        coordinates=direction, centers=cen)
                        close(self, got, without)
                        (f_kept,) = sv.sampling_variables(kind, fr, pk(sample, m), ('f',), order=order, y=pk(y),
                                                          full_weight=pk(of_kind(kind, per_sample)),
                                                          centers=cen)
                        self.assertGreater(abs(float(f_kept) - float(got[0])), 1e-3 * abs(float(got[0])))


class TestAZeroBlockDeletesTheBlock(unittest.TestCase):
    """A block weight of zero at one block (probe: mode ``i`` at slot ``k``; apply: slot ``k``; entries: the one block)
    deletes that block: ``f``, ``g``, ``Jp_norm_sq`` and ``JtJp`` equal the reference's with that block's entries
    removed by a full weight that is zero on them (every other block keeping its block weight), and ``f`` equals half
    the reference's unweighted block sums over the other blocks, each times its block weight squared. The block's
    deletion is visible: with its block weight nonzero, ``f`` changes. The block tables are drawn at random and the
    slot is not the middle one, so a block weight read on the wrong slot (or after the flip) would show."""

    def test_f_g_and_the_gauss_newton_terms(self):
        problems = (defs.PROBLEMS[0], defs.PROBLEMS[1])                     # small (sizes coincide), tails
        for labels, P, kind, case in defs.cases(problems=problems, jet_cases=(defs.NO_JETS, defs.LINE_3, defs.PLANE)):
            rng = np.random.default_rng(7)
            sample = P.sample(kind, case)
            shapes = [np.shape(a) for a in leaves(sdef.z(kind, P.frame, sample, None, case.order, centers=P.centers))]
            y = of_kind(kind, [rng.standard_normal(sh) for sh in shapes])
            lead = (P.d,) if kind == 'probe' else ()
            block = np.asarray(0.5 + rng.random(lead + case.box))
            at = (min(1, P.d - 1),) if kind == 'probe' else ()              # the block deleted: mode 1 (or 0) ...
            at += tuple(n for n in case.order[:1]) + (0,) * max(case.m - 1, 0)   # ... at its last slot on axis 0
            zero = block.copy()
            zero[at] = 0.0
            mask = [np.ones(sh) for sh in shapes]                           # zero on the deleted block's entries
            i = at[0] if kind == 'probe' else 0
            mask[i][at[1:] if kind == 'probe' else at] = 0.0
            restored = block.copy()                                         # any value: the full weight deletes it
            names = ('f', 'g', 'Jp_norm_sq', 'JtJp')
            with self.subTest(**labels):
                got = dict(zip(names, sv.sampling_variables(kind, P.frame, sample, names, order=case.order, y=y,
                                                            block_weight=zero, coordinates=(P.V, P.H),
                                                            centers=P.centers)))
                reference = dict(y=y, block_weight=restored, full_weight=of_kind(kind, mask), centers=P.centers)
                for name in names:
                    extra = dict(coordinates=(P.V, P.H)) if name in ('Jp_norm_sq', 'JtJp') else {}
                    expected = getattr(sdef, name)(kind, P.frame, sample, None, case.order, **reference, **extra)
                    for a, b in zip(leaves(got[name]), leaves(expected)):
                        self.assertLessEqual(defs.relative_error(a, b), defs.TOL, name)
                sums = sdef.r_block_norm_sq(kind, P.frame, sample, None, case.order, y=y,
                                          centers=P.centers)                # unweighted, per block
                self.assertLessEqual(defs.relative_error(got['f'], 0.5 * np.sum(zero ** 2 * sums)), defs.TOL)
                (f_kept,) = sv.sampling_variables(kind, P.frame, sample, ('f',), order=case.order, y=y,
                                                  block_weight=block, centers=P.centers)
                self.assertGreater(abs(float(f_kept) - float(got['f'])), 1e-6 * abs(float(f_kept)))


class TestStackedDataAreSeparateFits(unittest.TestCase):

    def test_element_by_element(self):
        rng = np.random.default_rng(2)
        np.random.seed(2)
        C, W = (2,), (3,)
        x = t3.TuckerTensorTrain.randn(SHAPE, TUCKER, TT, stack_shape=C)
        base = t3m.MANIFOLD.base_point(x)
        frame, centers = base.frame.data, base.centers
        names = ('f', 'r', 'g', 'w_tilde')
        for kind in ('probe', 'apply', 'entries'):
            for order in (((), (1,)) if kind != 'entries' else ((),)):
                m = len(order)
                sample = sample_of(rng, kind, order, W)
                shapes = z_shapes(kind, order, W, C)
                y = of_kind(kind, [rng.standard_normal(s) for s in shapes])
                weight = of_kind(kind, [0.5 + rng.random(s) for s in shapes])
                block = 0.5 + rng.random(((d,) if kind == 'probe' else ()) + tuple(n + 1 for n in order))
                with self.subTest(kind=kind, order=repr(order)):
                    stacked = dict(zip(names, sv.sampling_variables(kind, frame, sample, names, order=order, y=y,
                                                                    block_weight=block, full_weight=weight,
                                                                    centers=centers)))
                    lead = m + len(W)
                    for c in range(C[0]):
                        at = lambda v: of_kind(kind, [a[(slice(None),) * lead + (c,)] for a in leaves(v)])
                        frame_c = tuple(tuple(core[c] for core in store) for store in frame)
                        centers_c = tuple(tuple(core[c] for core in store) for store in centers)
                        alone = dict(zip(names, sv.sampling_variables(kind, frame_c, sample, names, order=order,
                                                                      y=at(y), block_weight=block,
                                                                      full_weight=at(weight),
                                                                      centers=centers_c)))
                        close(self, np.asarray(stacked['f'])[c], alone['f'])
                        close(self, at(stacked['r']), alone['r'])
                        close(self, at(stacked['w_tilde']), alone['w_tilde'])
                        close(self, [b[c] for b in leaves(stacked['g'])], alone['g'])
                    frame_1 = tuple(tuple(core[1] for core in store) for store in frame)
                    centers_1 = tuple(tuple(core[1] for core in store) for store in centers)
                    other = dict(zip(names, sv.sampling_variables(kind, frame_1, sample, names,
                                                                  order=order, y=of_kind(kind, [a[(slice(None),) *
                                                                  lead + (0,)] for a in leaves(y)]),
                                                                  block_weight=block, full_weight=None,
                                                                  centers=centers_1)))
                    self.assertGreater(abs(float(other['f']) - float(np.asarray(stacked['f'])[1])), 1e-6)


class TestTheUniformEdgeOfOne(unittest.TestCase):
    """The probe ``y`` and weights on the uniform layout, against the ragged layout on the same frame (the uniform frame
    packs the ragged one, so ``g`` is in the same gauge and compares block by block). Since K1's part 2 an edge of 1 is
    a size-1 structural axis, refused for ``y`` and the full weight on both layouts, and so are modes whose size-1
    stack axes disagree (the refusal names ``np.broadcast_to``); the uniform layout takes them packed only; what
    stays is the
    masking of the padding of a packed ``y`` and full weight, the full weight always."""

    NAMES = ('f', 'g', 'r_block_norm_sq')

    def setUp(self):
        self.rng = np.random.default_rng(3)
        np.random.seed(3)
        self.C, self.W = (2,), (3,)
        x = t3.TuckerTensorTrain.randn(SHAPE, TUCKER, TT, stack_shape=self.C)
        base = t3m.MANIFOLD.base_point(x)
        self.frame, self.centers = base.frame.data, base.centers
        self.ufr = ufv_conversions.t3frame_to_ut3frame(self.frame)
        self.ucenters = ufv_conversions.t3coordinates_to_ut3coordinates(self.centers)

    def uniform_sample(self, sample, order):
        """The sample packed to the uniform frame's ``N``, for the uniform calls."""
        return packing.pack_vectors(sample, N=self.ufr[0].shape[-1], len_P=len(order))

    def assert_same(self, uniform, ragged):
        close(self, uniform[0], ragged[0])
        close(self, uniform[2], ragged[2])
        for a, b in zip(uniform[1][0], ragged[1][0]):                                     # the V blocks
            close(self, a[..., :b.shape[-2], :b.shape[-1]], b)
        for a, b in zip(uniform[1][1], ragged[1][1]):                                     # the H blocks
            close(self, a[..., :b.shape[-3], :b.shape[-2], :b.shape[-1]], b)

    def test_y_and_the_weight_constant_over_the_edge(self):
        """Every mode's edge 1, given ragged or packed, for ``y`` or the full weight: refused on both layouts (M2's
        edge-of-1 form; since K1's part 2 written out on the edge, ``np.broadcast_to``); on the uniform layout a list
        is refused first for its form (a ``TypeError``: the packed form only)."""
        rng, C, W = self.rng, self.C, self.W
        for order in ((), (2,)):
            sample = sample_of(rng, 'probe', order, W)
            F = tuple(n + 1 for n in order)
            y_1 = [rng.standard_normal(F + W + C + (1,)) for _ in SHAPE]
            y = [rng.standard_normal(F + W + C + (n,)) for n in SHAPE]
            w_1 = [0.5 + rng.random(F + (1,) + C + (1,)) for _ in SHAPE]
            samples = dict(ragged=sample, uniform=self.uniform_sample(sample, order))
            y_of = dict(ragged=y, uniform=packing.pack_vectors(y, N=self.ufr[0].shape[-1]))  # beside a full weight
            for key, value, with_y in (('y', y_1, False), ('full_weight', w_1, True)):
                for layout, frame, centers, form in (('ragged', self.frame, self.centers, list),
                                                     ('uniform', self.ufr, self.ucenters, list),
                                                     ('uniform', self.ufr, self.ucenters, np.stack)):
                    refused, words = ((TypeError, 'of the probe kind is one packed array') if (layout, form) == (
                        'uniform', list) else (ValueError, ''))
                    with self.subTest(order=repr(order), object=key, layout=layout, form=form.__name__):
                        with self.assertRaisesRegex(refused, words):
                            sv.sampling_variables('probe', frame, samples[layout], self.NAMES, order=order,
                                                  **{key: form(value)}, **(dict(y=y_of[layout]) if with_y else {}),
                                                  centers=centers)

    def test_mixed_edges(self):
        """Given ragged, the edge 1 in some modes and ``N_i`` in others: refused (M2 broadcast the edges of 1 over
        ``N``; since K1's part 2 an edge of 1 is a size-1 structural axis). On the ragged layout only: one packed
        array cannot hold them, and the uniform layout takes no other form."""
        rng, C, W = self.rng, self.C, self.W
        for order in ((), (2,)):
            sample = sample_of(rng, 'probe', order, W)
            F = tuple(n + 1 for n in order)
            y = [rng.standard_normal(F + W + C + ((1,) if i == 0 else (n,))) for i, n in enumerate(SHAPE)]
            weight = [0.5 + rng.random(F + (1,) + C + ((1,) if i == 1 else (n,))) for i, n in enumerate(SHAPE)]
            y_full = [rng.standard_normal(F + W + C + (n,)) for n in SHAPE]
            samples = dict(ragged=sample, uniform=self.uniform_sample(sample, order))
            for label, arguments in (('y', dict(y=y)), ('the full weight', dict(y=y_full, full_weight=weight))):
                for layout, frame in (('ragged', self.frame),):
                    with self.subTest(order=repr(order), object=label, layout=layout):
                        with self.assertRaises(ValueError):
                            sv.sampling_variables('probe', frame, samples[layout], self.NAMES, order=order,
                                                  **arguments, centers=self.centers)

    def test_modes_with_different_size_1_axes(self):
        """Given ragged, each mode legal alone, the modes differing in their size-1 stack axes: ``y`` with ``C`` of 1
        in one mode, a full weight with ``W`` of 1 in one mode and ``C`` of 1 in another. Refused, naming
        ``np.broadcast_to``; on the ragged layout only (the uniform layout takes one packed array, which cannot hold
        them)."""
        rng, C, W = self.rng, self.C, self.W
        order = (2,)
        sample = sample_of(rng, 'probe', order, W)
        F = (3,)
        y = [rng.standard_normal(F + W + C + (n,)) for n in SHAPE]
        mixed_y = [rng.standard_normal(F + W + ((1,) if i == 1 else C) + (n,)) for i, n in enumerate(SHAPE)]
        mixed_weight = [0.5 + rng.random(F + ((1,) if i == 0 else W) + ((1,) if i == 2 else C) + (n,))
                        for i, n in enumerate(SHAPE)]
        samples = dict(ragged=sample, uniform=self.uniform_sample(sample, order))
        for label, arguments in (('y', dict(y=mixed_y)), ('the full weight', dict(y=y, full_weight=mixed_weight))):
            for layout, frame in (('ragged', self.frame),):
                with self.subTest(object=label, layout=layout):
                    with self.assertRaisesRegex(ValueError, 'np.broadcast_to'):
                        sv.sampling_variables('probe', frame, samples[layout], self.NAMES, order=order, **arguments,
                                              centers=self.centers)

    def test_finite_junk_in_the_padding_of_y_and_the_full_weight(self):
        """Packed ``y`` and full weight (``W`` of 1) with finite junk in their padding, and a block weight (drawn at
        random, the whole table against the packed residual): the ragged layout's values, the full weight's junk
        masked on entry as ``y``'s is. And the packed ``y`` alone, with
        no full weight beside it, whose mask would otherwise zero ``y``'s junk through the product: ``y``'s own mask."""
        rng, C, W = self.rng, self.C, self.W
        N = max(SHAPE)
        for order in ((), (2,)):
            sample = sample_of(rng, 'probe', order, W)
            F = tuple(n + 1 for n in order)
            y = [rng.standard_normal(F + W + C + (n,)) for n in SHAPE]
            weight = [0.5 + rng.random(F + (1,) + C + (n,)) for n in SHAPE]
            block = 0.5 + rng.random((d,) + F)
            y_packed = 1e3 * rng.standard_normal((d,) + F + W + C + (N,))
            w_packed = 1e3 * rng.standard_normal((d,) + F + (1,) + C + (N,))
            for i, n in enumerate(SHAPE):
                y_packed[i, ..., :n], w_packed[i, ..., :n] = y[i], weight[i]
            ragged = sv.sampling_variables('probe', self.frame, sample, self.NAMES, order=order, y=y,
                                           block_weight=block, full_weight=weight, centers=self.centers)
            sample_u = self.uniform_sample(sample, order)
            for form, (y_u, w_u) in (('packed, junk in the padding', (y_packed, w_packed)),):
                with self.subTest(order=repr(order), form=form):
                    self.assert_same(sv.sampling_variables('probe', self.ufr, sample_u, self.NAMES, order=order,
                                                           y=y_u, block_weight=block, full_weight=w_u,
                                                           centers=self.ucenters), ragged)
            alone = sv.sampling_variables('probe', self.frame, sample, self.NAMES, order=order, y=y, block_weight=block,
                                          centers=self.centers)
            with self.subTest(order=repr(order), form='packed y alone, junk in the padding, no full weight'):
                self.assert_same(sv.sampling_variables('probe', self.ufr, sample_u, self.NAMES, order=order,
                                                       y=y_packed, block_weight=block,
                                                       centers=self.ucenters), alone)

class TestTheLaws(unittest.TestCase):
    """The jet law (``s_j -> ell_j s_j``) and the input law (``w_i -> Delta_i w_i``) on the engine's outputs at a
    corewise point, with ``y`` moved as a measurement and the weight by its own law."""

    NAMES = ('f', 'r', 'w_tilde', 'g', 'Jp', 'Jp_norm_sq', 'JtJp', 'Kp')

    def setUp(self):
        np.random.seed(4)
        self.rng = np.random.default_rng(4)
        self.x = t3.TuckerTensorTrain.randn(SHAPE, TUCKER, TT).data
        self.cd = ([self.rng.standard_normal(B.shape) for B in self.x[0]],
                   [self.rng.standard_normal(G.shape) for G in self.x[1]])

    def run_engine(self, kind, order):
        def function(x, sample, y, weight, cd):
            return sv.sampling_variables(kind, x, sample, self.NAMES, order=order, y=y, full_weight=weight,
                                         core_directions=cd, centers=None)
        return function

    def test_the_jet_law(self):
        for kind in ('probe', 'apply'):
            for order, ell in (((2,), (0.7,)), ((1, 1), (0.7, 1.9)), ((2, 1), (0.7, 1.9))):
                with self.subTest(kind=kind, order=repr(order)):
                    law = JetLaw(order, ell)
                    sample = sample_of(self.rng, kind, order, (3,))
                    shapes = z_shapes(kind, order, (3,))
                    y = of_kind(kind, [self.rng.standard_normal(s) for s in shapes])
                    weight = of_kind(kind, [0.5 + self.rng.random(s) for s in shapes])

                    def move_out(out):
                        f, r, w_tilde, g, Jp, Jp_norm_sq, JtJp, Kp = out
                        return (f, law.P(r), law.P_star_flipped(w_tilde), g, law.P(Jp), Jp_norm_sq, JtJp, Kp)
                    assert_law(self, self.run_engine(kind, order), (self.x, sample, y, weight, self.cd),
                               (self.x, law.inputs(sample), law.P(y), law.P_star(weight), self.cd), move_out,
                               rtol=1e-11)

    def test_the_input_law(self):
        for kind in ('probe', 'apply'):
            for order in ((), (2,)):
                with self.subTest(kind=kind, order=repr(order)):
                    law = InputLaw([0.5 + 1.5 * self.rng.random(n) for n in SHAPE])
                    sample = sample_of(self.rng, kind, order, (3,))
                    shapes = z_shapes(kind, order, (3,))
                    y = of_kind(kind, [self.rng.standard_normal(s) for s in shapes])
                    weight = of_kind(kind, [0.5 + self.rng.random(s) for s in shapes])    # a full edge (probe)
                    moved_cd = (law.tucker((self.cd[0], ()))[0], self.cd[1])
                    measurement = law.V_star if kind == 'probe' else (lambda v: v)
                    dual = law.V if kind == 'probe' else (lambda v: v)
                    blocks = lambda pair: (law.tucker_dual(pair[0]), pair[1])

                    def move_out(out):
                        f, r, w_tilde, g, Jp, Jp_norm_sq, JtJp, Kp = out
                        return (f, measurement(r), dual(w_tilde), blocks(g), measurement(Jp), Jp_norm_sq,
                                blocks(JtJp), blocks(Kp))
                    assert_law(self, self.run_engine(kind, order), (self.x, sample, y, weight, self.cd),
                               (law.tucker(self.x), law.inputs(sample), measurement(y), dual(weight), moved_cd),
                               move_out, rtol=1e-11)


class TestAHeldSeedIsNotWeighted(unittest.TestCase):
    """The seed of ``JtJp``, held: ``JtJp_seed`` is an element of ``Y``, flipped, so no weight given to the engine
    reaches it. Held as ``flip(c)`` with a full weight of 2 and a block weight, ``JtJp`` is the one with no weight, and
    both are ``J^T c``, the reference's ``g`` seeded by ``flip(c)``. Its stack ``K`` is read off it; a direction's
    ``K`` must agree. ``w_tilde`` never carries ``K``: held with one, it is refused, and so is a second-order
    transpose's ``c`` with one. Three kinds, a manifold frame and a corewise point, the jet shapes ``()`` and
    ``(2,)``."""

    def setUp(self):
        np.random.seed(5)
        self.rng = np.random.default_rng(5)
        self.x = t3.TuckerTensorTrain.randn(SHAPE, TUCKER, TT)
        base = t3m.MANIFOLD.base_point(self.x)
        self.frame, self.centers = base.frame.data, base.centers

    def flip(self, kind, order, c):
        m = len(order)
        flipped = lambda a: np.asarray(a)[(slice(None, None, -1),) * m]          # every jet axis, by slicing
        return [flipped(a) for a in c] if kind == 'probe' else flipped(c)

    def cases(self):
        for kind in ('probe', 'apply', 'entries'):
            for order in (((),) if kind == 'entries' else ((), (2,))):
                yield kind, order

    def test_no_weight_reaches_the_held_seed(self):
        W = (3,)
        for kind, order in self.cases():
            F = tuple(n + 1 for n in order)
            sample = sample_of(self.rng, kind, order, W)
            c = of_kind(kind, [self.rng.standard_normal(s) for s in z_shapes(kind, order, W)])
            seed = self.flip(kind, order, c)
            full = of_kind(kind, [np.full(s, 2.0) for s in z_shapes(kind, order, W)])
            block = 0.5 + self.rng.random(((d,) if kind == 'probe' else ()) + F)
            for base, centers in ((self.frame, self.centers), (self.x.data, None)):
                with self.subTest(kind=kind, order=order, base=len(base)):
                    held = sv.HeldVariables(JtJp_seed=seed)
                    (bare,) = sv.sampling_variables(kind, base, sample, ('JtJp',), order=order, held=held)
                    (weighted,) = sv.sampling_variables(kind, base, sample, ('JtJp',), order=order, held=held,
                                                        full_weight=full, block_weight=block, centers=centers)
                    close(self, weighted, bare, tol=0.0)
                    frame = base if len(base) == 4 else (base[0], base[1], base[1], base[1])
                    close(self, bare, sdef.g(kind, frame, sample, None, order, w_tilde=seed))     # J^T c

    def test_K_is_read_off_the_held_seed(self):
        W, K = (3,), (2,)
        for kind, order in self.cases():
            sample = sample_of(self.rng, kind, order, W)
            F = tuple(n + 1 for n in order)
            shapes = [F + W + K + (n,) for n in SHAPE] if kind == 'probe' else [F + W + K]
            c = of_kind(kind, [self.rng.standard_normal(s) for s in shapes])
            seed = self.flip(kind, order, c)
            with self.subTest(kind=kind, order=order):
                held = sv.HeldVariables(JtJp_seed=seed)
                ((V, H),) = sv.sampling_variables(kind, self.frame, sample, ('JtJp',), order=order, held=held)
                self.assertEqual([v.shape[:1] for v in V + H], [K] * (2 * d))
                lead = len(F) + len(W)
                for k in range(2):                                               # element by element of K
                    seed_k = [np.take(a, k, axis=lead) for a in seed] if kind == 'probe' else np.take(seed, k, lead)
                    (one,) = sv.sampling_variables(kind, self.frame, sample, ('JtJp',), order=order,
                                                   held=sv.HeldVariables(JtJp_seed=seed_k))
                    close(self, ([v[k] for v in V], [h[k] for h in H]), one)
                other = t3m.MANIFOLD.randn(t3m.MANIFOLD.base_point(self.x).frame, tangent_stack_shape=(3,)).coordinates
                with self.assertRaisesRegex(ValueError, r'the held JtJp_seed has the stack of directions K = \(2,\), '
                                                        r'where the directions give K = \(3,\)'):
                    sv.sampling_variables(kind, self.frame, sample, ('JtJp',), order=order, held=held,
                                          coordinates=other)

    def test_w_tilde_and_a_second_order_c_never_carry_K(self):
        import t3toolbox.backend.sampling.probing as probing
        import t3toolbox.backend.sampling.apply as apply
        import t3toolbox.backend.sampling.entries as entries
        import t3toolbox.backend.sampling.ut3_sampling as ut3_sampling
        W, K = (3,), (2,)
        u = ut3.UniformTuckerTensorTrain.from_t3(self.x, N=7)
        cd = ([self.rng.standard_normal(B.shape) for B in self.x.data[0]],
              [self.rng.standard_normal(G.shape) for G in self.x.data[1]])
        ucd = ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain(*cd), N=7).data[:2]
        for kind, order in self.cases():
            F = tuple(n + 1 for n in order)
            sample = sample_of(self.rng, kind, order, W)
            shapes = [F + W + K + (n,) for n in SHAPE] if kind == 'probe' else [F + W + K]
            c = of_kind(kind, [self.rng.standard_normal(s) for s in shapes])
            o = {} if kind == 'entries' else dict(order=order)
            packed_sample = packing.pack_index(sample) if kind == 'entries' else packing.pack_vectors(
                sample, N=7, len_P=len(order))
            packed_c = packing.pack_vectors(c, N=7) if kind == 'probe' else c
            module = {'probe': probing, 'apply': apply, 'entries': entries}[kind]
            calls = {
                'held w_tilde': lambda: sv.sampling_variables(kind, self.x.data, sample, ('Kp',), order=order,
                                                              core_directions=cd,
                                                              held=sv.HeldVariables(w_tilde=self.flip(kind, order, c)),
                                                              centers=None),
                'ragged hessian': lambda: getattr(module, 't3_%s_corewise_hessian' % kind)(self.x.data, sample, c, cd,
                                                                                           **o),
                'uniform hessian': lambda: getattr(ut3_sampling, 'ut3_%s_corewise_hessian' % kind)(
                    u.data, packed_sample, packed_c, ucd, **o),
            }
            words = {'held w_tilde': 'the held w_tilde',          # the engine; a Hessian's parse: c has an axis too many
                     'ragged hessian': r'^t3_%s_corewise_hessian: c(\[0\])? has shape \(.*\): \d+ axes, where its '
                                       r'pattern needs ' % kind,
                     'uniform hessian': r'^ut3_%s_corewise_hessian: c has shape \(.*\): \d+ axes, where its pattern '
                                        r'needs ' % kind}
            for label, call in calls.items():
                with self.subTest(kind=kind, order=order, call=label):
                    with self.assertRaisesRegex(ValueError, words[label]):
                        call()


if __name__ == '__main__':
    unittest.main()
