# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""The engine on data-space objects of the type of ``z`` (the data-metric arc, M2 part 2).

``y`` and the weight ``omega`` are of the type of ``z``: each array of ``z``'s rank, each axis 1 or ``z``'s size,
never the stack of directions ``K``. The matrices of ``test_sampling_variables``, ``_stacks`` and ``_uniform`` check
the values against the reference module (part 1, pinned against brute force) and the unstacked engine; here are the
named oracles of the plan, each independent of the engine's weighting:

1. **The structural check** (`TestTheCheck`): every other form raises a ``ValueError``; in particular a ``y`` without
   ``C`` on a stacked model with ``W`` of the size of ``C``, which plain ``z - y`` would right-align along ``C`` with
   no error. The accepted forms (size-1 axes, a mode-leading array) pass.
2. **A sample with ``omega = 0`` is the batch without it** (`TestAZeroWeightDeletesASample`): ``f``, ``g``,
   ``Jp_norm_sq`` and ``JtJp`` equal those of the batch with that sample deleted, the sample's residual being nonzero
   (its deletion is visible: with weight 1 it changes ``f``); three kinds, ragged and uniform.
3. **Per-element stacked data are separate fits** (`TestStackedDataAreSeparateFits`): on a stack ``C = (2,)``, ``y``
   and ``omega`` different per element give, element by element, the unstacked call at that element's data.
4. **The uniform layout with an edge of 1** (`TestTheUniformEdgeOfOne`): a probe ``y`` and ``omega`` constant over the
   mode edge give the ragged values; the ``y`` mask is what keeps ``y`` off the padding of ``r`` (correction b).
5. **The laws on the engine** (`TestTheLaws`): the jet law and the input law (``tests/_typing_laws.py``) on ``f``,
   ``g``, ``r``, ``w_tilde``, ``Jp``, ``Jp_norm_sq``, ``JtJp`` and ``Kp``, with the weight moved by its own law.

Garbage in the padding is finite garbage (the masks multiply; a NaN survives ``0 * NaN``, the house rule of
``docs/contributor/testing_strategy.md``). numpy only.
"""
import unittest

import numpy as np

import t3toolbox.tucker_tensor_train as t3
import t3toolbox.uniform_tucker_tensor_train as ut3
import t3toolbox.manifold as t3m
import t3toolbox.uniform_manifold as ut3m
import t3toolbox.backend.sampling_variables as sv
from t3toolbox.backend.jets import affine_jet, blocks_to_weight

from _typing_laws import JetLaw, InputLaw, assert_law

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
        return np.stack([rng.integers(0, n, size=W) for n in SHAPE])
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


class TestTheCheck(unittest.TestCase):

    def setUp(self):
        np.random.seed(0)
        self.rng = np.random.default_rng(0)
        self.x = t3.TuckerTensorTrain.randn(SHAPE, TUCKER, TT, stack_shape=(2,))
        self.frame = t3m.MANIFOLD.frame(self.x).data

    def call(self, kind, sample, **arguments):
        return sv.sampling_variables(kind, self.frame, sample, ('f',), **arguments)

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
        W, order = (3,), (2,)
        F = (3,)
        sample = sample_of(self.rng, 'probe', order, W)
        y = [self.rng.standard_normal(F + W + (1,) + (n,)) for n in SHAPE]
        good = blocks_to_weight('probe', order, 0.5 + self.rng.random((d,) + F), y)       # (d,)+F+(1,1)+(1,)
        bad = {'one per block, (d,) + F': 0.5 + self.rng.random((d,) + F),
               'with a stack of directions K': np.expand_dims(good, 3),
               'an axis neither 1 nor its size': np.ones((d,) + F + (2, 1, 1)),
               'a mode axis of 1': good[:1],
               'd - 1 arrays': list(good[:d - 1])}
        for label, weight in bad.items():
            with self.subTest(weight=label):
                with self.assertRaises(ValueError):
                    self.call('probe', sample, order=order, y=y, weight=weight)
        self.call('probe', sample, order=order, y=y, weight=good)
        self.call('probe', sample, order=order, y=y, weight=list(good))
        with self.subTest(y='a tuple for apply'):
            with self.assertRaises(ValueError):
                self.call('apply', sample, order=order, y=(self.rng.standard_normal(F + W + (2,)),))
        with self.subTest(y='larger than z where z is 1'):           # a one-sample batch, a y of three samples
            one = sample_of(self.rng, 'apply', (), (1,))
            with self.assertRaises(ValueError):
                self.call('apply', one, y=self.rng.standard_normal((3, 2)))

    def test_a_packed_object_has_an_edge_of_1_or_N(self):
        ux = ut3.UniformTuckerTensorTrain.from_t3(self.x)
        frame = ut3m.UNIFORM_MANIFOLD.frame(ux).data
        N = max(SHAPE)
        W = (3,)
        sample = sample_of(self.rng, 'probe', (), W)
        for edge, raises in ((1, False), (N, False), (N - 1, True)):
            with self.subTest(edge=edge):
                y = self.rng.standard_normal((d,) + W + (2,) + (edge,))
                if raises:
                    with self.assertRaises(ValueError):
                        sv.sampling_variables('probe', frame, sample, ('f',), y=y)
                else:
                    sv.sampling_variables('probe', frame, sample, ('f',), y=y)


class TestAZeroWeightDeletesASample(unittest.TestCase):

    def test_f_g_and_the_gauss_newton_terms(self):
        rng = np.random.default_rng(1)
        np.random.seed(1)
        x = t3.TuckerTensorTrain.randn(SHAPE, TUCKER, TT)
        frame, variations = t3m.MANIFOLD.frame(x).data, None
        V = [rng.standard_normal(np.shape(U)[-2:-1] + (n,)) for U, n in zip(frame[1], SHAPE)]
        H = [rng.standard_normal(np.shape(L)[:-1] + np.shape(R)[-1:]) for L, R in zip(frame[2], frame[3])]
        ux = ut3.UniformTuckerTensorTrain.from_t3(x)
        ufr = ut3m.UNIFORM_MANIFOLD.frame(ux).data
        names = ('f', 'g', 'Jp_norm_sq', 'JtJp')
        W, drop = (5,), 2
        keep = [j for j in range(W[0]) if j != drop]
        for kind in ('probe', 'apply', 'entries'):
            for order in (((), (2,)) if kind != 'entries' else ((),)):
                m = len(order)
                sample = sample_of(rng, kind, order, W)
                y = of_kind(kind, [rng.standard_normal(s) for s in z_shapes(kind, order, W)])
                per_sample = [0.5 + rng.random(tuple(n if a == m else 1 for a, n in enumerate(s)))
                              for s in z_shapes(kind, order, W)]                     # a weight per sample
                zeroed = [w.copy() for w in per_sample]
                for w in zeroed:
                    w[(slice(None),) * m + (drop,)] = 0.0
                take = lambda v, axis: np.take(np.asarray(v), keep, axis=axis)
                sample_without = (take(sample, 1) if kind == 'entries' else [take(w, m) for w in sample])
                y_without = of_kind(kind, [take(a, m) for a in leaves(y)])
                weight_without = of_kind(kind, [take(w, m) for w in per_sample])
                layouts = [('ragged', frame, (V, H))]
                if kind == 'probe':
                    pad = ufr[0].shape[-1]
                    Vu = np.stack([np.pad(v, ((0, ufr[1].shape[-2] - v.shape[0]), (0, pad - v.shape[1]))) for v in V])
                    Hu = np.stack([np.pad(h, [(0, a - b) for a, b in zip(ufr[2].shape[1:], h.shape)]) for h in H])
                    layouts.append(('uniform', ufr, (Vu, Hu)))
                for layout, fr, direction in layouts:
                    with self.subTest(kind=kind, order=repr(order), layout=layout):
                        got = sv.sampling_variables(kind, fr, sample, names, order=order, y=y,
                                                    weight=of_kind(kind, zeroed), variations=direction)
                        without = sv.sampling_variables(kind, fr, sample_without, names, order=order, y=y_without,
                                                        weight=weight_without, variations=direction)
                        close(self, got, without)
                        (f_kept,) = sv.sampling_variables(kind, fr, sample, ('f',), order=order, y=y,
                                                          weight=of_kind(kind, per_sample))
                        self.assertGreater(abs(float(f_kept) - float(got[0])), 1e-3 * abs(float(got[0])))


class TestStackedDataAreSeparateFits(unittest.TestCase):

    def test_element_by_element(self):
        rng = np.random.default_rng(2)
        np.random.seed(2)
        C, W = (2,), (3,)
        x = t3.TuckerTensorTrain.randn(SHAPE, TUCKER, TT, stack_shape=C)
        frame = t3m.MANIFOLD.frame(x).data
        names = ('f', 'r', 'g', 'w_tilde')
        for kind in ('probe', 'apply', 'entries'):
            for order in (((), (1,)) if kind != 'entries' else ((),)):
                m = len(order)
                sample = sample_of(rng, kind, order, W)
                shapes = z_shapes(kind, order, W, C)
                y = of_kind(kind, [rng.standard_normal(s) for s in shapes])
                weight = of_kind(kind, [0.5 + rng.random(s) for s in shapes])
                with self.subTest(kind=kind, order=repr(order)):
                    stacked = dict(zip(names, sv.sampling_variables(kind, frame, sample, names, order=order, y=y,
                                                                    weight=weight)))
                    lead = m + len(W)
                    for c in range(C[0]):
                        at = lambda v: of_kind(kind, [a[(slice(None),) * lead + (c,)] for a in leaves(v)])
                        frame_c = tuple(tuple(core[c] for core in store) for store in frame)
                        alone = dict(zip(names, sv.sampling_variables(kind, frame_c, sample, names, order=order,
                                                                      y=at(y), weight=at(weight))))
                        close(self, np.asarray(stacked['f'])[c], alone['f'])
                        close(self, at(stacked['r']), alone['r'])
                        close(self, at(stacked['w_tilde']), alone['w_tilde'])
                        close(self, [b[c] for b in leaves(stacked['g'])], alone['g'])
                    other = dict(zip(names, sv.sampling_variables(kind, tuple(tuple(core[1] for core in store)
                                                                              for store in frame), sample, names,
                                                                  order=order, y=of_kind(kind, [a[(slice(None),) *
                                                                  lead + (0,)] for a in leaves(y)]), weight=None)))
                    self.assertGreater(abs(float(other['f']) - float(np.asarray(stacked['f'])[1])), 1e-6)


class TestTheUniformEdgeOfOne(unittest.TestCase):

    def test_y_and_the_weight_constant_over_the_edge(self):
        rng = np.random.default_rng(3)
        np.random.seed(3)
        C, W = (2,), (3,)
        x = t3.TuckerTensorTrain.randn(SHAPE, TUCKER, TT, stack_shape=C)
        ux = ut3.UniformTuckerTensorTrain.from_t3(x)
        frame, ufr = t3m.MANIFOLD.frame(x).data, ut3m.UNIFORM_MANIFOLD.frame(ux).data
        names = ('f', 'g', 'r_block_sumsq')
        for order in ((), (2,)):
            sample = sample_of(rng, 'probe', order, W)
            F = tuple(n + 1 for n in order)
            y = [rng.standard_normal(F + W + C + (1,)) for _ in SHAPE]
            for weight_label, weight in (('edge 1', [0.5 + rng.random(F + (1,) + C + (1,)) for _ in SHAPE]),
                                         ('none', None)):
                with self.subTest(order=repr(order), weight=weight_label):
                    ragged = sv.sampling_variables('probe', frame, sample, names, order=order, y=y, weight=weight)
                    for form, (y_u, w_u) in (('ragged in', (y, weight)),
                                             ('packed in', (np.stack(y), None if weight is None else
                                                            np.stack(weight)))):
                        uniform = sv.sampling_variables('probe', ufr, sample, names, order=order, y=y_u, weight=w_u)
                        close(self, uniform[0], ragged[0])
                        close(self, uniform[2], ragged[2])
                        for a, b, n_d, n in zip(uniform[1][0], ragged[1][0], TUCKER, SHAPE):     # the V blocks
                            close(self, a[..., :n_d, :n], b)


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
            return sv.sampling_variables(kind, x, sample, self.NAMES, order=order, y=y, weight=weight,
                                         core_directions=cd)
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
                        return (f, law.P(r), law.P_star_turned(w_tilde), g, law.P(Jp), Jp_norm_sq, JtJp, Kp)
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


if __name__ == '__main__':
    unittest.main()
