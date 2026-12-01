# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""The data metric ``M: Y* -> Y`` (``backend.jets.data_metric``), its weight from blocks (``blocks_to_weight``) and the
batch's method (``LeastSquaresBatch.data_metric``): graded messages, the data-metric sub-arc, M1.

1. **Values** (`TestValues`): against an explicit loop over every index, ``gamma * omega[k]**2 * r[k]`` with the
   weight read at index 0 on its axes of size 1 (no broadcasting in the oracle). Probe ragged (the weight a tuple, or
   one array whose first axis is the mode), probe packed, apply, entries; the stack ``C`` empty or not; the sizes of
   ``F``, ``W``, ``C`` distinct, and all equal (where a transposed axis cannot fail by shape); weights per slot, per
   sample, per entry, per mode, with a ``C`` of 1; the scale ``None``, a number, a 0-d array.
2. **What raises, and what does not** (`TestStructure`): a weight of another rank (a residual with a stack of
   directions ``K``); with no weight, ``gamma r`` for any ``r``, ``K`` included; a weight axis that is neither 1 nor
   ``r``'s size (a weight never grows ``r``); a ragged ``r`` with a weight of another mode count, or a mode axis of 1;
   a packed ``r`` with a ragged weight; a scale that is not a scalar; a missing argument. The structure of the result.
3. **The precision** (`TestPrecision`): the lower floating precision of ``r`` and the weight; a float64 scale does not
   raise a float32 result.
4. **``blocks_to_weight``** (`TestBlocksToWeight`): the placement against arrays filled by loops, ragged and packed,
   with and without ``C``; through ``data_metric`` with no scale it gives the old block weighting
   (``_squared_weights``, the divisor and factor of the dual-jet converters) **bitwise**, the bridge of M2. With a
   scale the two agree only to rounding (``(gamma omega**2) r`` against a scale applied to the sums), which is not
   tested here. Wrong blocks raise.
5. **The batch method** (`TestBatchMethod`): the metric of the batch's kind with its two weights and its scale, for
   the three kinds, against ``two_weight_loop``; a block weight of another shape raises through the method.

numpy only, by the house convention; jax and jit are in ``test_dispatch.py``.
"""
import inspect
import itertools
import unittest

import numpy as np

import t3toolbox.backend.jets as jets
from t3toolbox.backend.fitting import LeastSquaresBatch

TOL = 1e-15


def metric_loop(r, omega, gamma):
    """The definition, by an explicit loop: ``gamma * omega[k]**2 * r[k]`` with omega read at 0 on its size-1 axes."""
    r = np.asarray(r, dtype=float)
    out = np.empty(r.shape)
    for idx in np.ndindex(*r.shape):
        if omega is None:
            w2 = 1.0
        else:
            w = np.asarray(omega, dtype=float)
            w2 = w[tuple(0 if w.shape[a] == 1 else idx[a] for a in range(r.ndim))] ** 2
        out[idx] = (1.0 if gamma is None else float(gamma)) * w2 * r[idx]
    return out


def relerr(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-300))


# (m-tuple F, W, C, N per mode): sizes distinct, and all equal
SIZES = {'distinct': ((3,), (4,), (2,), (5, 6, 7)),
         'equal': ((2,), (2,), (2,), (2, 2, 2)),
         'no stack': ((2, 3), (4,), (), (5, 6, 7))}


def weight_forms(rng, F, W, C, edge):
    """Full-form weights of one array of shape F+W+C+edge: per slot, per sample, per entry, per mode (all 1), with a
    C of 1."""
    m, w, c = len(F), len(W), len(C)
    forms = {'per slot': F + (1,) * (w + c) + (1,) * len(edge),
             'per sample': (1,) * m + W + (1,) * c + (1,) * len(edge),
             'per entry': F + W + C + edge,
             'one number': (1,) * (m + w + c + len(edge)),
             'C of 1': F + W + (1,) * c + edge}
    return {name: 0.5 + rng.random(shape) for name, shape in forms.items()}


class TestValues(unittest.TestCase):

    def test_apply_and_entries(self):
        rng = np.random.default_rng(1)
        for (label, (F, W, C, _)), gamma in itertools.product(SIZES.items(), (None, 2.5, np.asarray(0.25))):
            r_apply = rng.standard_normal(F + W + C)
            for name, omega in weight_forms(rng, F, W, C, ()).items():
                with self.subTest(kind='apply', sizes=label, weight=name, gamma=repr(gamma)):
                    self.assertLessEqual(relerr(jets.data_metric(r_apply, omega, gamma),
                                                metric_loop(r_apply, omega, gamma)), TOL)
            r_entries = rng.standard_normal(W + C)
            for name, omega in weight_forms(rng, (), W, C, ()).items():
                with self.subTest(kind='entries', sizes=label, weight=name, gamma=repr(gamma)):
                    self.assertLessEqual(relerr(jets.data_metric(r_entries, omega, gamma),
                                                metric_loop(r_entries, omega, gamma)), TOL)

    def test_probe_ragged_with_a_tuple_and_with_an_array_weight(self):
        rng = np.random.default_rng(2)
        for (label, (F, W, C, N)), gamma in itertools.product(SIZES.items(), (None, 2.5)):
            r = tuple(rng.standard_normal(F + W + C + (n,)) for n in N)
            per_mode = [weight_forms(rng, F, W, C, (n,)) for n in N]
            for name in per_mode[0]:
                omega = tuple(forms[name] for forms in per_mode)
                with self.subTest(sizes=label, weight=name + ' (a tuple)', gamma=repr(gamma)):
                    got = jets.data_metric(r, omega, gamma)
                    self.assertIs(type(got), tuple)
                    for got_i, r_i, w_i in zip(got, r, omega):
                        self.assertLessEqual(relerr(got_i, metric_loop(r_i, w_i, gamma)), TOL)
            # one array, the mode first: the edge 1 (the modes differ in it), and per mode and slot
            omega = 0.5 + rng.random((len(N),) + F + (1,) * (len(W) + len(C)) + (1,))
            with self.subTest(sizes=label, weight='a d-leading array', gamma=repr(gamma)):
                got = jets.data_metric(list(r), omega, gamma)              # a list in gives a tuple
                self.assertIs(type(got), tuple)
                for i, (got_i, r_i) in enumerate(zip(got, r)):
                    self.assertLessEqual(relerr(got_i, metric_loop(r_i, omega[i], gamma)), TOL)

    def test_probe_packed(self):
        """A packed ``r`` pairs with a packed weight elementwise, its padding included (masking is the engine's)."""
        rng = np.random.default_rng(3)
        for label, (F, W, C, N) in SIZES.items():
            d, n_pad = len(N), max(N)
            r = rng.standard_normal((d,) + F + W + C + (n_pad,))
            for name, omega in {'full edge': 0.5 + rng.random((d,) + F + W + C + (n_pad,)),
                                'per mode and slot': 0.5 + rng.random((d,) + F + (1,) * (len(W) + len(C) + 1)),
                                'a mode axis of 1 (broadcast: the documented limit)':
                                    0.5 + rng.random((1,) + F + (1,) * (len(W) + len(C)) + (n_pad,))}.items():
                with self.subTest(sizes=label, weight=name):
                    got = jets.data_metric(r, omega, 3.0)
                    self.assertIs(type(got), np.ndarray)
                    self.assertLessEqual(relerr(got, metric_loop(r, omega, 3.0)), TOL)


class TestStructure(unittest.TestCase):

    def test_a_weight_of_another_rank_raises_and_no_weight_takes_any_r(self):
        rng = np.random.default_rng(4)
        F, W, K, C = (3,), (4,), (2,), (2,)
        r_K = rng.standard_normal(F + W + K + C)                       # apply, with a stack of directions
        omega = 0.5 + rng.random(F + W + C)
        with self.assertRaisesRegex(ValueError, 'rank'):
            jets.data_metric(r_K, omega, None)
        with self.assertRaisesRegex(ValueError, 'rank'):
            jets.data_metric(tuple(rng.standard_normal(F + W + K + C + (n,)) for n in (5, 6)),
                             tuple(0.5 + rng.random(F + W + C + (n,)) for n in (5, 6)), None)
        self.assertTrue(np.array_equal(jets.data_metric(r_K, None, 2.0), 2.0 * r_K))
        self.assertTrue(np.array_equal(jets.data_metric(r_K, None, None), r_K))

    def test_a_weight_never_grows_r(self):
        """An ``r`` of one sample and a weight of four: equal rank, and broadcasting would return four samples."""
        rng = np.random.default_rng(5)
        r = rng.standard_normal((3, 1, 2))                             # apply: F + W + C, W = (1,)
        with self.assertRaisesRegex(ValueError, 'axis 1'):
            jets.data_metric(r, 0.5 + rng.random((3, 4, 2)), None)
        with self.assertRaisesRegex(ValueError, 'axis 2'):           # a C of 1 against a weight with a C of 2
            jets.data_metric(rng.standard_normal((3, 4, 1)), np.ones((1, 1, 2)), None)
        with self.assertRaisesRegex(ValueError, 'mode 1'):           # probe: named by its mode
            jets.data_metric((np.ones((3, 4, 5)), np.ones((3, 1, 6))), (np.ones((3, 1, 5)), np.ones((3, 4, 6))), None)

    def test_the_mode_count_of_a_ragged_r_is_exact(self):
        rng = np.random.default_rng(6)
        r = tuple(rng.standard_normal((3, 4, n)) for n in (5, 6, 7))
        for label, omega in (('a tuple of 2', (np.ones((3, 1, 1)),) * 2),
                             ('an array of 2 modes', np.ones((2, 3, 1, 1))),
                             ('an array with a mode axis of 1', np.ones((1, 3, 1, 1))),
                             ('a 0-d array', np.asarray(2.0))):
            with self.subTest(weight=label):
                with self.assertRaisesRegex(ValueError, 'modes'):
                    jets.data_metric(r, omega, None)

    def test_a_packed_r_with_a_ragged_weight_raises(self):
        with self.assertRaisesRegex(ValueError, 'pack_batch'):
            jets.data_metric(np.ones((3, 2, 4, 7)), tuple(np.ones((2, 1, 1)) for _ in range(3)), None)

    def test_the_scale_is_a_scalar(self):
        for scale in (np.ones(4), np.ones((1,)), [2.0]):
            with self.subTest(scale=repr(scale)):
                with self.assertRaisesRegex(ValueError, 'scale'):
                    jets.data_metric(np.ones((3, 4)), None, scale)

    def test_both_factors_are_required(self):
        parameters = inspect.signature(jets.data_metric).parameters
        self.assertEqual(['r', 'weight', 'minibatch_scale'], list(parameters))
        self.assertTrue(all(p.default is inspect.Parameter.empty for p in parameters.values()))
        with self.assertRaises(TypeError):
            jets.data_metric(np.ones(3), None)

    def test_the_result_has_r_s_shapes_and_structure(self):
        rng = np.random.default_rng(7)
        r = [rng.standard_normal((2, 3, n)) for n in (4, 5)]
        out = jets.data_metric(r, (np.ones((2, 1, 1)), np.ones((2, 3, 5))), 1.5)
        self.assertEqual((type(out), [o.shape for o in out]), (tuple, [(2, 3, 4), (2, 3, 5)]))
        self.assertIs(type(jets.data_metric(np.asarray(2.0), np.asarray(3.0), None)), np.ndarray)


class TestPrecision(unittest.TestCase):

    def test_the_lower_precision_and_a_scale_that_does_not_raise_it(self):
        r64, omega64 = np.ones((3, 4)), np.full((3, 1), 2.0)
        for r_dtype, w_dtype in itertools.product((np.float32, np.float64), repeat=2):
            expected = np.float32 if np.float32 in (r_dtype, w_dtype) else np.float64
            for scale in (None, 2.0, np.asarray(2.0), np.asarray(2.0, dtype=np.float32)):
                with self.subTest(r=r_dtype.__name__, weight=w_dtype.__name__, scale=repr(scale)):
                    out = jets.data_metric(r64.astype(r_dtype), omega64.astype(w_dtype), scale)
                    self.assertEqual(out.dtype, expected)
            self.assertEqual(jets.data_metric(r64.astype(r_dtype), None, np.asarray(2.0)).dtype, r_dtype)


class TestBlocksToWeight(unittest.TestCase):

    CASES = (((2,), (4,), (2,)), ((1, 2), (3,), ()), ((), (5,), (2, 3)))      # (order, W, C)
    N = (4, 5, 6)

    def _y(self, rng, kind, order, W, C, packed=False):
        F = tuple(n + 1 for n in order)
        if kind == 'probe':
            if packed:
                return rng.standard_normal((len(self.N),) + F + W + C + (max(self.N),))
            return tuple(rng.standard_normal(F + W + C + (n,)) for n in self.N)
        return rng.standard_normal(F + W + C) if kind == 'apply' else rng.standard_normal(W + C)

    def _blocks(self, rng, kind, order):
        F = tuple(n + 1 for n in order)
        return 0.5 + rng.random(((len(self.N),) + F) if kind == 'probe' else F if kind == 'apply' else ())

    def test_the_placement_against_a_loop(self):
        rng = np.random.default_rng(8)
        for (order, W, C), kind, packed in itertools.product(self.CASES, ('probe', 'apply', 'entries'), (False, True)):
            if (kind == 'entries' and order) or (packed and kind != 'probe'):
                continue
            m = len(order)
            y, blocks = self._y(rng, kind, order, W, C, packed), self._blocks(rng, kind, order)
            with self.subTest(kind=kind, order=order, W=W, C=C, packed=packed):
                weight = jets.blocks_to_weight(kind, order, blocks, y)
                arrays = (list(y) if kind == 'probe' else [y])
                for i, y_i in enumerate(arrays):
                    w_i = weight[i] if kind == 'probe' else weight
                    self.assertEqual(w_i.ndim, np.ndim(y_i))
                    expected = np.empty(np.shape(y_i))
                    for idx in np.ndindex(*np.shape(y_i)):             # the block of the slot, on every entry
                        block = blocks[i] if kind == 'probe' else blocks
                        expected[idx] = block[idx[:m]] if m else block
                    self.assertTrue(np.array_equal(np.broadcast_to(w_i, np.shape(y_i)), expected))
                    self.assertTrue(all(a == 1 for a in w_i.shape[m:]))  # size 1 off the jet axes

    @staticmethod
    def _old_block_weighting(kind, r, blocks):
        """The pre-M2 seed before its turn, written out here (M2 part 3 routed ``jet_to_dual_jet`` through
        ``data_metric``, so the library's own converter can no longer be the reference): for each array of ``r`` (the
        modes along the first axis for probe), its block row (probe) or the blocks, cast to the lower floating
        precision of the array and the whole block array, squared, placed on the leading jet axes, times the array
        cast the same way."""
        arrays = [r[i] for i in range(len(r))] if kind == 'probe' else [r]
        out = []
        for i, r_FX in enumerate(arrays):
            r_FX = np.asarray(r_FX)
            dtype = min((np.dtype(r_FX.dtype), np.dtype(blocks.dtype)), key=lambda t: t.itemsize)
            omega_F = np.asarray(blocks[i] if kind == 'probe' else blocks, dtype=dtype)
            squared_F = (omega_F * omega_F).reshape(omega_F.shape + (1,) * (r_FX.ndim - omega_F.ndim))
            out.append(squared_F * np.asarray(r_FX, dtype=dtype))
        return out

    def test_through_the_metric_it_is_the_old_block_weighting_bitwise(self):
        """With no scale, ``data_metric(r, blocks_to_weight(...), None)`` is the old block weighting exactly (written
        out in `_old_block_weighting`): the same cast to the lower precision, the same square, one multiply; and
        the dual-jet converter of the kind with the blocks as its block weight is it turned (K1 part 3; entries:
        ``entries_data_metric``, nothing to turn). In every pairing of float32 and float64 (a square
        formed in the higher precision and cast after differs in the last bit). (With a scale the two agree only to
        rounding.)"""
        rng = np.random.default_rng(9)
        dtypes = ((np.float64, np.float64), (np.float32, np.float64), (np.float64, np.float32), (np.float32, np.float32))
        for (order, W, C), kind, packed, (r_dtype, w_dtype) in itertools.product(
                self.CASES, ('probe', 'apply', 'entries'), (False, True), dtypes):
            if (kind == 'entries' and order) or (packed and kind != 'probe'):
                continue
            r, blocks = self._y(rng, kind, order, W, C, packed), self._blocks(rng, kind, order).astype(w_dtype)
            r = tuple(r_i.astype(r_dtype) for r_i in r) if isinstance(r, tuple) else r.astype(r_dtype)
            with self.subTest(kind=kind, order=order, W=W, C=C, packed=packed, r=r_dtype.__name__,
                              weight=w_dtype.__name__):
                weight = jets.blocks_to_weight(kind, order, blocks, r)
                new = jets.data_metric(r, weight, None)
                if kind == 'probe':                                                   # the metric, then the turn
                    seed = jets.probe_jet_to_dual_jet(order, list(r), blocks, None)
                elif kind == 'apply':
                    seed = jets.apply_jet_to_dual_jet(order, r, blocks, None)
                else:
                    seed = jets.entries_data_metric(r, blocks, None, None)
                old = self._old_block_weighting(kind, r, blocks)
                new = list(new) if kind == 'probe' else [new]
                seed = [np.asarray(a)[(slice(None, None, -1),) * len(order)] for a in   # the turn undone, by hand
                        (seed if kind == 'probe' else [seed])]
                self.assertEqual(len(new), len(old))
                for a, b, c in zip(new, old, seed):
                    self.assertEqual((a.dtype, c.dtype), (b.dtype, b.dtype))
                    self.assertTrue(np.array_equal(a, b))
                    self.assertTrue(np.array_equal(c, b))

    def test_wrong_blocks_raise(self):
        rng = np.random.default_rng(10)
        y = tuple(rng.standard_normal((3, 4, n)) for n in self.N)
        for label, call in (('probe blocks of the apply shape', lambda: jets.blocks_to_weight('probe', (2,), np.ones(3), y)),
                            ('probe blocks of another mode count', lambda: jets.blocks_to_weight('probe', (2,), np.ones((2, 3)), y)),
                            ('apply blocks of another F', lambda: jets.blocks_to_weight('apply', (2,), np.ones(2), y[0])),
                            ('entries blocks not one number', lambda: jets.blocks_to_weight('entries', (), np.ones(1), y[0])),
                            ('y of too low a rank', lambda: jets.blocks_to_weight('apply', (1, 2), np.ones((2, 3)), np.ones(2))),
                            ('ragged modes of different ranks',
                             lambda: jets.blocks_to_weight('probe', (2,), np.ones((2, 3)), (np.ones((3, 4, 5)), np.ones((3, 5))))),
                            ('entries with jets', lambda: jets.blocks_to_weight('entries', (2,), np.ones(3), y[0]))):
            with self.subTest(case=label):
                with self.assertRaises(ValueError):
                    call()


class TestBatchMethod(unittest.TestCase):

    def test_it_is_the_metric_of_its_kind_with_the_batch_s_two_weights_and_scale(self):
        """K1 part 4: ``batch.data_metric(r)`` is the metric of the batch's kind (``probe_data_metric``,
        ``apply_data_metric``, ``entries_data_metric``) with the batch's order, block weight, full weight and scale,
        checked bitwise against that call and against ``two_weight_loop``, for no weight, either and both. Sizes
        distinct (``d = 2``, ``F = (3,)``, ``W = (4,)``, ``N_i = 5, 6``); the block tables asymmetric; the full weight
        per sample (``z``'s shape)."""
        rng = np.random.default_rng(11)
        y_probe = tuple(rng.standard_normal((3, 4, n)) for n in (5, 6))
        r_probe = tuple(rng.standard_normal((3, 4, n)) for n in (5, 6))
        y_apply, r_apply = rng.standard_normal((3, 4)), rng.standard_normal((3, 4))
        cases = (('probe', (2,), y_probe, r_probe, 0.5 + rng.random((2, 3)),
                  [0.5 + rng.random((3, 4, n)) for n in (5, 6)], 1, 1),
                 ('apply', (2,), y_apply, r_apply, 0.5 + rng.random(3), 0.5 + rng.random((3, 4)), 1, 0),
                 ('entries', (), y_apply[0], r_apply[0], np.asarray(0.5 + rng.random()), 0.5 + rng.random(4), 0, 0))
        metrics = {'probe': jets.probe_data_metric, 'apply': jets.apply_data_metric}
        for kind, order, y, r, block, full, m, lead in cases:
            for weights, (b, f) in (('neither', (None, None)), ('block', (block, None)), ('full', (None, full)),
                                    ('both', (block, full))):
                for scale in (None, 2.0):
                    batch = LeastSquaresBatch(kind, order, None, y, block_weight=b, full_weight=f,
                                              minibatch_scale=scale)
                    with self.subTest(kind=kind, weights=weights, scale=repr(scale)):
                        got = batch.data_metric(r)
                        wanted = (jets.entries_data_metric(r, b, f, scale) if kind == 'entries' else
                                  metrics[kind](order, r, b, f, scale))
                        pairs = list(zip(got, wanted)) if kind == 'probe' else [(got, wanted)]
                        self.assertTrue(all(np.array_equal(u, v) for u, v in pairs))
                        rs = r if kind == 'probe' else [r]
                        fs = [None] * len(rs) if f is None else (f if kind == 'probe' else [f])
                        outs = got if kind == 'probe' else [got]
                        for i, (out, r_i, f_i) in enumerate(zip(outs, rs, fs)):
                            b_i = None if b is None else (b[i] if kind == 'probe' else b)
                            self.assertLessEqual(relerr(out, two_weight_loop(r_i, b_i, f_i, scale, m, 0)), TOL)

    def test_a_batch_with_a_block_weight_of_another_shape_raises(self):
        """K1 part 4: the old subject (a weight per block given as the one weight) is the block weight now; a block
        weight of another shape than the block shape raises through the method, never read per mode or broadcast."""
        rng = np.random.default_rng(12)
        y_apply, y_probe = rng.standard_normal((3, 4)), tuple(rng.standard_normal((3, 4, n)) for n in (5, 6))
        for label, batch, r in (('apply', LeastSquaresBatch('apply', (2,), None, y_apply,
                                                            block_weight=0.5 + rng.random(4)), y_apply),
                                ('probe', LeastSquaresBatch('probe', (2,), None, y_probe,
                                                            block_weight=0.5 + rng.random((3, 2))), y_probe),
                                ('entries', LeastSquaresBatch('entries', (), None, y_apply[0],
                                                              block_weight=np.full((1,), 0.5)), y_apply[0])):
            with self.subTest(kind=label):
                with self.assertRaisesRegex(ValueError, 'block weight'):
                    batch.data_metric(r)


# ------------------------------------------------------------------------------------------------- K1 part 3
def two_weight_loop(r, block, full, gamma, m, lead):
    """``gamma * block[k]**2 * full[idx]**2 * r[idx]`` by a loop over every index of one array of ``r``: ``k`` the
    ``lead`` leading axes (a packed mode axis) and the ``m`` jet axes; the full weight read at 0 on its axes of 1."""
    out = np.empty(np.shape(r))
    for idx in np.ndindex(np.shape(r)):
        b = 1.0 if block is None else float(np.asarray(block)[idx[:lead + m]])
        f = 1.0 if full is None else float(full[tuple(0 if s == 1 else i for s, i in zip(full.shape, idx))])
        out[idx] = (1.0 if gamma is None else gamma) * b * b * f * f * r[idx]
    return out


class TestTheThreeMetrics(unittest.TestCase):
    """K1 part 3: ``probe_data_metric``, ``apply_data_metric``, ``entries_data_metric`` against loops over every index
    (no broadcasting in the oracle), with both weights, either and neither; probe ragged and packed; a stack of
    directions ``K`` (the full weight with an axis of 1 there) and ``C``; sizes distinct and all equal (``d = 3 = n +
    1`` at ``(2,)``, ``W = K = C = (3,)``, every ``N_i = 3``); block tables drawn at random (asymmetric on every jet
    axis). Then the refusals of the design note's §4.4 table, and the dtype rule."""

    CASES = (('distinct', (2,), (4,), (2,), (3,), (5, 6, 7)), ('distinct, two jets', (2, 1), (2,), (), (2,), (4, 5)),
             ('coinciding', (2,), (3,), (3,), (3,), (3, 3, 3)), ('no jets', (), (4,), (2,), (), (5, 6)))

    def problems(self, rng):
        for label, order, W, K, C, Ns in self.CASES:
            F, m, d = tuple(n + 1 for n in order), len(order), len(Ns)
            body = F + W + K + C
            r = [rng.standard_normal(body + (N,)) for N in Ns]
            block = 0.5 + rng.random((d,) + F)
            full = [0.5 + rng.random(F + (1,) * len(W) + (1,) * len(K) + C + (N,)) for N in Ns]   # W and K of 1
            yield label, order, m, d, r, block, full, Ns

    def test_probe_ragged_and_packed_against_loops(self):
        from t3toolbox.backend.ut3_operations import pack_vectors
        rng = np.random.default_rng(31)
        for label, order, m, d, r, block, full, Ns in self.problems(rng):
            for weights, (b, f) in (('neither', (None, None)), ('block', (block, None)), ('full', (None, full)),
                                    ('both', (block, full))):
                for gamma in (None, 0.25):
                    with self.subTest(case=label, weights=weights, gamma=gamma):
                        got = jets.probe_data_metric(order, r, b, f, gamma)
                        self.assertIsInstance(got, tuple)
                        packed = jets.probe_data_metric(order, pack_vectors(r), b,
                                                        None if f is None else pack_vectors(f), gamma)
                        for i, N in enumerate(Ns):
                            expected = two_weight_loop(r[i], None if b is None else b[i],
                                                       None if f is None else f[i], gamma, m, 0)
                            self.assertLess(relerr(got[i], expected), TOL)
                            self.assertLess(relerr(packed[i, ..., :N], expected), TOL)
                            self.assertFalse(np.any(packed[i, ..., N:]))             # zero padding in, zero out

    def test_apply_and_entries_against_loops(self):
        rng = np.random.default_rng(32)
        for label, order, W, K, C, _ in self.CASES:
            F, m = tuple(n + 1 for n in order), len(order)
            r = rng.standard_normal(F + W + K + C)
            block = 0.5 + rng.random(F)
            full = 0.5 + rng.random(F + (1,) * len(W) + (1,) * len(K) + C)
            for weights, (b, f) in (('neither', (None, None)), ('block', (block, None)), ('full', (None, full)),
                                    ('both', (block, full))):
                with self.subTest(case=label, weights=weights):
                    self.assertLess(relerr(jets.apply_data_metric(order, r, b, f, 2.0),
                                           two_weight_loop(r, b, f, 2.0, m, 0)), TOL)
                    if not order:
                        e = jets.entries_data_metric(r, None if b is None else float(b), f, 2.0)
                        self.assertLess(relerr(e, two_weight_loop(r, b, f, 2.0, 0, 0)), TOL)

    def test_a_zero_block_deletes_the_block(self):
        rng = np.random.default_rng(33)
        r = [rng.standard_normal((3, 4, N)) for N in (5, 6)]
        block = 0.5 + rng.random((2, 3))
        block[1, 2] = 0.0
        got = jets.probe_data_metric((2,), r, block, None, None)
        self.assertFalse(np.any(got[1][2]))
        self.assertTrue(np.all(got[0][2] != 0) and np.all(got[1][1] != 0))

    def test_the_refusals(self):
        """The design note's §4.4 table, cell by cell: a ``ValueError`` for a shape, a ``TypeError`` for a container
        of the wrong kind (P3-3)."""
        from t3toolbox.backend.ut3_operations import pack_vectors
        rng = np.random.default_rng(34)
        r = [rng.standard_normal((3, 4, N)) for N in (5, 6, 7)]                 # d = 3 = n + 1 at (2,): E3b
        block = 0.5 + rng.random((3, 3))
        a = rng.standard_normal((3, 4))
        r3, a3 = [rng.standard_normal((3, 4, 3)) for _ in range(3)], rng.standard_normal((3, 3))   # sizes coincide
        cases = {
            'probe: the block weight per slot, (n+1,), against d = n+1 modes (E3b)':
                (ValueError, lambda: jets.probe_data_metric((2,), r, np.ones(3), None, None)),
            'probe: the block weight transposed': (ValueError, lambda: jets.probe_data_metric(
                (2,), r[:2], np.ones((3, 2)), None, None)),
            'probe: the block weight a list': (TypeError, lambda: jets.probe_data_metric(
                (2,), r, [b for b in block], None, None)),
            'probe: an r of a size-1 slot axis': (ValueError, lambda: jets.probe_data_metric(
                (2,), [x[:1] for x in r], None, None, None)),
            'probe: no mode': (ValueError, lambda: jets.probe_data_metric((2,), [], None, None, None)),
            'probe: a full weight with an edge of 1': (ValueError, lambda: jets.probe_data_metric(
                (2,), r, None, [np.ones((3, 1, 1))] * 3, None)),
            'probe: a full weight with a jet axis of 1': (ValueError, lambda: jets.probe_data_metric(
                (2,), r, None, [np.ones((1, 4, x.shape[-1])) for x in r], None)),
            'probe: a full weight of another rank': (ValueError, lambda: jets.probe_data_metric(
                (2,), r, None, [np.ones(x.shape[:1] + x.shape[2:]) for x in r], None)),
            'probe: a full weight of another mode count': (ValueError, lambda: jets.probe_data_metric(
                (2,), r, None, [np.ones(x.shape) for x in r[:2]], None)),
            'probe: a packed full weight with a ragged r': (TypeError, lambda: jets.probe_data_metric(
                (2,), r, None, pack_vectors([np.ones(x.shape) for x in r]), None)),
            'probe: a ragged full weight with a packed r': (TypeError, lambda: jets.probe_data_metric(
                (2,), pack_vectors(r), None, [np.ones(x.shape) for x in r], None)),
            'probe: a packed full weight with a mode axis of 1': (ValueError, lambda: jets.probe_data_metric(
                (2,), pack_vectors(r), None, np.ones((1, 3, 4, 7)), None)),
            'probe: a packed full weight with a jet axis of 1': (ValueError, lambda: jets.probe_data_metric(
                (2,), pack_vectors(r), None, np.ones((3, 1, 4, 7)), None)),
            'probe: a full weight F against F + W + (N_i,), N_i = 3: of a lower rank, it would broadcast on the edge':
                (ValueError, lambda: jets.probe_data_metric((2,), r3, None, [np.ones(3)] * 3, None)),
            'probe: a scale per sample': (ValueError, lambda: jets.probe_data_metric((2,), r, None, None, np.ones(4))),
            'probe: a scale of shape (1,), which would broadcast': (ValueError, lambda: jets.probe_data_metric(
                (2,), r, None, None, np.ones(1))),
            'probe: an integer jet shape': (TypeError, lambda: jets.probe_data_metric(2, r, None, None, None)),
            'probe: a negative jet shape': (ValueError, lambda: jets.probe_data_metric((-1,), r, None, None, None)),
            'apply: r a tuple': (TypeError, lambda: jets.apply_data_metric((2,), (a,), None, None, None)),
            'apply: r of a size-1 slot axis': (ValueError, lambda: jets.apply_data_metric(
                (2,), a[:1], np.ones(3), None, None)),
            'apply: the block weight of another shape': (ValueError, lambda: jets.apply_data_metric(
                (2,), a, np.ones((3, 1)), None, None)),
            'apply: a full weight with a jet axis of 1': (ValueError, lambda: jets.apply_data_metric(
                (2,), a, None, np.ones((1, 4)), None)),
            'apply: a full weight of another rank': (ValueError, lambda: jets.apply_data_metric(
                (2,), a, None, np.ones(3), None)),
            'apply: a full weight a list': (TypeError, lambda: jets.apply_data_metric(
                (2,), a, None, [np.ones((3, 4))], None)),
            'apply: a full weight of a lower rank, F against F + W with W = (3,): it would broadcast on W':
                (ValueError, lambda: jets.apply_data_metric((2,), a3, None, np.ones(3), None)),
            'apply: a scale of shape (1,), which would broadcast': (ValueError, lambda: jets.apply_data_metric(
                (2,), a, None, None, np.ones(1))),
            'entries: the block weight of shape (1,)': (ValueError, lambda: jets.entries_data_metric(
                np.ones(4), np.ones(1), None, None)),
            'entries: a full weight of another size': (ValueError, lambda: jets.entries_data_metric(
                np.ones(4), None, np.ones(3), None)),
            'entries: r a list': (TypeError, lambda: jets.entries_data_metric([np.ones(4)], None, None, None)),
            'entries: a full weight of rank 0, which would broadcast': (ValueError, lambda: jets.entries_data_metric(
                np.ones(4), None, np.ones(()), None)),
            'entries: a scale of shape (1,), which would broadcast': (ValueError, lambda: jets.entries_data_metric(
                np.ones(4), None, None, np.ones(1))),
        }
        for label, (error, call) in cases.items():
            with self.subTest(case=label):
                with self.assertRaises(error):
                    call()

    def test_with_nothing_to_apply_the_result_is_r_itself(self):
        """Review r1 of part 3, the ruling on the class: with no weight and no scale there is nothing to apply, and a
        floating ``r`` comes back itself (each mode's array for a tuple); the texts say so (copy before writing into
        it). A weight or a scale gives a new array, and so does an integer ``r`` (cast to the default float)."""
        from t3toolbox.backend.ut3_operations import pack_vectors
        rng = np.random.default_rng(36)
        r = [rng.standard_normal((3, 4, N)) for N in (5, 6)]
        packed, a = pack_vectors(r), rng.standard_normal((3, 4))
        e = a[0]                                                            # one object: a[0] is a new view each time
        same = {'probe, a tuple': (jets.probe_data_metric((2,), r, None, None, None), r),
                'probe, packed': ([jets.probe_data_metric((2,), packed, None, None, None)], [packed]),
                'apply': ([jets.apply_data_metric((2,), a, None, None, None)], [a]),
                'entries': ([jets.entries_data_metric(e, None, None, None)], [e])}
        for label, (got, given) in same.items():
            with self.subTest(case=label, applied='nothing'):
                self.assertTrue(all(x is y for x, y in zip(got, given)))
        new = {'probe, a scale': (jets.probe_data_metric((2,), r, None, None, 2.0), r),
               'probe, a block weight': (jets.probe_data_metric((2,), r, np.ones((2, 3)), None, None), r),
               'apply, a full weight': ([jets.apply_data_metric((2,), a, None, np.ones((3, 1)), None)], [a]),
               'entries, integer data': ([jets.entries_data_metric(np.arange(4), None, None, None)], [np.arange(4)])}
        for label, (got, given) in new.items():
            with self.subTest(case=label, applied='something'):
                self.assertFalse(any(np.shares_memory(x, y) for x, y in zip(got, given)))

    def test_the_dtype_is_the_lowest_of_r_and_every_weight(self):
        """The dtype rule (``_metric``'s): the lowest floating precision of ``r`` and the weights given, the scale cast
        to it. A float32 weight with float64 data gives float32: a metric whose dtype were read off the data alone
        (which no engine test can see, the engine casting every input first) fails here."""
        rng = np.random.default_rng(35)
        r64 = [rng.standard_normal((3, 4, N)) for N in (5, 6)]
        b32 = (0.5 + rng.random((2, 3))).astype(np.float32)
        f32 = [(0.5 + rng.random((3, 1, N))).astype(np.float32) for N in (5, 6)]
        a64, ab32, af32 = rng.standard_normal((3, 4)), b32[0], f32[0][..., 0]
        cases = {'probe, a float32 block weight': (jets.probe_data_metric((2,), r64, b32, None, np.float64(2.0)),
                                                   np.float32),
                 'probe, a float32 full weight': (jets.probe_data_metric((2,), r64, None, f32, None), np.float32),
                 'probe, float64 alone': (jets.probe_data_metric((2,), r64, None, None, np.float64(2.0)), np.float64),
                 'apply, a float32 block weight': (jets.apply_data_metric((2,), a64, ab32, None, None), np.float32),
                 'apply, a float32 full weight': (jets.apply_data_metric((2,), a64, None, af32, None), np.float32),
                 'entries, a float32 block weight': (jets.entries_data_metric(a64[0], np.float32(2.0), None, None),
                                                     np.float32),
                 'entries, integer data, no weight': (jets.entries_data_metric(np.arange(4), None, None, None),
                                                      np.float64)}
        for label, (got, dtype) in cases.items():
            with self.subTest(case=label):
                for array in (got if isinstance(got, tuple) else (got,)):
                    self.assertEqual(np.asarray(array).dtype, np.dtype(dtype))


if __name__ == '__main__':
    unittest.main()
