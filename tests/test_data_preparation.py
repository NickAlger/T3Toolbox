# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""``backend.data_preparation``, and ``unscale_coordinates`` on the two tensor classes.

The jet shape ``order = (n_1, ..., n_m)`` is a tuple, the box ``F = (n_1 + 1, ...)``, and a sample of the probe and
apply kinds is its input jets ``ww`` (``F_in_i + W + (Ni,)``); the entries kind has no jets.

1. **The block norms and the equalizing weight** (`TestEqualizing`): the norms against ``numpy.linalg.norm``
   block by block, in the block shape for every jet shape (as a batch's block weight, its ``check`` accepts
   them); the weight
   against ``1 / max(x, floor * max(x))``, the floor weight on a zero block, and that the floor is relative.
2. **Rescaling the direction** (`TestRescaleDirection`): the rescaled data are the data of the SAME dense
   tensor at the rescaled input jets (the dense functions), so the unknowns do not change; at ``m = 1`` and
   ``m = 2``, with one length and with one per jet variable; slot ``k`` times ``length_1**k_1 ... length_m**k_m``.
3. **Rescaling the coordinates** (`TestRescaleCoordinates`): the rescaled data are the data of the tensor in
   the new coordinates; ``t3_unscale_coordinates`` then gives back the same probe values in the original
   coordinates, at an input jet; the method equals the function.
4. **The kind-first functions** (`TestTheKindFirstFunctions`): ``probe_``, ``apply_`` and
   ``entries_data_block_norms``, ``probe_`` and ``apply_rescale_direction``, ``probe_`` and
   ``apply_rescale_coordinates`` and the frontend's two, against the same oracles: ``numpy.linalg.norm``, the dense
   functions, ``t3_unscale_coordinates``; the frontend's two give the backend's arrays and refuse wrong scales; per-mode
   arguments paired by index have one count (a cubic tensor, where a short one would be read silently). Their refusals
   (`TestTheRaggedOnlyHelpers`), each with its whole message and its fix run.
5. **The uniform twin** (`TestUniformUnscaleCoordinates`), by the three prongs of
   ``docs/contributor/testing_strategy.md``: equal to ragged on real parts over the ``(C, force_pad)`` matrix and
   a stack of varying ranks; the output masks exactly the input's; garbage in every padded slot of the input.

Numerical comparisons are to a tolerance, structural ones exact. numpy only, by the house convention; the
functions under jit are in ``test_dispatch.py``.
"""
import inspect
import math
import re
import unittest
import unittest.mock
import warnings

import numpy as np

import t3toolbox.fitting as fitting
import t3toolbox.safety as safety
import t3toolbox.tucker_tensor_train as t3
import t3toolbox.uniform_tucker_tensor_train as ut3
import t3toolbox.backend.apply as bapply
import t3toolbox.backend.data_preparation as prep
import t3toolbox.backend.entries as bentries
import t3toolbox.backend.jets as jets
import t3toolbox.backend.packing as packing
import t3toolbox.backend.probing as probing
import t3toolbox.backend.ut3_conversions as ut3_conversions
from t3toolbox.backend.fitting import LeastSquaresBatch

TOL = 1e-12
SHAPE = (4, 5, 6)           # the mode sizes N_i
D = len(SHAPE)
STRUCTURE = (SHAPE, (2, 3, 2), (1, 2, 2, 1))
JET_SHAPES = ((), (1,), (3,), (1, 2))
BLOCK_NORMS = {'probe': prep.probe_data_block_norms, 'apply': prep.apply_data_block_norms}   # entries: no jet shape
RESCALE_DIRECTION = {'probe': prep.probe_rescale_direction, 'apply': prep.apply_rescale_direction}
RESCALE_COORDINATES = {'probe': prep.probe_rescale_coordinates, 'apply': prep.apply_rescale_coordinates}
FRONTEND_RESCALE_COORDINATES = {'probe': fitting.probe_rescale_coordinates, 'apply': fitting.apply_rescale_coordinates}


def relerr(a, b):
    return np.linalg.norm(np.asarray(a) - np.asarray(b)) / np.linalg.norm(np.asarray(b))


def F_of(order):
    return tuple(n + 1 for n in order)


def per_mode(kind, value):
    return list(value) if kind == 'probe' else [value]


def dense_sample(kind, T, sample, order):
    """The data of the dense tensor ``T`` at a sample, of the type of z, through the dense functions."""
    if kind == 'entries':
        return bentries.dense_entries(T, sample)
    return {'probe': probing.dense_probe, 'apply': bapply.dense_apply}[kind](T, sample, order)


def random_sample(rng, kind, order, W=(7,), sizes=None):
    """Input jets of the given jet sizes per mode (default: the box ``F``), or an index for the entries kind."""
    if kind == 'entries':
        return np.stack([rng.integers(0, N, size=W) for N in SHAPE])
    sizes = [F_of(order)] * D if sizes is None else sizes
    return [rng.standard_normal(tuple(s) + W + (N,)) for s, N in zip(sizes, SHAPE)]


def random_data(rng, kind, order, W=(7,)):
    if kind == 'probe':
        return [rng.standard_normal(F_of(order) + W + (N,)) for N in SHAPE]
    return rng.standard_normal(F_of(order) + W)


def slot_factor(lengths, k):
    """``length_1**k_1 ... length_m**k_m``, written out."""
    return math.prod(length ** k_j for length, k_j in zip(lengths, k))


class TestEqualizing(unittest.TestCase):

    def test_the_block_norms_have_the_block_shape(self):
        """The block shape ``(d,) + F``, ``F`` or ``()`` (per-block quantities, not weights: the data-metric arc); as
        a batch's block weight they are accepted by its ``check``."""
        rng = np.random.default_rng(0)
        for kind in ('probe', 'apply', 'entries'):
            for order in (JET_SHAPES if kind != 'entries' else ((),)):
                for W in ((7,), (), (2, 3)):
                    y = random_data(rng, kind, order, W)
                    sample = (tuple(rng.integers(0, N, size=W) for N in SHAPE) if kind == 'entries'
                              else [rng.standard_normal(F_of(order) + W + (N,)) for N in SHAPE])
                    norms = prep.entries_data_block_norms(y) if kind == 'entries' else BLOCK_NORMS[kind](order, y)
                    with self.subTest(kind=kind, order=order, W=W):
                        self.assertEqual(norms.shape, ((D,) if kind == 'probe' else ()) + F_of(order))
                        for blocks in (norms, prep.equalizing_weight(norms)):
                            LeastSquaresBatch(kind, order, sample, y, block_weight=blocks).check(SHAPE)

    def test_the_block_norms_are_the_norms_of_the_blocks(self):
        rng = np.random.default_rng(1)
        for kind in ('probe', 'apply', 'entries'):
            for order in (JET_SHAPES if kind != 'entries' else ((),)):
                y = random_data(rng, kind, order, (2, 3))
                norms = prep.entries_data_block_norms(y) if kind == 'entries' else BLOCK_NORMS[kind](order, y)
                rows = [norms[i] for i in range(D)] if kind == 'probe' else [norms]
                with self.subTest(kind=kind, order=order):
                    for norms_F, y_FX in zip(rows, per_mode(kind, y)):
                        for k in np.ndindex(*F_of(order)):                  # with no jets, the one block ()
                            self.assertLessEqual(abs(float(norms_F[k]) - np.linalg.norm(y_FX[k])),
                                                 TOL * np.linalg.norm(y_FX[k]))
        with self.assertRaisesRegex(ValueError, 'unknown sampling kind'):
            prep.data_block_norms('probe_derivatives', (), y)
        with self.assertRaisesRegex(ValueError, 'the entries kind has no jets'):
            prep.data_block_norms('entries', (1,), np.zeros((2, 7)))
        with self.assertRaisesRegex(TypeError, 'order is the jet shape'):
            prep.apply_data_block_norms(1, np.zeros((2, 7)))

    def test_the_equalizing_weight_is_the_filtered_inverse(self):
        rng = np.random.default_rng(2)
        norms = 10.0 ** rng.uniform(-9.0, 2.0, size=(D, 4))                 # blocks over eleven decades
        for floor in (1e-6, 1e-3, 0.5):
            weight = prep.equalizing_weight(norms, floor) if floor != 1e-6 else prep.equalizing_weight(norms)
            cut = floor * norms.max()
            with self.subTest(floor=floor):
                self.assertEqual(weight.shape, norms.shape)
                self.assertTrue((norms < cut).any() and (norms > cut).any())            # both branches are met
                for x, w in zip(norms.ravel(), weight.ravel()):
                    self.assertLessEqual(abs(w - 1.0 / max(x, cut)), TOL / max(x, cut))
                above = norms >= cut
                self.assertLessEqual(np.abs(weight[above] * norms[above] - 1.0).max(), TOL)     # equalized
                self.assertLessEqual(np.abs(weight[~above] * cut - 1.0).max(), TOL)             # the floor weight

    def test_a_zero_block_gets_the_floor_weight(self):
        norms = np.array([[5.0, 0.5, 0.0], [2.0, 0.0, 1e-9]])
        weight = prep.equalizing_weight(norms)
        self.assertTrue(np.isfinite(weight).all())
        self.assertLessEqual(np.abs(weight[norms == 0.0] * (1e-6 * 5.0) - 1.0).max(), TOL)      # 1 / (floor * max)
        self.assertLessEqual(abs(weight[1, 2] * (1e-6 * 5.0) - 1.0), TOL)                       # below the floor too
        self.assertLessEqual(np.abs(weight[norms > 1e-3] * norms[norms > 1e-3] - 1.0).max(), TOL)
        weight = prep.equalizing_weight(norms, floor=0.25)
        self.assertLessEqual(np.abs(weight - 1.0 / np.array([[5.0, 1.25, 1.25], [2.0, 1.25, 1.25]])).max(), TOL)

    def test_the_floor_is_relative_to_the_largest_block(self):
        """Equalizing does not depend on the units of the data: ``weight(c x) = weight(x) / c``."""
        norms = np.array([5.0, 0.5, 0.0, 1e-9])
        for c in (1e-8, 1e8):
            self.assertLessEqual(relerr(prep.equalizing_weight(c * norms), prep.equalizing_weight(norms) / c), TOL)

    def test_all_zero_norms_give_infinity_silently_and_a_number_gives_an_array(self):
        with warnings.catch_warnings():
            warnings.simplefilter('error')                                  # a warning would be an error here
            weight = prep.equalizing_weight(np.zeros((D, 3)))
            single = prep.equalizing_weight(np.zeros(()))
        self.assertEqual(weight.shape, (D, 3))
        self.assertTrue(np.isposinf(weight).all())
        self.assertTrue(type(single) is np.ndarray and single.shape == () and np.isposinf(single))
        # a 0-dimensional input (the apply kind with no jets) gives a 0-dimensional array, not a numpy scalar
        weight = prep.equalizing_weight(prep.apply_data_block_norms((), np.array([3.0, 4.0])))
        self.assertTrue(type(weight) is np.ndarray and weight.shape == ())
        self.assertLessEqual(abs(float(weight) - 0.2), TOL)

    def test_the_weighted_blocks_of_real_data_have_norm_one(self):
        rng = np.random.default_rng(3)
        T = rng.standard_normal(SHAPE)
        ww = [rng.standard_normal((7, N)) for N in SHAPE]
        pp = [1e-2 * rng.standard_normal((7, N)) for N in SHAPE]
        qq = [1e-1 * rng.standard_normal((7, N)) for N in SHAPE]
        for order, sample in (((2,), jets.affine_jet(ww, pp)), ((1, 1), jets.affine_jet(ww, pp, qq))):
            y = probing.dense_probe(T, sample, order)
            weight = prep.equalizing_weight(prep.probe_data_block_norms(order, y))
            weighted = [weight[i].reshape(F_of(order) + (1, 1)) * y[i] for i in range(D)]
            with self.subTest(order=order):
                self.assertLessEqual(np.abs(prep.probe_data_block_norms(order, weighted) - 1.0).max(), TOL)


class TestRescaleDirection(unittest.TestCase):

    def cases(self, rng):
        """(order, input jets, lengths as given, the length per jet variable): a line, a plane and input jets of
        sizes of their own (one length, and one per jet variable)."""
        ww, pp, qq = ([rng.standard_normal((7, N)) for N in SHAPE] for _ in range(3))
        line, plane = jets.affine_jet(ww, pp), jets.affine_jet(ww, pp, qq)
        mixed = random_sample(rng, 'probe', (1, 2), sizes=[(2, 3), (1, 2), (2, 1)])
        return [((1,), line, 100.0, (100.0,)), ((3,), line, 0.3, (0.3,)), ((3,), random_sample(rng, 'apply', (3,)), 2.0, (2.0,)),
                ((1, 2), plane, 10.0, (10.0, 10.0)), ((1, 2), plane, (2.0, 0.1), (2.0, 0.1)),
                ((2, 1), plane, np.array([0.5, 3.0]), (0.5, 3.0)), ((1, 2), mixed, [3.0, 0.5], (3.0, 0.5))]

    def test_the_rescaled_data_are_the_data_of_the_same_tensor(self):
        """The new variables ``s_j = length_j s'_j``: slot ``k`` of each input jet and of the data times
        ``length_1**k_1 ... length_m**k_m``, and the data are those of the same dense tensor at the new input jets."""
        rng = np.random.default_rng(4)
        T = rng.standard_normal(SHAPE)
        for kind in ('probe', 'apply'):
            for order, sample, length, lengths in self.cases(rng):
                y = dense_sample(kind, T, sample, order)
                sample_scaled, y_scaled = RESCALE_DIRECTION[kind](order, sample, y, length)
                with self.subTest(kind=kind, order=order, length=str(length)):
                    self.assertEqual((type(sample_scaled), len(sample_scaled)), (tuple, D))
                    for w_scaled, w in zip(sample_scaled, sample):
                        self.assertEqual(w_scaled.shape, w.shape)
                        for k in np.ndindex(*w.shape[:len(order)]):           # the input jet's own sizes
                            self.assertLessEqual(np.linalg.norm(w_scaled[k] - slot_factor(lengths, k) * w[k]),
                                                 TOL * slot_factor(lengths, k) * np.linalg.norm(w[k]))
                    reference = dense_sample(kind, T, sample_scaled, order)
                    self.assertEqual(type(y_scaled), tuple if kind == 'probe' else np.ndarray)
                    for a_FX, b_FX, y_FX in zip(per_mode(kind, y_scaled), per_mode(kind, reference), per_mode(kind, y)):
                        self.assertLessEqual(relerr(a_FX, b_FX), TOL)
                        self.assertEqual(a_FX.shape, y_FX.shape)
                        for k in np.ndindex(*F_of(order)):    # (a probe's slot of total degree above d - 1 is zero)
                            self.assertLessEqual(np.linalg.norm(a_FX[k] - slot_factor(lengths, k) * y_FX[k]),
                                                 TOL * slot_factor(lengths, k) * np.linalg.norm(y_FX))

    def test_the_block_norms_scale_by_the_length_to_the_multi_index(self):
        rng = np.random.default_rng(5)
        for order, lengths in (((3,), 7.0), ((1, 2), (7.0, 0.5))):
            sample, y = random_sample(rng, 'probe', order), random_data(rng, 'probe', order)
            _, y_scaled = prep.probe_rescale_direction(order, sample, y, lengths)
            before, after = prep.probe_data_block_norms(order, y), prep.probe_data_block_norms(order, y_scaled)
            factor = np.ones(F_of(order))
            for k in np.ndindex(*F_of(order)):
                factor[k] = slot_factor(np.broadcast_to(lengths, (len(order),)), k)
            with self.subTest(order=order):
                self.assertLessEqual(relerr(after, before * factor), TOL)

    def test_the_length_may_be_a_zero_dimensional_array_or_a_sequence(self):
        rng = np.random.default_rng(14)
        sample, y = random_sample(rng, 'apply', (2,)), random_data(rng, 'apply', (2,))
        sample_a, y_a = prep.apply_rescale_direction((2,), sample, y, 3.0)
        for length in (np.asarray(3.0), [3.0], (3.0,), np.array([3.0])):
            sample_b, y_b = prep.apply_rescale_direction((2,), sample, y, length)
            with self.subTest(length=repr(length)):
                self.assertTrue(np.array_equal(y_a, y_b) and all(np.array_equal(a, b) for a, b in zip(sample_a, sample_b)))
        sample_c, y_c = prep.apply_rescale_direction((2,), sample, y.astype(np.float32), np.asarray(3.0))
        self.assertEqual((y_c.dtype, sample_c[0].dtype), (np.float32, np.float64))      # each in its own array's dtype
        for bad in ((2.0, 3.0), np.ones((1, 1)), [[2.0]]):
            with self.subTest(bad=repr(bad)):
                with self.assertRaisesRegex(ValueError, 'length is one number, or one per jet variable'):
                    prep.apply_rescale_direction((2,), sample, y, bad)
        with self.assertRaisesRegex(ValueError, 'length is one number, or one per jet variable'):
            prep.apply_rescale_direction((1, 2), random_sample(rng, 'apply', (1, 2)),
                                         random_data(rng, 'apply', (1, 2)), (2.0, 3.0, 4.0))

    def test_no_jets_entries_an_unknown_kind_and_an_integer_order_raise(self):
        rng = np.random.default_rng(6)
        with self.assertRaisesRegex(ValueError, 'at least one jet variable'):
            prep.apply_rescale_direction((), random_sample(rng, 'apply', ()), np.zeros(7), 2.0)
        with self.assertRaisesRegex(ValueError, 'the entries kind has no jets'):
            prep.rescale_direction('entries', (), random_sample(rng, 'entries', ()), np.zeros(7), 2.0)
        with self.assertRaisesRegex(ValueError, 'unknown sampling kind'):
            prep.rescale_direction('apply_derivatives', (1,), random_sample(rng, 'apply', (1,)), np.zeros((2, 7)), 2.0)
        with self.assertRaisesRegex(TypeError, 'order is the jet shape'):
            prep.apply_rescale_direction(1, random_sample(rng, 'apply', (1,)), np.zeros((2, 7)), 2.0)

    def test_the_dtype_is_kept(self):
        rng = np.random.default_rng(7)
        sample32 = [w.astype(np.float32) for w in random_sample(rng, 'apply', (2,))]
        sample_scaled, y_scaled = prep.apply_rescale_direction((2,), sample32, np.ones((3, 7), dtype=np.float32), 3.0)
        self.assertEqual({w.dtype for w in sample_scaled} | {y_scaled.dtype}, {np.dtype(np.float32)})


class TestRescaleCoordinates(unittest.TestCase):

    def setUp(self):
        np.random.seed(0)
        self.rng = np.random.default_rng(8)
        self.x = t3.TuckerTensorTrain.randn(*STRUCTURE)
        self.scales = [10.0 ** self.rng.uniform(-2.0, 2.0, size=N) for N in SHAPE]      # one scale per coordinate
        # the same tensor seen in the rescaled coordinates: what a fit to the rescaled sample finds
        self.x_rescaled = t3.TuckerTensorTrain(tuple(B / s for B, s in zip(self.x.tucker_cores, self.scales)),
                                               self.x.tt_cores)

    def test_the_rescaled_data_are_the_data_of_the_tensor_in_the_new_coordinates(self):
        rng = self.rng
        dense, dense_rescaled = self.x.to_dense(), self.x_rescaled.to_dense()
        for kind in ('probe', 'apply'):
            for order in ((), (2,), (1, 2)):
                sample = random_sample(rng, kind, order)
                y = dense_sample(kind, dense, sample, order)
                sample_rescaled, y_rescaled = RESCALE_COORDINATES[kind](order, sample, y, self.scales)
                with self.subTest(kind=kind, order=order):
                    self.assertEqual((type(sample_rescaled), len(sample_rescaled)), (tuple, D))
                    for i in range(D):                                          # every slot of every input jet
                        self.assertLessEqual(relerr(sample_rescaled[i], sample[i] * self.scales[i]), TOL)
                    reference = dense_sample(kind, dense_rescaled, sample_rescaled, order)
                    for a_FX, b_FX in zip(per_mode(kind, y_rescaled), per_mode(kind, reference)):
                        self.assertLessEqual(relerr(a_FX, b_FX), 1e-11)
                    if kind == 'apply':
                        self.assertIs(y_rescaled, y)                                    # a number per sample: unchanged
                    else:
                        for i in range(D):
                            self.assertLessEqual(relerr(y_rescaled[i], y[i] / self.scales[i]), TOL)

    def test_rescale_then_unscale_gives_back_the_probe_values_in_the_original_coordinates(self):
        """The round trip of a fit: rescale the sample and the data; the tensor that fits them, unscaled, has the
        original data at the original sample, an input jet included."""
        rng = self.rng
        for order in ((), (2,), (1, 2)):
            sample = random_sample(rng, 'probe', order)
            y = dense_sample('probe', self.x.to_dense(), sample, order)
            sample_rescaled, y_rescaled = prep.probe_rescale_coordinates(order, sample, y, self.scales)
            # x_rescaled fits the rescaled problem exactly (checked through the frontend's own probe with no jets) ...
            if order == ():
                for a, b in zip(self.x_rescaled.probe(list(sample_rescaled)), y_rescaled):
                    self.assertLessEqual(relerr(a, b), 1e-11)
            for a, b in zip(dense_sample('probe', self.x_rescaled.to_dense(), sample_rescaled, order), y_rescaled):
                self.assertLessEqual(relerr(a, b), 1e-11)
            # ... and unscaled it has the original probe values at the original sample
            unscaled = prep.t3_unscale_coordinates(self.x_rescaled.data, self.scales)
            back = dense_sample('probe', t3.TuckerTensorTrain(*unscaled).to_dense(), sample, order)
            with self.subTest(order=order):
                for a_FX, y_FX in zip(back, y):
                    self.assertLessEqual(relerr(a_FX, y_FX), 1e-11)
                self.assertLessEqual(relerr(t3.TuckerTensorTrain(*unscaled).to_dense(), self.x.to_dense()), 1e-11)

    def test_unscale_is_the_dense_tensor_scaled_along_every_mode(self):
        for C in ((), (2,), (2, 3)):
            x = t3.TuckerTensorTrain.randn(*STRUCTURE, stack_shape=C)
            unscaled = prep.t3_unscale_coordinates(x.data, self.scales)
            s0, s1, s2 = self.scales
            reference = x.to_dense() * s0[:, None, None] * s1[None, :, None] * s2[None, None, :]
            with self.subTest(C=C):
                self.assertEqual((type(unscaled[0]), type(unscaled[1])), (tuple, tuple))
                self.assertEqual([B.shape for B in unscaled[0]], [B.shape for B in x.tucker_cores])     # the ranks stay
                self.assertTrue(all(a is b for a, b in zip(unscaled[1], x.tt_cores)))                   # TT cores as given
                self.assertLessEqual(relerr(t3.TuckerTensorTrain(*unscaled).to_dense(), reference), TOL)

    def test_the_method_equals_the_function(self):
        for C in ((), (2,)):
            x = t3.TuckerTensorTrain.randn(*STRUCTURE, stack_shape=C)
            from_method = x.unscale_coordinates(self.scales)
            from_function = prep.t3_unscale_coordinates(x.data, self.scales)
            with self.subTest(C=C):
                self.assertIsInstance(from_method, t3.TuckerTensorTrain)
                self.assertEqual(from_method.structure, x.structure)
                for a, b in zip(from_method.tucker_cores + from_method.tt_cores, from_function[0] + from_function[1]):
                    self.assertTrue(np.array_equal(a, b))

    def wrong_scales(self):
        """(wrong scales, the message's pattern): each wrong form of ``scales`` for the mode sizes ``SHAPE``."""
        s = self.scales
        return (
            (s[:2], 'one array per mode .*got length 2'),                                # a wrong count
            (s + s[:1], 'one array per mode .*got length 4'),
            (np.ones(3), 'one array per mode .*got a ndarray'),                          # one number per mode
            (np.ones((3, 6)), 'one array per mode .*got a ndarray'),                     # packed to (d, N)
            ([s[0], np.ones(1), s[2]], r'scales\[1\] has shape \(1,\); expected \(N_1,\) = \(5,\)'),   # a length of 1
            ([s[0], np.ones(6), s[2]], r'scales\[1\] has shape \(6,\)'),                # a wrong length for the mode
            ([s[0], 2.0, s[2]], r'scales\[1\] has shape \(\)'),                         # a wrong rank: a number
            ([s[0], np.ones((1, 5)), s[2]], r'scales\[1\] has shape \(1, 5\)'),         # a wrong rank: two axes
            ([s[0], [1.0] * 5, s[2]], r'scales\[1\] has a list'),                       # a list in place of an array
        )

    def test_check_coordinate_scales_passes_good_scales_and_raises_on_each_wrong_form(self):
        s = self.scales
        self.assertIsNone(prep.check_coordinate_scales(s, SHAPE))
        self.assertIsNone(prep.check_coordinate_scales(tuple(s), list(SHAPE)))
        self.assertIsNone(prep.check_coordinate_scales([x.astype(np.float32) for x in s], SHAPE))
        self.assertIsNone(prep.check_coordinate_scales([np.ones(2)], (2,)))               # one mode
        for bad, pattern in self.wrong_scales():
            with self.subTest(pattern=pattern):
                with self.assertRaisesRegex(ValueError, pattern):
                    prep.check_coordinate_scales(bad, SHAPE)

    def test_check_coordinate_scales_looks_at_no_value(self):
        """Form only: the backend raises on no numerical condition. A zero, a negative, an infinite and a nan
        scale pass, and do what the docstring says: a zero scale zeroes that coordinate's slice of the tensor."""
        s = [x.copy() for x in self.scales]
        s[0][1], s[1][0], s[2][2], s[2][3] = 0.0, -1.0, np.inf, np.nan
        self.assertIsNone(prep.check_coordinate_scales(s, SHAPE))
        zero_scale = [x.copy() for x in self.scales]
        zero_scale[0][1] = 0.0
        dense = t3.TuckerTensorTrain(*prep.t3_unscale_coordinates(self.x.data, zero_scale)).to_dense()
        self.assertFalse(dense[1].any())
        self.assertTrue(dense[0].any())

    def test_the_backend_functions_do_not_check_scales(self):
        """Checkers, not guarantees. What wrong ``scales`` silently do, as the docstrings say: a short list drops
        a mode, a scale of length 1 is broadcast."""
        rng, s = self.rng, self.scales
        ww = random_sample(rng, 'apply', ())
        short, _ = prep.rescale_coordinates('apply', (), ww, np.zeros(7), s[:2])
        self.assertEqual(len(short), 2)                                             # a mode is gone, no error
        self.assertEqual(len(prep.t3_unscale_coordinates(self.x.data, s[:2])[0]), 2)
        broadcast = [s[0], np.array([3.0]), s[2]]
        with self.assertRaises(ValueError):
            prep.check_coordinate_scales(broadcast, SHAPE)
        scaled, _ = prep.apply_rescale_coordinates((), ww, np.zeros(7), broadcast)
        self.assertLessEqual(relerr(scaled[1], 3.0 * ww[1]), TOL)
        self.assertLessEqual(relerr(prep.t3_unscale_coordinates(self.x.data, broadcast)[0][1],
                                    3.0 * self.x.tucker_cores[1]), TOL)

    def test_the_frontend_rescale_coordinates_checks_the_scales_and_gives_the_backend_s_numbers(self):
        """``fitting.rescale_coordinates`` is the frontend's own function: it raises on each wrong form of
        ``scales`` (a wrong count, a wrong length for a mode, a length of 1, ...), where the backend function drops
        a mode or broadcasts; the check is structural, so it is made in unsafe mode too; on good input it returns
        what the backend function returns."""
        rng = self.rng
        for kind in ('probe', 'apply'):
            for order in ((), (2,), (1, 2)):
                sample, y = random_sample(rng, kind, order), random_data(rng, kind, order)
                with self.subTest(kind=kind, order=order):
                    for bad, pattern in self.wrong_scales():
                        with self.assertRaisesRegex(ValueError, pattern):
                            FRONTEND_RESCALE_COORDINATES[kind](order, sample, y, bad)
                        with safety.unsafe():                                       # structural: both modes
                            with self.assertRaisesRegex(ValueError, pattern):
                                FRONTEND_RESCALE_COORDINATES[kind](order, sample, y, bad)
                    reference = RESCALE_COORDINATES[kind](order, sample, y, self.scales)
                    for mode in ('safe', 'unsafe'):
                        if mode == 'safe':
                            out = FRONTEND_RESCALE_COORDINATES[kind](order, sample, y, self.scales)
                        else:
                            with safety.unsafe():
                                out = FRONTEND_RESCALE_COORDINATES[kind](order, sample, y, tuple(self.scales))
                        flat = lambda value: sum((flat(v) for v in value), []) if isinstance(value, (tuple, list)) else [value]
                        self.assertEqual(len(flat(out)), len(flat(reference)))
                        for a, b in zip(flat(out), flat(reference)):
                            self.assertTrue(np.array_equal(a, b))
                    if kind == 'apply':
                        self.assertIs(out[1], y)
        # the difference: on the backend function a short list and a length-1 scale give no error
        ww = random_sample(rng, 'apply', ())
        s = self.scales
        for bad in (s[:2], [s[0], np.ones(1), s[2]]):
            prep.rescale_coordinates('apply', (), ww, np.zeros(7), bad)
        # the mode sizes are read off the sample: scales right for another tensor are refused
        with self.assertRaisesRegex(ValueError, r'scales\[0\] has shape \(5,\); expected \(N_0,\) = \(4,\)'):
            fitting.apply_rescale_coordinates((), ww, np.zeros(7), [np.ones(5), np.ones(5), np.ones(6)])
        # a kind the backend function refuses: its error, not the checker's
        with self.assertRaisesRegex(ValueError, "is for 'probe' and 'apply'"):
            fitting.rescale_coordinates('entries', (), np.zeros((D, 7), dtype=int), np.zeros(7), s[:2])
        with self.assertRaisesRegex(ValueError, 'unknown sampling kind'):
            fitting.rescale_coordinates('probes', (), ww, np.zeros(7), s)
        # it goes through the backend checker
        with unittest.mock.patch.object(prep, 'check_coordinate_scales', side_effect=ValueError('the checker')):
            with self.assertRaisesRegex(ValueError, 'the checker'):
                fitting.apply_rescale_coordinates((), ww, np.zeros(7), s)

    def test_the_methods_raise_on_scales_of_the_wrong_form(self):
        """Structural, so always an error. The ragged method checks its ragged scales through the backend checker:
        one vector of ``Ni`` scales per mode (O-35). The uniform method takes a ``PackedVectors`` of the tensor's
        mode sizes and ``N``, of shape ``(d, N)``, and refuses anything else in its own words."""
        s = self.scales
        x = self.x
        with self.subTest(layout='TuckerTensorTrain'):
            for bad, pattern in self.wrong_scales():
                with self.assertRaisesRegex(ValueError, pattern):
                    x.unscale_coordinates(bad)
            self.assertIsNotNone(x.unscale_coordinates(tuple(s)))
            with unittest.mock.patch.object(prep, 'check_coordinate_scales', side_effect=ValueError('the checker')):
                with self.assertRaisesRegex(ValueError, 'the checker'):     # the method calls the backend checker
                    x.unscale_coordinates(s)
        ux = ut3.UniformTuckerTensorTrain.from_t3(x)
        who, N = 'UniformTuckerTensorTrain.unscale_coordinates', ux.N
        head = who + ': scales is a PackedVectors, the packed array with the mode sizes it was packed from; got '
        other = [np.ones(n) for n in x.shape[:-1]] + [np.ones(x.shape[-1] - 1)]
        rows = [('U1', TypeError, head + 'a list (ragged); pack it once with PackedVectors.pack(scales, N=%d)' % N,
                 list(s)),
                ('U2', TypeError, head + 'one bare array; wrap a packed array with its mode sizes, '
                 'PackedVectors(array, %s)' % (tuple(x.shape),), ut3.PackedVectors.pack(s).array),
                ('U4', ValueError, '%s: scales has the mode sizes %s, where this tensor has the shape %s; data of '
                 'other widths are not data of this tensor' % (who, tuple(x.shape[:-1]) + (x.shape[-1] - 1,),
                                                               tuple(x.shape)),
                 ut3.PackedVectors.pack(other, N=N)),
                ('U5', ValueError, '%s: scales is packed to N = %d, where this tensor is padded to N = %d; repack it '
                 'with PackedVectors.pack(scales.unpack(), N=%d)' % (who, N + 2, N, N),
                 ut3.PackedVectors.pack(s, N=N + 2)),
                ('U6 (the backend S3)', ValueError, 'ut3_unscale_coordinates: scales has shape %s; one scale per '
                 'coordinate, packed: (d, N) = %s' % ((len(x.shape), 2, N), (len(x.shape), N)),
                 ut3.PackedVectors(np.ones((len(x.shape), 2, N)), tuple(x.shape)))]
        for row, error, words, bad in rows:
            with self.subTest(layout='UniformTuckerTensorTrain', row=row):
                with self.assertRaisesRegex(error, '^' + re.escape(words) + '$'):
                    ux.unscale_coordinates(bad)
        self.assertTrue(np.allclose(ux.unscale_coordinates(ut3.PackedVectors.pack(s, N=N)).to_dense(),
                                    x.unscale_coordinates(s).to_dense()))

    def test_entries_an_unknown_kind_and_an_integer_order_raise(self):
        index = np.zeros((D, 7), dtype=int)
        with self.assertRaisesRegex(ValueError, "is for 'probe' and 'apply'"):
            prep.rescale_coordinates('entries', (), index, np.zeros(7), self.scales)
        with self.assertRaisesRegex(ValueError, 'unknown sampling kind'):
            prep.rescale_coordinates('probes', (), index, np.zeros(7), self.scales)
        with self.assertRaisesRegex(ValueError, 'the entries kind has no jets'):
            prep.rescale_coordinates('entries', (1,), index, np.zeros(7), self.scales)
        with self.assertRaisesRegex(TypeError, 'order is the jet shape'):
            prep.probe_rescale_coordinates(0, random_sample(self.rng, 'probe', ()), np.zeros(7), self.scales)
        with self.assertRaisesRegex(TypeError, 'order is the jet shape'):
            fitting.rescale_coordinates('probe', 0, random_sample(self.rng, 'probe', ()), np.zeros(7), self.scales)

    def test_the_result_has_the_lower_precision_of_the_arrays_that_meet(self):
        ww = [np.ones((7, N), dtype=np.float32) for N in SHAPE]
        y = [np.ones((7, N)) for N in SHAPE]
        ww_rescaled, y_rescaled = prep.probe_rescale_coordinates((), ww, y, self.scales)          # scales: float64
        self.assertEqual({w.dtype for w in ww_rescaled}, {np.dtype(np.float32)})
        self.assertEqual({a.dtype for a in y_rescaled}, {np.dtype(np.float64)})
        scales32 = [s.astype(np.float32) for s in self.scales]
        unscaled = prep.t3_unscale_coordinates(self.x.data, scales32)
        self.assertEqual({B.dtype for B in unscaled[0]}, {np.dtype(np.float32)})


# The `(C, force_pad)` matrix of `docs/contributor/testing_strategy.md`, as in `tests/test_uniform_tucker_tensor_train.py`.
_CONFIGS = [((), False), ((2,), False), ((), True), ((2,), True), ((2, 3), False), ((2, 3), True)]
_PAD = dict(N=9, n=5, r=5)                      # forced-larger padding: every core gets a padded region
_STRUCT_ASYM = ((5, 7, 6), (2, 3, 2), (1, 2, 2, 1))


def _real_indicators(data):
    """1.0 on the real entries of the two supercores and 0.0 on every padded slot: the rank padding (from the
    masks) and the mode padding beyond each ``Ni`` (from ``shape``). Derived here from the masks and the shape."""
    tucker_supercore, tt_supercore, shape, (tucker_edge_mask, tt_edge_mask) = data
    d, N = tucker_supercore.shape[0], tucker_supercore.shape[-1]
    mode_mask = np.arange(N)[None, :] < np.asarray(shape)[:, None]                              # (d, N)
    mode_mask = mode_mask.reshape((d,) + (1,) * (tucker_supercore.ndim - 3) + (1, N))
    tucker_real = tucker_edge_mask[..., :, None] & mode_mask
    tt_real = tt_edge_mask[:-1][..., :, None, None] & tucker_edge_mask[..., None, :, None] & tt_edge_mask[1:][..., None, None, :]
    return tucker_real.astype(float), tt_real.astype(float)


def _corrupt(data, rng, scale=1e3):
    """Garbage in EVERY padded slot of both supercores; the real entries untouched."""
    tucker_real, tt_real = _real_indicators(data)
    tucker_supercore, tt_supercore, shape, masks = data
    return (tucker_supercore + scale * (1.0 - tucker_real) * rng.standard_normal(tucker_supercore.shape),
            tt_supercore + scale * (1.0 - tt_real) * rng.standard_normal(tt_supercore.shape), shape, masks)


class TestUniformUnscaleCoordinates(unittest.TestCase):

    def setUp(self):
        np.random.seed(0)
        self.rng = np.random.default_rng(9)
        self.scales = [10.0 ** self.rng.uniform(-2.0, 2.0, size=N) for N in _STRUCT_ASYM[0]]

    def cases(self):
        """(label, the ragged tensors of the stack as a flat list, the uniform .data)."""
        for C, force_pad in _CONFIGS:
            x = t3.TuckerTensorTrain.randn(*_STRUCT_ASYM, stack_shape=C)
            data = ut3_conversions.t3_to_ut3(x.data, **(_PAD if force_pad else {}))
            yield 'C=%s, force_pad=%s' % (C, force_pad), x, data
        # a stack whose elements have different ranks (the determinantal variety)
        xa = t3.TuckerTensorTrain.randn((5, 7, 6), (2, 3, 2), (1, 2, 2, 1))
        xb = t3.TuckerTensorTrain.randn((5, 7, 6), (4, 2, 3), (1, 3, 2, 1))
        stacked = ut3.UniformTuckerTensorTrain.stack([ut3.UniformTuckerTensorTrain.from_t3(x, N=8, n=4, r=3)
                                                      for x in (xa, xb)])
        yield 'varying ranks', [xa, xb], stacked.data

    def ragged_dense(self, x):
        """The dense tensor of the ragged twin: ``t3_unscale_coordinates`` on the ragged cores."""
        if isinstance(x, list):
            return np.stack([t3.TuckerTensorTrain(*prep.t3_unscale_coordinates(xi.data, self.scales)).to_dense() for xi in x])
        return t3.TuckerTensorTrain(*prep.t3_unscale_coordinates(x.data, self.scales)).to_dense()

    def test_the_corruption_helper_reaches_only_the_padding(self):
        """The garbage must not touch a real entry (else the garbage test below proves nothing), and must change
        what an UNMASKED read of the supercores sees."""
        for label, x, data in self.cases():
            corrupted = _corrupt(data, self.rng)
            with self.subTest(case=label):
                self.assertLessEqual(relerr(ut3_conversions.ut3_to_dense(corrupted), ut3_conversions.ut3_to_dense(data)), TOL)
                tucker_real, tt_real = _real_indicators(data)
                self.assertTrue(np.array_equal(corrupted[0] * tucker_real, data[0] * tucker_real))
                if (tucker_real == 0.0).any():
                    self.assertFalse(np.array_equal(corrupted[0], data[0]))

    def test_equal_to_ragged_on_real_parts_with_exact_masks_and_garbage_in_the_padding(self):
        for label, x, data in self.cases():
            reference = self.ragged_dense(x)
            for garbage in (False, True):
                given = _corrupt(data, self.rng) if garbage else data
                out = prep.ut3_unscale_coordinates(given, packing.pack_vectors(self.scales, N=data[0].shape[-1]))
                with self.subTest(case=label, garbage=garbage):
                    # prong 1: the represented tensor is the ragged one
                    self.assertLessEqual(relerr(ut3_conversions.ut3_to_dense(out), reference), TOL)
                    # ... and so are the real entries of the Tucker supercore, entry by entry
                    tucker_real, _ = _real_indicators(data)
                    d, N = data[0].shape[0], data[0].shape[-1]
                    packed = np.zeros((d, N))
                    for i, s in enumerate(self.scales):
                        packed[i, :len(s)] = s
                    wanted = given[0] * packed.reshape((d,) + (1,) * (data[0].ndim - 2) + (N,))
                    self.assertLessEqual(relerr(out[0] * tucker_real, wanted * tucker_real), TOL)
                    # prong 2: exact output structure. The ranks do not change, so the masks and the shape are
                    # the input's, and the masks are host numpy bool arrays
                    self.assertEqual(out[2], data[2])
                    for mask_out, mask_in in zip(out[3], data[3]):
                        self.assertTrue(type(mask_out) is np.ndarray and mask_out.dtype == bool)
                        self.assertTrue(np.array_equal(mask_out, mask_in))
                    self.assertEqual((out[0].shape, out[1].shape), (data[0].shape, data[1].shape))
                    _, tt_real = _real_indicators(data)                                 # the TT supercore: its
                    real = tt_real == 1.0                                               #   real slots as given,
                    self.assertTrue(np.array_equal(out[1][real], given[1][real]))       #   its padding zero
                    self.assertFalse(out[1][~real].any())
                    # the mode padding beyond each Ni comes out zero, whatever it held
                    for i, Ni in enumerate(data[2]):
                        self.assertFalse(out[0][i, ..., Ni:].any())

    def test_packed_scales_are_the_ragged_ones(self):
        """``scales`` packed to ``(d, N)`` gives the result of the ragged sequence on the real parts, also with
        garbage beyond each ``Ni`` in the packed scales."""
        for label, x, data in self.cases():
            d, N = data[0].shape[0], data[0].shape[-1]
            packed = self.rng.standard_normal((d, N)) * 1e3                             # garbage everywhere ...
            for i, s in enumerate(self.scales):
                packed[i, :len(s)] = s                                                  # ... but on the real coordinates
            for garbage in (False, True):
                given = _corrupt(data, self.rng) if garbage else data
                out = prep.ut3_unscale_coordinates(given, packed)
                with self.subTest(case=label, garbage=garbage):
                    self.assertLessEqual(relerr(ut3_conversions.ut3_to_dense(out), self.ragged_dense(x)), TOL)
                    # the docstring's statement: the mode padding comes out zero for packed scales too, whatever
                    # the supercore and the packed scales held there; within each Ni the real block (by the down
                    # mask) is the input's times the scale of its coordinate, and the rank padding is zero
                    down = np.asarray(data[3][0], dtype=bool)
                    for i, Ni in enumerate(data[2]):
                        self.assertFalse(out[0][i, ..., Ni:].any())
                        real = down[i][..., None]
                        expected = np.where(real, given[0][i, ..., :Ni] * packed[i, :Ni], 0.0)
                        self.assertLessEqual(relerr(out[0][i, ..., :Ni], expected), TOL)
                        self.assertFalse(np.where(real, 0.0, out[0][i, ..., :Ni]).any())

    def test_junk_in_every_padding_reaches_nothing(self):
        """``+inf``, ``-inf`` and ``nan`` in the padding of the packed scales, of the Tucker supercore (its rank and its
        mode padding) and of the TT supercore, each alone and all at once: the output is finite and represents the
        ragged tensor, the TT supercore's real slots are bitwise the input's, and every padded slot of both supercores
        is exactly zero (the real slots from the masks and the shape it holds, ``_real_indicators``)."""
        def hostile(shape):
            z = self.rng.standard_normal(shape)
            return np.where(z > 0.5, np.inf, np.where(z < -0.5, -np.inf, np.nan))
        for label, x, data in self.cases():
            reference = self.ragged_dense(x)
            tucker_real, tt_real = (real == 1.0 for real in _real_indicators(data))
            d, N = data[0].shape[0], data[0].shape[-1]
            scales_real = np.arange(N)[None, :] < np.asarray(data[2])[:, None]
            packed = np.zeros((d, N))
            for i, s in enumerate(self.scales):
                packed[i, :len(s)] = s
            for where in ('scales', 'tucker', 'tt', 'all'):
                B = np.where(tucker_real, data[0], hostile(data[0].shape)) if where in ('tucker', 'all') else data[0]
                G = np.where(tt_real, data[1], hostile(data[1].shape)) if where in ('tt', 'all') else data[1]
                scales = np.where(scales_real, packed, hostile((d, N))) if where in ('scales', 'all') else packed
                out = prep.ut3_unscale_coordinates((B, G, data[2], data[3]), scales)
                with self.subTest(case=label, junk=where):
                    self.assertTrue(np.isfinite(out[0]).all() and np.isfinite(out[1]).all())
                    self.assertLessEqual(relerr(ut3_conversions.ut3_to_dense(out), reference), TOL)
                    self.assertTrue(np.array_equal(out[1][tt_real], data[1][tt_real]))
                    self.assertFalse(out[0][~tucker_real].any())
                    self.assertFalse(out[1][~tt_real].any())

    def test_the_method_equals_the_function_and_the_ragged_method(self):
        for C, force_pad in _CONFIGS:
            x = t3.TuckerTensorTrain.randn(*_STRUCT_ASYM, stack_shape=C)
            ux = ut3.UniformTuckerTensorTrain.from_t3(x, **(_PAD if force_pad else {}))
            from_method = ux.unscale_coordinates(ut3.PackedVectors.pack(self.scales, N=ux.N))
            from_function = prep.ut3_unscale_coordinates(ux.data, packing.pack_vectors(self.scales, N=ux.N))
            with self.subTest(C=C, force_pad=force_pad):
                self.assertIsInstance(from_method, ut3.UniformTuckerTensorTrain)
                self.assertTrue(np.array_equal(from_method.tucker_supercore, from_function[0]))
                self.assertTrue(np.array_equal(from_method.tt_supercore, from_function[1]))
                self.assertEqual(from_method.shape, ux.shape)
                for a, b in zip(from_method.masks.data, ux.masks.data):
                    self.assertTrue(np.array_equal(a, b))
                self.assertLessEqual(relerr(from_method.to_dense(), x.unscale_coordinates(self.scales).to_dense()), TOL)


def same_values(a, b):
    """The same container shape and, leaf by leaf, equal arrays (a fix's result against the call it names)."""
    if isinstance(a, (tuple, list)) or isinstance(b, (tuple, list)):
        return (isinstance(a, (tuple, list)) and isinstance(b, (tuple, list)) and len(a) == len(b)
                and all(same_values(u, v) for u, v in zip(a, b)))
    return np.array_equal(np.asarray(a), np.asarray(b))


NORMS = {'probe': lambda order, y: prep.probe_data_block_norms(order, y),
         'apply': lambda order, y: prep.apply_data_block_norms(order, y),
         'entries': lambda order, y: prep.entries_data_block_norms(y)}
DIRECTION = {'probe': prep.probe_rescale_direction, 'apply': prep.apply_rescale_direction}
COORDINATES = {'probe': prep.probe_rescale_coordinates, 'apply': prep.apply_rescale_coordinates}
FRONTEND_COORDINATES = {'probe': fitting.probe_rescale_coordinates, 'apply': fitting.apply_rescale_coordinates}


class TestTheKindFirstFunctions(unittest.TestCase):
    """The seven kind-first functions of the module and the frontend's two, against oracles of their own: the block
    norms against ``numpy.linalg.norm`` block by block; the rescaled data against the dense functions (the data of the
    same tensor at the rescaled sample; of the tensor in the new coordinates); the round trip with
    ``t3_unscale_coordinates``; the dtype rules and the forms of the length. The frontend's two on good input give the
    backend's arrays exactly, and refuse wrong scales in safe and unsafe mode."""

    def test_the_block_norms_are_the_norms_of_the_blocks_in_the_block_shape(self):
        """``(d,) + F`` for probe (a tuple or a list), ``F`` for apply, ``()`` for entries: each entry the root of the
        sum of squares of its block, over every axis after the jet axes; as a batch's block weight, its ``check``
        accepts the norms and the equalizing weight."""
        rng = np.random.default_rng(31)
        for kind in ('probe', 'apply', 'entries'):
            for order in (JET_SHAPES if kind != 'entries' else ((),)):
                for W in ((7,), (), (2, 3)):
                    y = random_data(rng, kind, order, W)
                    for container in ((list, tuple) if kind == 'probe' else (None,)):
                        norms = NORMS[kind](order, y if container is None else container(y))
                        rows = [norms[i] for i in range(D)] if kind == 'probe' else [norms]
                        with self.subTest(kind=kind, order=order, W=W,
                                          container=None if container is None else container.__name__):
                            self.assertIsInstance(norms, np.ndarray)
                            self.assertEqual(norms.shape, ((D,) if kind == 'probe' else ()) + F_of(order))
                            for norms_F, y_FX in zip(rows, per_mode(kind, y)):
                                for k in np.ndindex(*F_of(order)):              # with no jets, the one block ()
                                    self.assertLessEqual(abs(float(norms_F[k]) - np.linalg.norm(y_FX[k])),
                                                         TOL * np.linalg.norm(y_FX[k]))
                            sample = (tuple(rng.integers(0, N, size=W) for N in SHAPE) if kind == 'entries'
                                      else [rng.standard_normal(F_of(order) + W + (N,)) for N in SHAPE])
                            for blocks in (norms, prep.equalizing_weight(norms)):
                                LeastSquaresBatch(kind, order, sample, y, block_weight=blocks).check(SHAPE)

    def test_the_weighted_blocks_of_real_data_have_norm_one(self):
        rng = np.random.default_rng(32)
        T = rng.standard_normal(SHAPE)
        ww = [rng.standard_normal((7, N)) for N in SHAPE]
        pp = [1e-2 * rng.standard_normal((7, N)) for N in SHAPE]
        qq = [1e-1 * rng.standard_normal((7, N)) for N in SHAPE]
        for order, sample in (((2,), jets.affine_jet(ww, pp)), ((1, 1), jets.affine_jet(ww, pp, qq))):
            for kind in ('probe', 'apply'):
                y = dense_sample(kind, T, sample, order)
                weight = prep.equalizing_weight(NORMS[kind](order, y))
                if kind == 'probe':
                    weighted = [weight[i].reshape(F_of(order) + (1, 1)) * y[i] for i in range(D)]
                else:
                    weighted = weight.reshape(F_of(order) + (1,)) * y
                with self.subTest(kind=kind, order=order):
                    self.assertLessEqual(np.abs(NORMS[kind](order, weighted) - 1.0).max(), TOL)

    def direction_cases(self, rng):
        """(order, input jets, the length as given, the length per jet variable): a line, a plane with one length and
        with two different ones (in both orders of the variables), and input jets of sizes of their own."""
        ww, pp, qq = ([rng.standard_normal((7, N)) for N in SHAPE] for _ in range(3))
        line, plane = jets.affine_jet(ww, pp), jets.affine_jet(ww, pp, qq)
        mixed = random_sample(rng, 'probe', (1, 2), sizes=[(2, 3), (1, 2), (2, 1)])
        return [((1,), line, 100.0, (100.0,)), ((3,), line, 0.3, (0.3,)),
                ((3,), random_sample(rng, 'apply', (3,)), 2.0, (2.0,)),
                ((1, 2), plane, 10.0, (10.0, 10.0)), ((1, 2), plane, (2.0, 0.1), (2.0, 0.1)),
                ((2, 1), plane, np.array([0.5, 3.0]), (0.5, 3.0)), ((1, 2), mixed, [3.0, 0.5], (3.0, 0.5))]

    def test_the_rescaled_direction_gives_the_data_of_the_same_tensor(self):
        """``s_j = length_j s'_j``: slot ``k`` of each input jet and of the data times
        ``length_1**k_1 ... length_m**k_m`` (written out), and the data returned are those of the same dense tensor at
        the input jets returned."""
        rng = np.random.default_rng(33)
        T = rng.standard_normal(SHAPE)
        for kind in ('probe', 'apply'):
            for order, sample, length, lengths in self.direction_cases(rng):
                y = dense_sample(kind, T, sample, order)
                sample_scaled, y_scaled = DIRECTION[kind](order, sample, y, length)
                with self.subTest(kind=kind, order=order, length=str(length)):
                    self.assertEqual((type(sample_scaled), len(sample_scaled)), (tuple, D))
                    for w_scaled, w in zip(sample_scaled, sample):
                        self.assertEqual(w_scaled.shape, w.shape)
                        for k in np.ndindex(*w.shape[:len(order)]):           # the input jet's own sizes
                            self.assertLessEqual(np.linalg.norm(w_scaled[k] - slot_factor(lengths, k) * w[k]),
                                                 TOL * slot_factor(lengths, k) * np.linalg.norm(w[k]))
                    reference = dense_sample(kind, T, sample_scaled, order)
                    self.assertEqual(type(y_scaled), tuple if kind == 'probe' else np.ndarray)
                    for a_FX, b_FX, y_FX in zip(per_mode(kind, y_scaled), per_mode(kind, reference), per_mode(kind, y)):
                        self.assertLessEqual(relerr(a_FX, b_FX), TOL)
                        self.assertEqual(a_FX.shape, y_FX.shape)
                        for k in np.ndindex(*F_of(order)):
                            self.assertLessEqual(np.linalg.norm(a_FX[k] - slot_factor(lengths, k) * y_FX[k]),
                                                 TOL * slot_factor(lengths, k) * np.linalg.norm(y_FX))

    def test_the_length_s_forms_and_the_dtype_of_the_rescaled_direction(self):
        """One number, a 0-d array, a list, a tuple or a 1-d array of ``m`` lengths: the same arrays. Each array in its
        own floating precision."""
        rng = np.random.default_rng(34)
        for kind in ('probe', 'apply'):
            sample, y = random_sample(rng, kind, (2,)), random_data(rng, kind, (2,))
            sample_a, y_a = DIRECTION[kind]((2,), sample, y, 3.0)
            for length in (np.asarray(3.0), [3.0], (3.0,), np.array([3.0])):
                sample_b, y_b = DIRECTION[kind]((2,), sample, y, length)
                with self.subTest(kind=kind, length=repr(length)):
                    self.assertTrue(same_values(sample_a, sample_b) and same_values(y_a, y_b))
            y32 = [a.astype(np.float32) for a in y] if kind == 'probe' else y.astype(np.float32)
            sample_c, y_c = DIRECTION[kind]((2,), sample, y32, np.asarray(3.0))
            with self.subTest(kind=kind, dtype='float32 data'):
                self.assertEqual({a.dtype for a in per_mode(kind, y_c)}, {np.dtype(np.float32)})
                self.assertEqual({w.dtype for w in sample_c}, {np.dtype(np.float64)})

    def test_the_rescaled_coordinates_give_the_data_of_the_tensor_in_the_new_coordinates(self):
        """Coordinate ``j`` of mode ``i`` of every input jet times ``scales[i][j]``; the probe data of mode ``i``
        divided by ``scales[i]``, the apply data returned as given (the same object); and the data returned are those
        of the tensor in the new coordinates (its Tucker cores divided by the scales) at the sample returned."""
        np.random.seed(0)
        rng = np.random.default_rng(35)
        x = t3.TuckerTensorTrain.randn(*STRUCTURE)
        scales = [10.0 ** rng.uniform(-2.0, 2.0, size=N) for N in SHAPE]
        x_new = t3.TuckerTensorTrain(tuple(B / s for B, s in zip(x.tucker_cores, scales)), x.tt_cores)
        for kind in ('probe', 'apply'):
            for order in ((), (2,), (1, 2)):
                sample = random_sample(rng, kind, order)
                y = dense_sample(kind, x.to_dense(), sample, order)
                for given_scales in (scales, tuple(scales)):
                    sample_new, y_new = COORDINATES[kind](order, sample, y, given_scales)
                    with self.subTest(kind=kind, order=order, scales=type(given_scales).__name__):
                        self.assertEqual((type(sample_new), len(sample_new)), (tuple, D))
                        for i in range(D):
                            self.assertLessEqual(relerr(sample_new[i], sample[i] * scales[i]), TOL)
                        reference = dense_sample(kind, x_new.to_dense(), sample_new, order)
                        for a_FX, b_FX in zip(per_mode(kind, y_new), per_mode(kind, reference)):
                            self.assertLessEqual(relerr(a_FX, b_FX), 1e-11)
                        if kind == 'apply':
                            self.assertIs(y_new, y)
                        else:
                            self.assertEqual((type(y_new), len(y_new)), (tuple, D))
                            for i in range(D):
                                self.assertLessEqual(relerr(y_new[i], y[i] / scales[i]), TOL)

    def test_rescale_then_unscale_gives_back_the_data_in_the_original_coordinates(self):
        """The round trip of a fit: the tensor that fits the rescaled data, unscaled by ``t3_unscale_coordinates``, has
        the original data at the original sample, an input jet included, for both kinds."""
        np.random.seed(1)
        rng = np.random.default_rng(36)
        x = t3.TuckerTensorTrain.randn(*STRUCTURE)
        scales = [10.0 ** rng.uniform(-2.0, 2.0, size=N) for N in SHAPE]
        x_new = t3.TuckerTensorTrain(tuple(B / s for B, s in zip(x.tucker_cores, scales)), x.tt_cores)
        for kind in ('probe', 'apply'):
            for order in ((), (2,), (1, 2)):
                sample = random_sample(rng, kind, order)
                y = dense_sample(kind, x.to_dense(), sample, order)
                sample_new, y_new = COORDINATES[kind](order, sample, y, scales)
                fitted = dense_sample(kind, x_new.to_dense(), sample_new, order)
                back = dense_sample(kind, t3.TuckerTensorTrain(*prep.t3_unscale_coordinates(x_new.data, scales))
                                    .to_dense(), sample, order)
                with self.subTest(kind=kind, order=order):
                    for a, b in zip(per_mode(kind, fitted), per_mode(kind, y_new)):      # x_new fits the new problem
                        self.assertLessEqual(relerr(a, b), 1e-11)
                    for a, b in zip(per_mode(kind, back), per_mode(kind, y)):            # unscaled: the original data
                        self.assertLessEqual(relerr(a, b), 1e-11)

    def test_the_rescaled_coordinates_have_the_lower_precision_of_the_arrays_that_meet(self):
        scales = [np.full(N, 2.0) for N in SHAPE]                                   # float64
        ww32 = [np.ones((7, N), dtype=np.float32) for N in SHAPE]
        ww_new, y_new = prep.probe_rescale_coordinates((), ww32, [np.ones((7, N)) for N in SHAPE], scales)
        self.assertEqual({w.dtype for w in ww_new}, {np.dtype(np.float32)})
        self.assertEqual({a.dtype for a in y_new}, {np.dtype(np.float64)})
        _, y_new = prep.probe_rescale_coordinates((), ww32, [np.ones((7, N)) for N in SHAPE],
                                                  [s.astype(np.float32) for s in scales])
        self.assertEqual({a.dtype for a in y_new}, {np.dtype(np.float32)})
        ww_new, y_new = prep.apply_rescale_coordinates((), ww32, np.ones(7), scales)
        self.assertEqual(({w.dtype for w in ww_new}, y_new.dtype), ({np.dtype(np.float32)}, np.dtype(np.float64)))

    def wrong_scales(self, s):
        """(label, wrong scales, the message's pattern) for the mode sizes ``SHAPE``: the rows whose exception and words
        are ``check_coordinate_scales``' own (a wrong count or shape, a ``ValueError``)."""
        return (
            ('a wrong count', s[:2], 'one array per mode .*got length 2'),
            ('one too many', s + s[:1], 'one array per mode .*got length 4'),
            ('a length of 1', [s[0], np.ones(1), s[2]], r'scales\[1\] has shape \(1,\); expected \(N_1,\) = \(5,\)'),
            ('a wrong length', [s[0], np.ones(6), s[2]], r'scales\[1\] has shape \(6,\)'),
            ('a number', [s[0], 2.0, s[2]], r'scales\[1\] has shape \(\)'),
            ('two axes', [s[0], np.ones((1, 5)), s[2]], r'scales\[1\] has shape \(1, 5\)'),
        )

    def test_the_frontend_functions_check_the_scales_and_give_the_backend_s_arrays(self):
        """``fitting.probe_rescale_coordinates`` and ``fitting.apply_rescale_coordinates`` are the frontend's own: the
        backend's parameters; each wrong form of the scales raises, in safe and in unsafe mode (structural), through
        ``check_coordinate_scales``; on good input, the backend function's arrays exactly (the probe face's of the
        probe face, the apply face's of the apply face: the same object ``y`` for apply)."""
        rng = np.random.default_rng(37)
        scales = [10.0 ** rng.uniform(-2.0, 2.0, size=N) for N in SHAPE]
        for kind in ('probe', 'apply'):
            front, back = FRONTEND_COORDINATES[kind], COORDINATES[kind]
            with self.subTest(kind=kind, check='parameters'):
                self.assertIsNot(front, back)
                self.assertEqual(front.__module__, 't3toolbox.fitting')
                self.assertEqual(list(inspect.signature(front).parameters), list(inspect.signature(back).parameters))
            for order in ((), (2,), (1, 2)):
                sample, y = random_sample(rng, kind, order), random_data(rng, kind, order)
                reference = back(order, sample, y, scales)
                for mode in ('safe', 'unsafe'):
                    with self.subTest(kind=kind, order=order, mode=mode):
                        if mode == 'safe':
                            out = front(order, sample, y, scales)
                        else:
                            with safety.unsafe():
                                out = front(order, sample, y, tuple(scales))
                        self.assertTrue(same_values(out, reference))
                        self.assertEqual(type(out[1]), type(reference[1]))
                        if kind == 'apply':
                            self.assertIs(out[1], y)
                        for label, bad, pattern in self.wrong_scales(scales):
                            with self.subTest(kind=kind, order=order, mode=mode, wrong=label):
                                with self.assertRaisesRegex(ValueError, pattern):
                                    if mode == 'safe':
                                        front(order, sample, y, bad)
                                    else:
                                        with safety.unsafe():
                                            front(order, sample, y, bad)
            ww = random_sample(rng, kind, ())
            with self.subTest(kind=kind, check='the widths are read off the sample'):
                with self.assertRaisesRegex(ValueError, r'scales\[0\] has shape \(5,\); expected \(N_0,\) = \(4,\)'):
                    front((), ww, random_data(rng, kind, ()), [np.ones(5), np.ones(5), np.ones(6)])
            with self.subTest(kind=kind, check='through the backend checker'):
                with unittest.mock.patch.object(prep, 'check_coordinate_scales', side_effect=ValueError('the checker')):
                    with self.assertRaisesRegex(ValueError, 'the checker'):
                        front((), ww, random_data(rng, kind, ()), scales)

    def test_the_counts_of_the_per_mode_arguments_paired_by_index(self):
        """A cubic tensor, where every mode has the same size: a ``y`` missing a mode would be paired with the wrong
        scales, silently (a coincidence of sizes). Every function that pairs per-mode sequences by index refuses
        another count, naming the two that disagree; the frontend's probe face also reads ``y``'s widths against the
        sample's (on a tensor whose modes differ)."""
        rng = np.random.default_rng(38)
        cube = (5, 5, 5)
        order = (1,)
        sample = [rng.standard_normal((2, 7, N)) for N in cube]
        y = [rng.standard_normal((2, 7, N)) for N in cube]
        ya = rng.standard_normal((2, 7))
        scales = [0.5 + rng.random(N) for N in cube]
        paired = 'they are paired mode by mode'
        rows = [
            ('probe y one mode short', lambda: prep.probe_rescale_coordinates(order, sample, y[1:], scales),
             'probe_rescale_coordinates: y has 2 arrays (modes) but sample has 3; ' + paired),
            ('probe the sample one mode short', lambda: prep.probe_rescale_coordinates(order, sample[:2], y, scales),
             'probe_rescale_coordinates: y has 3 arrays (modes) but sample has 2; ' + paired),
            ('probe scales one mode short', lambda: prep.probe_rescale_coordinates(order, sample, y, scales[:2]),
             'probe_rescale_coordinates: scales has 2 arrays (modes) but sample has 3; ' + paired),
            ('apply scales one mode short', lambda: prep.apply_rescale_coordinates(order, sample, ya, scales[:2]),
             'apply_rescale_coordinates: scales has 2 arrays (modes) but sample has 3; ' + paired),
            ('frontend probe y one mode short', lambda: fitting.probe_rescale_coordinates(order, sample, y[1:], scales),
             'probe_rescale_coordinates: y has 2 arrays (modes) but sample has 3; ' + paired),
        ]
        for label, call, words in rows:
            with self.subTest(row=label):
                with self.assertRaisesRegex(ValueError, '^' + re.escape(words) + '$'):
                    call()
        sample = [rng.standard_normal((2, 7, N)) for N in SHAPE]
        y = [rng.standard_normal((2, 7, N)) for N in SHAPE]
        scales = [0.5 + rng.random(N) for N in SHAPE]
        with self.assertRaisesRegex(ValueError, '^' + re.escape(
                'probe_rescale_coordinates: y (mode 0) has shape (2, 7, 5), whose last axis is not the mode size of '
                'the sample there, N_0 = 4') + '$'):
            fitting.probe_rescale_coordinates(order, sample, [y[1], y[0], y[2]], scales)
        self.assertTrue(same_values(fitting.probe_rescale_coordinates(order, sample, y, scales),      # in their order
                                    prep.probe_rescale_coordinates(order, sample, y, scales)))


class TestTheRaggedOnlyHelpers(unittest.TestCase):
    """The refusals of the kind-first functions of this module and of the frontend's two (``k6/prose_edits.md`` §0, rows
    J1 to J5, J7 to J10, the counts of S2, F1's sample rows and F2): the exception type and the whole message, and each
    named fix run to its end against the ragged call it names (equal values). A packed array with ``nan`` and ``inf``
    in its padding is refused, and the fix, ``unpack_vectors``, gives the clean call's values."""

    def rows(self):
        rng = np.random.default_rng(39)
        order, F = (2,), (3,)
        y = [rng.standard_normal(F + (7, N)) for N in SHAPE]                       # probe data, F + W + (Ni,)
        ya = rng.standard_normal(F + (7,))                                          # apply data, F + W
        ye = rng.standard_normal((7,))                                              # entries data, W
        ww = [rng.standard_normal((2, 7, N)) for N in SHAPE]                        # input jets, F_in = (2,)
        scales = [10.0 ** rng.uniform(-1, 1, size=N) for N in SHAPE]
        packed_y, pv_y = packing.pack_vectors(y), ut3.PackedVectors.pack(y)
        packed_ww, pv_ww = packing.pack_vectors(ww, len_P=1), ut3.PackedVectors.pack(ww, order=(1,))
        packed_s, pv_s = packing.pack_vectors(scales), ut3.PackedVectors.pack(scales)
        hostile = packed_y.copy()
        for i, N in enumerate(SHAPE):
            hostile[i, ..., N:] = np.where(np.arange(hostile.shape[-1] - N) % 2, np.nan, np.inf)
        unpack = '; for one packed array use packing.unpack_vectors(packed, mode_sizes); got '
        pv_unpack = '; got a PackedVectors (its .unpack() is the ragged form)'
        rows = []                                   # (label, call, exception, words, the fix, the call it names)
        # J1 to J3: the probe data of the probe faces (backend and frontend)
        probe_data = [('probe_data_block_norms', lambda v: prep.probe_data_block_norms(order, v)),
                      ('probe_rescale_direction', lambda v: prep.probe_rescale_direction(order, ww, v, 2.0)),
                      ('probe_rescale_coordinates', lambda v: prep.probe_rescale_coordinates(order, ww, v, scales)),
                      ('fitting.probe_rescale_coordinates',
                       lambda v: fitting.probe_rescale_coordinates(order, ww, v, scales))]
        for name, f in probe_data:
            short = name.split('.')[-1]
            head = '%s: y is a tuple or a list of d arrays, one per mode' % short
            rows += [
                ('J1 %s one packed array' % name, lambda f=f: f(packed_y), TypeError,
                 head + unpack + 'one array (packed)',
                 lambda f=f: f(packing.unpack_vectors(packed_y, SHAPE)), lambda f=f: f(y)),
                ('J1 %s nan and inf in the padding' % name, lambda f=f: f(hostile), TypeError,
                 head + unpack + 'one array (packed)',
                 lambda f=f: f(packing.unpack_vectors(hostile, SHAPE)), lambda f=f: f(y)),
                ('J1 %s a PackedVectors' % name, lambda f=f: f(pv_y), TypeError, head + pv_unpack,
                 lambda f=f: f(pv_y.unpack()), lambda f=f: f(y)),
                ('J1 %s a dict' % name, lambda f=f: f(dict(enumerate(y))), TypeError, head + unpack + 'a dict',
                 None, None),
                ('J2 %s no mode' % name, lambda f=f: f([]), ValueError, '%s: y has no mode (an empty list)' % short,
                 None, None),
                ('J3 %s a size-1 jet axis' % name, lambda f=f: f([y[0], y[1][:1], y[2]]), ValueError,
                 '%s: y (mode 1) has shape (1, 7, 5); it leads with the jet axes F = (3,) exactly, then has a mode '
                 'edge' % short, None, None),
            ]
        # J4, J5: the apply and entries faces given probe data, or data at another jet shape
        apply_data = [('apply_data_block_norms', 'apply', lambda v: prep.apply_data_block_norms(order, v),
                       lambda v: prep.probe_data_block_norms(order, v), y),
                      ('apply_rescale_direction', 'apply', lambda v: prep.apply_rescale_direction(order, ww, v, 2.0),
                       lambda v: prep.probe_rescale_direction(order, ww, v, 2.0), y),
                      ('apply_rescale_coordinates', 'apply',
                       lambda v: prep.apply_rescale_coordinates(order, ww, v, scales),
                       lambda v: prep.probe_rescale_coordinates(order, ww, v, scales), y),
                      ('entries_data_block_norms', 'entries', lambda v: prep.entries_data_block_norms(v),
                       lambda v: prep.probe_data_block_norms((), [a[0] for a in v]), y)]
        for name, kind, f, twin_of, probe in apply_data:
            twin = name.replace(kind, 'probe', 1)
            for label, value, given in (('a list (probe data)', probe, 'list'), ('a tuple', tuple(probe), 'tuple'),
                                        ('a PackedVectors', pv_y, 'PackedVectors')):
                pv = given == 'PackedVectors'
                rows.append(('J4 %s %s' % (name, label), lambda f=f, v=value: f(v), TypeError,
                             '%s: y of the %s kind is one array, never a tuple or a list; got a %s (for probe data, '
                             'one array per mode, call %s%s)'
                             % (name, kind, given, twin, ' on its .unpack()' if pv else ''),
                             lambda t=twin_of, v=value, pv=pv: t(v.unpack() if pv else v), lambda t=twin_of: t(y)))
            if kind == 'apply':
                rows.append(('J5 %s a size-1 jet axis' % name, lambda f=f: f(ya[:1]), ValueError,
                             '%s: y has shape (1, 7); it leads with the jet axes F = (3,) exactly' % name, None, None))
        # J7: the jet shape
        for name, f in (('probe_data_block_norms', lambda o: prep.probe_data_block_norms(o, y)),
                        ('apply_data_block_norms', lambda o: prep.apply_data_block_norms(o, ya)),
                        ('probe_rescale_direction', lambda o: prep.probe_rescale_direction(o, ww, y, 2.0)),
                        ('apply_rescale_direction', lambda o: prep.apply_rescale_direction(o, ww, ya, 2.0)),
                        ('probe_rescale_coordinates', lambda o: prep.probe_rescale_coordinates(o, ww, y, scales)),
                        ('apply_rescale_coordinates', lambda o: prep.apply_rescale_coordinates(o, ww, ya, scales))):
            rows.append(('J7 %s an integer order' % name, lambda f=f: f(2), TypeError,
                         '%s: order is the jet shape, a tuple of maximum orders, one per jet variable (() for none, '
                         '(n,) for one), got 2.' % name, None, None))
            rows.append(('J7 %s a negative order' % name, lambda f=f: f((-1,)), ValueError,
                         '%s: every entry of the jet shape is >= 0, got (-1,).' % name, None, None))
        # J8: the direction's jet variables and its length
        for name, f, data in (('probe_rescale_direction', prep.probe_rescale_direction, y),
                              ('apply_rescale_direction', prep.apply_rescale_direction, ya)):
            no_jets = [a[0] for a in data] if name.startswith('probe') else data[0]
            rows.append(('J8 %s no jet variable' % name, lambda f=f, v=no_jets: f((), ww, v, 2.0), ValueError,
                         '%s needs a jet shape with at least one jet variable: with no jets a sample has no direction'
                         % name, None, None))
            for label, bad, shape in (('two lengths for one variable', (2.0, 3.0), '(2,)'),
                                      ('a matrix', np.ones((1, 1)), '(1, 1)')):
                rows.append(('J8 %s %s' % (name, label), lambda f=f, v=data, b=bad: f(order, ww, v, b), ValueError,
                             '%s: length is one number, or one per jet variable (1); got shape %s' % (name, shape),
                             None, None))
        # J9: the sample of the four rescalings and of the frontend's two
        for name, f in (('probe_rescale_direction', lambda s: prep.probe_rescale_direction(order, s, y, 2.0)),
                        ('apply_rescale_direction', lambda s: prep.apply_rescale_direction(order, s, ya, 2.0)),
                        ('probe_rescale_coordinates', lambda s: prep.probe_rescale_coordinates(order, s, y, scales)),
                        ('apply_rescale_coordinates', lambda s: prep.apply_rescale_coordinates(order, s, ya, scales)),
                        ('fitting.probe_rescale_coordinates',
                         lambda s: fitting.probe_rescale_coordinates(order, s, y, scales)),
                        ('fitting.apply_rescale_coordinates',
                         lambda s: fitting.apply_rescale_coordinates(order, s, ya, scales))):
            short = name.split('.')[-1]
            head = '%s: sample is a tuple or a list of d arrays, one per mode' % short
            rows += [
                ('J9 %s the sample packed' % name, lambda f=f: f(packed_ww), TypeError,
                 head + unpack + 'one array (packed)',
                 lambda f=f: f(packing.unpack_vectors(packed_ww, SHAPE)), lambda f=f: f(ww)),
                ('J9 %s the sample a PackedVectors' % name, lambda f=f: f(pv_ww), TypeError, head + pv_unpack,
                 lambda f=f: f(pv_ww.unpack()), lambda f=f: f(ww)),
                ('J9 %s the sample empty' % name, lambda f=f: f([]), ValueError,
                 '%s: sample has no mode (an empty list)' % short, None, None),
            ]
        # J10: the scales of the two backend coordinate rescalings
        for name, f in (('probe_rescale_coordinates', lambda s: prep.probe_rescale_coordinates(order, ww, y, s)),
                        ('apply_rescale_coordinates', lambda s: prep.apply_rescale_coordinates(order, ww, ya, s))):
            head = '%s: scales is a tuple or a list of d arrays, one per mode' % name
            rows += [
                ('J10 %s the scales packed' % name, lambda f=f: f(packed_s), TypeError,
                 head + unpack + 'one array (packed)',
                 lambda f=f: f(packing.unpack_vectors(packed_s, SHAPE)), lambda f=f: f(scales)),
                ('J10 %s the scales a PackedVectors' % name, lambda f=f: f(pv_s), TypeError, head + pv_unpack,
                 lambda f=f: f(pv_s.unpack()), lambda f=f: f(scales)),
                ('J10 %s the scales empty' % name, lambda f=f: f([]), ValueError,
                 '%s: scales has no mode (an empty list)' % name, None, None),
            ]
        # S2: the counts; F2: the frontend's widths of y (the fix: the modes in their order)
        paired = 'they are paired mode by mode'
        rows += [
            ('S2 probe_rescale_coordinates y one mode short',
             lambda: prep.probe_rescale_coordinates(order, ww, y[1:], scales), ValueError,
             'probe_rescale_coordinates: y has 2 arrays (modes) but sample has 3; ' + paired,
             lambda: prep.probe_rescale_coordinates(order, ww, y, scales), None),
            ('S2 fitting.probe_rescale_coordinates y one mode short',
             lambda: fitting.probe_rescale_coordinates(order, ww, y[1:], scales), ValueError,
             'probe_rescale_coordinates: y has 2 arrays (modes) but sample has 3; ' + paired,
             lambda: fitting.probe_rescale_coordinates(order, ww, y, scales), None),
            ('S2 probe_rescale_coordinates the scales one mode short',
             lambda: prep.probe_rescale_coordinates(order, ww, y, scales[:2]), ValueError,
             'probe_rescale_coordinates: scales has 2 arrays (modes) but sample has 3; ' + paired, None, None),
            ('S2 apply_rescale_coordinates the scales one mode short',
             lambda: prep.apply_rescale_coordinates(order, ww, ya, scales[:2]), ValueError,
             'apply_rescale_coordinates: scales has 2 arrays (modes) but sample has 3; ' + paired, None, None),
            ('F2 fitting.probe_rescale_coordinates the modes of y in another order',
             lambda: fitting.probe_rescale_coordinates(order, ww, [y[1], y[0], y[2]], scales), ValueError,
             'probe_rescale_coordinates: y (mode 0) has shape (3, 7, 5), whose last axis is not the mode size of the '
             'sample there, N_0 = 4',
             lambda: fitting.probe_rescale_coordinates(order, ww, y, scales),
             lambda: prep.probe_rescale_coordinates(order, ww, y, scales)),
        ]
        # F1: the frontend reads the sample's form before it reads widths off it (with scales that are wrong too)
        for name, f in (('fitting.probe_rescale_coordinates',
                         lambda s, c: fitting.probe_rescale_coordinates(order, s, y, c)),
                        ('fitting.apply_rescale_coordinates',
                         lambda s, c: fitting.apply_rescale_coordinates(order, s, ya, c))):
            short = name.split('.')[-1]
            rows.append(('F1 %s the sample a PackedVectors, before the scales' % name,
                         lambda f=f: f(pv_ww, scales[:2]), TypeError,
                         '%s: sample is a tuple or a list of d arrays, one per mode' % short + pv_unpack, None, None))
            rows.append(('F1 %s the sample packed, before the scales' % name, lambda f=f: f(packed_ww, scales[:2]),
                         TypeError, '%s: sample is a tuple or a list of d arrays, one per mode' % short + unpack +
                         'one array (packed)', None, None))
        return rows

    def test_every_refusal_with_its_words_and_its_fix(self):
        for label, call, error, words, fix, reference in self.rows():
            with self.subTest(row=label):
                with self.assertRaisesRegex(error, '^' + re.escape(words) + '$'):
                    call()
                if fix is not None:
                    out = fix()
                    if reference is not None:
                        self.assertTrue(same_values(out, reference()))


class TestPublicNames(unittest.TestCase):
    """The module's public names, exact. A name dropped from ``__all__`` loses its documentation page with no
    other test failing (that happened to ``ut3_unscale_coordinates`` in the review of this slice)."""

    def test_the_public_names_are_these(self):
        self.assertEqual(
            tuple(prep.__all__),
            (
                'data_block_norms',
                'probe_data_block_norms',
                'apply_data_block_norms',
                'entries_data_block_norms',
                'equalizing_weight',
                'rescale_direction',
                'probe_rescale_direction',
                'apply_rescale_direction',
                'rescale_coordinates',
                'probe_rescale_coordinates',
                'apply_rescale_coordinates',
                't3_unscale_coordinates',
                'ut3_unscale_coordinates',
                'check_coordinate_scales',
            ),
        )

    def test_every_public_name_is_a_function_of_the_module(self):
        for name in prep.__all__:
            with self.subTest(name=name):
                self.assertTrue(callable(getattr(prep, name)))
                self.assertEqual(getattr(prep, name).__module__, prep.__name__)


if __name__ == '__main__':
    unittest.main()
