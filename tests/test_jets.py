# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""``backend.jets``: the dual jet, derivative data and the checkers, in the jet shape; and their reach from
``t3toolbox.fitting`` and ``t3toolbox``.

The jet shape ``order = (n_1, ..., n_m)`` is a tuple; the box is ``F = (n_1 + 1, ..., n_m + 1)``; the entries kind
has no jets. The jet shapes tested: ``()``, ``(1,)``, ``(3,)``, ``(1, 2)`` and ``(2, 0)`` (a second variable of
order 0).

1. **The dual jet** (`TestDualJet`): the four converters (``probe_jet_to_dual_jet``, ``apply_jet_to_dual_jet`` and
   their inverses) against their definition written out slot by slot (the two weights, then a flip of every jet
   axis), with a block table asymmetric on every jet axis and a full weight; the round trip; **the pairing identity**,
   with the corner coefficient of the product taken here by explicit loops over multi-indices, a route the functions
   do not take; the inverse at a zero weight (it divides, and raises and warns nothing); the refusals; the dtype;
   with no weight, a view of the jet.
2. **The frontend has no dual-jet converter** (M1, 9.2): the engine's turned form is the backend's. The data metric
   and its weight are tested in ``test_data_metric.py``.
3. **The derivative block weight** (`TestTheDerivativeBlockWeight`): ``derivative_block_weight_to_taylor`` and
   ``prepare_{probe,apply}_derivative_data`` against the factorials written out; the objective on derivatives
   reproduced with a full weight passed as it is; the block weight returned a new floating array, with jets and
   without; with no jets the data come back as given; the forms and the validation data.
4. **Derivative data** (`TestDerivativeData`): the conversions against mixed partial derivatives of a known
   polynomial in two variables (``numpy.polynomial.polyder`` along each axis), against an analytic function, and
   against derivatives of the dense tensor's outputs; the weight conversion and ``prepare_derivative_data``
   reproducing the objective written on derivatives; the weight ``k_1! ... k_m!`` when none is given, for apply and
   for probe with its mode axis; the entries kind with ``()`` returns its data as they are, and with a jet shape
   raises.
5. **The checkers** (`TestCheckers`): each passes every good input and raises on each wrong form; the trap of a
   forgotten jet shape; no backend module calls one; the validators of ``pp`` are gone.
6. **The reach from the frontend** (`TestFrontendReach`): the names of ``t3toolbox.fitting`` and of ``t3toolbox``.

Numerical comparisons are to a tolerance, structural ones exact. numpy only, by the house convention; the functions
under jit are in ``test_dispatch.py``.
"""
import ast
import inspect
import itertools
import math
import pathlib
import unittest
import warnings

import numpy as np

import t3toolbox
import t3toolbox.fitting as fitting
import t3toolbox.backend.apply as bapply
import t3toolbox.backend.jets as jets
import t3toolbox.backend.probing as probing
from t3toolbox.backend.fitting import LeastSquaresBatch

TOL = 1e-13
SHAPE = (4, 5, 6)           # the mode sizes N_i
D = len(SHAPE)
JET_SHAPES = ((), (1,), (3,), (1, 2), (2, 0))


def relerr(a, b):
    return np.linalg.norm(np.asarray(a) - np.asarray(b)) / np.linalg.norm(np.asarray(b))


def F_of(order):
    return tuple(n + 1 for n in order)


def corner_minus(order, k):
    """The multi-index ``order - k``: where slot ``k`` of a jet goes when every jet axis is flipped."""
    return tuple(n - k_j for n, k_j in zip(order, k))


def random_jet(rng, kind, order, W, extra=()):
    """An object of the type of z: probe len=d, elm_shape=F+W+extra+(Ni,); apply F+W+extra; entries W+extra."""
    if kind == 'probe':
        return [rng.standard_normal(F_of(order) + W + extra + (N,)) for N in SHAPE]
    return rng.standard_normal(F_of(order) + W + extra)


def random_weight(rng, kind, order, W=(), extra=()):
    """A weight of the type of z, one per entry (data-metric arc): probe a list, one array F+W+extra+(Ni,) per mode;
    apply F+W+extra; entries W+extra."""
    if kind == 'probe':
        return [0.5 + rng.random(F_of(order) + W + extra + (N,)) for N in SHAPE]
    return 0.5 + rng.random(F_of(order) + W + extra)


def per_mode(kind, value):
    """The arrays of an object of the type of z, as a list (one per mode for probe, one otherwise)."""
    return list(value) if kind == 'probe' else [value]


def mode_weights(kind, weight):
    """The weight of each array of an object of the type of z: its mode's array for probe, the weight otherwise."""
    return [weight[i] for i in range(len(weight))] if kind == 'probe' else [weight]


def mapped(kind, function, value):
    """``function`` applied to each array of an object of the type of z, in its form (a list for probe)."""
    return [function(a) for a in value] if kind == 'probe' else function(value)


def factorials(order):
    """``k_1! ... k_m!`` on the box, written out slot by slot."""
    out = np.zeros(F_of(order))
    for k in np.ndindex(*F_of(order)):
        out[k] = math.prod(math.factorial(k_j) for k_j in k)
    return out


CASES = [(kind, order, W, extra)
         for kind in ('probe', 'apply', 'entries')
         for order in (JET_SHAPES if kind != 'entries' else ((),))
         for W, extra in (((7,), ()), ((), ()), ((2, 3), ()), ((7,), (2, 3)))]     # extra: the stacks K + C


def dual_by_loops(jet, block, full, order):
    """``dual[k] = block[order - k]**2 * full[order - k]**2 * jet[order - k]`` by a loop over every index of one array
    (the full weight read at 0 on its axes of 1): the definition of the dual jet, written out."""
    m = len(order)
    out = np.empty(np.shape(jet))
    for idx in np.ndindex(np.shape(jet)):
        src = tuple(n - k for n, k in zip(order, idx[:m])) + tuple(idx[m:])
        b = 1.0 if block is None else float(block[src[:m]])
        f = 1.0 if full is None else float(full[tuple(0 if s == 1 else i for s, i in zip(full.shape, src))])
        out[idx] = b * b * f * f * jet[src]
    return out


class TestDualJet(unittest.TestCase):
    """K1 part 3: the four converters (``probe_jet_to_dual_jet``, ``apply_jet_to_dual_jet`` and their inverses), each
    against the definition written out by loops, with a block weight drawn at random (no two slots of a jet axis
    equal: a weight applied after the turn would show) and a full weight with ``W`` and ``K`` axes of 1; sizes distinct
    and coinciding; the pairing law; the round trip; a zero weight; the refusals of the design note's §4.5."""

    CASES = (((2,), (4,), (2,), (5, 6, 7)), ((2, 1), (3,), (), (4, 5)), ((2,), (3,), (3,), (3, 3, 3)),
             ((), (4,), (2,), (5, 6)))                     # (order, W, K, the N_i); the third every size 3, d = n + 1

    def problem(self, rng, order, W, K, Ns):
        F = F_of(order)
        jet = [rng.standard_normal(F + W + K + (N,)) for N in Ns]
        block = 0.5 + rng.random((len(Ns),) + F)
        full = [0.5 + rng.random(F + (1,) * len(W) + (1,) * len(K) + (N,)) for N in Ns]
        return jet, block, full

    def test_the_dual_jet_is_the_weights_then_the_turn(self):
        rng = np.random.default_rng(41)
        for order, W, K, Ns in self.CASES:
            jet, block, full = self.problem(rng, order, W, K, Ns)
            for weights, (b, f) in (('neither', (None, None)), ('block', (block, None)), ('full', (None, full)),
                                    ('both', (block, full))):
                with self.subTest(order=repr(order), weights=weights):
                    dual = jets.probe_jet_to_dual_jet(order, jet, b, f)
                    self.assertIsInstance(dual, tuple)
                    for i in range(len(Ns)):
                        expected = dual_by_loops(jet[i], None if b is None else b[i], None if f is None else f[i],
                                                 order)
                        self.assertLess(relerr(dual[i], expected), TOL)
                    a_dual = jets.apply_jet_to_dual_jet(order, jet[0][..., 0], None if b is None else b[0],
                                                        None if f is None else f[0][..., 0])
                    expected = dual_by_loops(jet[0][..., 0], None if b is None else b[0],
                                             None if f is None else f[0][..., 0], order)
                    self.assertLess(relerr(a_dual, expected), TOL)

    def test_the_pairing_and_the_round_trip(self):
        """The corner coefficient of the product of the dual jet and a jet ``a`` is ``sum_k M[k] r[k] a[k]``; the
        inverse gives the jet back."""
        rng = np.random.default_rng(42)
        for order, W, K, Ns in self.CASES:
            jet, block, full = self.problem(rng, order, W, K, Ns)
            a = [rng.standard_normal(x.shape) for x in jet]
            dual = jets.probe_jet_to_dual_jet(order, jet, block, full)
            with self.subTest(order=repr(order)):
                for i in range(len(Ns)):
                    corner = weighted = 0.0
                    for k in itertools.product(*(range(n + 1) for n in order)):
                        turned = tuple(n - t for n, t in zip(order, k))
                        corner = corner + dual[i][turned] * a[i][k]
                        weighted = weighted + block[i][k] ** 2 * full[i][k] ** 2 * jet[i][k] * a[i][k]
                    self.assertLess(relerr(corner, weighted), TOL)
                back = jets.probe_dual_jet_to_jet(order, dual, block, full)
                self.assertTrue(all(relerr(x, y) < TOL for x, y in zip(back, jet)))
                a_back = jets.apply_dual_jet_to_jet(order, jets.apply_jet_to_dual_jet(order, jet[0], block[0], full[0]),
                                                    block[0], full[0])
                self.assertLess(relerr(a_back, jet[0]), TOL)
            with self.subTest(order=repr(order), weights='full only'):          # no block weight: the inverse still
                back = jets.probe_dual_jet_to_jet(order, jets.probe_jet_to_dual_jet(order, jet, None, full), None,
                                                  full)                          #   divides by the full weight
                self.assertTrue(all(relerr(x, y) < TOL for x, y in zip(back, jet)))
                a_back = jets.apply_dual_jet_to_jet(order, jets.apply_jet_to_dual_jet(order, jet[0], None, full[0]),
                                                    None, full[0])
                self.assertLess(relerr(a_back, jet[0]), TOL)

    def test_no_weight_is_the_turn_alone(self):
        rng = np.random.default_rng(43)
        jet = [rng.standard_normal((3, 2, 4, N)) for N in (5, 6)]
        dual = jets.probe_jet_to_dual_jet((2, 1), jet, None, None)
        self.assertTrue(all(np.array_equal(x, y[::-1, ::-1]) for x, y in zip(dual, jet)))
        self.assertTrue(all(np.array_equal(x, y) for x, y in zip(jets.probe_dual_jet_to_jet((2, 1), dual, None, None),
                                                                  jet)))

    def test_with_nothing_to_apply_the_result_is_a_view_of_the_jet(self):
        """Review r1 of part 3, the ruling on the class: with no weight there is nothing to apply, and each converter
        gives back the input itself or a view of it (its texts say so: copy before writing into it); with a weight it
        is a new array."""
        rng = np.random.default_rng(56)
        jet = [rng.standard_normal((3, 4, N)) for N in (5, 6)]
        block = 0.5 + rng.random((2, 3))
        for label, function, given, weight in (
                ('probe_jet_to_dual_jet', jets.probe_jet_to_dual_jet, jet, block),
                ('probe_dual_jet_to_jet', jets.probe_dual_jet_to_jet, jet, block),
                ('apply_jet_to_dual_jet', jets.apply_jet_to_dual_jet, jet[0][..., 0], block[0]),
                ('apply_dual_jet_to_jet', jets.apply_dual_jet_to_jet, jet[0][..., 0], block[0])):
            pairs = lambda out: list(zip(out, given)) if isinstance(given, list) else [(out, given)]
            with self.subTest(function=label, weight='none'):
                self.assertTrue(all(np.shares_memory(a, b) for a, b in pairs(function((2,), given, None, None))))
            with self.subTest(function=label, weight='a block weight'):
                self.assertFalse(any(np.shares_memory(a, b) for a, b in pairs(function((2,), given, weight, None))))

    def test_the_inverse_divides_by_a_zero_weight_and_raises_nothing(self):
        """A zero weight: ``nan`` for a dual jet made with it (``0/0``), ``inf`` for a nonzero one; a square that
        underflows divides by zero too. No error and no warning, on numpy."""
        r = np.ones((3, 7))
        zero = np.array([1.0, 0.0, 2.0])
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            made = jets.apply_dual_jet_to_jet((2,), jets.apply_jet_to_dual_jet((2,), r, zero, None), zero, None)
            other = jets.apply_dual_jet_to_jet((2,), r, zero, None)
            tiny = jets.apply_dual_jet_to_jet((2,), r, np.array([1.0, 1e-200, 1.0]), None)
        self.assertTrue(np.isnan(made[1]).all() and np.isfinite(made[[0, 2]]).all())
        self.assertTrue(np.isinf(other[1]).all() and np.isinf(tiny[1]).all())

    def test_the_refusals(self):
        from t3toolbox.backend.ut3_operations import pack_vectors
        rng = np.random.default_rng(44)
        jet, block, full = self.problem(rng, (2,), (4,), (), (5, 6, 7))
        a = jet[0][..., 0]
        cases = {
            'a packed jet': (TypeError, 'unpack_vectors', lambda: jets.probe_jet_to_dual_jet((2,), pack_vectors(jet),
                                                                                        block, None)),
            'a packed dual jet': (TypeError, 'unpack_vectors', lambda: jets.probe_dual_jet_to_jet(
                (2,), pack_vectors(jet), None, None)),
            'a packed full weight': (TypeError, 'unpack_vectors', lambda: jets.probe_jet_to_dual_jet(
                (2,), jet, None, pack_vectors(full))),
            'a block weight per slot against d = n + 1 modes': (ValueError, 'block weight', lambda:
                jets.probe_jet_to_dual_jet((2,), jet, np.ones(3), None)),
            'a block weight as a list': (TypeError, 'block weight', lambda: jets.probe_jet_to_dual_jet(
                (2,), jet, list(block), None)),
            'a full weight with an edge of 1': (ValueError, 'full weight', lambda: jets.probe_jet_to_dual_jet(
                (2,), jet, None, [np.ones((3, 1, 1))] * 3)),
            'a jet of a size-1 slot axis': (ValueError, 'jet', lambda: jets.probe_jet_to_dual_jet(
                (2,), [x[:1] for x in jet], None, None)),
            'an apply jet as a tuple': (TypeError, 'the jet', lambda: jets.apply_jet_to_dual_jet((2,), (a,), None,
                                                                                               None)),
            'an apply block weight of the probe shape': (ValueError, 'block weight', lambda:
                jets.apply_jet_to_dual_jet((2,), a, block, None)),
            'an apply full weight with a jet axis of 1': (ValueError, 'full weight', lambda:
                jets.apply_dual_jet_to_jet((2,), a, None, np.ones((1, 4)))),
            'an integer jet shape': (TypeError, 'order', lambda: jets.apply_jet_to_dual_jet(2, a, None, None)),
            'a probe full weight of a lower rank, sizes coinciding (it would broadcast on the edge)':
                (ValueError, 'full weight', lambda: jets.probe_jet_to_dual_jet(
                    (2,), [rng.standard_normal((3, 4, 3))] * 2, None, [np.ones(3)] * 2)),
            'an apply full weight of a lower rank, sizes coinciding (it would broadcast on W)':
                (ValueError, 'full weight', lambda: jets.apply_jet_to_dual_jet(
                    (2,), rng.standard_normal((3, 3)), None, np.ones(3))),
        }
        for label, (error, words, call) in cases.items():
            with self.subTest(case=label):
                with self.assertRaisesRegex(error, words):
                    call()

    def test_the_dtype_is_the_metric_s_and_a_zero_dimensional_input_gives_an_array(self):
        rng = np.random.default_rng(45)
        jet = [rng.standard_normal((3, 4, N)) for N in (5, 6)]
        b32 = (0.5 + rng.random((2, 3))).astype(np.float32)
        for name, out in (('to dual', jets.probe_jet_to_dual_jet((2,), jet, b32, None)),
                          ('to jet', jets.probe_dual_jet_to_jet((2,), jet, b32, None))):
            with self.subTest(converter=name):
                self.assertTrue(all(x.dtype == np.float32 for x in out))
        for name, out in (('to dual', jets.apply_jet_to_dual_jet((2,), np.arange(6).reshape(3, 2), None, None)),
                          ('to jet', jets.apply_dual_jet_to_jet((2,), np.arange(6).reshape(3, 2), None, None))):
            with self.subTest(converter=name, data='integer, no weight'):           # the metric's rule: the
                self.assertEqual(out.dtype, np.float64)                            #   default float
        for out in (jets.apply_jet_to_dual_jet((), np.float64(2.0), None, None),
                    jets.apply_dual_jet_to_jet((), np.float64(2.0), 3.0 * np.ones(()), None)):
            self.assertIsInstance(out, np.ndarray)


class TestTheDerivativeBlockWeight(unittest.TestCase):
    """K1 part 3: ``derivative_block_weight_to_taylor`` and ``prepare_{probe,apply}_derivative_data``, against the
    factorials written out, and the objective written on derivatives reproduced in Taylor coordinates with a full
    weight passed as it is beside the converted block weight."""

    @staticmethod
    def factorials(order):
        F = F_of(order)
        out = np.ones(F)
        for k in np.ndindex(F):
            out[k] = math.prod(math.factorial(t) for t in k)
        return out

    def test_the_block_weight_times_the_factorials(self):
        rng = np.random.default_rng(51)
        for order in ((2, 1), (3,), ()):
            fact = self.factorials(order)
            for label, block in (('apply, F', 0.5 + rng.random(F_of(order))),
                                 ('probe, (d,)+F', 0.5 + rng.random((3,) + F_of(order)))):
                with self.subTest(order=repr(order), table=label):
                    got = jets.derivative_block_weight_to_taylor(order, block)
                    expected = np.empty(block.shape)
                    for idx in np.ndindex(block.shape):
                        expected[idx] = block[idx] * fact[idx[block.ndim - len(order):]]
                    self.assertTrue(np.allclose(got, expected, rtol=1e-15, atol=0))

    def test_the_refusals_of_the_block_weight(self):
        for label, error, call in (
                ('a weight of the type of z, F + (1,)', ValueError,
                 lambda: jets.derivative_block_weight_to_taylor((3,), np.ones((4, 1)))),
                ('a table of rank m + 2', ValueError,
                 lambda: jets.derivative_block_weight_to_taylor((3,), np.ones((2, 2, 4)))),
                ('a list', TypeError, lambda: jets.derivative_block_weight_to_taylor((3,), [1.0, 1.0, 1.0, 1.0])),
                ('None, at no jets too', TypeError, lambda: jets.derivative_block_weight_to_taylor((), None))):
            with self.subTest(case=label):
                with self.assertRaises(error):
                    call()

    def test_the_objective_written_on_derivatives_is_reproduced(self):
        """``sum (b_d[k] f[idx] (z_d - y_d)[idx])**2`` on derivatives equals ``sum (b_t[k] f[idx] (z_t - y_t)[idx])**2``
        with ``(y_t, b_t)`` from ``prepare_*``, the full weight ``f`` passed as it is (loops over every index)."""
        rng = np.random.default_rng(52)
        order, W = (2, 1), (4,)
        F = F_of(order)
        fact = self.factorials(order)
        for kind, d, Ns in (('apply', None, None), ('probe', 2, (5, 6))):
            if kind == 'apply':
                z_t, y_d = [rng.standard_normal(F + W)], [rng.standard_normal(F + W)]
                b_d, full = 0.5 + rng.random(F), [0.5 + rng.random(F + W)]
                y_t, b_t, _ = jets.prepare_apply_derivative_data(order, y_d[0], b_d)
                y_t, rows_d, rows_t = [y_t], [b_d], [b_t]
            else:
                z_t = [rng.standard_normal(F + W + (N,)) for N in Ns]
                y_d = [rng.standard_normal(F + W + (N,)) for N in Ns]
                b_d, full = 0.5 + rng.random((d,) + F), [0.5 + rng.random(F + (1,) + (N,)) for N in Ns]
                y_t, b_t, _ = jets.prepare_probe_derivative_data(order, y_d, b_d)
                rows_d, rows_t = list(b_d), list(b_t)
            in_derivatives = in_taylor = 0.0
            for i in range(len(z_t)):
                for idx in np.ndindex(z_t[i].shape):
                    k = idx[:len(order)]
                    f = full[i][tuple(0 if s == 1 else j for s, j in zip(full[i].shape, idx))]
                    in_derivatives += (rows_d[i][k] * f * (fact[k] * z_t[i][idx] - y_d[i][idx])) ** 2
                    in_taylor += (rows_t[i][k] * f * (z_t[i][idx] - y_t[i][idx])) ** 2
            with self.subTest(kind=kind):
                self.assertLess(abs(in_derivatives - in_taylor) / in_derivatives, 1e-13)

    def test_no_block_weight_returns_the_factorial_table_fresh_and_in_the_lowest_precision_of_y(self):
        """P3-4: a new, writable array; P3-5: the lowest floating precision of ``y``'s arrays (a ragged ``y`` whose
        modes differ in precision gives float32; ``prepare_derivative_data`` read mode 0's alone)."""
        rng = np.random.default_rng(53)
        y = [rng.standard_normal((3, 4, 5)), rng.standard_normal((3, 4, 6)).astype(np.float32)]
        _, block, _ = jets.prepare_probe_derivative_data((2,), y)
        self.assertEqual(block.shape, (2, 3))
        self.assertEqual(block.dtype, np.float32)
        self.assertTrue(np.array_equal(block, [[1.0, 1.0, 2.0]] * 2))
        block[0, 1] = 0.0                                                   # writable: a user zeroes a block
        _, block, _ = jets.prepare_apply_derivative_data((), rng.standard_normal(4))
        self.assertEqual((block.shape, float(block)), ((), 1.0))

    def test_the_block_weight_returned_is_a_new_floating_array_also_with_no_jets(self):
        """Review r1 of part 3, finding 1: at ``order = ()`` the block weight came back as the caller's own table, and
        an integer table kept its integer dtype. Through the converter and both ``prepare_*``, with jets and without,
        it is a new array in the table's floating precision (the default float for an integer table); writing into it
        leaves the caller's table as it was."""
        rng = np.random.default_rng(57)
        for order in ((), (2,)):
            F = F_of(order)
            fact = self.factorials(order)
            y_probe = [rng.standard_normal(F + (4, N)) for N in (5, 6)]
            y_apply = rng.standard_normal(F + (4,))
            for dtype, expected_dtype in ((np.int64, np.float64), (np.float32, np.float32), (np.float64, np.float64)):
                probe_table = np.arange(1, 1 + 2 * math.prod(F)).reshape((2,) + F).astype(dtype)
                apply_table = np.arange(1, 1 + math.prod(F)).reshape(F).astype(dtype)
                for label, table, call in (
                        ('the converter, a probe table', probe_table,
                         lambda t: jets.derivative_block_weight_to_taylor(order, t)),
                        ('the converter, an apply table', apply_table,
                         lambda t: jets.derivative_block_weight_to_taylor(order, t)),
                        ('prepare_probe_derivative_data', probe_table,
                         lambda t: jets.prepare_probe_derivative_data(order, y_probe, t)[1]),
                        ('prepare_apply_derivative_data', apply_table,
                         lambda t: jets.prepare_apply_derivative_data(order, y_apply, t)[1])):
                    with self.subTest(order=repr(order), dtype=np.dtype(dtype).name, call=label):
                        kept = table.copy()
                        out = call(table)
                        self.assertIsNot(out, table)
                        self.assertFalse(np.shares_memory(out, table))
                        self.assertEqual(out.dtype, np.dtype(expected_dtype))
                        self.assertTrue(np.array_equal(out, table * fact))
                        out[...] = 0                                    # a user zeroes blocks of the result
                        self.assertTrue(np.array_equal(table, kept))

    def test_with_no_jets_the_data_come_back_as_given(self):
        """The ruling on the class: with no jets there is nothing to apply to the data, and ``prepare_*`` give back the
        data and the validation data themselves (an integer ``y`` stays integer); their texts say so. With jets the
        data are divided by the factorials, a new array."""
        rng = np.random.default_rng(58)
        y = [rng.standard_normal((4, N)) for N in (5, 6)]
        validation = [rng.standard_normal((4, N)) for N in (5, 6)]
        y_t, _, v_t = jets.prepare_probe_derivative_data((), y, None, validation)
        self.assertTrue(all(a is b for a, b in zip(y_t + v_t, y + validation)))
        y_int = np.arange(4)
        y_t, _, _ = jets.prepare_apply_derivative_data((), y_int)
        self.assertIs(y_t, y_int)
        y_jets = [rng.standard_normal((3, 4, N)) for N in (5, 6)]
        y_t, _, _ = jets.prepare_probe_derivative_data((2,), y_jets)
        self.assertFalse(any(np.shares_memory(a, b) for a, b in zip(y_t, y_jets)))

    def test_the_forms_and_the_validation_data(self):
        from t3toolbox.backend.ut3_operations import pack_vectors
        rng = np.random.default_rng(54)
        y = [rng.standard_normal((3, 4, N)) for N in (5, 6)]
        _, _, validation = jets.prepare_probe_derivative_data((2,), y, validation=[2.0 * x for x in y])
        self.assertTrue(all(np.allclose(v[2], x[2]) for v, x in zip(validation, y)))       # 2 y / 2! at slot 2
        for label, error, call in (
                ('packed data', TypeError, lambda: jets.prepare_probe_derivative_data((2,), pack_vectors(y))),
                ('packed validation data', TypeError,
                 lambda: jets.prepare_probe_derivative_data((2,), y, validation=pack_vectors(y))),
                ('validation of another mode count', ValueError,
                 lambda: jets.prepare_probe_derivative_data((2,), y, validation=y[:1])),
                ('a block weight per slot for probe', ValueError,
                 lambda: jets.prepare_probe_derivative_data((2,), y, np.ones(3))),
                ('apply data as a tuple', TypeError, lambda: jets.prepare_apply_derivative_data((2,), (y[0][..., 0],))),
                ('apply data not leading with F', ValueError,
                 lambda: jets.prepare_apply_derivative_data((2,), np.ones((2, 4))))):
            with self.subTest(case=label):
                with self.assertRaises(error):
                    call()


def interpolated_derivatives(values_of, order, n_points):
    """The derivatives at ``s = 0``, orders ``0 .. order``, of the polynomial through ``values_of(s)`` at
    ``n_points`` Chebyshev points: fitted and differentiated by ``numpy.polynomial``. shape=(order+1,)+X."""
    nodes = np.cos(np.pi * (np.arange(n_points) + 0.5) / n_points)
    values_mX = np.stack([values_of(s) for s in nodes])
    flat_mx = values_mX.reshape(n_points, -1)
    out_Tx = np.zeros((order + 1, flat_mx.shape[1]))
    for k in range(flat_mx.shape[1]):
        polynomial = np.polynomial.Polynomial(np.polynomial.polynomial.polyfit(nodes, flat_mx[:, k], n_points - 1))
        for t in range(order + 1):
            out_Tx[t, k] = polynomial.deriv(t)(0.0) if t else polynomial(0.0)
    return out_Tx.reshape((order + 1,) + values_mX.shape[1:])


class TestDerivativeData(unittest.TestCase):

    def test_an_analytic_function(self):
        """``exp(a s)``: derivatives ``a**t``, Taylor coefficients ``a**t / t!``; and ``exp(a s_1 + b s_2)``: mixed
        derivatives ``a**k_1 b**k_2``, Taylor coefficients ``a**k_1 b**k_2 / (k_1! k_2!)``."""
        a, b = 1.7, -0.6
        derivatives = np.array([[a ** t] for t in range(7)])
        taylor = np.array([[a ** t / math.factorial(t)] for t in range(7)])
        self.assertLessEqual(relerr(jets.derivatives_to_taylor('apply', (6,), derivatives), taylor), TOL)
        self.assertLessEqual(relerr(jets.taylor_to_derivatives('apply', (6,), taylor), derivatives), TOL)
        derivatives = np.array([[a ** k1 * b ** k2 for k2 in range(5)] for k1 in range(4)])
        taylor = np.array([[a ** k1 * b ** k2 / (math.factorial(k1) * math.factorial(k2)) for k2 in range(5)]
                           for k1 in range(4)])
        self.assertLessEqual(relerr(jets.derivatives_to_taylor('apply', (3, 4), derivatives), taylor), TOL)
        self.assertLessEqual(relerr(jets.taylor_to_derivatives('apply', (3, 4), taylor), derivatives), TOL)

    def test_against_mixed_partial_derivatives_of_a_polynomial_in_two_variables(self):
        """A known polynomial ``p(s_1, s_2) = sum_k c[k] s_1^k_1 s_2^k_2`` (a matrix of coefficients per sample):
        its mixed partial derivatives at 0 are taken here by ``numpy.polynomial.polynomial.polyder`` along each axis
        in turn, and ``taylor_to_derivatives`` of the coefficients must be them; ``derivatives_to_taylor`` the
        reverse. For apply and for probe."""
        rng = np.random.default_rng(17)
        order = (3, 2)
        F = F_of(order)
        for kind in ('apply', 'probe'):
            coefficients = random_jet(rng, kind, order, (2,))
            with self.subTest(kind=kind):
                for c_FX, derivatives_FX, taylor_FX in zip(
                        per_mode(kind, coefficients), per_mode(kind, jets.taylor_to_derivatives(kind, order, coefficients)),
                        per_mode(kind, jets.derivatives_to_taylor(kind, order,
                                                                  jets.taylor_to_derivatives(kind, order, coefficients)))):
                    for k in np.ndindex(*F):
                        mixed = np.polynomial.polynomial.polyder(c_FX, m=k[0], axis=0)
                        mixed = np.polynomial.polynomial.polyder(mixed, m=k[1], axis=1)
                        self.assertLessEqual(relerr(derivatives_FX[k], mixed[0, 0]), TOL)
                    self.assertLessEqual(relerr(taylor_FX, c_FX), TOL)

    def test_against_derivatives_of_the_dense_tensor_s_outputs(self):
        """The library's jets are Taylor coefficients (``dense_probe``, ``dense_apply``). The derivatives of the
        same outputs along ``ww + s pp`` are taken here from an interpolating polynomial, by ``numpy.polynomial``;
        ``derivatives_to_taylor`` of them must be the library's jets, and ``taylor_to_derivatives`` the reverse."""
        rng = np.random.default_rng(6)
        T = rng.standard_normal(SHAPE)
        ww = [rng.standard_normal((3, N)) for N in SHAPE]
        pp = [rng.standard_normal((3, N)) for N in SHAPE]
        along = lambda s: [w + s * p for w, p in zip(ww, pp)]
        order = (3,)                                                # the outputs have degree d = 3 in s (probe: 2)
        apply_derivatives = interpolated_derivatives(lambda s: bapply.dense_apply(T, along(s)), 3, D + 2)
        apply_taylor = bapply.dense_apply(T, jets.affine_jet(ww, pp), order)
        self.assertLessEqual(relerr(jets.derivatives_to_taylor('apply', order, apply_derivatives), apply_taylor), 1e-11)
        self.assertLessEqual(relerr(jets.taylor_to_derivatives('apply', order, apply_taylor), apply_derivatives), 1e-11)
        probe_taylor = probing.dense_probe(T, jets.affine_jet(ww, pp), order)
        probe_derivatives = [interpolated_derivatives(lambda s: probing.dense_probe(T, along(s))[i], 3, D + 2)
                             for i in range(D)]
        converted = jets.derivatives_to_taylor('probe', order, probe_derivatives)
        self.assertEqual(type(converted), tuple)
        for i in range(D):
            self.assertLessEqual(relerr(converted[i][:3], probe_taylor[i][:3]), 1e-11)
            self.assertLessEqual(np.linalg.norm(converted[i][3]), 1e-11 * np.linalg.norm(probe_taylor[i][0]))
            self.assertLessEqual(relerr(jets.taylor_to_derivatives('probe', order, probe_taylor)[i][:3],
                                        probe_derivatives[i][:3]), 1e-11)

    def test_slot_by_slot_and_the_round_trip(self):
        rng = np.random.default_rng(7)
        for kind, order, W, extra in CASES:
            jet = random_jet(rng, kind, order, W, extra)
            taylor = jets.derivatives_to_taylor(kind, order, jet)
            derivatives = jets.taylor_to_derivatives(kind, order, jet)
            back = jets.taylor_to_derivatives(kind, order, taylor)
            with self.subTest(kind=kind, order=order, W=W, extra=extra):
                self.assertIsInstance(taylor, tuple if kind == 'probe' else (np.ndarray, np.generic))
                for x_FX, taylor_FX, derivatives_FX, back_FX in zip(per_mode(kind, jet), per_mode(kind, taylor),
                                                                   per_mode(kind, derivatives), per_mode(kind, back)):
                    self.assertEqual(taylor_FX.shape, x_FX.shape)
                    self.assertLessEqual(relerr(back_FX, x_FX), TOL)
                    if order == ():
                        self.assertTrue(np.array_equal(taylor_FX, x_FX))
                        self.assertTrue(np.array_equal(derivatives_FX, x_FX))
                    for k in (np.ndindex(*F_of(order)) if order else ()):
                        factor = math.prod(math.factorial(k_j) for k_j in k)
                        self.assertLessEqual(relerr(taylor_FX[k], x_FX[k] / factor), TOL)
                        self.assertLessEqual(relerr(derivatives_FX[k], x_FX[k] * factor), TOL)

    def test_the_weight_goes_the_opposite_way_on_its_jet_axes(self):
        """The factorials by hand, on the LEADING jet axes of a weight of the type of z (after the mode axis of a
        mode-leading probe array), entry by entry: per entry, per sample (jet axes of 1, which come back full), and a
        mode-leading probe array; the sizes of ``F``, ``W`` and the edge distinct, and equal (``F = W = (3,)`` against
        an edge of 3), where a factor on the wrong axis cannot fail by shape. The form comes back as given."""
        rng = np.random.default_rng(8)
        for kind in ('probe', 'apply', 'entries'):
            for order in (JET_SHAPES if kind != 'entries' else ((),)) + (((2,),) if kind != 'entries' else ()):
                for W in ((5,), (3,)):
                    F, m = F_of(order), len(order)
                    edges = (3, 3, 3) if W == (3,) else SHAPE
                    per_entry = ([0.5 + rng.random(F + W + (N,)) for N in edges] if kind == 'probe'
                                 else 0.5 + rng.random(F + W))
                    per_sample = mapped(kind, lambda w: w[(slice(0, 1),) * m], per_entry)
                    forms = [('per entry', per_entry), ('per sample', per_sample)]
                    if kind == 'probe' and W == (3,):
                        forms.append(('mode-leading', np.stack(per_entry)))
                    for label, weight in forms:
                        converted = jets.derivative_weight_to_taylor_weight(kind, order, weight)
                        with self.subTest(kind=kind, order=order, W=W, form=label):
                            self.assertEqual(type(converted), tuple if isinstance(weight, list) else np.ndarray)
                            for got, given in zip(mode_weights(kind, converted), mode_weights(kind, weight)):
                                given = np.asarray(given)
                                self.assertEqual(got.shape, F + given.shape[m:])        # a jet axis of 1 comes back full
                                for index in np.ndindex(*got.shape):
                                    k = index[:m]
                                    factor = math.prod(math.factorial(k_j) for k_j in k)
                                    source = tuple(0 if n == 1 else i for n, i in zip(given.shape, index))
                                    self.assertEqual(got[index], given[source] * factor)

    def test_the_objective_written_on_derivatives_is_reproduced(self):
        """The draft's case 2, for apply and probe at ``(1,)``, ``(3,)`` and ``(1, 2)``: ``1/2 sum (weight *
        (derivative residual))**2`` equals the fit's objective ``1/2 sum (Taylor weight * (Taylor residual))**2``
        after ``prepare_derivative_data``. With no weight given: the plain sum of squares of the derivative
        residuals."""
        rng = np.random.default_rng(9)

        def objective(kind, order, weight, z, y):   # the misfit of the library: 1/2 sum (weight * (z - y))**2
            return 0.5 * sum(float(np.sum((np.asarray(omega_FX) * (z_FX - y_FX)) ** 2))     # positionally: z's type
                             for omega_FX, z_FX, y_FX in zip(mode_weights(kind, weight), per_mode(kind, z),
                                                            per_mode(kind, y)))

        for kind in ('probe', 'apply'):
            for order in ((1,), (3,), (1, 2)):
                z_taylor = random_jet(rng, kind, order, (5,))               # the model's output, as the library gives it
                z_derivatives = jets.taylor_to_derivatives(kind, order, z_taylor)
                y_derivatives = random_jet(rng, kind, order, (5,))
                weight_derivatives = random_weight(rng, kind, order, (5,))
                ones = mapped(kind, np.ones_like, weight_derivatives)
                with self.subTest(kind=kind, order=order):
                    wanted = objective(kind, order, weight_derivatives, z_derivatives, y_derivatives)
                    y, weight, validation = jets.prepare_derivative_data(kind, order, y_derivatives, weight_derivatives)
                    self.assertIsNone(validation)
                    self.assertLessEqual(abs(objective(kind, order, weight, z_taylor, y) - wanted), 1e-12 * wanted)
                    # the trap: no weight means ones on the DERIVATIVES
                    wanted = objective(kind, order, ones, z_derivatives, y_derivatives)
                    y, weight, _ = jets.prepare_derivative_data(kind, order, y_derivatives)
                    self.assertLessEqual(abs(objective(kind, order, weight, z_taylor, y) - wanted), 1e-12 * wanted)
                    # and it is NOT the objective with ones on the Taylor coefficients (the test can tell them
                    # apart where some factorial is not 1)
                    if max(order) >= 2:
                        self.assertGreater(abs(objective(kind, order, ones, z_taylor, y) - wanted), 1e-3 * wanted)

    def test_no_weight_returns_the_factorials(self):
        """``k_1! ... k_m!`` per slot, in the form of ``blocks_to_weight`` (size 1 off the jet axes): for apply ``F +
        (1,)``; for probe one mode-leading array ``(d,) + F + (1,) + (1,)``, every mode's factorials: the block weight
        of the two-weight function (``prepare_probe_derivative_data``, ``prepare_apply_derivative_data``), placed,
        which a batch's ``check`` accepts as its block weight (K1 part 4: ``check_weight`` is deleted)."""
        rng = np.random.default_rng(10)
        for order in ((1,), (2,), (5,), (1, 2), (2, 0)):
            for kind in ('probe', 'apply'):
                y = random_jet(rng, kind, order, (4,))
                y_taylor, weight, validation = jets.prepare_derivative_data(kind, order, y)
                with self.subTest(kind=kind, order=order):
                    if kind == 'probe':
                        expected = np.stack([factorials(order)] * D).reshape((D,) + F_of(order) + (1, 1))
                    else:
                        expected = factorials(order).reshape(F_of(order) + (1,))
                    self.assertEqual(weight.shape, expected.shape)
                    self.assertEqual(weight.tolist(), expected.tolist())
                    self.assertEqual(weight.dtype, np.float64)
                    sample = [rng.standard_normal(F_of(order) + (4, N)) for N in SHAPE]
                    prepare = jets.prepare_probe_derivative_data if kind == 'probe' else \
                        jets.prepare_apply_derivative_data
                    _, block, _ = prepare(order, y)
                    self.assertTrue(np.array_equal(jets.blocks_to_weight(kind, order, block, y_taylor), weight))
                    LeastSquaresBatch(kind, order, sample, y_taylor, block_weight=block).check(SHAPE)
                    self.assertIsNone(validation)
                    for a, b in zip(per_mode(kind, y_taylor), per_mode(kind, jets.derivatives_to_taylor(kind, order, y))):
                        self.assertTrue(np.array_equal(a, b))
        # no jets: nothing to convert, and the weight is ones, of the type of z
        y, weight, _ = jets.prepare_derivative_data('probe', (), random_jet(rng, 'probe', (), (4,)))
        self.assertEqual((weight.shape, weight.ravel().tolist()), ((D, 1, 1), [1.0] * D))
        y, weight, _ = jets.prepare_derivative_data('apply', (), random_jet(rng, 'apply', (), (4,)))
        self.assertEqual((weight.shape, float(weight[0])), ((1,), 1.0))

    def test_a_given_weight_and_validation_data_are_converted(self):
        rng = np.random.default_rng(11)
        for kind, order in (('probe', (3,)), ('apply', (3,)), ('probe', (1, 2)), ('apply', (1, 2)), ('entries', ())):
            y, validation = random_jet(rng, kind, order, (4,)), random_jet(rng, kind, order, (2,))
            weight = random_weight(rng, kind, order, (4,))
            y_taylor, weight_taylor, validation_taylor = jets.prepare_derivative_data(kind, order, y, weight, validation)
            with self.subTest(kind=kind, order=order):
                for a, b in zip(mode_weights(kind, weight_taylor),
                                mode_weights(kind, jets.derivative_weight_to_taylor_weight(kind, order, weight))):
                    self.assertTrue(np.array_equal(a, b))
                for a, b in zip(per_mode(kind, validation_taylor),
                                per_mode(kind, jets.derivatives_to_taylor(kind, order, validation))):
                    self.assertTrue(np.array_equal(a, b))
                for a, b in zip(per_mode(kind, y_taylor), per_mode(kind, jets.derivatives_to_taylor(kind, order, y))):
                    self.assertTrue(np.array_equal(a, b))

    def test_the_dtype_is_kept_and_an_unknown_kind_raises(self):
        y32 = np.ones((4, 3), dtype=np.float32)
        y, weight, validation = jets.prepare_derivative_data('apply', (3,), y32, validation=y32)
        self.assertEqual((y.dtype, weight.dtype, validation.dtype), (np.float32,) * 3)
        self.assertEqual(jets.taylor_to_derivatives('apply', (3,), y32).dtype, np.float32)
        self.assertEqual(jets.derivative_weight_to_taylor_weight('apply', (3,), np.ones((4, 1), dtype=np.float32)).dtype,
                         np.float32)
        self.assertEqual(jets.taylor_to_derivatives('apply', (1, 2), np.ones((2, 3), dtype=np.float32)).dtype, np.float32)
        with self.assertRaisesRegex(ValueError, 'unknown sampling kind'):
            jets.prepare_derivative_data('probe_derivatives', (3,), y32)


class TestCheckers(unittest.TestCase):

    def setUp(self):
        rng = np.random.default_rng(12)
        self.rng = rng
        self.W = (7,)
        self.ww = [rng.standard_normal(self.W + (N,)) for N in SHAPE]
        self.pp = [rng.standard_normal(self.W + (N,)) for N in SHAPE]
        self.index = np.stack([rng.integers(0, N, size=self.W) for N in SHAPE])

    def good_sample(self, kind, order, W=None, sizes=None):
        """Input jets of the given jet sizes per mode (default: the box), or an index."""
        W = self.W if W is None else W
        rng = self.rng
        if kind == 'entries':
            return np.stack([rng.integers(0, N, size=W) for N in SHAPE]) if W else np.array([1, 2, 3])
        sizes = [F_of(order)] * D if sizes is None else sizes
        return [rng.standard_normal(tuple(s) + W + (N,)) for s, N in zip(sizes, SHAPE)]

    def good_data(self, kind, order, W=None):
        W = self.W if W is None else W
        if kind == 'probe':
            return [np.zeros(F_of(order) + W + (N,)) for N in SHAPE]
        return np.zeros(F_of(order) + W)

    def assert_raises(self, pattern, function, *args):
        with self.assertRaisesRegex(ValueError, pattern):
            function(*args)

    @staticmethod
    def check_full_weight(kind, order, sample, full, C=()):
        """The batch's ``check`` of a full weight alone (K1 part 4: the rows of the deleted ``check_weight``, re-ruled
        to the full weight's rule: ``z``'s shape, each ``W`` and ``C`` axis 1 or full)."""
        return LeastSquaresBatch(kind, order, sample, full_weight=full).check(SHAPE, C)

    # ------------------------------------------------------------------------------------------ check_sample
    def test_check_sample_passes_every_good_sample(self):
        for kind in ('probe', 'apply', 'entries'):
            for order in (JET_SHAPES if kind != 'entries' else ((),)):
                for W in ((7,), (), (2, 3)):
                    with self.subTest(kind=kind, order=order, W=W):
                        self.assertIsNone(jets.check_sample(kind, order, self.good_sample(kind, order, W), SHAPE))
        mixed = [(3, 2), (1, 1), (2, 3)]                                    # input jet sizes of their own, per mode
        self.assertIsNone(jets.check_sample('probe', (1, 2), self.good_sample('probe', (1, 2), sizes=mixed), SHAPE))
        self.assertIsNone(jets.check_sample('apply', (2,), jets.affine_jet(self.ww, self.pp), SHAPE))
        self.assertIsNone(jets.check_sample('apply', (), tuple(self.ww), list(SHAPE)))      # a tuple, and a list of sizes
        self.assertIsNone(jets.check_sample('entries', (), self.index.astype(np.int32), SHAPE))
        self.assertIsNone(jets.check_sample('apply', (np.int64(2),), jets.affine_jet(self.ww, self.pp), SHAPE))

    def test_check_sample_raises_on_each_wrong_form_of_the_input_jets(self):
        ww = self.ww
        line = list(jets.affine_jet(self.ww, self.pp))
        for kind in ('probe', 'apply'):
            with self.subTest(kind=kind):
                self.assert_raises('one array per mode: expected 3, got 2', jets.check_sample, kind, (), ww[:2], SHAPE)
                self.assert_raises('one array per mode: expected 3, got 4', jets.check_sample, kind, (), ww + ww[:1], SHAPE)
                wrong_size = ww[:2] + [np.zeros((7, 9))]
                self.assert_raises(r'ww\[2\] has the mode size 9; expected N_2 = 6', jets.check_sample, kind, (), wrong_size, SHAPE)
                wrong_stack = [ww[0], np.zeros((8, 5)), ww[2]]
                self.assert_raises(r'ww\[1\] has the sample stack W = \(8,\)', jets.check_sample, kind, (), wrong_stack, SHAPE)
                packed = np.zeros((3, 7, 6))                                    # the uniform layout's packed form
                self.assert_raises('ww must be a tuple or a list', jets.check_sample, kind, (), packed, SHAPE)
                self.assert_raises(r'ww\[0\] has shape \(\): too few axes', jets.check_sample, kind, (), [1.0, ww[1], ww[2]], SHAPE)
                self.assert_raises(r'ww\[0\] must be one array', jets.check_sample, kind, (), [ww[:1], ww[1], ww[2]], SHAPE)
                # too few axes for the jet shape
                self.assert_raises(r'ww\[0\] has shape \(7, 4\): too few axes for the jet shape, which has 2',
                                   jets.check_sample, kind, (1, 2), ww, SHAPE)
                # modes whose W disagree once the jet axes are read: different jet sizes, read with too few jet axes
                mixed = self.good_sample(kind, (2,), sizes=[(3,), (2,), (3,)])
                self.assert_raises(r'ww\[1\] has the sample stack W = \(2, 7\) once its 0 jet axes are read; ww\[0\] has '
                                   r'W = \(3, 7\)', jets.check_sample, kind, (), mixed, SHAPE)
                # a jet axis of size 0
                self.assert_raises(r'ww\[1\] has the jet sizes \(0,\)', jets.check_sample, kind, (2,),
                                   [line[0], line[1][:0], line[2]], SHAPE)
                # the old pair (ww, pp) is not a sample
                self.assert_raises('one array per mode: expected 3, got 2', jets.check_sample, kind, (1,),
                                   (self.ww, self.pp), SHAPE)

    def test_the_trap_of_a_forgotten_jet_shape(self):
        """What the docstrings state: a shape cannot say how many leading axes are jet axes. Input jets that all have
        the same jet sizes, given with no jet shape, pass, their jet axis read as one more sample axis; read with two
        jet axes, a line's second axis is read as a jet axis too, and they pass."""
        line = jets.affine_jet(self.ww, self.pp)                        # (2, 7, N_i)
        self.assertIsNone(jets.check_sample('probe', (), line, SHAPE))
        self.assertIsNone(jets.check_sample('probe', (1, 2), line, SHAPE))
        for checker in (jets.check_sample, jets.check_data):          # the full weight is checked by check_data's rule
            self.assertIn('forgotten jet shape', checker.__doc__)
        y = np.zeros((2, 7))                                            # the jets of the line at (1,), for apply
        self.assertIsNone(jets.check_data('apply', (1,), line, y))
        self.assertIsNone(jets.check_data('apply', (), line, y))        # and with no jet shape: W read as (2, 7)

    def test_check_sample_raises_on_each_wrong_form_of_the_index(self):
        index = self.index
        self.assert_raises(r'index must have shape \(d,\)\+W with d=3', jets.check_sample, 'entries', (), index[:2], SHAPE)
        self.assert_raises(r'index must have shape \(d,\)\+W', jets.check_sample, 'entries', (), np.asarray(3), SHAPE)
        self.assert_raises('index must be an integer array', jets.check_sample, 'entries', (), index.astype(float), SHAPE)
        self.assert_raises('the entries kind has no jets', jets.check_sample, 'entries', (2,), index, SHAPE)
        self.assert_raises('index must be one integer array', jets.check_sample, 'entries', (), (index, self.pp), SHAPE)
        self.assert_raises('index must be one integer array', jets.check_sample, 'entries', (), index.tolist(), SHAPE)

    def test_the_checkers_raise_on_an_unknown_kind_and_a_bad_jet_shape(self):
        for function, args in ((jets.check_sample, (self.ww, SHAPE)), (jets.check_data, (self.ww, np.zeros(7)))):
            with self.subTest(function=function.__name__):
                self.assert_raises('unknown sampling kind', function, 'apply_derivatives', (), *args)
                self.assert_raises('every entry of the jet shape is >= 0', function, 'apply', (-1,), *args)
                for bad in (0, 2, [1], (1.0,), (True,)):
                    with self.assertRaises(TypeError):
                        function('apply', bad, *args)

    # ------------------------------------------------------------------------------------------ check_data
    def test_check_data_passes_every_good_y(self):
        for kind in ('probe', 'apply', 'entries'):
            for order in (JET_SHAPES if kind != 'entries' else ((),)):
                for W in ((7,), (), (2, 3)):
                    with self.subTest(kind=kind, order=order, W=W):
                        sample = self.good_sample(kind, order, W)
                        self.assertIsNone(jets.check_data(kind, order, sample, self.good_data(kind, order, W)))
        self.assertIsNone(jets.check_data('probe', (), self.ww, tuple(self.good_data('probe', ()))))
        # the data are on the full box whatever the input jet sizes
        mixed = self.good_sample('probe', (1, 2), sizes=[(3, 2), (1, 1), (2, 3)])
        self.assertIsNone(jets.check_data('probe', (1, 2), mixed, self.good_data('probe', (1, 2))))

    def test_check_data_raises_on_each_wrong_y(self):
        """The data-space rule (data-metric arc): exactly ``d`` arrays for probe (a tuple, a list, or a mode-leading
        array), each of ``z``'s rank, each axis 1 or ``z``'s size; ``C`` only with ``stack_shape``."""
        line = jets.affine_jet(self.ww, self.pp)                        # F_in = (2,)
        order = (2,)
        good = self.good_data('probe', order)
        self.assert_raises('exactly d = 3 arrays.*got 2 arrays', jets.check_data, 'probe', order, line, good[:2])
        self.assert_raises(r'exactly d = 3 arrays.*got shape \(1, 3, 7, 4\)', jets.check_data, 'probe', order, line,
                           np.zeros((1, 3, 7, 4)))                                       # a mode axis of 1
        self.assert_raises(r'\(mode 0\) has shape \(3, 7, 6\).*\(3, 7, 4\)', jets.check_data, 'probe', order, line,
                           np.zeros((3, 3, 7, 6)))                                       # a padded edge, mode-leading
        wrong_size = good[:2] + [np.zeros((3, 7, 9))]
        self.assert_raises(r'\(mode 2\) has shape \(3, 7, 9\); .* F\+W\+C\+\(N_2,\) = \(3, 7, 6\)',
                           jets.check_data, 'probe', order, line, wrong_size)
        self.assert_raises(r'\(mode 0\) has shape \(7, 4\); .* = \(3, 7, 4\)',
                           jets.check_data, 'probe', order, line, self.good_data('probe', ()))      # no jet axis
        self.assert_raises(r'\(mode 0\) has shape \(2, 7, 4\); .* = \(3, 7, 4\)',                    # the input's
                           jets.check_data, 'probe', order, line, [np.zeros((2, 7, N)) for N in SHAPE])  # sizes, not F
        self.assert_raises(r'\(mode 0\) has shape \(3, 7, 4\); .* = \(7, 4\)',
                           jets.check_data, 'probe', (), self.ww, good)                  # a jet axis with no jets
        wrong_stack = [np.zeros((3, 8, N)) for N in SHAPE]
        self.assert_raises(r'\(mode 0\) has shape \(3, 8, 4\)', jets.check_data, 'probe', order, line, wrong_stack)
        with_C = [np.zeros((3, 7, 2, N)) for N in SHAPE]                            # a stack of base points
        self.assert_raises(r'\(mode 0\) has shape \(3, 7, 2, 4\)', jets.check_data, 'probe', order, line, with_C)
        self.assertIsNone(jets.check_data('probe', order, line, with_C, stack_shape=(2,)))
        self.assert_raises(r'\(mode 0\) has shape \(3, 7, 2, 4\)', jets.check_data, 'probe', order, line, with_C, (3,))
        plane = jets.affine_jet(self.ww, self.pp, self.pp)
        self.assert_raises(r'has shape \(2, 7\); .* F\+W\+C = \(2, 3, 7\)',
                           jets.check_data, 'apply', (1, 2), plane, np.zeros((2, 7)))            # not of the full box
        self.assert_raises(r'has shape \(7,\); .* = \(3, 7\)', jets.check_data, 'apply', order, line, np.zeros(7))
        self.assert_raises(r'has shape \(3, 7\); .* = \(7,\)', jets.check_data, 'apply', (), self.ww, np.zeros((3, 7)))
        self.assert_raises(r'has shape \(3, 8\)', jets.check_data, 'apply', order, line, np.zeros((3, 8)))
        self.assert_raises('is one array, of the type of z; got a list of length 3', jets.check_data, 'apply', order,
                           line, good)
        self.assert_raises(r'has shape \(3, 7\); .* W\+C = \(7,\)', jets.check_data, 'entries', (), self.index,
                           np.zeros((3, 7)))
        self.assert_raises('the entries kind has no jets', jets.check_data, 'entries', order, self.index, np.zeros(7))

    def test_an_object_larger_than_z_where_z_has_a_size_of_one_raises(self):
        """Where ``z``'s axis is 1 (a one-sample batch; the jet axis at ``(0,)``) an object with 3 there raises: a size of
        1 is the object's to broadcast, never ``z``'s."""
        rng = self.rng
        one = [rng.standard_normal((1, N)) for N in SHAPE]                           # W = (1,)
        clipped = [rng.standard_normal((1,) + self.W + (N,)) for N in SHAPE]         # order (0,): F = (1,)
        for label, order, sample, shape in (('W = (1,)', (), one, (3,)), ('order (0,)', (0,), clipped, (3,) + self.W)):
            for kind in ('probe', 'apply'):
                z = [np.zeros(shape + (N,)) for N in SHAPE] if kind == 'probe' else np.zeros(shape)
                good = mapped(kind, lambda a: np.zeros(tuple(1 if n == 3 else n for n in a.shape)), z)
                with self.subTest(case=label, kind=kind):
                    self.assertIsNone(jets.check_data(kind, order, sample, good))
                    self.assertIsNone(self.check_full_weight(kind, order, sample, good))
                    self.assert_raises('has shape', jets.check_data, kind, order, sample, z)
                    self.assert_raises('has shape', self.check_full_weight, kind, order, sample, z)

    def test_check_data_passes_size_1_C_axes_and_refuses_every_other_size_1_axis(self):
        """K1 part 3: ``y`` has ``z``'s shape exactly, but that each ``C`` axis may be 1 (data shared by a stack),
        with one pattern of them across the modes of probe data; a size-1 ``W``, jet or edge axis is refused (the
        cases this test passed before part 3), as are modes whose size-1 ``C`` axes disagree."""
        line = jets.affine_jet(self.ww, self.pp)
        order = (2,)
        for label, kind, y, C in (('apply, shared by C', 'apply', np.zeros((3, 7, 1)), (2,)),
                                  ('apply, per element of C', 'apply', np.zeros((3, 7, 2)), (2,)),
                                  ('probe, shared by C', 'probe', [np.zeros((3, 7, 1, N)) for N in SHAPE], (2,)),
                                  ('probe, mode-leading, every N_i equal', 'probe', np.zeros((D, 3, 7, 1, 4)), (2,)),
                                  ('entries, shared by C', 'entries', np.zeros((7, 1)), (2,))):
            with self.subTest(case=label):
                sample = self.index if kind == 'entries' else line
                if label.startswith('probe, mode-leading'):
                    sample = [w[..., :4] for w in line]
                self.assertIsNone(jets.check_data(kind, () if kind == 'entries' else order, sample, y, C))
        for label, kind, y, C, words in (
                ('apply, constant in W', 'apply', np.zeros((3, 1)), (), 'exactly that shape'),
                ('apply, per slot', 'apply', np.zeros((3, 1, 1)), (2,), 'exactly that shape'),
                ('probe, constant over the edge', 'probe', [np.zeros((3, 7, 1))] * D, (), r'\(mode 0\) has shape'),
                ('probe, a jet axis of 1', 'probe', [np.zeros((1, 7, N)) for N in SHAPE], (), 'of the type of z'),
                ('probe, modes disagreeing in C', 'probe',
                 [np.zeros((3, 7, 1 if i else 2, N)) for i, N in enumerate(SHAPE)], (2,), 'np.broadcast_to'),
                ('entries, one number', 'entries', np.zeros((1,)), (), 'the data y')):
            with self.subTest(case=label):
                sample = self.index if kind == 'entries' else line
                self.assert_raises(words, jets.check_data, kind, () if kind == 'entries' else order, sample, y, C)

    # ------------------------------------------------ the batch's check of the two weights (check_weight deleted, K1)
    def test_the_batch_check_passes_each_good_weight_and_none(self):
        """K1 part 4: what ``check_weight`` passed, re-ruled. The full weight passes at ``z``'s shape and with every
        ``W`` and ``C`` axis 1, with a stack ``C`` and without; the block weight at the block shape; ``None`` for both.
        The old forms of every axis 1 and of the blocks placed by ``blocks_to_weight`` (size 1 off ``F``) pass as a full
        weight exactly when each axis outside ``W`` and ``C`` has ``z``'s size (apply's and entries' placed blocks,
        never probe's, whose edge is 1), and raise otherwise."""
        rng = self.rng
        for kind in ('probe', 'apply', 'entries'):
            for order in (JET_SHAPES if kind != 'entries' else ((),)):
                for C in ((), (2,)):
                    sample = self.good_sample(kind, order)
                    m = len(order) if kind != 'entries' else 0
                    stacks = range(m, m + len(self.W) + len(C))           # the W and C axes of each array
                    z = [np.zeros(F_of(order) + self.W + C + (N,)) for N in SHAPE] if kind == 'probe' else \
                        np.zeros((F_of(order) if kind == 'apply' else ()) + self.W + C)
                    blocks = 0.5 + rng.random(((D,) if kind == 'probe' else ()) + (F_of(order) if kind != 'entries'
                                                                                   else ()))
                    on_stacks = lambda a: np.ones(tuple(1 if k in stacks else n for k, n in enumerate(a.shape)))
                    for label, full in (('z\'s shape', mapped(kind, np.ones_like, z)),
                                        ('every W and C axis 1', mapped(kind, on_stacks, z))):
                        with self.subTest(kind=kind, order=order, C=C, form=label):
                            self.assertIsNone(self.check_full_weight(kind, order, sample, full, C))
                    with self.subTest(kind=kind, order=order, C=C, form='the block weight; None'):
                        self.assertIsNone(LeastSquaresBatch(kind, order, sample, block_weight=blocks).check(SHAPE, C))
                        self.assertIsNone(LeastSquaresBatch(kind, order, sample).check(SHAPE, C))
                    for label, full in (('every axis 1', mapped(kind, lambda a: np.ones((1,) * a.ndim), z)),
                                        ('from its blocks', jets.blocks_to_weight(kind, order, blocks, z))):
                        exact = all(np.shape(a)[k] == np.shape(b)[k]
                                    for a, b in zip(mode_weights(kind, full), mode_weights(kind, z))
                                    for k in range(np.ndim(b)) if k not in stacks)
                        with self.subTest(kind=kind, order=order, C=C, form=label, legal=exact):
                            if exact:
                                self.assertIsNone(self.check_full_weight(kind, order, sample, full, C))
                            else:
                                self.assert_raises('the full weight of the %s kind' % kind, self.check_full_weight,
                                                   kind, order, sample, full, C)

    def test_the_batch_check_raises_on_every_other_full_weight(self):
        """The old table of ``check_weight`` (``d = 3``, ``W = (7,)``, ``n = 3``, ``C = ()``), each weight given to the
        batch as its full weight: two cases are legal (a full form with a ``W`` axis of 1), the other 17 raise, by the
        mode count or by shape (rank, or a size that is neither 1 nor ``z``'s)."""
        n = 3
        cases = [
            ('probe', (n,), np.ones(n + 1), 'a bare per-slot vector', 'count'),
            ('probe', (n,), np.ones((1, n + 1)), 'a mode dimension of 1', 'count'),
            ('probe', (n,), np.ones((D, 1)), 'a jet dimension of 1', 'shape'),
            ('probe', (n,), np.ones(D), 'a bare per-mode vector', 'shape'),
            ('probe', (n,), np.ones((D + 1, n + 1)), 'more rows than modes', 'count'),
            ('probe', (n,), np.ones((n + 1, D)), 'the two axes exchanged', 'count'),
            ('probe', (1, 2), np.ones((D, 3)), 'a weight of (d, n + 1) given for m = 2', 'shape'),
            ('probe', (1, 2), np.ones((D, 3, 2)), 'the jet axes exchanged', 'shape'),
            ('probe', (), np.ones((D, 1)), 'no jets, with a jet axis', 'shape'),
            ('probe', (), np.ones(1), 'no jets, a mode dimension of 1', 'count'),
            ('probe', (), np.ones(()), 'no jets, a number', 'count'),
            ('apply', (n,), np.ones((1, n + 1)), 'a mode dimension of 1', 'shape'),
            ('apply', (n,), np.ones((D, n + 1)), 'a mode axis', 'shape'),
            ('apply', (n,), np.ones(1), 'a jet dimension of 1', 'shape'),
            ('apply', (n,), np.ones(()), 'a number with jets', 'shape'),
            ('apply', (1, 2), np.ones(3), 'one jet axis for two', 'shape'),
            ('apply', (), np.ones(1), 'a vector with no jets: W of 1, legal', None),
            ('entries', (), np.ones(1), 'a vector: W of 1, legal', None),
            ('entries', (), np.ones((1, n + 1)), 'a mode dimension of 1', 'shape'),
        ]
        self.assertEqual(sum(reason is not None for *_, reason in cases), 17)
        for kind, order, weight, what, reason in cases:
            with self.subTest(kind=kind, order=order, what=what):
                sample = self.good_sample(kind, order)
                if reason is None:
                    self.assertIsNone(self.check_full_weight(kind, order, sample, weight))
                    continue
                read = weight.shape[1:] if kind == 'probe' else weight.shape      # probe: mode 0's slice
                shape = str(read).replace('(', r'\(').replace(')', r'\)')
                pattern = ('the full weight of the probe kind has exactly d = 3 arrays' if reason == 'count' else
                           r'the full weight of the %s kind(?: \(mode 0\))? has shape %s; it is of the type of z'
                           % (kind, shape))
                self.assert_raises(pattern, self.check_full_weight, kind, order, sample, weight)
        self.assert_raises('the entries kind has no jets', self.check_full_weight, 'entries', (n,), self.index,
                           np.ones(n + 1))

    def test_the_batch_check_cannot_see_a_transposed_square_full_weight(self):
        """The limit ``check_data``'s docstring states, whose rule the batch's ``check`` applies to the full weight: a
        weight whose axes are given in another order passes when their sizes coincide (apply at ``(2,)`` with ``W =
        (3,)``: ``F + W = (3, 3)``)."""
        sample = [self.rng.standard_normal((3, 3, N)) for N in SHAPE]
        weight = np.arange(1.0, 10.0).reshape(3, 3)
        self.assertIsNone(self.check_full_weight('apply', (2,), sample, weight))
        self.assertIsNone(self.check_full_weight('apply', (2,), sample, weight.T))
        self.assertIn('another order', jets.check_data.__doc__)

    # ------------------------------------------------------------------------------------------ the tier
    def test_no_backend_module_calls_a_checker(self):
        """Checkers, not guarantees: outside ``jets`` itself, no backend module refers to one of the checkers, except
        ``LeastSquaresBatch.check`` in ``fitting.py``, itself a checker built from them (the plan's 2.2, O-29; P14;
        the batch's method since K1); and no backend module calls a batch's ``check``."""
        names = {'check_sample', 'check_data', 'check_weight', 'check_coordinate_scales'}
        backend = pathlib.Path(t3toolbox.__file__).resolve().parent / 'backend'
        files = sorted(backend.glob('*.py'))
        self.assertGreater(len(files), 30)
        for path in files:
            tree = ast.parse(path.read_text(), filename=str(path))
            used = {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)} \
                 | {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)} \
                 | {alias.name for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) for alias in node.names}
            with self.subTest(module=path.name):
                if path.name in ('jets.py', 'data_preparation.py'):          # where they are defined
                    calls = {node.func.id for node in ast.walk(tree)
                             if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)}
                    self.assertEqual(calls & names, set())                   # not even their own modules call them
                elif path.name == 'fitting.py':                              # only inside the batch's check
                    batch_checker = [node for cls in ast.walk(tree)
                                     if isinstance(cls, ast.ClassDef) and cls.name == 'LeastSquaresBatch'
                                     for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == 'check']
                    self.assertEqual(len(batch_checker), 1)
                    inner = {id(n) for f in batch_checker for n in ast.walk(f)}
                    inside = {n.attr for n in ast.walk(tree) if id(n) in inner and isinstance(n, ast.Attribute)}
                    outside = {n.attr for n in ast.walk(tree) if id(n) not in inner and isinstance(n, ast.Attribute)} \
                        | {n.id for n in ast.walk(tree) if id(n) not in inner and isinstance(n, ast.Name)}
                    self.assertEqual(outside & names, set())
                    self.assertEqual(inside & names, {'check_sample', 'check_data'})
                else:
                    self.assertEqual(used & names, set())
                # and nothing in the backend calls a batch's check: a checker, called by the frontend only (round 1)
                calls = {node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, 'id', None)
                         for node in ast.walk(tree) if isinstance(node, ast.Call)}
                self.assertNotIn('check_batch', calls)
                self.assertNotIn('check', calls)

    def test_the_validators_of_pp_are_gone(self):
        """There is no ``pp``: the two validators of the old ``sampling_derivatives`` (deleted in K0) are not in
        ``jets``."""
        for name in ('check_perturbation_vectors', 'check_perturbation_index'):
            self.assertNotIn(name, jets.__all__)
            self.assertFalse(hasattr(jets, name), name)

    def test_every_public_function_has_a_doctest(self):
        for name in jets.__all__:
            with self.subTest(name=name):
                self.assertIn('>>> ', getattr(jets, name).__doc__)
        self.assertIn('>>> ', jets.__doc__)


class TestFrontendReach(unittest.TestCase):

    def test_the_names_of_t3toolbox_fitting(self):
        """The preparation functions and the jet helpers are reachable from ``t3toolbox.fitting`` under their
        backend names. Eighteen are the backend functions themselves. One is the frontend's own function, with the
        backend's name and parameters, which makes a check and calls the backend one: ``rescale_coordinates`` (the
        form of the scales, always). The checkers are not re-exported, and neither are the dual-jet converters: the
        engine's turned form is the backend's (M1, 9.2), so no frontend name takes or returns it."""
        import t3toolbox.backend.data_preparation as data_preparation
        from_jets = ('derivatives_to_taylor', 'taylor_to_derivatives', 'derivative_weight_to_taylor_weight',
                     'prepare_derivative_data', 'data_metric', 'blocks_to_weight', 'affine_jet', 'index_to_one_hot',
                     'derivative_block_weight_to_taylor', 'prepare_probe_derivative_data',
                     'prepare_apply_derivative_data', 'probe_data_metric', 'apply_data_metric', 'entries_data_metric')
        from_preparation = ('data_block_norms', 'equalizing_weight', 'rescale_direction', 't3_unscale_coordinates')
        for module, names in ((jets, from_jets), (data_preparation, from_preparation)):
            for name in names:
                with self.subTest(name=name):
                    self.assertIs(getattr(fitting, name), getattr(module, name))
                    self.assertIn(name, fitting.__all__)
        for module, name in ((data_preparation, 'rescale_coordinates'),):
            with self.subTest(own=name):
                own, backend = getattr(fitting, name), getattr(module, name)
                self.assertIsNot(own, backend)
                self.assertEqual(own.__module__, 't3toolbox.fitting')
                self.assertEqual(list(inspect.signature(own).parameters), list(inspect.signature(backend).parameters))
                self.assertIn(name, fitting.__all__)
        for name in ('probe_jet_to_dual_jet', 'apply_jet_to_dual_jet', 'probe_dual_jet_to_jet', 'apply_dual_jet_to_jet',
                     'check_sample', 'check_data', 'check_weight', 'check_coordinate_scales',
                     'check_perturbation_vectors', 'check_perturbation_index', 'ut3_unscale_coordinates'):
            self.assertNotIn(name, fitting.__all__)
            self.assertFalse(hasattr(fitting, name), name)
        self.assertEqual(len(fitting.__all__), len(set(fitting.__all__)))

    def test_the_input_jet_helpers_are_reachable_from_t3toolbox(self):
        """O-37: ``affine_jet`` and ``index_to_one_hot`` from the top level too, the backend functions themselves."""
        for name in ('affine_jet', 'index_to_one_hot'):
            with self.subTest(name=name):
                self.assertIs(getattr(t3toolbox, name), getattr(jets, name))
                self.assertIn(name, t3toolbox.__all__)
        self.assertEqual(len(t3toolbox.__all__), len(set(t3toolbox.__all__)))


if __name__ == '__main__':
    unittest.main()
