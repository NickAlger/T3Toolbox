# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""``backend.sampling.jets``: the dual jet and derivative data, in the jet shape; and their reach from ``t3toolbox.fitting``
and ``t3toolbox``.

The jet shape ``order = (n_1, ..., n_m)`` is a tuple; the box is ``F = (n_1 + 1, ..., n_m + 1)``; the entries kind
has no jets. The jet shapes tested: ``()``, ``(1,)``, ``(3,)``, ``(1, 2)`` and ``(2, 0)`` (a second variable of
order 0).

1. **The dual jet** (`TestDualJet`): the four converters (``probe_jet_to_dual_jet``, ``apply_jet_to_dual_jet`` and
   their inverses) against their definition written out slot by slot (the two weights, then a flip of every jet
   axis), with a block table asymmetric on every jet axis and a full weight; the round trip; **the pairing identity**,
   with the corner coefficient of the product taken here by explicit loops over multi-indices, a route the functions
   do not take; the inverse at a zero weight (it divides, and raises and warns nothing); the refusals; the dtype;
   with no weight, a view of the jet.
   **The flip** (`TestTheFlip`): ``probe_flip_jet_axes`` and ``apply_flip_jet_axes`` against their definition by
   loops, each its own inverse, the packed form, no cast, the refusals.
2. **The frontend has no dual-jet converter** (M1, 9.2): the engine's flipped form is the backend's. The data metrics
   are tested in ``test_data_metric.py``.
3. **The derivative block weight** (`TestTheDerivativeBlockWeight`): ``derivative_block_weight_to_taylor`` and
   ``prepare_{probe,apply}_derivative_data`` against the factorials written out; the objective on derivatives
   reproduced with a full weight passed as it is; the block weight returned a new floating array, with jets and
   without; with no jets the data come back as given; the forms and the validation data.
4. **Derivative data** (`TestDerivativeData`): the four converters (``probe_`` and ``apply_derivatives_to_taylor``,
   ``probe_`` and ``apply_taylor_to_derivatives``) against mixed partial derivatives of a known polynomial in two
   variables (``numpy.polynomial.polyder`` along each axis), against an analytic function (the probe kind with one
   exponent per coordinate), and against derivatives of the dense tensor's outputs; slot by slot against the
   factorials written out, and the round trip (a probe object given as a list or a tuple comes back a tuple); the
   dtype; the block weight ``k_1! ... k_m!`` when none is given, for apply ``F`` and for probe ``(d,) + F``. The
   entries kind has no jets and no converter. The converters' refusals (`TestTheKindFirstConverters`) and those of
   K1's functions, a ``PackedVectors`` refused everywhere (`TestTheCarriedRefusals`), each with its whole message and
   its fix run.
5. **The module** (`TestTheModule`): the validators of ``pp`` are gone, and so are the kind-switched helpers of
   earlier builds; every public function has an example. (The checkers of a sample and its data are
   :py:mod:`~t3toolbox.backend.sampling.packing`'s, tested in ``tests/test_packing.py``.)
6. **The reach from the frontend** (`TestFrontendReach`): the names of ``t3toolbox.fitting`` and of ``t3toolbox``.

Numerical comparisons are to a tolerance, structural ones exact. numpy only, by the house convention; the functions
under jit are in ``test_dispatch.py``.
"""
import ast
import inspect
import itertools
import math
import pathlib
import re
import unittest
import warnings

import numpy as np

import t3toolbox
import t3toolbox.fitting as fitting
import t3toolbox.uniform_tucker_tensor_train as ut3
import t3toolbox.backend.sampling.apply as bapply
import t3toolbox.backend.sampling.jets as jets
import t3toolbox.backend.sampling.packing as packing
import t3toolbox.backend.sampling.probing as probing
from t3toolbox.backend.optimization.fitting import LeastSquaresBatch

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
TO_TAYLOR = {'probe': jets.probe_derivatives_to_taylor, 'apply': jets.apply_derivatives_to_taylor}
TO_DERIVATIVES = {'probe': jets.probe_taylor_to_derivatives, 'apply': jets.apply_taylor_to_derivatives}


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



_WAYS_OUT = ('packing.unpack_vectors', '.unpack()', 'pass tuple(index)', 'call probe_', 'ut3_unscale_modes',
             't3_unscale_modes', 'np.broadcast_to')
_TWO_WORDS = {'the jet': 'jet', 'the dual jet': 'dual_jet', 'the full weight': 'full_weight',
              'the block weight': 'block_weight', 'the minibatch scale': 'minibatch_scale', 'the index': 'index',
              'the sample': 'sample', 'direction': 'directions',
              'it converts a block weight chosen for derivative': 'block_weight'}


def assert_refused(test, error, words, call):
    """``call`` is refused with ``error``: in ``words`` exactly, or, where the function parses its arguments (B6),
    in its parse's words: the function, the argument named in ``words`` on the first line, and every way out that
    ``words`` names."""
    with test.assertRaises(error) as caught:
        call()
    message = str(caught.exception)
    if message == words:
        return
    head, _, rest = words.partition(': ')
    function = head if re.fullmatch(r'[\w.]+', head) and rest else None
    rest = rest if function else words
    for phrase, name in _TWO_WORDS.items():
        rest = name + rest[len(phrase):] if rest.startswith(phrase + ' ') else rest
    argument = re.match(r'\w+', rest).group(0)
    test.assertRegex(message.split('\n')[0], r'^%s(\w+: )?.*\b%s\b' % (re.escape(function + ': ') if function else '',
                                                                       argument), message)
    for way in _WAYS_OUT:                           # a way out for what it is for: unpack_vectors for one array
        if way in words and (way != 'packing.unpack_vectors' or 'one array (uniform)' in words):
            test.assertIn(way, message)


class TestDualJet(unittest.TestCase):
    """K1 part 3: the four converters (``probe_jet_to_dual_jet``, ``apply_jet_to_dual_jet`` and their inverses), each
    against the definition written out by loops, with a block weight drawn at random (no two slots of a jet axis
    equal: a weight applied after the flip would show) and a full weight with ``W`` and ``K`` axes of 1; sizes distinct
    and coinciding; the pairing law; the round trip; a zero weight; the refusals of the design note's §4.5."""

    CASES = (((2,), (4,), (2,), (5, 6, 7)), ((2, 1), (3,), (), (4, 5)), ((2,), (3,), (3,), (3, 3, 3)),
             ((), (4,), (2,), (5, 6)))                     # (order, W, K, the N_i); the third every size 3, d = n + 1

    def problem(self, rng, order, W, K, Ns):
        F = F_of(order)
        jet = [rng.standard_normal(F + W + K + (N,)) for N in Ns]
        block = 0.5 + rng.random((len(Ns),) + F)
        full = [0.5 + rng.random(F + (1,) * len(W) + (1,) * len(K) + (N,)) for N in Ns]
        return jet, block, full

    def test_the_dual_jet_is_the_weights_then_the_flip(self):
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
                        flipped = tuple(n - t for n, t in zip(order, k))
                        corner = corner + dual[i][flipped] * a[i][k]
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

    def test_no_weight_is_the_flip_alone(self):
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
        from t3toolbox.backend.sampling.packing import pack_vectors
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
            'an apply jet as a tuple': (TypeError, 'jet must be one array', lambda: jets.apply_jet_to_dual_jet((2,), (a,), None,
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


class TestTheFlip(unittest.TestCase):
    """``probe_flip_jet_axes`` and ``apply_flip_jet_axes``: ``flipped[k] = c[order - k]`` on every jet axis, written out
    by a loop over the multi-indices; each its own inverse; no metric and no cast; the probe one on the ragged and the
    packed forms alike (``pack(flip(c)) == flip(pack(c))``, exactly); the refusals."""

    def setUp(self):
        self.rng = np.random.default_rng(11)

    @staticmethod
    def flip_by_loops(array, order):
        m, out = len(order), np.empty(np.shape(array))
        for idx in np.ndindex(np.shape(array)):
            out[idx] = array[corner_minus(order, idx[:m]) + tuple(idx[m:])]
        return out

    def test_the_definition_and_the_involution(self):
        flips = {'probe': jets.probe_flip_jet_axes, 'apply': jets.apply_flip_jet_axes}
        for kind, order, W, extra in CASES:
            if kind == 'entries':                           # no jet axes: nothing to flip, and no function
                continue
            with self.subTest(kind=kind, order=order, W=W, extra=extra):
                c = random_jet(self.rng, kind, order, W, extra)
                flipped = flips[kind](order, c)
                self.assertIsInstance(flipped, tuple if kind == 'probe' else np.ndarray)
                for got, a in zip(per_mode(kind, flipped), per_mode(kind, c)):
                    self.assertTrue(np.array_equal(got, self.flip_by_loops(a, order)))
                for back, a in zip(per_mode(kind, flips[kind](order, flipped)), per_mode(kind, c)):
                    self.assertTrue(np.array_equal(back, a))

    def test_the_packed_form_and_no_cast(self):
        for order in JET_SHAPES:
            with self.subTest(order=order):
                c = [a.astype(np.float32) for a in random_jet(self.rng, 'probe', order, (3,), (2,))]
                packed = jets.probe_flip_jet_axes(order, packing.pack_vectors(c, N=7))
                self.assertTrue(np.array_equal(packed, packing.pack_vectors(jets.probe_flip_jet_axes(order, c), N=7)))
                self.assertEqual(packed.dtype, np.float32)
                self.assertEqual(jets.apply_flip_jet_axes(order, c[0][..., 0]).dtype, np.float32)

    def test_the_refusals(self):
        order = (2,)
        c = random_jet(self.rng, 'probe', order, (3,))
        rows = (
            (TypeError, 'probe_flip_jet_axes: c is a tuple or a list of d arrays (ragged) or one packed array; got a '
                        'PackedVectors (its .unpack() is the ragged form, its .array the packed one)',
             lambda: jets.probe_flip_jet_axes(order, ut3.PackedVectors.pack(c))),
            (TypeError, 'apply_flip_jet_axes: c of the apply kind is one array, never a tuple or a list; got a list '
                        '(for probe data, one array per mode, call probe_flip_jet_axes)',
             lambda: jets.apply_flip_jet_axes(order, c)),
            (ValueError, None, lambda: jets.probe_flip_jet_axes((3,), c)),                  # its F is (3,), not (4,)
            (ValueError, None, lambda: jets.apply_flip_jet_axes((3,), c[0])),
            (TypeError, None, lambda: jets.apply_flip_jet_axes(2, c[0])),                   # an integer is no jet shape
        )
        for exception, words, call in rows:
            with self.subTest(words=words):
                with self.assertRaises(exception) as caught:
                    call()
                if words is not None:                   # the parse's words: the function, the argument, the way out
                    assert_refused(self, exception, words, call)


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
        from t3toolbox.backend.sampling.packing import pack_vectors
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
        derivatives ``a**k_1 b**k_2``, Taylor coefficients ``a**k_1 b**k_2 / (k_1! k_2!)``. The apply kind's one array,
        and the probe kind with one exponent per coordinate of each mode (``F + (Ni,)``)."""
        a, b = 1.7, -0.6
        derivatives = np.array([[a ** t] for t in range(7)])
        taylor = np.array([[a ** t / math.factorial(t)] for t in range(7)])
        self.assertLessEqual(relerr(jets.apply_derivatives_to_taylor((6,), derivatives), taylor), TOL)
        self.assertLessEqual(relerr(jets.apply_taylor_to_derivatives((6,), taylor), derivatives), TOL)
        derivatives = np.array([[a ** k1 * b ** k2 for k2 in range(5)] for k1 in range(4)])
        taylor = np.array([[a ** k1 * b ** k2 / (math.factorial(k1) * math.factorial(k2)) for k2 in range(5)]
                           for k1 in range(4)])
        self.assertLessEqual(relerr(jets.apply_derivatives_to_taylor((3, 4), derivatives), taylor), TOL)
        self.assertLessEqual(relerr(jets.apply_taylor_to_derivatives((3, 4), taylor), derivatives), TOL)
        exponents = [np.linspace(-1.5, 2.0, N) for N in SHAPE]                  # one exponent per coordinate
        derivatives = [np.array([e ** t for t in range(5)]) for e in exponents]                 # F + (Ni,)
        taylor = [np.array([e ** t / math.factorial(t) for t in range(5)]) for e in exponents]
        for i, (got_t, got_d) in enumerate(zip(jets.probe_derivatives_to_taylor((4,), derivatives),
                                               jets.probe_taylor_to_derivatives((4,), taylor))):
            with self.subTest(mode=i):
                self.assertLessEqual(relerr(got_t, taylor[i]), TOL)
                self.assertLessEqual(relerr(got_d, derivatives[i]), TOL)

    def test_against_mixed_partial_derivatives_of_a_polynomial_in_two_variables(self):
        """A known polynomial ``p(s_1, s_2) = sum_k c[k] s_1^k_1 s_2^k_2`` (a matrix of coefficients per sample):
        its mixed partial derivatives at 0 are taken here by ``numpy.polynomial.polynomial.polyder`` along each axis
        in turn, and ``probe_`` or ``apply_taylor_to_derivatives`` of the coefficients must be them;
        ``probe_`` or ``apply_derivatives_to_taylor`` the reverse. For apply and for probe."""
        rng = np.random.default_rng(17)
        order = (3, 2)
        F = F_of(order)
        for kind in ('apply', 'probe'):
            coefficients = random_jet(rng, kind, order, (2,))
            with self.subTest(kind=kind):
                for c_FX, derivatives_FX, taylor_FX in zip(
                        per_mode(kind, coefficients), per_mode(kind, TO_DERIVATIVES[kind](order, coefficients)),
                        per_mode(kind, TO_TAYLOR[kind](order, TO_DERIVATIVES[kind](order, coefficients)))):
                    for k in np.ndindex(*F):
                        mixed = np.polynomial.polynomial.polyder(c_FX, m=k[0], axis=0)
                        mixed = np.polynomial.polynomial.polyder(mixed, m=k[1], axis=1)
                        self.assertLessEqual(relerr(derivatives_FX[k], mixed[0, 0]), TOL)
                    self.assertLessEqual(relerr(taylor_FX, c_FX), TOL)

    def test_against_derivatives_of_the_dense_tensor_s_outputs(self):
        """The library's jets are Taylor coefficients (``dense_probe``, ``dense_apply``). The derivatives of the
        same outputs along ``ww + s pp`` are taken here from an interpolating polynomial, by ``numpy.polynomial``;
        ``probe_`` or ``apply_derivatives_to_taylor`` of them must be the library's jets, and ``probe_`` or
        ``apply_taylor_to_derivatives`` the reverse."""
        rng = np.random.default_rng(6)
        T = rng.standard_normal(SHAPE)
        ww = [rng.standard_normal((3, N)) for N in SHAPE]
        pp = [rng.standard_normal((3, N)) for N in SHAPE]
        along = lambda s: [w + s * p for w, p in zip(ww, pp)]
        order = (3,)                                                # the outputs have degree d = 3 in s (probe: 2)
        apply_derivatives = interpolated_derivatives(lambda s: bapply.dense_apply(T, along(s)), 3, D + 2)
        apply_taylor = bapply.dense_apply(T, jets.affine_jet(ww, pp), order)
        self.assertLessEqual(relerr(jets.apply_derivatives_to_taylor(order, apply_derivatives), apply_taylor), 1e-11)
        self.assertLessEqual(relerr(jets.apply_taylor_to_derivatives(order, apply_taylor), apply_derivatives), 1e-11)
        probe_taylor = probing.dense_probe(T, jets.affine_jet(ww, pp), order)
        probe_derivatives = [interpolated_derivatives(lambda s: probing.dense_probe(T, along(s))[i], 3, D + 2)
                             for i in range(D)]
        converted = jets.probe_derivatives_to_taylor(order, probe_derivatives)
        self.assertEqual(type(converted), tuple)
        for i in range(D):
            self.assertLessEqual(relerr(converted[i][:3], probe_taylor[i][:3]), 1e-11)
            self.assertLessEqual(np.linalg.norm(converted[i][3]), 1e-11 * np.linalg.norm(probe_taylor[i][0]))
            self.assertLessEqual(relerr(jets.probe_taylor_to_derivatives(order, probe_taylor)[i][:3],
                                        probe_derivatives[i][:3]), 1e-11)

    def test_slot_by_slot_and_the_round_trip(self):
        """Slot ``k`` divided (to Taylor) or multiplied (to derivatives) by ``k_1! ... k_m!``, written out with
        ``math.factorial``, at every jet shape and stack; the round trip; with no jets the arrays as given. A probe
        object in a tuple or a list comes back a tuple of ``d`` arrays, the apply kind's one array an array. The
        entries kind has no jets and no converter (its data are given to a fit as they are)."""
        rng = np.random.default_rng(7)
        for kind, order, W, extra in CASES:
            if kind == 'entries':
                continue
            jet = random_jet(rng, kind, order, W, extra)
            for container in ((list, tuple) if kind == 'probe' else (None,)):
                given = jet if container is None else container(jet)
                taylor, derivatives = TO_TAYLOR[kind](order, given), TO_DERIVATIVES[kind](order, given)
                back = TO_DERIVATIVES[kind](order, taylor)
                with self.subTest(kind=kind, order=order, W=W, extra=extra,
                                  container=None if container is None else container.__name__):
                    if kind == 'probe':
                        self.assertEqual((type(taylor), len(taylor)), (tuple, D))
                        self.assertEqual((type(derivatives), len(derivatives)), (tuple, D))
                    else:
                        self.assertIsInstance(taylor, np.ndarray)
                        self.assertIsInstance(derivatives, np.ndarray)
                    for x_FX, taylor_FX, derivatives_FX, back_FX in zip(
                            per_mode(kind, jet), per_mode(kind, taylor), per_mode(kind, derivatives),
                            per_mode(kind, back)):
                        self.assertEqual((taylor_FX.shape, derivatives_FX.shape), (x_FX.shape, x_FX.shape))
                        self.assertLessEqual(relerr(back_FX, x_FX), TOL)
                        if order == ():
                            self.assertTrue(np.array_equal(taylor_FX, x_FX))
                            self.assertTrue(np.array_equal(derivatives_FX, x_FX))
                        for k in (np.ndindex(*F_of(order)) if order else ()):
                            factor = math.prod(math.factorial(k_j) for k_j in k)
                            self.assertLessEqual(relerr(taylor_FX[k], x_FX[k] / factor), TOL)
                            self.assertLessEqual(relerr(derivatives_FX[k], x_FX[k] * factor), TOL)

    def test_no_weight_returns_the_factorials(self):
        """``k_1! ... k_m!`` per slot when no block weight is given: the table ``F`` for apply, ``(d,) + F`` for probe
        (every mode's factorials), which a batch's ``check`` accepts as its block weight; the data divided by the
        factorials slot by slot (written out here, not through the library's converter); with no jets the block
        weight is ones, ``(d,)`` for probe and a 0-d ``1.0`` for apply."""
        rng = np.random.default_rng(10)
        for order in ((1,), (2,), (5,), (1, 2), (2, 0)):
            fact = factorials(order)
            for kind in ('probe', 'apply'):
                y = random_jet(rng, kind, order, (4,))
                prepare = jets.prepare_probe_derivative_data if kind == 'probe' else \
                    jets.prepare_apply_derivative_data
                y_taylor, block, validation = prepare(order, y)
                with self.subTest(kind=kind, order=order):
                    expected = np.stack([fact] * D) if kind == 'probe' else fact
                    self.assertEqual(block.shape, expected.shape)
                    self.assertEqual(block.tolist(), expected.tolist())
                    self.assertEqual(block.dtype, np.float64)
                    sample = [rng.standard_normal(F_of(order) + (4, N)) for N in SHAPE]
                    LeastSquaresBatch(kind, order, sample, y_taylor, block_weight=block).check(SHAPE)
                    self.assertIsNone(validation)
                    for a, b in zip(per_mode(kind, y_taylor), per_mode(kind, y)):
                        for k in np.ndindex(*F_of(order)):
                            self.assertTrue(np.array_equal(a[k], b[k] / fact[k]))
        # no jets: nothing to convert, and the block weight is ones
        _, block, _ = jets.prepare_probe_derivative_data((), random_jet(rng, 'probe', (), (4,)))
        self.assertEqual((block.shape, block.tolist()), ((D,), [1.0] * D))
        _, block, _ = jets.prepare_apply_derivative_data((), random_jet(rng, 'apply', (), (4,)))
        self.assertEqual((block.shape, float(block)), ((), 1.0))

    def test_the_dtype_is_kept(self):
        y32 = np.ones((4, 3), dtype=np.float32)
        y, block, validation = jets.prepare_apply_derivative_data((3,), y32, validation=y32)
        self.assertEqual((y.dtype, block.dtype, validation.dtype), (np.float32,) * 3)
        self.assertEqual(jets.apply_taylor_to_derivatives((3,), y32).dtype, np.float32)
        self.assertEqual(jets.derivative_block_weight_to_taylor((3,), np.ones(4, dtype=np.float32)).dtype, np.float32)
        self.assertEqual(jets.apply_taylor_to_derivatives((1, 2), np.ones((2, 3), dtype=np.float32)).dtype, np.float32)

    def test_the_dtype_of_the_converters_and_an_integer_array_becomes_the_default_float(self):
        """Each array keeps its floating precision (a probe object's modes each their own); an integer array becomes
        one of the default float."""
        for to_taylor, to_derivatives in KIND_FIRST.values():
            for function in (to_taylor, to_derivatives):
                probe = function.__name__.startswith('probe')
                for given, wanted in ((np.float32, np.float32), (np.float64, np.float64), (np.int64, np.float64)):
                    y = ([np.ones((4, 3, N), dtype=given) for N in SHAPE] if probe
                         else np.ones((4, 3), dtype=given))
                    with self.subTest(function=function.__name__, dtype=np.dtype(given).name):
                        out = function((3,), y)
                        self.assertEqual({a.dtype for a in per_mode('probe' if probe else 'apply', out)},
                                         {np.dtype(wanted)})
                if probe:
                    mixed = function((1, 2), [np.ones((2, 3, 4), dtype=np.float32), np.ones((2, 3, 5))])
                    self.assertEqual((mixed[0].dtype, mixed[1].dtype), (np.float32, np.float64))


def same_values(a, b):
    """The same container shape and, leaf by leaf, equal arrays (a fix's result against the call it names)."""
    if isinstance(a, (tuple, list)) or isinstance(b, (tuple, list)):
        return (isinstance(a, (tuple, list)) and isinstance(b, (tuple, list)) and len(a) == len(b)
                and all(same_values(u, v) for u, v in zip(a, b)))
    return np.array_equal(np.asarray(a), np.asarray(b))


KIND_FIRST = {'probe': (jets.probe_derivatives_to_taylor, jets.probe_taylor_to_derivatives),
              'apply': (jets.apply_derivatives_to_taylor, jets.apply_taylor_to_derivatives)}


class TestTheKindFirstConverters(unittest.TestCase):
    """The four kind-first converters, ``probe_derivatives_to_taylor``, ``apply_derivatives_to_taylor``,
    ``probe_taylor_to_derivatives`` and ``apply_taylor_to_derivatives`` (their values against oracles of their own: an
    analytic function written out, the mixed partial derivatives of a polynomial by ``polyder``, the derivatives of the
    dense tensor's outputs by an interpolating polynomial, the factorials slot by slot: ``TestDerivativeData``), and
    every refusal of theirs with its whole message and its named fix run to its end."""

    def test_the_refusals(self):
        """Every refusal of the four converters (``k6/prose_edits.md`` §0, rows J1 to J5 and J7): the exception type and
        the whole message, and each named fix run to its end, against the ragged call it names (equal values). A
        packed probe array with junk in its padding is refused, and the fix, ``unpack_vectors``, gives the clean
        call's values."""
        rng = np.random.default_rng(18)
        order, F = (2,), (3,)
        y = [rng.standard_normal(F + (7, N)) for N in SHAPE]                       # probe data, F + W + (Ni,)
        ya = rng.standard_normal(F + (7,))                                          # apply data, F + W
        packed, pv = packing.pack_vectors(y), ut3.PackedVectors.pack(y)
        junked = packed.copy()
        for i, N in enumerate(SHAPE):
            junked[i, ..., N:] = np.where(np.arange(junked.shape[-1] - N) % 2, 1e3, -1e3)
        unpack = '; for one packed array use packing.unpack_vectors(packed, mode_sizes); got '
        pv_unpack = '; got a PackedVectors (its .unpack() is the ragged form)'
        rows = []                                   # (label, call, exception, words, the fix, the call it names)
        for kind in ('probe', 'apply'):
            for function in KIND_FIRST[kind]:
                name = function.__name__
                data = y if kind == 'probe' else ya
                rows.append(('J7 %s an integer order' % name, lambda f=function, v=data: f(2, v), TypeError,
                             '%s: order is the jet shape, a tuple of maximum orders, one per jet variable (() for '
                             'none, (n,) for one), got 2.' % name, None, None))
                rows.append(('J7 %s a negative order' % name, lambda f=function, v=data: f((-1,), v), ValueError,
                             '%s: every entry of the jet shape is >= 0, got (-1,).' % name, None, None))
                if kind == 'probe':
                    head = '%s: jets is a tuple or a list of d arrays, one per mode' % name
                    rows += [
                        ('J1 %s one packed array' % name, lambda f=function: f(order, packed), TypeError,
                         head + unpack + 'one array (uniform)',
                         lambda f=function: f(order, packing.unpack_vectors(packed, SHAPE)),
                         lambda f=function: f(order, y)),
                        ('J1 %s junk in the padding' % name, lambda f=function: f(order, junked), TypeError,
                         head + unpack + 'one array (uniform)',
                         lambda f=function: f(order, packing.unpack_vectors(junked, SHAPE)),
                         lambda f=function: f(order, y)),
                        ('J1 %s a PackedVectors' % name, lambda f=function: f(order, pv), TypeError, head + pv_unpack,
                         lambda f=function: f(order, pv.unpack()), lambda f=function: f(order, y)),
                        ('J1 %s a number' % name, lambda f=function: f(order, 2.0), TypeError,
                         head + unpack + 'a float', None, None),
                        ('J1 %s a dict' % name, lambda f=function: f(order, dict(enumerate(y))), TypeError,
                         head + unpack + 'a dict', None, None),
                        ('J2 %s no mode' % name, lambda f=function: f(order, ()), ValueError,
                         '%s: jets has no mode (an empty tuple)' % name, None, None),
                        ('J3 %s a size-1 jet axis' % name, lambda f=function: f(order, [y[0], y[1][:1], y[2]]),
                         ValueError, '%s: jets (mode 1) has shape (1, 7, 5); it leads with the jet axes F = (3,) '
                         'exactly, then has a mode edge' % name, None, None),
                        ('J3 %s no mode axis' % name, lambda f=function: f(order, [y[0], y[1], y[2][:, 0, 0]]),
                         ValueError, '%s: jets (mode 2) has shape (3,); it leads with the jet axes F = (3,) exactly, '
                         'then has a mode edge' % name, None, None),
                    ]
                else:
                    twin = name.replace('apply', 'probe', 1)
                    twin_function = getattr(jets, twin)
                    for label, value, given in (('a list (probe data)', y, 'list'), ('a tuple', tuple(y), 'tuple'),
                                                ('a PackedVectors', pv, 'PackedVectors')):
                        rows.append(('J4 %s %s' % (name, label), lambda f=function, v=value: f(order, v), TypeError,
                                     '%s: jets of the apply kind is one array, never a tuple or a list; got a %s (for '
                                     'probe data, one array per mode, call %s%s)'
                                     % (name, given, twin, ' on its .unpack()' if given == 'PackedVectors' else ''),
                                     lambda t=twin_function, v=value, g=given:
                                     t(order, v.unpack() if g == 'PackedVectors' else v),
                                     lambda t=twin_function: t(order, y)))
                    rows.append(('J5 %s a size-1 jet axis' % name, lambda f=function: f(order, ya[:1]), ValueError,
                                 '%s: jets has shape (1, 7); it leads with the jet axes F = (3,) exactly' % name,
                                 None, None))
        for label, call, error, words, fix, reference in rows:
            with self.subTest(row=label):
                assert_refused(self, error, words, call)
                if fix is not None:
                    self.assertTrue(same_values(fix(), reference()))


class TestTheCarriedRefusals(unittest.TestCase):
    """K1's functions in ``packing``'s words, and a ``PackedVectors`` refused by every public function of the module
    (``k6/prose_edits.md`` §0, rows C1 to C8): the exception type and the whole message, and each named fix run to its
    end against the call it names (equal values). The probe converters name ``unpack_vectors`` for one packed array
    and a ``PackedVectors``' ``.unpack()``; the apply and entries faces name their probe twin; the functions that take
    both forms (``probe_data_metric``, ``affine_jet``) name a ``PackedVectors``' ``.unpack()`` (K7: they hold no
    masks, so its ``.array``, whose padding may hold anything, is not a fix), and the full weight of a packed ``r``
    states that its padding must be finite."""

    def rows(self):
        rng = np.random.default_rng(40)
        order, F = (2,), (3,)
        y = [rng.standard_normal(F + (7, N)) for N in SHAPE]                       # probe data, F + W + (Ni,)
        ya = rng.standard_normal(F + (7,))                                          # apply data, F + W
        full = [np.ones(F + (1, N)) for N in SHAPE]                                 # a full weight, a W of 1
        ww = [rng.standard_normal((7, N)) for N in SHAPE]
        packed, pv = packing.pack_vectors(y), ut3.PackedVectors.pack(y)
        unpack = '; for one packed array use packing.unpack_vectors(packed, mode_sizes); got one array (uniform)'
        pv_unpack = '; got a PackedVectors (its .unpack() is the ragged form)'
        rows = []                                   # (label, call, exception, words, the fix, the call it names)
        # C1: the probe dual-jet converters and the probe preparation, the ragged form only
        for name, what, f in (('probe_jet_to_dual_jet', 'the jet',
                               lambda v: jets.probe_jet_to_dual_jet(order, v, None, None)),
                              ('probe_dual_jet_to_jet', 'the dual jet',
                               lambda v: jets.probe_dual_jet_to_jet(order, v, None, None)),
                              ('prepare_probe_derivative_data', 'y',
                               lambda v: jets.prepare_probe_derivative_data(order, v)),
                              ('prepare_probe_derivative_data', 'validation',
                               lambda v: jets.prepare_probe_derivative_data(order, y, None, v))):
            head = '%s: %s is a tuple or a list of d arrays, one per mode' % (name, what)
            rows += [
                ('C1 %s %s packed' % (name, what), lambda f=f: f(packed), TypeError, head + unpack,
                 lambda f=f: f(packing.unpack_vectors(packed, SHAPE)), lambda f=f: f(y)),
                ('C1 %s %s a PackedVectors' % (name, what), lambda f=f: f(pv), TypeError, head + pv_unpack,
                 lambda f=f: f(pv.unpack()), lambda f=f: f(y)),
            ]
        # C2: the full weight of the probe dual-jet converters
        for name, f in (('probe_jet_to_dual_jet', lambda w: jets.probe_jet_to_dual_jet(order, y, None, w)),
                        ('probe_dual_jet_to_jet', lambda w: jets.probe_dual_jet_to_jet(order, y, None, w))):
            what = 'the jet' if name == 'probe_jet_to_dual_jet' else 'the dual jet'
            head = '%s: the full weight is in the form of %s, a tuple or a list of d = 3 arrays' % (name, what)
            rows += [
                ('C2 %s the full weight packed' % name, lambda f=f: f(packing.pack_vectors(full)), TypeError,
                 head + unpack, lambda f=f: f(packing.unpack_vectors(packing.pack_vectors(full), SHAPE)),
                 lambda f=f: f(full)),
                ('C2 %s the full weight a PackedVectors' % name, lambda f=f: f(ut3.PackedVectors.pack(full)),
                 TypeError, head + pv_unpack, lambda f=f: f(ut3.PackedVectors.pack(full).unpack()),
                 lambda f=f: f(full)),
            ]
        # C3, C4: the probe metric takes both forms; a PackedVectors is told its .unpack()
        metric = lambda r, w=None: jets.probe_data_metric(order, r, None, w, None)
        rows += [
            ('C3 probe_data_metric r a PackedVectors', lambda: metric(pv), TypeError,
             'probe_data_metric: r is a tuple or a list of d arrays (ragged) or one packed array' + pv_unpack,
             lambda: metric(pv.unpack()), lambda: metric(y)),
            ('C4 probe_data_metric ragged r, the full weight a PackedVectors',
             lambda: metric(y, ut3.PackedVectors.pack(full)), TypeError,
             'probe_data_metric: the full weight is in the form of r, a tuple or a list of d = 3 arrays' + pv_unpack,
             lambda: metric(y, ut3.PackedVectors.pack(full).unpack()), lambda: metric(y, full)),
            ('C4 probe_data_metric ragged r, the full weight packed (the words of before)',
             lambda: metric(y, packing.pack_vectors(full)), TypeError,
             'probe_data_metric: the full weight is in the form of r, a tuple or a list of d = 3 arrays; pack both, or '
             'neither', None, None),
            ('C4 probe_data_metric packed r, the full weight a PackedVectors',
             lambda: metric(packed, ut3.PackedVectors.pack(full)), TypeError,
             'probe_data_metric: the full weight is in the form of r, one packed array; got a PackedVectors (its '
             '.array is the packed array, whose padding must be finite: this function holds no masks)',
             lambda: metric(packed, ut3.PackedVectors.pack(full).array),
             lambda: metric(packed, packing.pack_vectors(full))),
        ]
        # C5: the apply and entries faces of K1, given probe data (a tuple, a PackedVectors): the probe twin named
        for name, kind, what, f, twin in (
                ('apply_data_metric', 'apply', 'r', lambda v: jets.apply_data_metric(order, v, None, None, None),
                 lambda v: jets.probe_data_metric(order, v, None, None, None)),
                ('entries_data_metric', 'entries', 'r', lambda v: jets.entries_data_metric(v, None, None, None),
                 lambda v: jets.probe_data_metric((), v, None, None, None)),
                ('apply_jet_to_dual_jet', 'apply', 'the jet',
                 lambda v: jets.apply_jet_to_dual_jet(order, v, None, None),
                 lambda v: jets.probe_jet_to_dual_jet(order, v, None, None)),
                ('apply_dual_jet_to_jet', 'apply', 'the dual jet',
                 lambda v: jets.apply_dual_jet_to_jet(order, v, None, None),
                 lambda v: jets.probe_dual_jet_to_jet(order, v, None, None)),
                ('prepare_apply_derivative_data', 'apply', 'y', lambda v: jets.prepare_apply_derivative_data(order, v),
                 lambda v: jets.prepare_probe_derivative_data(order, v))):
            data = y if kind == 'apply' else [a[0] for a in y]                      # entries: no jet axes
            twin_name = name.replace(kind, 'probe', 1) if kind == 'apply' else 'probe_data_metric'
            for label, value, given in (('a tuple', tuple(data), 'tuple'),
                                        ('a PackedVectors', ut3.PackedVectors.pack(data), 'PackedVectors')):
                pv_given = given == 'PackedVectors'
                rows.append(('C5 %s %s %s' % (name, what, label), lambda f=f, v=value: f(v), TypeError,
                             '%s: %s of the %s kind is one array, never a tuple or a list; got a %s (for probe data, '
                             'one array per mode, call %s%s)'
                             % (name, what, kind, given, twin_name, ' on its .unpack()' if pv_given else ''),
                             lambda t=twin, v=value, p=pv_given: t(v.unpack() if p else v),
                             lambda t=twin, v=data: t(v)))
        rows.append(('C5 apply_data_metric the full weight a PackedVectors',
                     lambda: jets.apply_data_metric(order, ya, None, pv, None), TypeError,
                     'apply_data_metric: the full weight of the apply kind is one array, never a tuple or a list; got '
                     'a PackedVectors (for probe data, one array per mode, call probe_data_metric on its .unpack())',
                     None, None))
        # C7: the block weight, one array, refuses a PackedVectors as it refuses a tuple
        blocks = ut3.PackedVectors.pack([np.ones(3)] * 3)
        for name, f, shape in (('probe_data_metric', lambda b: jets.probe_data_metric(order, y, b, None, None),
                                (3, 3)),
                               ('apply_data_metric', lambda b: jets.apply_data_metric(order, ya, b, None, None), (3,)),
                               ('prepare_apply_derivative_data',
                                lambda b: jets.prepare_apply_derivative_data(order, ya, b), (3,))):
            rows.append(('C7 %s the block weight a PackedVectors' % name, lambda f=f: f(blocks), TypeError,
                         '%s: the block weight is one array of the block shape %s (a number for entries), the same on '
                         'both layouts, never a tuple or a list; got a PackedVectors' % (name, shape), None, None))
        rows.append(('C7 derivative_block_weight_to_taylor a PackedVectors',
                     lambda: jets.derivative_block_weight_to_taylor(order, blocks), TypeError,
                     'derivative_block_weight_to_taylor: it converts a block weight chosen for derivative residuals, '
                     'one array, (d,)+F or F; got a PackedVectors (with no weight, prepare_probe_derivative_data and '
                     'prepare_apply_derivative_data return the k! table)',
                     lambda: jets.prepare_apply_derivative_data(order, ya)[1], lambda: factorials(order)))
        # C8: affine_jet takes both forms; a PackedVectors, in either place, is told its .unpack()
        pw = ut3.PackedVectors.pack(ww)
        rows += [
            ('C8 affine_jet ww a PackedVectors', lambda: jets.affine_jet(pw, ww), TypeError,
             'affine_jet: ww is a tuple or a list of d arrays (ragged) or one packed array' + pv_unpack,
             lambda: jets.affine_jet(pw.unpack(), ww), lambda: jets.affine_jet(ww, ww)),
            ('C8 affine_jet a direction a PackedVectors', lambda: jets.affine_jet(ww, pw), TypeError,
             'affine_jet: direction 0 is a tuple or a list of d arrays (ragged) or one packed array' + pv_unpack,
             lambda: jets.affine_jet(ww, pw.unpack()), lambda: jets.affine_jet(ww, ww)),
            ('C8 affine_jet no direction, ww a PackedVectors', lambda: jets.affine_jet(pw), TypeError,
             'affine_jet: ww is a tuple or a list of d arrays (ragged) or one packed array' + pv_unpack,
             lambda: jets.affine_jet(pw.unpack()), lambda: jets.affine_jet(ww)),
        ]
        return rows

    def test_every_refusal_with_its_words_and_its_fix(self):
        for label, call, error, words, fix, reference in self.rows():
            with self.subTest(row=label):
                assert_refused(self, error, words, call)
                if fix is not None:
                    self.assertTrue(same_values(fix(), reference()))

class TestTheModule(unittest.TestCase):

    def test_the_validators_of_pp_are_gone(self):
        """There is no ``pp``: the two validators of the old ``sampling_derivatives`` (deleted in K0) are not in
        ``jets``."""
        for name in ('check_perturbation_vectors', 'check_perturbation_index'):
            self.assertNotIn(name, jets.__all__)
            self.assertFalse(hasattr(jets, name), name)

    def test_the_kind_switched_helpers_are_gone(self):
        """The kind is in the name of every function that depends on it: the five kind-switched helpers of earlier
        builds (two converters here, three in ``data_preparation``, all re-exported by ``t3toolbox.fitting``) are in
        no module, nor are the private helpers that read a ``kind``; the four converters are in ``__all__``."""
        import t3toolbox.backend.sampling.data_preparation as data_preparation
        for name in ('probe_derivatives_to_taylor', 'apply_derivatives_to_taylor', 'probe_taylor_to_derivatives',
                     'apply_taylor_to_derivatives'):
            self.assertIn(name, jets.__all__)
        for module in (jets, data_preparation, fitting):
            for name in ('derivatives_to_taylor', 'taylor_to_derivatives', 'data_block_norms', 'rescale_direction',
                         'rescale_modes'):
                with self.subTest(module=module.__name__, name=name):
                    self.assertNotIn(name, module.__all__)
                    self.assertFalse(hasattr(module, name))
        for name in ('_require_kind', '_kind_and_order', '_KINDS', '_arrays', '_of_type_of_z', '_scale_slots'):
            with self.subTest(module='t3toolbox.backend.sampling.jets', name=name):
                self.assertFalse(hasattr(jets, name))

    def test_every_public_function_has_a_doctest(self):
        for name in jets.__all__:
            with self.subTest(name=name):
                self.assertIn('>>> ', getattr(jets, name).__doc__)
        self.assertIn('>>> ', jets.__doc__)


class TestFrontendReach(unittest.TestCase):

    def test_the_names_of_t3toolbox_fitting(self):
        """The preparation functions and the jet helpers whose names carry no kind are reachable from
        ``t3toolbox.fitting`` under their backend names, the backend functions themselves (the kind-first ones are the
        next test's). The checkers are not re-exported, and neither are the dual-jet converters: the engine's flipped
        form is the backend's (M1, 9.2), so no frontend name takes or returns it. Nor are the kind-switched helpers of
        earlier builds, which are gone."""
        import t3toolbox.backend.sampling.data_preparation as data_preparation
        from_jets = ('affine_jet', 'index_to_one_hot', 'derivative_block_weight_to_taylor',
                     'prepare_probe_derivative_data', 'prepare_apply_derivative_data', 'probe_data_metric',
                     'apply_data_metric', 'entries_data_metric')
        from_preparation = ('equalizing_weight', 't3_unscale_modes')
        for module, names in ((jets, from_jets), (data_preparation, from_preparation)):
            for name in names:
                with self.subTest(name=name):
                    self.assertIs(getattr(fitting, name), getattr(module, name))
                    self.assertIn(name, fitting.__all__)
        for name in ('probe_jet_to_dual_jet', 'apply_jet_to_dual_jet', 'probe_dual_jet_to_jet', 'apply_dual_jet_to_jet',
                     'check_sample', 'check_data', 'check_weight', 'check_mode_scales',
                     'check_perturbation_vectors', 'check_perturbation_index', 'ut3_unscale_modes',
                     'data_metric', 'blocks_to_weight', 'derivative_weight_to_taylor_weight',    # the one-weight functions, gone
                     'prepare_derivative_data',
                     'derivatives_to_taylor', 'taylor_to_derivatives', 'data_block_norms', 'rescale_direction',
                     'rescale_modes'):                                         # the kind-switched ones, gone
            self.assertNotIn(name, fitting.__all__)
            self.assertFalse(hasattr(fitting, name), name)
        self.assertEqual(len(fitting.__all__), len(set(fitting.__all__)))

    def test_the_kind_first_names_of_t3toolbox_fitting(self):
        """The kind-first names are reachable from ``t3toolbox.fitting``: nine are the backend functions themselves, and
        two, ``probe_rescale_modes`` and ``apply_rescale_modes``, are the frontend's own, with the backend's
        names and parameters (they check the scales, then call the backend's). Each is in its module's ``__all__``."""
        import t3toolbox.backend.sampling.data_preparation as data_preparation
        from_jets = ('probe_derivatives_to_taylor', 'apply_derivatives_to_taylor', 'probe_taylor_to_derivatives',
                     'apply_taylor_to_derivatives')
        from_preparation = ('probe_data_block_norms', 'apply_data_block_norms', 'entries_data_block_norms',
                            'probe_rescale_direction', 'apply_rescale_direction')
        for module, names in ((jets, from_jets), (data_preparation, from_preparation)):
            for name in names:
                with self.subTest(name=name):
                    self.assertIs(getattr(fitting, name), getattr(module, name))
                    self.assertIn(name, fitting.__all__)
                    self.assertIn(name, module.__all__)
        for name in ('probe_rescale_modes', 'apply_rescale_modes'):
            with self.subTest(own=name):
                own, backend = getattr(fitting, name), getattr(data_preparation, name)
                self.assertIsNot(own, backend)
                self.assertEqual(own.__module__, 't3toolbox.fitting')
                self.assertEqual(list(inspect.signature(own).parameters), list(inspect.signature(backend).parameters))
                self.assertIn(name, fitting.__all__)
                self.assertIn(name, data_preparation.__all__)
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
