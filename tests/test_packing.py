# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""The two forms of a per-mode object (``backend/sampling/packing.py``, K2 of the packing arc).

Each test is checked against something other than the function under test: index loops (the packers and unpackers),
the old checkers' rejection tables written out row by row with their exception types and words (the checkers), the
sampling engine on a ragged frame (the rule of the data and the full weight: an independent statement of it until K5),
and the frontend objects' own ``stack_shape`` (``frame_stack_shape``). Also here: ``RaggedOrUniform``'s behaviour on the
joiners of ``common`` and on ``jets.affine_jet`` (a tuple for a sequence, one form throughout).
"""
import ast
import collections
import inspect
import pathlib
import unittest

import numpy as np

import t3toolbox
import t3toolbox.backend.base.common as common
import t3toolbox.backend.sampling.jets as jets
import t3toolbox.backend.sampling.packing as packing
import t3toolbox.backend.sampling.sampling_variables as sv
import t3toolbox.manifold as t3m
import t3toolbox.tucker_tensor_train as t3
import t3toolbox.uniform_tangent_vectors as ubv
import t3toolbox.uniform_tucker_tensor_train as ut3


try:
    import jax
    import jax.numpy as jnp
except ImportError:                                     # pragma: no cover
    jax = None

SHAPE = (4, 5, 6)
D = len(SHAPE)


class Shaped:
    """Not an array, with a ``shape`` attribute that is not its array's (numpy's ``np.shape`` reads the attribute)."""
    def __init__(self, shape):
        self.shape = shape


def packed_by_loops(vectors, N, len_P):
    """The packed array written slot by slot into zeros: the oracle of ``pack_vectors``."""
    F_in = tuple(max(np.shape(v)[j] for v in vectors) for j in range(len_P))
    lead = np.shape(vectors[0])[len_P:-1]
    dtype = np.result_type(*vectors)
    out = np.zeros((len(vectors),) + F_in + lead + (N,), dtype=dtype)
    for i, v in enumerate(vectors):
        for k in np.ndindex(*np.shape(v)):
            out[(i,) + k] = v[k]
    return out


class TestFormOf(unittest.TestCase):

    def test_the_container_is_the_form(self):
        Pair = collections.namedtuple('Pair', 'a b')
        for value in ((), [np.ones(4)], (np.ones(4), np.ones(5)), Pair(np.ones(4), np.ones(5))):
            with self.subTest(value=type(value).__name__):
                self.assertEqual('ragged', packing.form_of(value))
        for value in (np.zeros(()), np.zeros(3), np.zeros((2, 3, 4))):
            with self.subTest(ndim=value.ndim):
                self.assertEqual('uniform', packing.form_of(value))

    def test_anything_else_raises_a_type_error(self):
        for value in ((w for w in [np.ones(3)]), 3, 3.0, np.float64(1.0), None, 'ab', {'a': 1}, range(3), Shaped((3,))):
            with self.subTest(value=type(value).__name__):
                with self.assertRaisesRegex(TypeError, 'form_of: a per-mode object is a tuple or a list'):
                    packing.form_of(value)

    @unittest.skipIf(jax is None, 'jax')
    def test_jax_and_a_traced_array_are_packed(self):
        self.assertEqual('uniform', packing.form_of(jnp.zeros((2, 3))))
        seen = []
        jax.jit(lambda a: (seen.append(packing.form_of(a)), a)[1])(jnp.zeros(3))
        self.assertEqual(['uniform'], seen)


class TestNeitherForm(unittest.TestCase):
    """B1: an object of neither form, to every public function that takes a per-mode object, is a ``TypeError`` in the
    function's own words, ending with what it got; ``form_of`` is never named."""

    def test_each_function_refuses_it_in_its_own_words(self):
        ww = [np.zeros((7, N)) for N in SHAPE]
        index = tuple(np.zeros(7, dtype=int) for _ in SHAPE)
        calls = {
            'pack_vectors': lambda v: packing.pack_vectors(v),
            'unpack_vectors': lambda v: packing.unpack_vectors(v, SHAPE),
            'pack_index': lambda v: packing.pack_index(v),
            'unpack_index': lambda v: packing.unpack_index(v),
            'check_vectors': lambda v: packing.check_vectors(v, (), SHAPE),
            'check_index': lambda v: packing.check_index(v, SHAPE),
            'check_probe_data y': lambda v: packing.check_probe_data(v, ww, ()),
            'check_probe_data sample': lambda v: packing.check_probe_data([np.zeros((7, N)) for N in SHAPE], v, ()),
            'check_apply_data sample': lambda v: packing.check_apply_data(np.zeros(7), v, ()),
            'check_entries_data index': lambda v: packing.check_entries_data(np.zeros(7), v),
            'check_probe_full_weight': lambda v: packing.check_probe_full_weight(v, ww, ()),
            'check_apply_full_weight sample': lambda v: packing.check_apply_full_weight(np.ones(1), v, ()),
            'check_entries_full_weight index': lambda v: packing.check_entries_full_weight(np.ones(1), v),
        }
        self.assertIsNotNone(index)
        for name, call in calls.items():
            for value in (None, (w for w in ww), {'a': 1}, range(3), 3.0):
                if name.startswith('unpack') and isinstance(value, float):
                    continue                                    # a number is a 0-d array: refused by its shape
                with self.subTest(function=name, given=type(value).__name__):
                    with self.assertRaises(TypeError) as caught:
                        call(value)
                    message = str(caught.exception)
                    self.assertNotIn('form_of', message)
                    self.assertTrue(message.startswith(name.split()[0] + ': '), message)
                    self.assertIn(' got ', message)


class TestPackVectors(unittest.TestCase):

    def setUp(self):
        self.rng = np.random.default_rng(0)

    def test_against_loops(self):
        rng = self.rng
        cases = {
            'len_P 0, W (3,)': ([rng.standard_normal((3, N)) for N in SHAPE], None, 0),
            'len_P 0, N wider': ([rng.standard_normal((3, N)) for N in SHAPE], 9, 0),
            'd = 1': ([rng.standard_normal((2, 4))], None, 0),
            'W = ()': ([rng.standard_normal(N) for N in SHAPE], None, 0),
            'a C axis': ([rng.standard_normal((3, 2, N)) for N in SHAPE], None, 0),
            'a mode of width 0': ([rng.standard_normal((3, 0)), rng.standard_normal((3, 5))], None, 0),
            'len_P 1, sizes by mode': ([rng.standard_normal((2, 3, 4)), rng.standard_normal((1, 3, 5))], None, 1),
            'len_P 2, sizes by mode': ([rng.standard_normal((2, 1, 3, 4)), rng.standard_normal((1, 3, 3, 5))], 7, 2),
            'float32 with float64': ([rng.standard_normal((3, 4)).astype(np.float32), rng.standard_normal((3, 5))],
                                     None, 0),
        }
        for label, (vectors, N, len_P) in cases.items():
            with self.subTest(case=label):
                got = packing.pack_vectors(vectors, N, len_P)
                want = packed_by_loops(vectors, max(np.shape(v)[-1] for v in vectors) if N is None else N, len_P)
                self.assertEqual(want.shape, got.shape)
                self.assertEqual(want.dtype, got.dtype)
                self.assertTrue(np.array_equal(want, got))

    def test_every_padded_slot_is_exactly_plus_zero(self):
        vectors = [np.full((2, 3, 4), -1.0), np.full((1, 3, 6), -1.0)]
        got = packing.pack_vectors(vectors, 8, 1)
        real = packed_by_loops([np.ones_like(v) for v in vectors], 8, 1).astype(bool)
        self.assertTrue(np.all(got[real] == -1.0))
        self.assertTrue(np.all(got[~real] == 0.0) and not np.signbit(got[~real]).any())

    def test_a_new_array(self):
        for vectors in ([np.arange(4.0)], [np.ones((2, 4)), np.ones((2, 4))]):
            with self.subTest(d=len(vectors)):
                before = [v.copy() for v in vectors]
                packing.pack_vectors(vectors)[...] = -7.0
                self.assertTrue(all(np.array_equal(a, b) for a, b in zip(vectors, before)))

    @unittest.skipIf(jax is None, 'jax')
    def test_jax_in_jax_out_and_under_jit(self):
        self.assertTrue(common.is_jax_ndarray(packing.pack_vectors([jnp.ones((3, 4)), np.ones((3, 5))])))
        out = jax.jit(lambda a, b: packing.pack_vectors([a, b], N=7, len_P=1))(jnp.ones((2, 3, 4)), jnp.ones((1, 3, 5)))
        self.assertEqual((2, 2, 3, 7), out.shape)
        want = packed_by_loops([np.ones((2, 3, 4)), np.ones((1, 3, 5))], 7, 1)
        self.assertTrue(np.array_equal(np.asarray(out), want))

    def test_refusals(self):
        ww = [np.ones((3, N)) for N in SHAPE]
        rows = [
            ('an array', TypeError, r'pack_vectors: vectors must be a tuple or a list.*got one array',
             lambda: packing.pack_vectors(np.ones((3, 4)))),
            ('no mode', ValueError, 'has no mode', lambda: packing.pack_vectors([])),
            ('N a float', TypeError, 'N is an integer', lambda: packing.pack_vectors(ww, N=6.0)),
            ('N a bool', TypeError, 'N is an integer', lambda: packing.pack_vectors(ww, N=True)),
            ('len_P a bool', TypeError, 'len_P is an integer', lambda: packing.pack_vectors(ww, len_P=True)),
            ('len_P negative', ValueError, 'len_P is the number of leading jet axes', lambda: packing.pack_vectors(
                ww, len_P=-1)),
            ('too few axes', ValueError, r'vectors\[0\] has shape \(3, 4\): 2 axes, where its pattern needs at least 3',
             lambda: packing.pack_vectors(ww, len_P=2)),
            ('leads disagree', ValueError, r'vectors\[1\] and vectors\[0\] disagree on stack',
             lambda: packing.pack_vectors([np.ones((3, 4)), np.ones((1, 5))])),
            ('N below a width', ValueError, r'N = 5 is below the width of vectors\[2\], 6',
             lambda: packing.pack_vectors(ww, N=5)),
            ('a list member', TypeError, r'vectors\[0\] must be one array', lambda: packing.pack_vectors([[1.0, 2.0]])),
            ('a member with its own shape', TypeError, r'vectors\[0\] must be one array',
             lambda: packing.pack_vectors([Shaped((3, 4))])),
            ('a number member (no edge)', ValueError, r'vectors\[0\] has shape \(\): 0 axes',
             lambda: packing.pack_vectors([1.0, 2.0])),
            ('a numpy number member', ValueError, r'vectors\[0\] has shape \(\): 0 axes',
             lambda: packing.pack_vectors([np.float64(1.0)])),
        ]
        for label, error, words, call in rows:
            with self.subTest(case=label):
                with self.assertRaisesRegex(error, words):
                    call()


class TestUnpackVectors(unittest.TestCase):

    def setUp(self):
        self.rng = np.random.default_rng(1)

    def test_against_loops_and_the_round_trip(self):
        rng = self.rng
        for label, vectors in (('F, W, C', [rng.standard_normal((3, 2, 2, N)) for N in SHAPE]),
                               ('W = ()', [rng.standard_normal(N) for N in SHAPE]),
                               ('a width of 0', [rng.standard_normal((2, 0)), rng.standard_normal((2, 3))])):
            sizes = tuple(np.shape(v)[-1] for v in vectors)
            packed = packed_by_loops(vectors, 8, 0)
            with self.subTest(case=label):
                back = packing.unpack_vectors(packed, sizes)
                self.assertIsInstance(back, tuple)
                for i, (a, v) in enumerate(zip(back, vectors)):
                    self.assertTrue(np.array_equal(a, packed[i, ..., :sizes[i]]))
                    self.assertTrue(np.array_equal(a, v))
                    self.assertTrue(np.shares_memory(a, packed) or a.size == 0)      # views on numpy

    def test_input_jets_come_back_with_the_largest_jet_sizes(self):
        line, still = self.rng.standard_normal((2, 3, 4)), self.rng.standard_normal((1, 3, 5))
        back = packing.unpack_vectors(packed_by_loops([line, still], 5, 1), (4, 5))
        self.assertTrue(np.array_equal(back[0], line))
        self.assertTrue(np.array_equal(back[1][:1], still) and np.all(back[1][1:] == 0))

    @unittest.skipIf(jax is None, 'jax')
    def test_jax_and_jit(self):
        packed = jnp.asarray(packed_by_loops([np.ones((3, N)) for N in SHAPE], 6, 0))
        self.assertTrue(all(common.is_jax_ndarray(a) for a in packing.unpack_vectors(packed, SHAPE)))
        out = jax.jit(lambda p: packing.unpack_vectors(p, SHAPE))(packed)
        self.assertEqual([(3, N) for N in SHAPE], [a.shape for a in out])

    def test_refusals(self):
        packed = np.zeros((3, 7, 8))
        rows = [
            ('a tuple', TypeError, 'unpack_vectors: packed must be one array; got a tuple(.|\n)*the ragged form already',
             lambda: packing.unpack_vectors((np.zeros(4),), (4,))),
            ('sizes a string', TypeError, 'unpack_vectors: mode_sizes must be a sequence of integers',
             lambda: packing.unpack_vectors(packed, '456')),
            ('a size a float', TypeError, 'unpack_vectors: mode_sizes must be a sequence of integers; it holds 4.0',
             lambda: packing.unpack_vectors(packed, (4.0, 5, 6))),
            ('one axis', ValueError, r'unpack_vectors: packed has shape \(3,\): 1 axis, where its pattern needs at least 2',
             lambda: packing.unpack_vectors(np.zeros(3), (1, 1, 1))),
            ('no mode', ValueError, 'no mode', lambda: packing.unpack_vectors(np.zeros((0, 4)), ())),
            ('too few sizes', ValueError, 'unpack_vectors: mode_sizes and packed disagree on d',
             lambda: packing.unpack_vectors(packed, (4, 5))),
            ('a size above N', ValueError, r'N is padded to 8 in packed; but N\[2\] = 9 \(from mode_sizes\)',
             lambda: packing.unpack_vectors(packed, (4, 5, 9))),
            ('a negative size', ValueError, r'unpack_vectors: mode_sizes has a negative size: \(4, -1, 6\)',
             lambda: packing.unpack_vectors(packed, (4, -1, 6))),
        ]
        for label, error, words, call in rows:
            with self.subTest(case=label):
                with self.assertRaisesRegex(error, words):
                    call()
        self.assertEqual(3, len(packing.unpack_vectors(packed, np.array(SHAPE))))     # a looser container of the sizes


class TestPackIndex(unittest.TestCase):

    def test_against_np_stack_and_the_round_trip(self):
        grid = np.zeros(SHAPE, dtype=bool)
        grid[1, 2, 3] = grid[0, 4, 5] = True
        for label, index, want in (
                ('np.nonzero', np.nonzero(grid), np.stack(np.nonzero(grid))),
                ('a list of ints, W = ()', [3, 1, 4], np.array([3, 1, 4])),
                ('a list of lists', [[1, 2], [3, 4], [5, 0]], np.array([[1, 2], [3, 4], [5, 0]])),
                ('int32 and int64', (np.arange(2, dtype=np.int32), np.arange(2), np.arange(2)),
                 np.stack([np.arange(2)] * 3))):
            with self.subTest(case=label):
                got = packing.pack_index(index)
                self.assertTrue(np.array_equal(want, got) and got.shape == want.shape)
                self.assertTrue(np.issubdtype(got.dtype, np.integer))
                back = packing.unpack_index(got)
                self.assertEqual(D, len(back))
                self.assertTrue(all(np.array_equal(a, np.asarray(b)) for a, b in zip(back, index)))

    def test_a_new_array(self):
        member = np.arange(3)
        packing.pack_index([member])[...] = 99
        self.assertEqual([0, 1, 2], member.tolist())

    @unittest.skipIf(jax is None, 'jax')
    def test_jax_and_jit(self):
        self.assertTrue(common.is_jax_ndarray(packing.pack_index([jnp.arange(3), [0, 1, 2]])))
        out = jax.jit(lambda a, b: packing.pack_index([a, b]))(jnp.arange(3), jnp.arange(3))
        self.assertEqual((2, 3), out.shape)
        self.assertEqual(3, len(jax.jit(packing.unpack_index)(jnp.zeros((3, 2), dtype=int))))

    def test_refusals(self):
        rows = [
            ('an array', TypeError, 'pack_index: index must be a tuple or a list', lambda: packing.pack_index(np.zeros((3, 2),
                                                                                                                 int))),
            ('no mode', ValueError, 'index has no mode', lambda: packing.pack_index([])),
            ('(2,) and (1,)', ValueError, r'pack_index: index\[1\] and index\[0\] disagree on W',
             lambda: packing.pack_index([np.arange(2), np.arange(1)])),
            ('a float member', ValueError, 'pack_index: index\\[0\\] must have an int dtype; got float64',
             lambda: packing.pack_index([np.arange(2.0), np.arange(2)])),
            ('a bool member', ValueError, 'must have an int dtype; got bool', lambda: packing.pack_index([np.array([True]), [1]])),
            ('a nested list of uneven lengths', ValueError, r'pack_index: index\[0\]',
             lambda: packing.pack_index([[[1, 2], [3]], [[1, 2], [3, 4]]])),
            ('unpack a tuple', TypeError, 'unpack_index: index must be one array whose first axis is the modes',
             lambda: packing.unpack_index((np.arange(2),))),
            ('unpack 0-d', TypeError, r'unpack_index: index must be one array whose first axis is the modes',
             lambda: packing.unpack_index(np.array(3))),
            ('unpack no mode', ValueError, 'with d >= 1', lambda: packing.unpack_index(np.zeros((0, 2), int))),
            ('unpack floats', ValueError, 'unpack_index: index must have an int dtype; got float64',
             lambda: packing.unpack_index(np.zeros((3, 2)))),
        ]
        for label, error, words, call in rows:
            with self.subTest(case=label):
                with self.assertRaisesRegex(error, words):
                    call()


class TestCheckVectors(unittest.TestCase):
    """The old tables of ``jets.check_sample`` (``tests/test_jets.py``, ``TestCheckers``) run through ``check_vectors``,
    the words now naming ``vectors``; two refusal rows become ``TypeError``s (the packed array, the nested member)."""

    def setUp(self):
        rng = np.random.default_rng(12)
        self.rng = rng
        self.ww = [rng.standard_normal((7, N)) for N in SHAPE]
        self.pp = [rng.standard_normal((7, N)) for N in SHAPE]

    def test_every_good_sample_passes(self):
        rng = self.rng
        for order in ((), (1,), (3,), (1, 2), (2, 0)):
            for W in ((7,), (), (2, 3)):
                F = tuple(n + 1 for n in order)
                with self.subTest(order=order, W=W):
                    self.assertIsNone(packing.check_vectors([rng.standard_normal(F + W + (N,)) for N in SHAPE], order,
                                                            SHAPE))
        mixed = [rng.standard_normal(s + (7, N)) for s, N in zip([(3, 2), (1, 1), (2, 3)], SHAPE)]
        self.assertIsNone(packing.check_vectors(mixed, (1, 2), SHAPE))
        self.assertIsNone(packing.check_vectors(tuple(self.ww), (), list(SHAPE)))      # a tuple, and a list of sizes
        self.assertIsNone(packing.check_vectors(jets.affine_jet(self.ww, self.pp), (np.int64(2),), SHAPE))

    def test_each_wrong_form_raises(self):
        ww, line = self.ww, list(jets.affine_jet(self.ww, self.pp))
        mixed = [self.rng.standard_normal(s + (7, N)) for s, N in zip([(3,), (2,), (3,)], SHAPE)]
        rows = [
            (ValueError, 'check_vectors: shape and vectors disagree on d', ww[:2], ()),
            (ValueError, 'check_vectors: shape and vectors disagree on d', ww + ww[:1], ()),
            (ValueError, r'check_vectors: shape and vectors\[2\] disagree on N\[2\]', ww[:2] + [np.zeros((7, 9))], ()),
            (ValueError, r'check_vectors: vectors\[1\] and vectors\[0\] disagree on W', [ww[0], np.zeros((8, 5)), ww[2]],
             ()),
            (TypeError, 'check_vectors: vectors must be a tuple or a list.*got one array(.|\n)*packing.unpack_vectors',
             np.zeros((3, 7, 6)), ()),
            (ValueError, r'check_vectors: vectors\[0\] has shape \(\): 0 axes', [1.0, ww[1], ww[2]], ()),  # a number: 0-d
            (TypeError, r'vectors\[0\] must be one array', [ww[:1], ww[1], ww[2]], ()),
            (TypeError, r'vectors\[0\] must be one array', [Shaped((7, 4)), ww[1], ww[2]], ()),
            (ValueError, r'vectors\[0\] has shape \(7, 4\): 2 axes, where its pattern needs at least 3', ww, (1, 2)),
            (ValueError, r'check_vectors: vectors\[1\] and vectors\[0\] disagree on W', mixed, ()),
            (ValueError, r'vectors\[1\] has the jet sizes \(0,\)', [line[0], line[1][:0], line[2]], (2,)),
            (TypeError, r'check_vectors: vectors\[0\] must be one array; got a list', (self.ww, self.pp), (1,)),
        ]
        for error, words, vectors, order in rows:
            with self.subTest(words=words):
                with self.assertRaisesRegex(error, words):
                    packing.check_vectors(vectors, order, SHAPE)

    def test_the_trap_of_a_forgotten_jet_shape(self):
        line = jets.affine_jet(self.ww, self.pp)
        self.assertIsNone(packing.check_vectors(line, (), SHAPE))
        self.assertIsNone(packing.check_vectors(line, (1, 2), SHAPE))
        self.assertIn('forgotten jet shape', packing.check_vectors.__doc__)

    def test_shape_and_order(self):
        self.assertIsNone(packing.check_vectors(self.ww, (), np.array(SHAPE)))      # a looser container of the sizes
        with self.assertRaisesRegex(TypeError, 'check_vectors: shape must be a sequence of integers'):
            packing.check_vectors(self.ww, (), 456)
        with self.assertRaisesRegex(ValueError, 'shape has no mode'):
            packing.check_vectors([], (), ())
        with self.assertRaisesRegex(ValueError, 'every entry of the jet shape is >= 0'):
            packing.check_vectors(self.ww, (-1,), SHAPE)
        for bad in (0, [1], (1.0,), (True,)):
            with self.subTest(order=repr(bad)):
                with self.assertRaisesRegex(TypeError, 'check_vectors: '):
                    packing.check_vectors(self.ww, bad, SHAPE)


class TestCheckIndex(unittest.TestCase):

    def setUp(self):
        rng = np.random.default_rng(12)
        self.index = np.stack([rng.integers(0, N, size=(7,)) for N in SHAPE])

    def test_good_indices_pass(self):
        index = self.index
        for label, value in (('a tuple', tuple(index)), ('np.nonzero', np.nonzero(np.ones(SHAPE))),
                             ('int32', tuple(index.astype(np.int32))), ('a list of ints', [3, 1, 4]),
                             ('a list of lists (index.tolist(): passes from K2 on)', index.tolist())):
            with self.subTest(case=label):
                self.assertIsNone(packing.check_index(value, SHAPE))

    def test_each_wrong_index_raises(self):
        index = self.index
        rows = [
            ('the count', ValueError, 'check_index: shape and index disagree on d', tuple(index[:2])),
            ('one array', TypeError, r'pass tuple\(index\)', index),
            ('a 0-d array', TypeError, r'pass tuple\(index\)', np.asarray(3)),
            ('floats', ValueError, 'check_index: index\\[0\\] must have an int dtype', tuple(index.astype(float))),
            ('index beside pp', ValueError, 'check_index: shape and index disagree on d', (index, index)),
            ('(7,) and (1,)', ValueError, 'they are not broadcast', (index[0], index[1][:1], index[2])),
            ('ranks 1 and 2', ValueError, 'they are not broadcast', (index[0], index[1][None], index[2])),
        ]
        for label, error, words, value in rows:
            with self.subTest(case=label):
                with self.assertRaisesRegex(error, words):
                    packing.check_index(value, SHAPE)
        with self.assertRaisesRegex(ValueError, 'check_index: shape has no mode'):
            packing.check_index([], ())


def data_check(kind, y, sample, order, C=()):
    if kind == 'probe':
        return packing.check_probe_data(y, sample, order, C)
    if kind == 'apply':
        return packing.check_apply_data(y, sample, order, C)
    return packing.check_entries_data(y, sample, C)


def full_check(kind, full, sample, order, C=()):
    if kind == 'probe':
        return packing.check_probe_full_weight(full, sample, order, C)
    if kind == 'apply':
        return packing.check_apply_full_weight(full, sample, order, C)
    return packing.check_entries_full_weight(full, sample, C)


class TestCheckData(unittest.TestCase):
    """The old tables of ``jets.check_data`` (``tests/test_jets.py``), the sample ragged (an index as
    ``tuple(index)``), each row's verdict as recorded there but for the forms (a mode-leading probe ``y`` and a tuple
    apply ``y`` are ``TypeError``s); plus the library's own ``z`` at ``W = ()`` (R2-1), a bad sample (F2) and the
    stated limit."""

    def setUp(self):
        rng = np.random.default_rng(12)
        self.rng = rng
        self.ww = [rng.standard_normal((7, N)) for N in SHAPE]
        self.pp = [rng.standard_normal((7, N)) for N in SHAPE]
        self.line = jets.affine_jet(self.ww, self.pp)
        self.index = tuple(np.stack([rng.integers(0, N, size=(7,)) for N in SHAPE]))

    def test_good_data_pass(self):
        line, index = self.line, self.index
        rows = [('probe', (2,), line, [np.zeros((3, 7, N)) for N in SHAPE], ()),
                ('probe', (2,), line, tuple(np.zeros((3, 7, N)) for N in SHAPE), ()),
                ('apply', (2,), line, np.zeros((3, 7)), ()),
                ('apply', (2,), line, np.zeros((3, 7, 2)), (2,)),
                ('apply, shared by C', (2,), line, np.zeros((3, 7, 1)), (2,)),
                ('probe, shared by C', (2,), line, [np.zeros((3, 7, 1, N)) for N in SHAPE], (2,)),
                ('entries', (), index, np.zeros(7), ()),
                ('entries, shared by C', (), index, np.zeros((7, 1)), (2,))]
        for label, order, sample, y, C in rows:
            with self.subTest(case=label):
                self.assertIsNone(data_check(label.split(',')[0], y, sample, order, C))

    def test_each_wrong_y_raises(self):
        line, ww, index = self.line, self.ww, self.index
        good = [np.zeros((3, 7, N)) for N in SHAPE]
        plane = jets.affine_jet(self.ww, self.pp, self.pp)
        rows = [
            ('probe', (2,), line, good[:2], (), ValueError, 'check_probe_data: y and sample disagree on d'),
            ('probe', (2,), line, np.zeros((1, 3, 7, 4)), (), TypeError, 'check_probe_data: y must be a tuple or a list'),
            ('probe', (2,), line, np.zeros((3, 3, 7, 6)), (), TypeError, r'y must be a tuple(.|\n)*packing\.unpack_vectors'),
            ('probe', (2,), line, good[:2] + [np.zeros((3, 7, 9))], (), ValueError,
             r'check_probe_data: y\[2\] and sample\[2\] disagree on N\[2\]'),
            ('probe', (2,), line, [np.zeros((7, N)) for N in SHAPE], (), ValueError,     # the sample is read first
             r'y\[0\] has shape \(7, 4\): 2 axes, where its pattern needs 3: F has 1 axis and W has 1 axis'),
            ('probe', (2,), line, [np.zeros((2, 7, N)) for N in SHAPE], (), ValueError, r'y\[0\] and given disagree on F'),
            ('probe', (), ww, good, (), ValueError, r'y\[0\] has shape \(3, 7, 4\): 3 axes, where its pattern needs 2'),
            ('probe', (2,), line, [np.zeros((3, 8, N)) for N in SHAPE], (), ValueError,
             r'y\[0\] has shape \(3, 8, 4\)|disagree on W'),
            ('probe', (2,), line, [np.zeros((3, 7, 2, N)) for N in SHAPE], (), ValueError,
             r'y\[0\] has shape \(3, 7, 2, 4\): 4 axes, where its pattern needs 3'),
            ('probe', (2,), line, [np.zeros((3, 7, 2, N)) for N in SHAPE], (3,), ValueError,
             r'y\[0\] has shape \(3, 7, 2, 4\)'),
            ('apply', (1, 2), plane, np.zeros((2, 7)), (), ValueError, r'y has shape \(2, 7\): 2 axes, .* needs 3'),
            ('apply', (2,), line, np.zeros(7), (), ValueError, r'y has shape \(7,\): 1 axis, .* needs 2'),
            ('apply', (), ww, np.zeros((3, 7)), (), ValueError, r'y has shape \(3, 7\): 2 axes, .* needs 1'),
            ('apply', (2,), line, np.zeros((3, 8)), (), ValueError, r'y and sample\[0\] disagree on W'),
            ('apply', (2,), line, good, (), TypeError, 'check_apply_data: y must be one array'),
            ('entries', (), index, np.zeros((3, 7)), (), ValueError, r'y has shape \(3, 7\): 2 axes, .* \(from index, stack_shape\)'),
            ('apply', (2,), line, np.zeros((3, 1)), (), ValueError, r'y and sample\[0\] disagree on W'),
            ('apply', (2,), line, np.zeros((3, 1, 1)), (2,), ValueError, r'y and sample\[0\] disagree on W'),
            ('probe', (2,), line, [np.zeros((3, 7, 1))] * D, (), ValueError, r'y\[0\] and sample\[0\] disagree on N\[0\]'),
            ('probe', (2,), line, [np.zeros((1, 7, N)) for N in SHAPE], (), ValueError, r'y\[0\] and given disagree on F'),
            ('probe', (2,), line, [np.zeros((3, 7, 1 if i else 2, N)) for i, N in enumerate(SHAPE)], (2,), ValueError,
             'np.broadcast_to'),
            ('entries', (), index, np.zeros((1,)), (), ValueError, r'check_entries_data: y and index\[0\] disagree on W'),
            ('apply', (2,), line, Shaped((3, 7)), (), TypeError, r'check_apply_data: y must be one array; got a Shaped'),
            ('probe', (2,), line, [Shaped((3, 7, N)) for N in SHAPE], (), TypeError, r'y\[0\] must be one array'),
            ('probe', (2,), line, [[0.0] * N for N in SHAPE], (), TypeError, r'y\[0\] must be one array'),
            ('probe', (2,), np.stack([w[..., :4] for w in line]), good, (), TypeError,
             r'check_probe_data: sample must be a tuple or a list'),
            ('entries', (), np.stack(index), np.zeros(7), (), TypeError, r'pass tuple\(index\)'),
            ('probe', (2,), [], good, (), ValueError, 'check_probe_data: y and sample disagree on d'),
            ('apply', (2,), line, np.zeros((3, 7)), 2, TypeError, 'check_apply_data: stack_shape must be a sequence of '
                                                                   'integers'),
        ]
        for kind, order, sample, y, C, error, words in rows:
            with self.subTest(kind=kind, words=words):
                with self.assertRaisesRegex(error, words):
                    data_check(kind, y, sample, order, C)

    def test_the_library_z_at_one_sample_passes_its_checker(self):
        """R2-1: with one sample (``W = ()``) the library returns the apply and entries ``z`` as a numpy scalar."""
        np.random.seed(0)
        x = t3.TuckerTensorTrain.randn(SHAPE, (2, 3, 2), (1, 2, 2, 1))
        ww = [np.random.randn(N) for N in SHAPE]
        z_entries, z_apply, z_probe = x.entries((1, 2, 3)), x.apply(ww), x.probe(ww)
        self.assertNotIsInstance(z_entries, np.ndarray)
        self.assertIsNone(packing.check_entries_data(z_entries, (1, 2, 3)))
        self.assertIsNone(packing.check_apply_data(z_apply, ww, ()))
        self.assertIsNone(packing.check_probe_data(list(z_probe), ww, ()))
        self.assertIsNone(packing.check_entries_full_weight(2.0, (1, 2, 3)))
        self.assertIsNone(packing.check_apply_full_weight(np.float32(2.0), ww, ()))
        with self.assertRaisesRegex(ValueError, r'check_apply_data: y has shape \(\): 0 axes'):
            packing.check_apply_data(1.0, self.ww, ())                                  # W = (7,): refused by shape
        with self.assertRaisesRegex(TypeError, 'got a str_'):
            packing.check_entries_data(np.str_('a'), (1, 2, 3))                         # not a number

    def test_a_bad_sample_raises_in_its_checker_words(self):
        """F2: the data checkers read the sample as its checker does, and say which checker to run."""
        rows = [
            ('probe', [1.0, 2.0, 3.0], [np.zeros(1)] * 3, ValueError, r'sample\[0\] has shape \(\)(.|\n)*check_vectors'),
            ('apply', [Shaped((7, N)) for N in SHAPE], np.zeros(7), TypeError, r'sample\[0\] must be one array(.|\n)*'
                                                                               r'check_vectors'),
            ('apply', [self.ww[0], np.zeros((3, 5)), self.ww[2]], np.zeros(7), ValueError,
             r'sample\[1\] and (y|sample\[0\]) disagree on W(.|\n)*check_vectors'),
            ('entries', (np.zeros(2),) * 3, np.zeros(2), ValueError, r'index\[0\] must have an int dtype(.|\n)*check_index'),
        ]
        for kind, sample, y, error, words in rows:
            for check in (data_check, full_check):
                with self.subTest(kind=kind, checker=check.__name__):
                    with self.assertRaisesRegex(error, words):
                        check(kind, y, sample, ())

    def test_the_stated_limit_a_c_of_size_1_passes_where_the_engine_refuses_it(self):
        """``check_probe_data`` is ``y``'s checker: a ``c`` (of the type of ``z``) with a ``C`` of 1 passes it, and a
        transpose refuses it (its parse; the engine too, as a held ``c``); the docstring says so."""
        np.random.seed(0)
        x = t3.TuckerTensorTrain.randn(SHAPE, (2, 3, 2), (1, 2, 2, 1), stack_shape=(2,))
        c = [np.ones((7, 1, N)) for N in SHAPE]
        self.assertIsNone(packing.check_probe_data(c, self.ww, (), (2,)))
        with self.assertRaisesRegex(ValueError, r'^TuckerTensorTrain\.probe_corewise_transpose: c\[0\] and '
                                                r'self\.tucker_cores\[0\] disagree on C\.'):
            t3.TuckerTensorTrain.probe_corewise_transpose(x, self.ww, c)
        self.assertIn('no public checker', packing.check_probe_data.__doc__)


class TestCheckFullWeight(unittest.TestCase):
    """The old table of the deleted ``check_weight``, re-ruled in K1 (the batch's ``check``), through the three
    full-weight checkers: two legal rows (a ``W`` of 1), 17 refusals by count or shape; and the good weights."""

    def setUp(self):
        rng = np.random.default_rng(12)
        self.rng = rng
        self.W = (7,)

    def sample(self, kind, order):
        F = tuple(n + 1 for n in order)
        if kind == 'entries':
            return tuple(np.stack([self.rng.integers(0, N, size=self.W) for N in SHAPE]))
        return [self.rng.standard_normal(F + self.W + (N,)) for N in SHAPE]

    def test_good_weights_pass(self):
        for kind in ('probe', 'apply', 'entries'):
            for order in (((), (1,), (3,), (1, 2)) if kind != 'entries' else ((),)):
                for C in ((), (2,)):
                    F = tuple(n + 1 for n in order) if kind != 'entries' else ()
                    sample = self.sample(kind, order)
                    if kind == 'probe':
                        forms = {'z': [np.ones(F + self.W + C + (N,)) for N in SHAPE],
                                 'stacks of 1': [np.ones(F + (1,) + (1,) * len(C) + (N,)) for N in SHAPE]}
                    else:
                        forms = {'z': np.ones(F + self.W + C), 'stacks of 1': np.ones(F + (1,) + (1,) * len(C))}
                    for label, full in forms.items():
                        with self.subTest(kind=kind, order=order, C=C, form=label):
                            self.assertIsNone(full_check(kind, full, sample, order, C))

    def test_every_other_full_weight_raises(self):
        n = 3
        cases = [
            ('probe', (n,), np.ones(n + 1), 'count'), ('probe', (n,), np.ones((1, n + 1)), 'count'),
            ('probe', (n,), np.ones((D, 1)), 'count'), ('probe', (n,), np.ones(D), 'count'),
            ('probe', (n,), np.ones((D + 1, n + 1)), 'count'), ('probe', (n,), np.ones((n + 1, D)), 'count'),
            ('probe', (1, 2), np.ones((D, 3)), 'count'), ('probe', (1, 2), np.ones((D, 3, 2)), 'count'),
            ('probe', (), np.ones((D, 1)), 'count'), ('probe', (), np.ones(1), 'count'),
            ('probe', (), np.ones(()), 'count'),
            ('apply', (n,), np.ones((1, n + 1)), 'shape'), ('apply', (n,), np.ones((D, n + 1)), 'shape'),
            ('apply', (n,), np.ones(1), 'shape'), ('apply', (n,), np.ones(()), 'shape'),
            ('apply', (1, 2), np.ones(3), 'shape'),
            ('apply', (), np.ones(1), None), ('entries', (), np.ones(1), None),
            ('entries', (), np.ones((1, n + 1)), 'shape'),
        ]
        self.assertEqual(17, sum(reason is not None for *_, reason in cases))
        for kind, order, weight, reason in cases:
            with self.subTest(kind=kind, order=order, shape=weight.shape):
                sample = self.sample(kind, order)
                if reason is None:
                    self.assertIsNone(full_check(kind, weight, sample, order))
                elif kind == 'probe':                       # one array where d are due: the form (ragged only)
                    with self.assertRaisesRegex(TypeError, 'check_probe_full_weight: full_weight must be a tuple or a '
                                                           'list'):
                        full_check(kind, weight, sample, order)
                else:                                       # a count blames the sample or the index, after full_weight
                    with self.assertRaisesRegex(ValueError, r'check_%s_full_weight: (full_weight|sample\[0\]|index\[0\])'
                                                            % kind):
                        full_check(kind, weight, sample, order)


# The rule of the data and the full weight, written out (the plan's §2.2; reviewer 10's cases): for each kind and jet
# shape, with and without a stack C, a change of z's shape and the verdict for y and for the full weight. A row's
# change is a name: 'exact'; 'W1 of 1' (the second W axis 1); 'all W of 1'; 'a K axis' (one axis more, after W);
# 'C of 1'; 'no C'; 'jet of 1' (the first jet axis 1); 'edge of 1' (probe); 'd - 1 modes' (probe); 'modes disagree on
# W' and 'on C' (probe: mode 1 alone has a size-1 axis there). The same verdict and exception type is asked of the
# checkers and of the engine on a ragged frame.
RULE = [
    # change,              y,            full weight,  when
    ('exact',              'ACCEPT',     'ACCEPT',     'always'),
    ('W1 of 1',            'ValueError', 'ACCEPT',     'always'),
    ('all W of 1',         'ValueError', 'ACCEPT',     'always'),
    ('a K axis',           'ValueError', 'ValueError', 'always'),
    ('C of 1',             'ACCEPT',     'ACCEPT',     'C'),
    ('no C',               'ValueError', 'ValueError', 'C'),
    ('jet of 1',           'ValueError', 'ValueError', 'jets'),
    ('edge of 1',          'ValueError', 'ValueError', 'probe'),
    ('d - 1 modes',        'ValueError', 'ValueError', 'probe'),
    ('modes disagree on W', None,        'ValueError', 'probe'),
    ('modes disagree on C', 'ValueError', 'ValueError', 'probe and C'),
]
RULE_SETTINGS = (('probe', ()), ('probe', (2,)), ('probe', (1,)), ('apply', (2,)), ('apply', (1, 1)), ('entries', ()))
RULE_W = (7, 5)


def _changed(change, s, i, w0, c0):
    """z's shape s (of mode i for probe) after a change of the table; None drops the mode."""
    set_axis = lambda shape, k, v: shape[:k] + (v,) + shape[k + 1:]
    return {'exact': lambda: s,
            'W1 of 1': lambda: set_axis(s, w0 + 1, 1),
            'all W of 1': lambda: s[:w0] + (1,) * len(RULE_W) + s[c0:],
            'a K axis': lambda: s[:c0] + (2,) + s[c0:],
            'C of 1': lambda: set_axis(s, c0, 1),
            'no C': lambda: s[:c0] + s[c0 + 1:],
            'jet of 1': lambda: set_axis(s, 0, 1),
            'edge of 1': lambda: s[:-1] + (1,),
            'd - 1 modes': lambda: None if i == D - 1 else s,
            'modes disagree on W': lambda: set_axis(s, w0, 1) if i == 1 else s,
            'modes disagree on C': lambda: set_axis(s, c0, 1) if i == 1 else s}[change]()


class TestTheRuleAgreesWithTheEngine(unittest.TestCase):

    def test_the_table(self):
        count = 0
        for kind, order in RULE_SETTINGS:
            for C in ((), (2,)):
                rng = np.random.default_rng(0)
                np.random.seed(0)
                x = t3.TuckerTensorTrain.randn(SHAPE, (2, 3, 2), (1, 2, 2, 1), stack_shape=C)
                base = t3m.MANIFOLD.base_point(x)
                frame, centers = base.frame.data, base.centers
                m, F = len(order), tuple(n + 1 for n in order)
                if kind == 'entries':
                    sample = np.stack([rng.integers(0, N, size=RULE_W) for N in SHAPE])
                    ragged = tuple(sample)
                else:
                    ww = [rng.standard_normal(RULE_W + (N,)) for N in SHAPE]
                    sample = ragged = jets.affine_jet(ww, *[[rng.standard_normal(RULE_W + (N,)) for N in SHAPE]
                                                            for _ in range(m)]) if m else ww
                w0 = m if kind != 'entries' else 0
                c0 = w0 + len(RULE_W)
                z = ([F + RULE_W + C + (N,) for N in SHAPE] if kind == 'probe' else
                     (F + RULE_W + C if kind == 'apply' else RULE_W + C))
                make = lambda change: ([rng.random(s) + 0.5 for s in (_changed(change, zi, i, w0, c0)
                                                                     for i, zi in enumerate(z)) if s is not None]
                                       if kind == 'probe' else rng.random(_changed(change, z, None, w0, c0)) + 0.5)
                y_good = make('exact')
                for change, for_y, for_full, when in RULE:
                    applies = {'always': True, 'C': bool(C), 'jets': bool(m), 'probe': kind == 'probe',
                               'probe and C': kind == 'probe' and bool(C)}[when]
                    if not applies:
                        continue
                    for which, expected in (('y', for_y), ('full', for_full)):
                        if expected is None:
                            continue
                        obj = make(change)
                        y, full = (obj, None) if which == 'y' else (y_good, obj)
                        checker = (lambda: data_check(kind, y, ragged, order, C)) if which == 'y' else \
                            (lambda: full_check(kind, full, ragged, order, C))
                        engine = lambda: sv.sampling_variables(kind, frame, tuple(sample), ('f',), order=order, y=y,
                                                               full_weight=full, centers=centers)
                        with self.subTest(kind=kind, order=order, C=C, object=which, change=change):
                            self.assertEqual(expected, _verdict(checker))
                            self.assertEqual(expected, _verdict(engine))
                        count += 1
        self.assertEqual(172, count)


def _verdict(function):
    try:
        function()
        return 'ACCEPT'
    except (ValueError, TypeError) as error:
        return type(error).__name__


class TestFrameStackShape(unittest.TestCase):

    def test_the_four_forms(self):
        for C in ((), (2,), (2, 3)):
            np.random.seed(0)
            x = t3.TuckerTensorTrain.randn(SHAPE, (2, 3, 2), (1, 2, 2, 1), stack_shape=C)
            ux = ut3.UniformTuckerTensorTrain.from_t3(x)
            forms = {'ragged frame': t3m.MANIFOLD.base_point(x).frame.data, 'ragged point': x.data,
                     'uniform frame': ubv.ut3_orthogonal_representations(ux).frame.data, 'uniform point': ux.data}
            for label, frame in forms.items():
                with self.subTest(C=C, form=label):
                    got = sv.frame_stack_shape(frame)
                    self.assertEqual(x.stack_shape, got)
                    self.assertTrue(all(type(n) is int for n in got))

    def test_bad_structures_raise(self):
        B, G = (np.ones((2, 4)),), (np.ones((1, 2, 1)),)
        for frame in ((B,), (B, G, G), np.ones(3)):
            with self.subTest(n=len(frame)):
                with self.assertRaises(ValueError):
                    sv.frame_stack_shape(frame)


class TestRaggedOrUniform(unittest.TestCase):
    """The behaviour the annotation states: a sequence in gives a tuple out, an array an array; mixed forms raise."""

    def test_the_joiners_and_affine_jet_give_a_tuple_for_lists(self):
        a, b = np.ones(2), np.zeros(2)
        for label, got in (('xcat, an empty left side', common.xcat([], [a])),
                           ('xcat, an empty right side', common.xcat([a], [])),
                           ('xcat', common.xcat([a], [b])), ('xappend', common.xappend([a], b)),
                           ('xprepend', common.xprepend(b, [a])), ('affine_jet, no direction', jets.affine_jet([a, b])),
                           ('affine_jet', jets.affine_jet([a, b], [b, a]))):
            with self.subTest(case=label):
                self.assertIsInstance(got, tuple)
        packed = np.ones((2, 3))
        self.assertIs(packed, jets.affine_jet(packed))
        self.assertIsInstance(common.xcat(packed, packed), np.ndarray)
        ww = [a, b]
        self.assertTrue(all(p is q for p, q in zip(jets.affine_jet(ww), ww)))

    def test_mixed_forms_raise_a_type_error(self):
        ww = [np.ones((7, N)) for N in SHAPE]
        rows = [('xcat', lambda: common.xcat(np.ones(2), (np.ones(2),))),
                ('xcat, the other side', lambda: common.xcat((np.ones(2),), np.ones(2))),
                ('xappend', lambda: common.xappend(np.ones((2, 2)), (1,))),
                ('xprepend', lambda: common.xprepend((1,), np.ones((2, 2)))),
                ('affine_jet, a list beside packed', lambda: jets.affine_jet(np.ones((3, 7, 6)), ww)),
                ('affine_jet, an array beside ragged', lambda: jets.affine_jet(ww, np.ones((3, 7, 6)))),
                ('affine_jet, a mode of lists (R2-2)', lambda: jets.affine_jet(ww, [w.tolist() for w in ww])),
                ('affine_jet, ww of lists (R2-2)', lambda: jets.affine_jet([w.tolist() for w in ww], ww))]
        for label, call in rows:
            with self.subTest(case=label):
                with self.assertRaises(TypeError):
                    call()

    def test_affine_jet_reads_a_number_as_a_0_d_array(self):
        self.assertEqual([(2,), (2,)], [a.shape for a in jets.affine_jet([1.0, np.float64(2.0)], [3.0, 4.0])])
        with self.assertRaisesRegex(ValueError, r'affine_jet: directions\[0\]\[0\] and ww\[0\] disagree'):
            jets.affine_jet([1.0, 2.0], [np.ones(2), np.ones(2)])


class TestTheModule(unittest.TestCase):

    def test_every_public_function_has_an_example(self):
        for name in packing.__all__:
            with self.subTest(name=name):
                self.assertIn('>>> ', getattr(packing, name).__doc__)
                self.assertEqual('t3toolbox.backend.sampling.packing', getattr(packing, name).__module__)

    def test_the_packers_are_not_re_exported(self):
        """The packers are this module's only: ``ut3_operations`` has none of the four names it once exported."""
        import t3toolbox.backend.algebra.ut3_operations as ut3_operations
        for name in ('pack_vectors', 'unpack_vectors', 'is_packed', 'pack_if_ragged'):
            with self.subTest(name=name):
                self.assertFalse(hasattr(ut3_operations, name))
                self.assertNotIn(name, ut3_operations.__all__)

    def test_it_imports_only_common_the_jet_shape_reader_and_the_parser(self):
        tree = ast.parse(inspect.getsource(packing))
        imported = {alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names} | \
            {node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
        self.assertEqual({'numbers', 'typing', 'numpy', 't3toolbox.backend.base.contractions', 't3toolbox.backend.base.common',
                          't3toolbox.backend.base.type_patterns'}, imported)
        used = {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)
                and isinstance(node.value, ast.Name) and node.value.id == 'contractions'}
        self.assertEqual({'_read_order'}, used)

    def test_no_backend_module_but_packing_names_its_checkers(self):
        """Checkers, not guarantees: outside ``packing`` no backend module names one of its checkers but ``fitting.py``,
        inside ``LeastSquaresBatch.check`` only, itself a checker built from them (the allowance the old checkers of
        ``jets`` had, moved with the batch's ``check``); and no backend module calls a batch's ``check``."""
        names = {name for name in packing.__all__ if name.startswith('check_')}
        self.assertEqual(8, len(names))
        backend = pathlib.Path(t3toolbox.__file__).resolve().parent / 'backend'
        for path in sorted(backend.rglob('*.py')):
            if path.name == 'packing.py':
                continue
            tree = ast.parse(path.read_text())
            used = {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)} | \
                {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
            with self.subTest(module=path.name):
                if path.name == 'fitting.py':                               # only inside the batch's check
                    batch_checker = [node for cls in ast.walk(tree)
                                     if isinstance(cls, ast.ClassDef) and cls.name == 'LeastSquaresBatch'
                                     for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == 'check']
                    self.assertEqual(len(batch_checker), 1)
                    inner = {id(n) for f in batch_checker for n in ast.walk(f)}
                    inside = {n.attr for n in ast.walk(tree) if id(n) in inner and isinstance(n, ast.Attribute)}
                    outside = {n.attr for n in ast.walk(tree) if id(n) not in inner and isinstance(n, ast.Attribute)} \
                        | {n.id for n in ast.walk(tree) if id(n) not in inner and isinstance(n, ast.Name)}
                    self.assertEqual(set(), outside & names)
                    self.assertEqual(names, inside & names)
                else:
                    self.assertEqual(set(), used & names)
                calls = {node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, 'id', None)
                         for node in ast.walk(tree) if isinstance(node, ast.Call)}
                self.assertNotIn('check', calls)                            # nothing in the backend calls it


class TestABackendUsersWalk(unittest.TestCase):
    """A backend user with a uniform point and a uniform frame and ragged data, by backend functions only: check the
    ragged data against the frame's mode sizes and stack, pack them to the frame's padded width
    (``frame_padded_width``), sample with the uniform twins, unpack with the mode sizes: the ragged twins' values on
    the ragged objects."""

    def test_check_pack_sample_unpack(self):
        import t3toolbox.backend.algebra.fv_conversions as fv_conversions
        import t3toolbox.backend.sampling.probing as probing
        import t3toolbox.backend.sampling.sampling_variables as sv
        import t3toolbox.backend.algebra.t3_constructors as t3_constructors
        import t3toolbox.backend.algebra.ufv_conversions as ufv_conversions
        import t3toolbox.backend.algebra.ut3_conversions as ut3_conversions
        import t3toolbox.backend.sampling.ut3_sampling as ut3_sampling
        import t3toolbox.backend.sampling.utv_sampling as utv_sampling
        np.random.seed(0)
        rng = np.random.default_rng(0)
        x = t3_constructors.t3_corewise_randn((4, 5, 3), (2, 3, 2), (1, 2, 2, 1))
        u = ut3_conversions.t3_to_ut3(x, N=7)
        frame = fv_conversions.t3_corewise_frame(x)                         # (B, G, G, G): a frame, not orthogonal
        uframe = ufv_conversions.t3frame_to_ut3frame(frame, N=7)
        ww = [rng.standard_normal((2, n)) for n in sv.frame_shape(u)]
        c = [rng.standard_normal((2, n)) for n in sv.frame_shape(u)]
        packing.check_vectors(ww, (), sv.frame_shape(u))
        packing.check_probe_data(c, ww, (), sv.frame_stack_shape(u))
        N = sv.frame_padded_width(u)
        self.assertEqual((N, sv.frame_padded_width(uframe)), (7, 7))
        z = ut3_sampling.ut3_probe(u, packing.pack_vectors(ww, N=N))
        for a, b in zip(packing.unpack_vectors(z, sv.frame_shape(u)), probing.t3_probe(x, ww)):
            self.assertTrue(np.allclose(a, b))
        V, H = utv_sampling.utv_probe_transpose(uframe, packing.pack_vectors(ww, N=N),
                                                 packing.pack_vectors(c, N=N))
        rV, rH = probing.tv_probe_transpose(frame, ww, c)
        for got, want in zip(list(V) + list(H), list(rV) + list(rH)):
            self.assertTrue(np.allclose(got[tuple(slice(0, s) for s in want.shape)], want))


if __name__ == '__main__':
    unittest.main()
