# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""Uniform Tucker tensor trains made from sizes alone, as raw arrays and masks: the zero tensor, the tensor of ones, and one with random cores.

A constructor is told the ranks and the stack, and its masks are to say the same: at an edge of rank ``k`` the first ``k`` slots are real. The padded widths
are the largest sizes, a rank axis at least 1.
"""
import importlib.util
import math
import unittest

import numpy as np

import t3toolbox.uniform as ut3
from t3toolbox.backend.algebra.ut3_constructors import ut3_corewise_randn, ut3_ones, ut3_zeros
from _uniform_reference import assert_close, dense, dense_element, real_blocks

HAS_JAX = importlib.util.find_spec('jax') is not None

SHAPE = (4, 6, 5)
LARGE = (110, 90, 80)            # for statistics of random numbers
TUCKER_BY_ELEMENT = np.array([[[1, 2, 3], [4, 1, 2]], [[2, 2, 1], [3, 5, 1]], [[3, 1, 1], [2, 2, 4]]])                              # (d,) + (2, 3)
TT_BY_ELEMENT = np.array([[[2, 1, 3], [1, 1, 2]], [[3, 1, 2], [2, 4, 1]], [[1, 2, 2], [6, 3, 1]], [[2, 3, 1], [1, 2, 5]]])          # (d+1,) + (2, 3)

RANKS = {  # shape, tucker_ranks, tt_ranks, stack_shape
    'the same ranks':               (SHAPE, (3, 3, 3), (2, 2, 2, 2), ()),
    'the same ranks, stack':        (SHAPE, (3, 3, 3), (2, 2, 2, 2), (3, 1, 2)),
    'one for each edge':            (SHAPE, (2, 3, 1), (4, 2, 3, 1), ()),
    'one for each edge, stack':     (SHAPE, (2, 3, 1), (4, 2, 3, 1), (3, 2)),
    'one for each stack element':   (SHAPE, TUCKER_BY_ELEMENT, TT_BY_ELEMENT, (2, 3)),
    'by element, and by edge':      (SHAPE, TUCKER_BY_ELEMENT, (4, 2, 3, 1), (2, 3)),
    'by edge, and by element':      (SHAPE, (3, 3, 3), TT_BY_ELEMENT, (2, 3)),
    'lists':                        ([4, 6, 5], [2, 3, 1], [4, 2, 3, 1], [2]),
    'one mode':                     ((4,), (3,), (2, 5), (2,)),
    'a rank above the mode size':   ((4, 3), (7, 2), (1, 2, 1), ()),
    'some ranks zero':              (SHAPE, (2, 0, 1), (2, 1, 0, 3), (2,)),
    'every rank zero':              (SHAPE, (0, 0, 0), (0, 0, 0, 0), ()),
}

REFUSED_RANKS = {  # tucker_ranks, tt_ranks, stack_shape for the shape (4, 6, 5): one thing is wrong
    'a negative Tucker rank':               ((2, -1, 2), (2, 2, 2, 2), ()),
    'a negative TT rank':                   ((2, 2, 2), (1, 2, 2, -1), ()),
    'a negative Tucker rank, one element':  ([[2, 2], [2, -1], [2, 2]], (2, 2, 2, 2), (2,)),
    'a negative TT rank, one element':      ((2, 2, 2), [[1, 1], [2, 2], [2, 2], [1, -1]], (2,)),
    'a Tucker rank that is no integer':     ((2, 2.7, 2), (2, 2, 2, 2), ()),
    'a TT rank that is no integer':         ((2, 2, 2), (1, 2, 2.7, 1), ()),
    'too many Tucker ranks':                ((2, 2, 2, 2), (2, 2, 2, 2), ()),
    'too few TT ranks':                     ((2, 2, 2), (1, 2, 1), ()),
    'Tucker ranks of another stack':        (np.full((3, 2), 2), (2, 2, 2, 2), (3,)),
    'TT ranks of another stack':            ((2, 2, 2), np.full((4, 2), 2), (3,)),
    'Tucker ranks of a stack, and none':    (np.full((3, 2), 2), (2, 2, 2, 2), ()),
}

REFUSED_SIZES = {  # shape, stack_shape: one thing is wrong
    'a negative mode size':             ((4, -2, 5), ()),
    'a mode size that is no integer':   ((4, 5.7, 5), ()),
    'a stack that is a number':         (SHAPE, 3),
}


def at_every_edge(ranks, edges, stack):
    """``ranks``, given in any of its forms, as one number for each edge of each stack element: ``(edges,) + stack``."""
    if np.ndim(ranks) == 1:
        ranks = np.reshape(ranks, (edges,) + (1,) * len(stack))
    return np.broadcast_to(ranks, (edges,) + stack)


def as_t3(result, shape):
    """The arrays and masks that a constructor returned, held as a T3 for the reference module to read."""
    cores, masks = result
    return ut3.UT3Supercores(*cores, tuple(shape)), ut3.UT3Masks(*masks)


def assert_sizes(x, masks, shape, tucker_ranks, tt_ranks, stack):
    """``x`` has this stack, the first slots of each edge are real, as many as its rank, and the widths are the largest sizes."""
    shape, stack = tuple(shape), tuple(stack)
    ranks = at_every_edge(tucker_ranks, len(shape), stack), at_every_edge(tt_ranks, len(shape) + 1, stack)
    assert x.stack_shape == stack
    assert (x.N, x.n, x.r) == (max(shape), max(1, ranks[0].max()), max(1, ranks[1].max()))
    for mask, k, width in zip(masks.data, ranks, (x.n, x.r)):
        np.testing.assert_array_equal(mask, np.arange(width) < k[..., None])


def assert_zero(x, masks):
    """The tensor of every stack element is zero, whatever its boundary legs are closed with."""
    for c in np.ndindex(*x.stack_shape):
        T = dense_element(x, masks, c, left='open', right='open')
        assert_close(T, np.zeros(T.shape), scale=1.0)


def real_entries(x, masks):
    """The numbers at the real slots of each core, Tucker cores first: ``2d`` flat arrays for each element of the stack, in one list."""
    return [A.ravel() for c in np.ndindex(*x.stack_shape) for cores in real_blocks(x, masks, c) for A in cores]


class TestUt3Zeros(unittest.TestCase):
    def test_definition(self):
        """The zero tensor, at the ranks given, in each form of them, with every core zero."""
        for name, (shape, tucker_ranks, tt_ranks, stack) in RANKS.items():
            with self.subTest(name):
                x, masks = as_t3(ut3_zeros(shape, tucker_ranks, tt_ranks, stack), shape)
                assert_sizes(x, masks, shape, tucker_ranks, tt_ranks, stack)
                assert_zero(x, masks)
                self.assertFalse(any(A.any() for A in real_entries(x, masks)))

    def test_ranks_not_given_are_one(self):
        """Both, or either one beside the other."""
        for ranks in ({}, dict(tucker_ranks=(2, 3, 1)), dict(tt_ranks=(4, 2, 3, 1))):
            with self.subTest(given=str(ranks)):
                x, masks = as_t3(ut3_zeros(SHAPE, stack_shape=(2,), **ranks), SHAPE)
                assert_sizes(x, masks, SHAPE, ranks.get('tucker_ranks', 1), ranks.get('tt_ranks', 1), (2,))
                assert_zero(x, masks)

    def test_refusals(self):
        """Ranks that are no ranks, or that do not fit the shape or the stack; and sizes that are no sizes."""
        for name, (tucker_ranks, tt_ranks, stack) in REFUSED_RANKS.items():
            with self.subTest(name), self.assertRaisesRegex((TypeError, ValueError), 'ut3_zeros: .*rank'):
                ut3_zeros(SHAPE, tucker_ranks, tt_ranks, stack)
        for name, (shape, stack) in REFUSED_SIZES.items():
            with self.subTest(name), self.assertRaisesRegex((TypeError, ValueError), 'ut3_zeros: .*shape'):
                ut3_zeros(shape, (2, 2, 2), (2, 2, 2, 2), stack)


class TestUt3Ones(unittest.TestCase):
    def test_definition(self):
        """Every entry of the tensor is 1, and every rank."""
        for shape, stack in [(SHAPE, ()), (SHAPE, (3, 1, 2)), ((4,), (2,)), ([4, 6], [3])]:
            with self.subTest(shape=str(shape), stack=str(stack)):
                x, masks = as_t3(ut3_ones(shape, stack), shape)
                assert_sizes(x, masks, shape, 1, 1, stack)
                assert_close(dense(x, masks), np.ones((*stack, *shape)))

    def test_refusals(self):
        """Sizes that are no sizes."""
        for name, (shape, stack) in REFUSED_SIZES.items():
            with self.subTest(name), self.assertRaisesRegex((TypeError, ValueError), 'ut3_ones: .*shape'):
                ut3_ones(shape, stack)


class TestUt3CorewiseRandn(unittest.TestCase):
    def setUp(self):
        np.random.seed(0)

    def test_sizes(self):
        """The ranks given, in each form of them."""
        for name, (shape, tucker_ranks, tt_ranks, stack) in RANKS.items():
            with self.subTest(name):
                x, masks = as_t3(ut3_corewise_randn(shape, tucker_ranks, tt_ranks, stack), shape)
                assert_sizes(x, masks, shape, tucker_ranks, tt_ranks, stack)

    def test_every_real_slot_has_its_own_number(self):
        """No two are the same: within a core, between cores or over the stack."""
        for name in ('one for each edge', 'the same ranks, stack', 'one for each stack element'):
            shape, tucker_ranks, tt_ranks, stack = RANKS[name]
            with self.subTest(name):
                x, masks = as_t3(ut3_corewise_randn(shape, tucker_ranks, tt_ranks, stack), shape)
                numbers = np.concatenate(real_entries(x, masks))
                self.assertEqual(len(np.unique(numbers)), len(numbers))

    def test_real_entries_are_standard_normal(self):
        """In each core. The fraction of ``m`` independent draws that are at most ``t`` is within ``e`` of the normal distribution function for
        all ``t`` at once, but for a chance of ``2 exp(-2 m e^2)`` (Dvoretzky, Kiefer and Wolfowitz, with the constant of Massart, Ann. Probab. 18,
        1990): here 1e-7 for a core, where ``e`` is at most 0.04."""
        for stack in [(), (2,)]:
            x, masks = as_t3(ut3_corewise_randn(LARGE, (50, 60, 70), (12, 20, 15, 10), stack), LARGE)
            entries = real_entries(x, masks)
            for k in range(6):
                numbers = np.sort(np.concatenate(entries[k::6]))                               # core k of every element of the stack
                with self.subTest(stack=stack, core=k):
                    m = len(numbers)
                    self.assertGreater(m, 5300)
                    normal = np.array([(1 + math.erf(t / math.sqrt(2))) / 2 for t in numbers])
                    self.assertLess(np.abs(np.arange(1, m + 1) / m - normal).max(), math.sqrt(8.4 / m))

    def test_cores_are_uncorrelated(self):
        """Any two cores, of one element of the stack or of two. The sample correlation of 5000 independent pairs has standard deviation 0.014."""
        x, masks = as_t3(ut3_corewise_randn(LARGE, (50, 60, 70), (12, 20, 15, 10), (2,)), LARGE)
        correlations = np.corrcoef([numbers[:5000] for numbers in real_entries(x, masks)])
        self.assertEqual(correlations.shape, (12, 12))
        self.assertLess(np.abs(correlations - np.eye(12)).max(), 0.1)

    def test_draws_from_numpys_global_state(self):
        """The same seed gives the same T3; the next draw is another."""
        first, second = (as_t3(ut3_corewise_randn(SHAPE, (3, 3, 3), (2, 2, 2, 2)), SHAPE) for _ in range(2))
        np.random.seed(0)
        again = as_t3(ut3_corewise_randn(SHAPE, (3, 3, 3), (2, 2, 2, 2)), SHAPE)
        for a, b, c in zip(real_entries(*first), real_entries(*second), real_entries(*again)):
            assert_close(c, a)
            self.assertGreater(np.abs(b - a).max(), 0.1)

    def test_refusals(self):
        """Ranks that are no ranks, or that do not fit the shape or the stack; and sizes that are no sizes."""
        for name, (tucker_ranks, tt_ranks, stack) in REFUSED_RANKS.items():
            with self.subTest(name), self.assertRaisesRegex((TypeError, ValueError), 'ut3_corewise_randn: .*rank'):
                ut3_corewise_randn(SHAPE, tucker_ranks, tt_ranks, stack)
        for name, (shape, stack) in REFUSED_SIZES.items():
            with self.subTest(name), self.assertRaisesRegex((TypeError, ValueError), 'ut3_corewise_randn: .*shape'):
                ut3_corewise_randn(shape, (2, 2, 2), (2, 2, 2, 2), stack)


class TestOneRankForAll(unittest.TestCase):
    def test_refused(self):
        """Ranks are a sequence: one integer in its place is a ``TypeError`` that names the argument."""
        for make in (ut3_zeros, ut3_corewise_randn):
            for name, tucker_ranks, tt_ranks in [('tucker_ranks', 2, (1, 2, 2, 1)), ('tt_ranks', (2, 2, 2), 2)]:
                with self.subTest(make.__name__, argument=name), self.assertRaisesRegex(TypeError, name):
                    make(SHAPE, tucker_ranks, tt_ranks)


@unittest.skipUnless(HAS_JAX, 'needs jax')
class TestUseJax(unittest.TestCase):
    def test_use_jax(self):
        """The supercores are numpy arrays by default and jax arrays on request; the masks are numpy either way."""
        import jax
        for name, make in dict(ut3_zeros=lambda **kw: ut3_zeros(SHAPE, (3, 3, 3), (2, 2, 2, 2), **kw), ut3_ones=lambda **kw: ut3_ones(SHAPE, **kw),
                               ut3_corewise_randn=lambda **kw: ut3_corewise_randn(SHAPE, (3, 3, 3), (2, 2, 2, 2), **kw)).items():
            for options, array_type in [({}, np.ndarray), (dict(use_jax=True), jax.Array)]:
                with self.subTest(name, **options):
                    cores, masks = make(**options)
                    for A in cores:
                        self.assertIsInstance(A, array_type)
                    for m in masks:
                        self.assertIsInstance(m, np.ndarray)


class TestNoModes(unittest.TestCase):
    def test_refused(self):
        """A limitation of the uniform layer: an object has at least one mode."""
        for name, call in [('ut3_zeros', lambda: ut3_zeros(())), ('ut3_ones', lambda: ut3_ones(())), ('ut3_corewise_randn', lambda: ut3_corewise_randn((), (), (1,)))]:
            with self.subTest(name), self.assertRaisesRegex(ValueError, name + ': shape'):
                call()
