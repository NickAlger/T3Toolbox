# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""``ut3.resize`` and ``ut3.continuation_ranks``: against dense tensors, and against the ragged functions of the same names."""
import unittest

import numpy as np

import t3toolbox.tucker_tensor_train as t3
import t3toolbox.uniform as ut3
from t3toolbox.backend.base import common

SHAPE = (6, 5, 6, 7)


def with_gaps(x, masks, seed=0):
    """The same tensor with its real slots scattered over wider arrays, junk between them; the boundary legs too."""
    rng = np.random.default_rng(seed)
    d, C, n, r = x.d, x.stack_shape, x.n + 3, x.r + 3
    where_n = np.sort(np.stack([rng.permutation(n)[:x.n] for _ in range(d)]), axis=-1)
    where_r = np.sort(np.stack([rng.permutation(r)[:x.r] for _ in range(d + 1)]), axis=-1)
    B, G = rng.standard_normal((d,) + C + (n, x.N)), rng.standard_normal((d,) + C + (r, n, r))
    mn, mr = np.zeros((d,) + C + (n,), dtype=bool), np.zeros((d + 1,) + C + (r,), dtype=bool)
    for i in range(d):
        B[i][..., where_n[i], :] = x.tucker_supercore[i]
        G[i][(...,) + np.ix_(where_r[i], where_n[i], where_r[i + 1])] = x.tt_supercore[i]
        mn[i][..., where_n[i]] = masks.tucker_edge_mask[i]
    for i in range(d + 1):
        mr[i][..., where_r[i]] = masks.tt_edge_mask[i]
    return ut3.UT3Supercores(B, G, x.shape), ut3.UT3Masks(mn, mr)


class TestResize(unittest.TestCase):

    def test_larger_ranks_keep_the_tensor(self):
        np.random.seed(0)
        for stack in ((), (2,), (2, 3)):
            for gaps in (False, True):
                with self.subTest(stack=stack, gaps=gaps):
                    x, masks = ut3.randn(SHAPE, (2, 3, 1, 2), (2, 2, 3, 2, 1), stack_shape=stack)
                    x, masks = with_gaps(x, masks) if gaps else (x.widened(n=6, r=6), masks.widened(n=6, r=6))
                    y, y_masks = ut3.resize(x, masks, (4, 5, 6, 2), (2, 6, 4, 3, 1))
                    self.assertEqual((y.n, y.r), (x.n, x.r))
                    np.testing.assert_array_equal(y_masks.tucker_edge_mask.sum(axis=-1), np.broadcast_to(np.array([4, 5, 6, 2]).reshape((4,) + (1,) * len(stack)), (4,) + stack))
                    np.testing.assert_allclose(ut3.to_dense(y, y_masks), ut3.to_dense(x, masks), atol=1e-12)
                    self.assertTrue(np.all(y_masks.tucker_edge_mask >= masks.tucker_edge_mask))   # no real slot moves

    def test_smaller_ranks_cut_the_cores(self):
        """As the ragged one: the first of each edge's slots."""
        np.random.seed(1)
        a = t3.TuckerTensorTrain.randn(SHAPE, (4, 5, 3, 4), (1, 4, 5, 4, 1))
        to = (2, 6, 1, 4), (1, 3, 5, 2, 1)
        for x, masks in (ut3.from_t3(a, n=6, r=6), with_gaps(*ut3.from_t3(a))):
            y, y_masks = ut3.resize(x, masks, *to)
            np.testing.assert_allclose(ut3.to_dense(y, y_masks), a.resize(SHAPE, *to).to_dense(), atol=1e-12)

    def test_ranks_for_each_element(self):
        np.random.seed(2)
        x, masks = ut3.randn(SHAPE, (2, 2, 2, 2), (1, 2, 2, 2, 1), stack_shape=(2,))
        x, masks = x.widened(n=5, r=5), masks.widened(n=5, r=5)
        tucker, tt = np.array([[3, 4]] * 4), np.array([[1, 1], [3, 5], [4, 2], [2, 2], [1, 1]])
        y, y_masks = ut3.resize(x, masks, tucker, tt)
        np.testing.assert_array_equal(y_masks.tucker_ranks, tucker)
        np.testing.assert_array_equal(y_masks.tt_ranks, tt)
        np.testing.assert_allclose(ut3.to_dense(y, y_masks), ut3.to_dense(x, masks), atol=1e-12)

    def test_refusals_and_sharing(self):
        x, masks = ut3.randn((5, 5, 4), (2, 2, 3), (1, 2, 2, 1))
        with self.assertRaisesRegex(ValueError, 'do not fit the padded width'):
            ut3.resize(x, masks, (4, 4, 4), (1, 2, 2, 1))
        with self.assertRaisesRegex(Exception, 'tied'):
            ut3.resize(x, masks, (3, 3, 3), (1, 2, 2, 1), sharing=(0, 0, 1))
        x, masks = ut3.shared(ut3.COREWISE, (0, 0, 1)).base_point(x, masks)
        y, y_masks = ut3.resize(x, masks, (3, 3, 3), (1, 2, 2, 1), sharing=(0, 0, 1))
        self.assertTrue(ut3.has_shared_tucker_factors(y, y_masks, (0, 0, 1)))
        with self.assertRaises(ValueError):
            ut3.resize(x, masks, (3, 2, 3), (1, 2, 2, 1), sharing=(0, 0, 1))

    @unittest.skipUnless(common.jax_available, 'jax not available')
    def test_traced_ranks(self):
        import jax
        x, masks = ut3.randn(SHAPE, (2, 2, 2, 2), (1, 2, 2, 2, 1))
        x, masks = x.widened(n=5, r=5), masks.widened(n=5, r=5)
        count = []

        def resized(x, masks, tucker, tt):
            count.append(1)
            return ut3.resize(x, masks, tucker, tt)
        for tucker, tt in (((3, 4, 2, 5), (1, 3, 5, 2, 1)), ((2, 2, 2, 3), (1, 2, 2, 2, 1))):
            y, y_masks = jax.jit(resized)(x, masks, np.array(tucker), np.array(tt))
            np.testing.assert_array_equal(y_masks.tucker_ranks, tucker)
            np.testing.assert_allclose(ut3.to_dense(y, y_masks), ut3.to_dense(x, masks), atol=1e-4)
        self.assertEqual(len(count), 1)


class TestContinuationRanks(unittest.TestCase):

    def iterates(self):
        """Tensors whose edges are conditioned differently, at ranks with and without room."""
        i, j, k, l = np.ogrid[1:7, 1:6, 1:7, 1:8]
        A = 1.0 / (i + 2 * j + 4 * k + 9 * l)
        rng = np.random.default_rng(0)
        for ranks in ((1, 1, 1, 1), (2, 2, 2, 2), (3, 2, 3, 2), (6, 5, 6, 7)):
            yield t3.TuckerTensorTrain.t3svd_dense(A, max_tucker_ranks=ranks, max_tt_ranks=max(ranks))[0]
        yield t3.TuckerTensorTrain.t3svd_dense(A + 1e-3 * rng.standard_normal(A.shape), max_tucker_ranks=3, max_tt_ranks=3)[0]

    def test_the_ragged_proposal(self):
        for number, a in enumerate(self.iterates()):
            for options in ({}, {'tau': 1.5}, {'tau': 1.0, 'max_grow': 1}, {'n_chunk': 2, 'tau': 2.0}, {'kappa_guard': 5.0}, {'rtol': 1e-2}, {'atol': 1e-3, 'tau': 2.0}):
                with self.subTest(number=number, options=options):
                    want = a.continuation_ranks(**options)
                    self.assertEqual(ut3.continuation_ranks(*ut3.from_t3(a), **options), want)
                    self.assertEqual(ut3.continuation_ranks(*with_gaps(*ut3.from_t3(a)), **options), want)

    def test_shared(self):
        np.random.seed(0)
        i, j, k = np.ogrid[1:7, 1:7, 1:7]
        a = t3.TuckerTensorTrain.t3svd_dense(1.0 / (i + 2 * j + 4 * k))[0].share((0, 0, 1), max_tucker_ranks=2, max_tt_ranks=2)
        for options in ({}, {'tau': 1.0, 'max_grow': 1}):
            self.assertEqual(ut3.continuation_ranks(*ut3.from_t3(a, n=4, r=4), sharing=(0, 0, 1), **options), a.continuation_ranks(sharing=(0, 0, 1), **options))

    def test_wide_legs_stay(self):
        np.random.seed(0)
        a = t3.TuckerTensorTrain.randn(SHAPE, (2, 2, 2, 2), (2, 2, 2, 2, 3))
        want = a.continuation_ranks()
        self.assertEqual((want[1][0], want[1][-1]), (2, 3))
        self.assertEqual(ut3.continuation_ranks(*with_gaps(*ut3.from_t3(a))), want)


if __name__ == '__main__':
    unittest.main()
