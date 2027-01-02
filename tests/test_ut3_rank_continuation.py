# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""``ut3.continuation_ranks``, against the ragged function of the same name."""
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
            for options in ({}, {'tau': 1.5}, {'tau': 1.0, 'max_grow': 1}, {'n_chunk': 2, 'tau': 2.0}, {'kappa_guard': 5.0}):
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
