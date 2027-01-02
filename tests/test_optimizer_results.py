# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
"""What the signatures of the frontend optimizers, of ``augmented_start`` and of ``LocalModel`` say in words of the object they
return, which the type language cannot say because it depends on the geometry: the ranks, the boundary legs, the masks, the ties.
Read from the cores and the masks by hand."""
import unittest

import numpy as np

import t3toolbox.fitting as fitting
import t3toolbox.manifold as t3m
import t3toolbox.optimizers as optimizers
import t3toolbox.tucker_tensor_train as t3
import t3toolbox.uniform as ut3

SHAPE, SHARING = (5, 5, 7), (0, 0, 1)
RANKS = ((2, 2, 4), (1, 3, 5, 1))                  # not minimal: the last Tucker core and TT bond allow 4 = min(4, 5)
MINIMAL = ((2, 2, 4), (1, 2, 4, 1))                # r1 <= 1*2, r2 <= min(r1*2, 4) = 4, n3 <= r2 = 4


def ranks_of(x):
    return tuple(int(n) for n in np.asarray(x.tucker_ranks)), tuple(int(r) for r in np.asarray(x.tt_ranks))


def orthonormality(frame):
    """The largest entry of (core^T core - 1) over the ragged frame's four stores, each in its direction."""
    grams = [np.einsum('ao,bo->ab', D, D) for D in frame.down_tucker_cores]
    grams += [np.einsum('aib,ajb->ij', U, U) for U in frame.up_tt_cores]
    grams += [np.einsum('aib,aic->bc', L, L) for L in frame.left_tt_cores[:-1]]
    grams += [np.einsum('aib,cib->ac', R, R) for R in frame.right_tt_cores[1:]]
    return max(float(np.max(np.abs(g - np.eye(len(g))))) for g in grams)


class TestOptimizerResults(unittest.TestCase):
    def setUp(self):
        np.random.seed(0)
        target = t3.TuckerTensorTrain.randn(SHAPE, (2, 2, 3), (1, 2, 3, 1))
        ww = [np.random.randn(60, N) for N in SHAPE]
        self.batch = fitting.ProbeBatch((), ww, target.probe(ww))
        x0 = t3.TuckerTensorTrain.randn(SHAPE, *RANKS)
        self.starts = {'ragged': (x0, self.batch), 'uniform': (ut3.from_t3(x0), self.batch.pack())}

    def test_ranks_legs_masks_and_ties(self):
        runs = {'gradient_descent': lambda g, b, x: optimizers.gradient_descent(g, b, x, n_iter=2),
                'mc_sgd': lambda g, b, x: optimizers.mc_sgd(g, b, x, np.random.default_rng(0), 30, max_iter=2),
                'newton_cg': lambda g, b, x: optimizers.newton_cg(g, b, x, max_newton=2)}
        for name_of_base, expected in (('MANIFOLD', MINIMAL), ('COREWISE', RANKS)):
            for shared in (False, True):
                for layer, (x0, batch) in self.starts.items():
                    module = t3m if layer == 'ragged' else ut3
                    base = getattr(module, name_of_base)
                    for name, run in runs.items():
                        with self.subTest(base=type(base).__name__, shared=shared, layer=layer, run=name):
                            x, stats = run(module.shared(base, SHARING) if shared else base, batch, x0)
                            self.assertIs(type(x), type(x0))
                            x, masks = (x, None) if layer == 'ragged' else x
                            self.assertEqual(ranks_of(x if layer == 'ragged' else masks), expected)
                            B = x.tucker_cores if layer == 'ragged' else x.tucker_supercore
                            self.assertEqual(bool(np.allclose(B[0], B[1])), shared)      # x0's own two factors differ
                            if layer == 'uniform':
                                for mask in masks.data:
                                    self.assertTrue(np.all(mask[..., :-1] >= mask[..., 1:]))       # a prefix


class TestBasePoints(unittest.TestCase):
    def test_the_base_point_of_a_model_and_of_an_augmented_start(self):
        np.random.seed(1)
        shape = (5, 6, 7)
        ww = [np.random.randn(60, N) for N in shape]
        batch = fitting.ProbeBatch((), ww, t3.TuckerTensorTrain.randn(shape, (3, 4, 3), (1, 3, 3, 1)).probe(ww))
        x = t3.TuckerTensorTrain.randn(shape, (2, 3, 2), (1, 2, 2, 1))
        points = {'model': fitting.local_model(t3m.MANIFOLD, batch, x).base_point,
                  'start': fitting.augmented_start(t3m.MANIFOLD, batch, x, (3, 4, 3), (1, 3, 3, 1))[0]}
        for name, p in points.items():
            with self.subTest(name):
                self.assertLess(orthonormality(p.frame), 1e-12)
                self.assertEqual((p.frame.left_tt_cores[0].shape[0], p.frame.right_tt_cores[-1].shape[-1]), (1, 1))
                self.assertLess(np.linalg.norm(p.to_t3().to_dense() - x.to_dense()), 1e-12 * np.linalg.norm(x.to_dense()))


if __name__ == '__main__':
    unittest.main()
