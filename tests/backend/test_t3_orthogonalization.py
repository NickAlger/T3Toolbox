# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""Direct tests for the orthogonalization backend's untested public surface (Phase D of the 2026-08-22
review, finding R2-9; promoted from ``repros/R2/r2_04_orthogonalization.py``): ``t3_right_orthogonalize``,
the relative-to-core orthogonalizations, the five single-core SVD steps, and
``t3_up_orthogonalize_tt_cores`` -- each must preserve the represented tensor and attain its
orthogonality contract."""
import unittest
import numpy as np

import t3toolbox.tucker_tensor_train as t3
from t3toolbox.backend.algebra import t3_orthogonalization as O, t3_conversions as C
from t3toolbox.backend.algebra.tt_orthogonalization import tt_left_orthogonalize

STRUCTS = [((4,), (3,), (1, 1)),
           ((4, 5), (3, 2), (1, 3, 1)),
           ((4, 5, 6, 3), (3, 2, 4, 2), (1, 2, 3, 2, 1)),
           ((3, 5, 6), (4, 2, 3), (2, 2, 3, 2))]          # unsquashed boundary tails
STACKS = [(), (2,), (2, 3)]


def _dense(d):
    return C.t3_to_dense(d)


def _relerr(a, b):
    return float(np.linalg.norm(np.asarray(a) - np.asarray(b)) / np.linalg.norm(np.asarray(b)))


def _tucker_res(B):
    return float(np.abs(np.einsum('...io,...jo->...ij', B, B) - np.eye(B.shape[-2])).max())


def _left_res(G):
    return float(np.abs(np.einsum('...aib,...aic->...bc', G, G) - np.eye(G.shape[-1])).max())


def _right_res(G):
    return float(np.abs(np.einsum('...aib,...cib->...ac', G, G) - np.eye(G.shape[-3])).max())


def _up_res(G):
    return float(np.abs(np.einsum('...aib,...ajb->...ij', G, G) - np.eye(G.shape[-2])).max())


class TestRightOrthogonalize(unittest.TestCase):
    def setUp(self):
        np.random.seed(0)

    def test_preserves_tensor_and_right_orthogonal(self):
        for shape, tr, ttr in STRUCTS:
            for ss in STACKS:
                with self.subTest(shape=shape, stack=ss):
                    x = t3.TuckerTensorTrain.randn(shape, tr, ttr, stack_shape=ss).data
                    y = O.t3_right_orthogonalize(x)
                    self.assertLess(_relerr(_dense(y), _dense(x)), 1e-12)
                    self.assertLess(float(np.max(O.t3_orthogonality_residual(y, 'right'))), 1e-12)


class TestColumnsOfDifferentSizes(unittest.TestCase):
    def test_each_column_is_accurate(self):
        """The error in each column of the core that is factored is relative to that column. The cores beside it are the identity, so the tensor is that
        core, with its columns along one axis."""
        rng = np.random.default_rng(0)
        sizes = np.array([1.0, 1e17, 1e-17, 0.0, 1e-300])
        A, B = rng.standard_normal((2, 4, 5)) * sizes, rng.standard_normal((5, 6)) * sizes[:, None]
        I4, I5 = np.eye(4), np.eye(5)
        for name, f, x, T, axis in [      # the T3 x, its tensor with both legs open, the axis that numbers the columns
                ('left', O.t3_left_orthogonalize, ((I4, I5), (A, I5[:, :, None])), A[..., None], 2),
                ('right', O.t3_right_orthogonalize, ((I5, I4), (I5[None], A.transpose(2, 1, 0))), A.transpose(2, 1, 0)[None], 1),
                ('down', O.t3_down_orthogonalize_tucker_cores, ((B,), (I5[None],)), B.T[None], 2)]:
            with self.subTest(name):
                error = np.moveaxis(C.t3_to_dense(f(x), 'open', 'open') - T, axis, -1).reshape(-1, 5)
                self.assertTrue(np.all(np.abs(error).max(axis=0) <= 1e-12 * sizes), np.abs(error).max(axis=0))


class TestSingularBasis(unittest.TestCase):
    def test_each_bond_of_a_right_orthogonal_chain(self):
        """On a right-orthogonal T3 the left cores up to a bond hold the left singular vectors ``Q`` of the tensor there: with ``A`` its unfolding,
        ``Q^T A A^T Q = diag(s^2)``, the largest first."""
        np.random.seed(0)
        x = O.t3_right_orthogonalize(t3.TuckerTensorTrain.randn((4, 5, 6), (3, 4, 3), (2, 4, 3, 2)).data)
        T = C.t3_to_dense(x, 'open', 'open')
        tucker_cores, left_cores = x[0], tt_left_orthogonalize(x[1])
        Q = np.einsum('anb,nN->aNb', left_cores[0], tucker_cores[0])
        for k, A in [(1, T.reshape(8, -1)), (2, T.reshape(40, -1))]:
            with self.subTest(bond=k):
                if k == 2:
                    Q = np.einsum('aNb,bmc,mM->aNMc', Q, left_cores[1], tucker_cores[1])
                Q_k, s = Q.reshape(len(A), -1), np.linalg.svd(A, compute_uv=False)
                np.testing.assert_allclose(Q_k.T @ A @ A.T @ Q_k, np.diag(s[:Q_k.shape[1]] ** 2), rtol=0, atol=1e-10 * s[0] ** 2)


class TestOrthogonalityResidual(unittest.TestCase):
    def test_edge_of_rank_zero(self):
        """An edge of rank 0 has no entries to deviate. The largest deviation is that of ``B_0 B_0^T = 4 I``, here 3."""
        B, G = 2.0 * np.eye(2, 4), np.eye(2)
        for side, x in [('left',  ((B, np.zeros((0, 5))), (G[None, :, :], np.zeros((2, 0, 1))))),
                        ('right', ((np.zeros((0, 5)), B), (np.zeros((1, 0, 2)), G[:, :, None])))]:
            with self.subTest('Tucker edge', side=side):
                self.assertAlmostEqual(float(O.t3_orthogonality_residual(x, side)), 3.0)
            with self.subTest('bond', side=side):
                y = ((B, B), (np.zeros((1, 2, 0)), np.zeros((0, 2, 1))))
                self.assertAlmostEqual(float(O.t3_orthogonality_residual(y, side)), 3.0)


class TestRelativeToCoreOrthogonalizations(unittest.TestCase):
    def setUp(self):
        np.random.seed(0)

    def test_relative_to_tucker_core(self):
        # everything orthogonal EXCEPT tucker core ii; tensor preserved; tt core ii up-orthonormal
        for shape, tr, ttr in STRUCTS[1:3]:
            for ss in [(), (2,)]:
                x = t3.TuckerTensorTrain.randn(shape, tr, ttr, stack_shape=ss).data
                X = _dense(x)
                for ii in range(len(shape)):
                    with self.subTest(shape=shape, stack=ss, ii=ii):
                        tk, tt = O.t3_orthogonalize_relative_to_tucker_core(x, ii)
                        self.assertLess(_relerr(_dense((tk, tt)), X), 1e-12)
                        res = max([_tucker_res(B) for j, B in enumerate(tk) if j != ii]
                                  + [_left_res(G) for G in tt[:ii]]
                                  + [_right_res(G) for G in tt[ii + 1:]] + [_up_res(tt[ii])])
                        self.assertLess(res, 1e-12)

    def test_relative_to_tt_core(self):
        for shape, tr, ttr in STRUCTS[1:3]:
            for ss in [(), (2,)]:
                x = t3.TuckerTensorTrain.randn(shape, tr, ttr, stack_shape=ss).data
                X = _dense(x)
                for ii in range(len(shape)):
                    with self.subTest(shape=shape, stack=ss, ii=ii):
                        tk, tt = O.t3_orthogonalize_relative_to_tt_core(x, ii)
                        self.assertLess(_relerr(_dense((tk, tt)), X), 1e-12)
                        res = max([_tucker_res(B) for B in tk]
                                  + [_left_res(G) for G in tt[:ii]]
                                  + [_right_res(G) for G in tt[ii + 1:]])
                        self.assertLess(res, 1e-12)


class TestSingleCoreSvdSteps(unittest.TestCase):
    def setUp(self):
        np.random.seed(0)

    def test_each_step_preserves_tensor(self):
        steps = [('down_svd_tucker', O.t3_down_svd_tucker_core), ('left_svd_tt', O.t3_left_svd_tt_core),
                 ('right_svd_tt', O.t3_right_svd_tt_core), ('down_svd_tt', O.t3_down_svd_tt_core),
                 ('up_svd_tt', O.t3_up_svd_tt_core)]
        for shape, tr, ttr in STRUCTS[1:3]:
            for ss in [(), (2,)]:
                x = t3.TuckerTensorTrain.randn(shape, tr, ttr, stack_shape=ss).data
                X = _dense(x)
                for ii in range(len(shape)):
                    for name, f in steps:
                        if (name, ii) in (('left_svd_tt', len(shape) - 1), ('right_svd_tt', 0)):
                            continue                                      # no neighbour to take the factor: refused
                        with self.subTest(shape=shape, stack=ss, ii=ii, step=name):
                            nx, _sv = f(x, ii)
                            self.assertLess(_relerr(_dense(nx), X), 1e-12)


class TestUpOrthogonalizeTtCores(unittest.TestCase):
    def setUp(self):
        np.random.seed(0)

    def test_coordinate_outer_split(self):
        # (coordinates, outer) represent the same tensor; the outer cores are up-orthonormal
        for shape, tr, ttr in STRUCTS:
            for ss in STACKS:
                with self.subTest(shape=shape, stack=ss):
                    x = t3.TuckerTensorTrain.randn(shape, tr, ttr, stack_shape=ss).data
                    V, Uc = O.t3_up_orthogonalize_tt_cores(x)
                    self.assertLess(_relerr(_dense((V, Uc)), _dense(x)), 1e-12)
                    self.assertLess(max(_up_res(G) for G in Uc), 1e-12)
