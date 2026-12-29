# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""The reference module against a second way of saying the same thing: every slot contracted, after the padding is set to zero by hand."""
import unittest

import numpy as np

import t3toolbox.uniform as ut3
from _uniform_reference import (assert_close, assert_orthogonal, coordinate_real_slots, edge_ranks, edge_singular_values, dense, dense_element, dense_tangent, dense_tangent_element, frame_blocks, frame_real_slots, matricization, orthonormal_frame,
                                coordinate_blocks, orthogonal_t3, random_corewise_vector, random_frame, random_masks, random_t3, random_tangent, random_vectors, real_blocks, real_slots, tied, unfolding,
                                with_legs_of)


class TestDense(unittest.TestCase):

    def setUp(self):
        self.rng = np.random.default_rng(0)

    def test_dense_is_the_contraction_of_all_slots_once_the_padding_is_zero(self):
        for stack in ((), (2,), (2, 3)):
            with self.subTest(stack=stack):
                x, masks = random_t3(self.rng, stack=stack)
                a, b = self.rng.standard_normal((2,) + stack + (x.r,))
                real_B, real_G = real_slots(x.shape, x.N, masks)
                B, G = np.where(real_B, x.tucker_supercore, 0.0), np.where(real_G, x.tt_supercore, 0.0)
                for c in np.ndindex(*stack):
                    (B0, B1, B2), (G0, G1, G2) = B[(slice(None),) + c], G[(slice(None),) + c]
                    full = np.einsum('aib,bjc,ckd,ix,jy,kz->axyzd', G0, G1, G2, B0, B1, B2)[:, :4, :5, :6, :]
                    mr = masks.tt_edge_mask[(slice(None),) + c]
                    assert_close(dense_element(x, masks, c), full.sum(axis=(0, -1)))
                    assert_close(dense_element(x, masks, c, a[c], b[c]), np.einsum('a,axyzd,d->xyz', a[c], full, b[c]))
                    assert_close(dense_element(x, masks, c, 'open', 'open'), full[mr[0]][..., mr[-1]])
                    assert_close(dense(x, masks, a, b)[c], np.einsum('a,axyzd,d->xyz', a[c], full, b[c]))
                    assert_close(dense(x, masks, a[c], 'ones')[c], np.einsum('a,axyzd->xyz', a[c], full))

    def test_no_masks_means_every_slot(self):
        x, masks = random_t3(self.rng, junk=1.0)
        (B0, B1, B2), (G0, G1, G2) = x.tucker_supercore, x.tt_supercore
        full = np.einsum('aib,bjc,ckd,ix,jy,kz->xyz', G0, G1, G2, B0, B1, B2)[:4, :5, :6]
        assert_close(dense(x, None), full)

    def test_one_mode_and_rank_zero(self):
        x, masks = random_t3(self.rng, shape=(7,), legs=(2, 2))
        (B,), (G,) = real_blocks(x, masks)
        assert_close(dense(x, masks), np.einsum('anb,nN->N', G, B))
        x, masks = random_t3(self.rng, tucker_ranks=[2, 0, 3])
        self.assertEqual(float(np.abs(dense(x, masks)).max()), 0.0)


class TestRandomT3(unittest.TestCase):

    def test_what_it_promises(self):
        rng = np.random.default_rng(1)
        x, masks = random_t3(rng, stack=(2, 3), legs=(2, 3))
        self.assertEqual((x.shape, x.stack_shape, x.n, x.r), ((4, 5, 6), (2, 3), 4, 5))
        self.assertTrue(np.all(masks.tt_ranks[0] == 2) and np.all(masks.tt_ranks[-1] == 3))
        self.assertTrue(np.all(masks.tucker_ranks >= 1) and np.all(masks.tucker_ranks < x.n))            # padding on every edge
        self.assertGreater(len({tuple(row) for row in masks.tucker_ranks.reshape(3, -1).T}), 1)          # the ranks vary over the stack
        real_B, real_G = real_slots(x.shape, x.N, masks)
        self.assertGreater(np.abs(x.tucker_supercore[~real_B]).mean(), 100.0)                            # junk
        self.assertLess(np.abs(x.tucker_supercore[real_B]).max(), 10.0)
        self.assertEqual({random_t3(rng)[0].N for _ in range(40)}, {6, 7})                               # with and without padding on the largest mode
        self.assertEqual(random_t3(rng, N=9)[0].N, 9)
        self.assertEqual(random_t3(rng, dtype=np.float32)[0].tt_supercore.dtype, np.float32)


class TestRandomVectors(unittest.TestCase):

    def setUp(self):
        self.rng = np.random.default_rng(5)

    def test_random_vectors(self):
        """One vector for each mode, stacked over the axes given: ordinary numbers within the mode's size, and junk past it."""
        ww = random_vectors(self.rng, (4, 5, 6), 7, (2, 3))
        self.assertEqual((ww.array.shape, ww.mode_sizes), ((3, 2, 3, 7), (4, 5, 6)))
        for i, size in enumerate((4, 5, 6)):
            self.assertLess(np.abs(ww.array[i, ..., :size]).max(), 10.0)
            self.assertGreater(np.abs(ww.array[i, ..., size:]).max(), 100.0)

    def test_random_corewise_vector(self):
        """Arrays of the shapes of the supercores, with the stack K before that of x: ordinary numbers at the real slots of x, and junk elsewhere."""
        x, masks = random_t3(self.rng, stack=(2,))
        for cls in (ut3.UT3CorewiseTangentSupercores, ut3.UT3CorewiseCotangentSupercores):
            v = random_corewise_vector(self.rng, x, masks, (3, 4), cls)
            self.assertIsInstance(v, cls)
            for A, S, real in zip(v.coordinates, x.supercores, real_slots(x.shape, x.N, masks)):
                self.assertEqual(A.shape, S.shape[:1] + (3, 4) + S.shape[1:])
                A = np.moveaxis(A, (1, 2), (0, 1))                                   # the stack K first, then the shape of ``real``
                self.assertLess(np.abs(A[:, :, real]).max(), 10.0)
                self.assertGreater(np.abs(A[:, :, ~real]).max(), 100.0)


class TestAssertClose(unittest.TestCase):

    def test_what_it_accepts_and_refuses(self):
        a = np.array([1.0, 2.0, 1000.0])
        assert_close(a + 1e-7, a)                                    # 1e-7 against the scale 1000
        assert_close(np.float32(1.0) + np.float32(5e-5), 1.0)
        assert_close(np.zeros(3) + 1e-12, np.zeros(3), scale=1.0)
        for actual, expected, options in ((a + 1e-5, a, {}), (a[:2], a, {}), (1.0, a, {}), (np.zeros(3), np.zeros(3), {}),
                                          (np.array([np.nan, 2.0, 1000.0]), a, {}), (a + 1e-7, a, dict(rtol=1e-12))):
            with self.assertRaises(AssertionError):
                assert_close(actual, expected, **options)


class TestMatrices(unittest.TestCase):

    def test_the_matrices_at_the_edges(self):
        T = np.random.default_rng(2).standard_normal((2, 3, 4, 5, 3))                   # legs of 2 and 3, modes 3, 4, 5
        assert_close(matricization(T, 1), np.stack([T[:, :, k].ravel() for k in range(4)]))
        assert_close(unfolding(T, 2), np.stack([T[a, i, j].ravel() for a in range(2) for i in range(3) for j in range(4)]))
        self.assertEqual((unfolding(T, 0).shape, unfolding(T, 3).shape), ((2, 180), (120, 3)))

    def test_the_ranks_at_the_edges(self):
        """A tensor made of cores of known ranks needs those ranks, and no more than its matrices allow. Two modes with one factor share an edge."""
        rng = np.random.default_rng(4)
        B = [rng.standard_normal((2, 5)), rng.standard_normal((3, 6)), rng.standard_normal((2, 5))]
        G = [rng.standard_normal((2, 2, 3)), rng.standard_normal((3, 3, 2)), rng.standard_normal((2, 2, 1))]
        T = np.einsum('aib,bjc,cke,ix,jy,kz->axyze', *G, *B)
        self.assertEqual(edge_ranks(T), ([2, 3, 2], [2, 3, 2, 1]))
        self.assertEqual([len(s) for s in edge_singular_values(T)[0]], [5, 6, 5])
        self.assertEqual(edge_ranks(T, groups=[(0, 2)])[0], [4, 3, 4])                  # two factors of rank 2 side by side
        B[2] = B[0]
        T = np.einsum('aib,bjc,cke,ix,jy,kz->axyze', *G, *B)
        self.assertEqual(edge_ranks(T, groups=[(0, 2)])[0], [2, 3, 2])                  # one factor, shared
        self.assertEqual(edge_ranks(np.zeros((1, 3, 4, 1))), ([0, 0], [0, 0, 0]))


class TestInputsWithAProperty(unittest.TestCase):

    def setUp(self):
        self.rng = np.random.default_rng(3)

    def test_orthogonal_t3(self):
        x, masks = random_t3(self.rng, shape=(5, 6, 7), stack=(2,), n=5, r=6, tucker_ranks=3, tt_ranks=[2, 4, 4, 3])
        for toward in (0, 1, 2):
            y = orthogonal_t3(x, masks, toward)
            for c in ((0,), (1,)):
                tucker_cores, tt_cores = real_blocks(y, masks, c)
                for i, (B, G) in enumerate(zip(tucker_cores, tt_cores)):
                    assert_close(B @ B.T, np.eye(len(B)))
                    if i < toward:
                        assert_close(np.einsum('anb,anc->bc', G, G), np.eye(G.shape[2]))
                    if i > toward:
                        assert_close(np.einsum('anb,cnb->ac', G, G), np.eye(G.shape[0]))
            real_B, real_G = real_slots(x.shape, x.N, masks)
            self.assertTrue(np.array_equal(y.tucker_supercore[~real_B], x.tucker_supercore[~real_B]))       # the padding is as it was
            self.assertTrue(np.array_equal(y.tt_supercore[toward], x.tt_supercore[toward]))
        with self.assertRaises(ValueError):
            orthogonal_t3(*random_t3(self.rng, tucker_ranks=1, tt_ranks=[1, 4, 1, 1]), 0)               # a bond of 4 over 1 * 1

    def test_assert_orthogonal(self):
        """It accepts what orthogonal_t3 makes, toward the same core only, and refuses one element of a stack that is not."""
        x, masks = random_t3(self.rng, shape=(5, 6, 7), stack=(2,), n=5, r=6, tucker_ranks=3, tt_ranks=[2, 4, 4, 3])
        y = orthogonal_t3(x, masks, 1)
        assert_orthogonal(y, masks, 1)
        for toward in (0, 2):
            with self.assertRaises(AssertionError):
                assert_orthogonal(y, masks, toward)
        G = y.tt_supercore.copy()
        G[0, 1] *= 2.0                                                                  # TT core 0 of stack element 1
        with self.assertRaises(AssertionError):
            assert_orthogonal(ut3.UT3Supercores(y.tucker_supercore, G, y.shape), masks, 1)

    def test_a_rank_that_does_not_fit_says_so(self):
        with self.assertRaisesRegex(ValueError, 'legs'):
            random_t3(self.rng, r=2)
        x, masks = random_t3(self.rng, stack=(2,), legs=(np.array([1, 2]), 3))          # a leg rank for each stack element
        np.testing.assert_array_equal(masks.tt_ranks[[0, -1]], [[1, 2], [3, 3]])

    def test_tied_and_with_legs_of(self):
        x, masks = random_t3(self.rng, shape=(5, 6, 5, 5), stack=(2,), junk=1.0)
        y, y_masks = tied(x, masks, ('a', 'b', 'a', 'a'))
        for c in ((0,), (1,)):
            tucker_cores, _ = real_blocks(y, y_masks, c)
            assert_close(tucker_cores[2], tucker_cores[0])
            assert_close(tucker_cores[3], tucker_cores[0])
            assert_close(tucker_cores[1], real_blocks(x, masks, c)[0][1])
        self.assertTrue(np.array_equal(y_masks.tucker_edge_mask[[2, 3]], y_masks.tucker_edge_mask[[0, 0]]))
        _, wider = random_t3(self.rng, shape=(5, 6, 5, 5), stack=(2,), r=7)
        fitted = with_legs_of(wider, masks, (0,))
        self.assertTrue(np.array_equal(fitted.tt_edge_mask[0][..., :5], masks.tt_edge_mask[0]) and not fitted.tt_edge_mask[0][..., 5:].any())
        self.assertTrue(np.array_equal(fitted.tt_edge_mask[1:], wider.tt_edge_mask[1:]))


class TestFrames(unittest.TestCase):

    def setUp(self):
        self.rng = np.random.default_rng(4)

    def test_dense_tangent_is_the_sum_of_the_six_chains_once_the_padding_is_zero(self):
        for C, K in (((), ()), ((2,), ()), ((), (3,)), ((2,), (3, 2))):
            with self.subTest(C=C, K=K):
                frame, masks = random_frame(self.rng, stack=C)
                v = random_tangent(self.rng, frame, masks, K)
                a, b = self.rng.standard_normal(C + (frame.rL,)), self.rng.standard_normal(C + (frame.rR,))
                cores = [np.where(real, S, 0.0) for S, real in zip(frame.supercores, frame_real_slots(frame.shape, frame.N, masks))]
                for s in np.ndindex(*v.stack_shape):
                    c = s[len(K):]
                    (D0, D1, D2), (U0, U1, U2), (L0, L1, L2), (R0, R1, R2) = (S[(slice(None),) + c] for S in cores)
                    mD, mU, mL, mR = (m[(slice(None),) + c] for m in masks.data)
                    V, H = (A[(slice(None),) + s] for A in v.coordinates)
                    V = [np.where(mU[i][:, None], V[i], 0.0) for i in range(3)]
                    H = [np.where(mL[i][:, None, None] & mD[i][None, :, None] & mR[i + 1][None, None, :], H[i], 0.0) for i in range(3)]
                    one = lambda G0, G1, G2, B0, B1, B2: np.einsum('aib,bjc,ckd,ix,jy,kz->axyzd', G0, G1, G2, B0, B1, B2, optimize=True)[:, :4, :5, :6, :]
                    full = (one(U0, R1, R2, V[0], D1, D2) + one(L0, U1, R2, D0, V[1], D2) + one(L0, L1, U2, D0, D1, V[2])
                            + one(H[0], R1, R2, D0, D1, D2) + one(L0, H[1], R2, D0, D1, D2) + one(L0, L1, H[2], D0, D1, D2))
                    assert_close(dense_tangent_element(v, masks, s), full.sum(axis=(0, -1)))
                    assert_close(dense_tangent_element(v, masks, s, 'open', 'open'), full[mL[0]][..., mR[-1]])
                    assert_close(dense_tangent_element(v, masks, s, a[c], 'open'), np.einsum('a,axyzd->xyzd', a[c], full)[..., mR[-1]])
                    assert_close(dense_tangent(v, masks, a, b)[s], np.einsum('a,axyzd,d->xyz', a[c], full, b[c]))

    def test_what_stands_at_a_frame(self):
        """A stack K of vectors or of covectors, or a point: ordinary numbers at the real slots of the frame's coordinates, and junk elsewhere."""
        frame, masks = random_frame(self.rng, stack=(2,))
        for cls, K in ((ut3.UT3TangentSupercores, (3, 4)), (ut3.UT3CotangentSupercores, (3,)), (ut3.UT3BasePointSupercores, ())):
            v = random_tangent(self.rng, frame, masks, K, cls=cls)
            self.assertIsInstance(v, cls)
            self.assertIs(v.frame, frame)
            pair = v.centers if cls is ut3.UT3BasePointSupercores else v.coordinates
            for A, shape, real in zip(pair, frame.coordinate_shapes, coordinate_real_slots(frame.shape, frame.N, masks, K)):
                self.assertEqual((A.shape, real.shape), (shape[:1] + K + (2,) + shape[1:],) * 2)             # (d,) + K + C + the core
                self.assertLess(np.abs(A[real]).max(), 10.0)
                self.assertGreater(np.abs(A[~real]).max(), 100.0)
        mD, mU, mL, mR = masks.data
        real_V, real_H = coordinate_real_slots(frame.shape, frame.N, masks)
        for i, N_i in enumerate(frame.shape):
            for c in ((0,), (1,)):
                self.assertTrue(np.array_equal(real_V[(i,) + c], np.outer(mU[(i,) + c], np.arange(frame.N) < N_i)))
                self.assertTrue(np.array_equal(real_H[(i,) + c], np.einsum('a,n,b->anb', mL[(i,) + c], mD[(i,) + c], mR[(i + 1,) + c])))

    def test_a_frame_with_the_masks_given(self):
        """The cores are drawn for the masks given: here an edge of rank 0 inside each chain, and a stack. The centers of a point are read like coordinates."""
        ranks = np.array([[2, 1], [0, 3], [1, 2], [3, 0]])                               # of the four bonds, at the two frames
        given = ut3.UT3FrameMasks(random_masks(self.rng, 3, (2,), 4), random_masks(self.rng, 3, (2,), 3), random_masks(self.rng, 4, (2,), 5, ranks),
                                  random_masks(self.rng, 4, (2,), 6, ranks[::-1]))
        frame, masks = random_frame(self.rng, masks=given)
        self.assertIs(masks, given)
        self.assertEqual((frame.stack_shape, frame.nD, frame.nU, frame.rL, frame.rR), ((2,), 4, 3, 5, 6))
        for S, real in zip(frame.supercores, frame_real_slots(frame.shape, frame.N, masks)):
            self.assertLess(np.abs(S[real]).max(), 10.0)
            self.assertGreater(np.abs(S[~real]).max(), 100.0)
        down = given.down_mask[:, 0].sum(axis=-1).tolist()                                 # at the first frame, where the left bonds have ranks 2, 0, 1, 3
        self.assertEqual([L.shape for L in frame_blocks(frame, masks, (0,))[2]], [(2, down[0], 0), (0, down[1], 1), (1, down[2], 3)])
        p = random_tangent(self.rng, frame, masks, cls=ut3.UT3BasePointSupercores)
        v = ut3.UT3TangentSupercores(frame, p.centers)
        for A, B in zip(coordinate_blocks(p, masks, (1,)), coordinate_blocks(v, masks, (1,))):
            self.assertEqual([a.shape for a in A], [b.shape for b in B])
            self.assertTrue(all(np.array_equal(a, b) for a, b in zip(A, B)))

    def test_legs_given_as_ranks_or_as_masks(self):
        frame, masks = random_frame(self.rng, stack=(2,), legs=(2, [1, 3]), orthonormal=True)
        self.assertEqual((masks.frame_left_mask[0].sum(axis=-1).tolist(), masks.frame_right_mask[-1].sum(axis=-1).tolist()), ([2, 2], [1, 3]))
        legs = (masks.frame_left_mask[0], masks.frame_right_mask[-1])
        x, x_masks = random_t3(self.rng, stack=(2,), r=7, legs=legs)                   # wider than the frame's legs
        other, other_masks = random_frame(self.rng, stack=(2,), rL=6, legs=legs, orthonormal=True)
        for mask, leg, width in ((x_masks.tt_edge_mask[0], legs[0], 5), (x_masks.tt_edge_mask[-1], legs[1], 6), (other_masks.frame_left_mask[0], legs[0], 5),
                                 (other_masks.frame_right_mask[-1], legs[1], 6)):
            self.assertTrue(np.array_equal(mask[..., :width], leg) and not mask[..., width:].any())
        self.assertEqual(dense_element(x, x_masks, (1,), 'open', 'open').shape, (2, 4, 5, 6, 3))

    def test_an_orthonormal_frame_with_an_edge_of_rank_zero(self):
        frame, masks = random_frame(self.rng, orthonormal=True)
        up = masks.up_mask.copy()
        up[1] = False                                                                   # the up edge of mode 1 has no real slot
        cleared = ut3.UT3FrameMasks(masks.down_mask, up, masks.frame_left_mask, masks.frame_right_mask)
        self.assertEqual(frame_blocks(orthonormal_frame(frame, cleared), cleared)[1][1].shape[1], 0)

    def test_an_orthonormal_frame(self):
        frame, masks = random_frame(self.rng, stack=(2,), orthonormal=True)
        for c in ((0,), (1,)):
            for D, U, L, R in zip(*frame_blocks(frame, masks, c)):
                assert_close(D @ D.T, np.eye(len(D)))
                assert_close(np.einsum('anb,amb->nm', U, U), np.eye(U.shape[1]))
                assert_close(np.einsum('anb,anc->bc', L, L), np.eye(L.shape[2]))
                assert_close(np.einsum('anb,cnb->ac', R, R), np.eye(R.shape[0]))
        plain, _ = random_frame(self.rng)
        self.assertGreater(np.abs(frame_blocks(plain, _, ())[0][0] @ frame_blocks(plain, _, ())[0][0].T - np.eye(len(frame_blocks(plain, _, ())[0][0]))).max(), 0.1)


if __name__ == '__main__':
    unittest.main()
