"""Backend functions on inputs that used to be answered wrongly without a word, or refused though they make sense. Found by the
signature audit (2026-12-22)."""
import unittest

import numpy as np

import t3toolbox as t3t
import t3toolbox.manifold as t3m
import t3toolbox.uniform_tangent_vectors as ubv
from t3toolbox.backend.algebra import ranks, sharing, stacking, t3_operations, tv_operations, ufv_masking, ut3_linalg, ut3_operations, utv_operations
from t3toolbox.backend.base import common, corewise as cw
from t3toolbox.backend.sampling import data_preparation, packing, probing, ut3_sampling

T3, UT3, M = t3t.TuckerTensorTrain, t3t.UniformTuckerTensorTrain, t3m.MANIFOLD


class TestTrees(unittest.TestCase):
    def test_nothing_of_a_tree_is_dropped(self):
        a, b, c = np.ones(2), 2 * np.ones(2), 3 * np.ones(2)
        np.testing.assert_array_equal(stacking.stack(((a, b), (b, c)), (0, 1)), [[a, b], [b, c]])
        for tree, axes in ((((a,), (b, c)), (0, 1)), (((a,), (b, c)), (0,)), (((a, b), (c, (a,))), (0,))):
            with self.subTest(tree=len(tree)), self.assertRaisesRegex(ValueError, 'stack: '):
                stacking.stack(tree, axes)

    def test_a_negative_axis_counts_from_each_arrays_own_end(self):
        A, B = np.arange(8.).reshape(4, 2), np.arange(60.).reshape(5, 6, 2)
        first, second = stacking.unstack((A, B), (-1,))
        for k, (x, y) in enumerate((first, second)):
            np.testing.assert_array_equal(x, A[:, k])
            np.testing.assert_array_equal(y, B[:, :, k])
        with self.assertRaisesRegex(ValueError, 'different sizes'):
            stacking.unstack((A, B), (0,))

    def test_strings_are_leaves(self):
        self.assertTrue(stacking.trees_have_same_structure(('ab', 1), ('c', 2)))
        self.assertFalse(stacking.trees_have_same_structure(('ab', 1), (('c',), 2)))

    def test_corewise(self):
        X = (np.ones(2), (np.ones(3), ()))
        for f in (lambda: cw.corewise_map(lambda a, b: a + b, (np.ones(2),) * 2, (np.ones(2),)), lambda: cw.corewise_map(max, X, X[:1])):
            with self.assertRaisesRegex(ValueError, 'different structures'):
                f()
        x, y = (np.ones((2, 3)), (1.0,)), (np.ones(3), (1.0,))
        for f in (cw.corewise_add, cw.corewise_sub, cw.corewise_dot, cw.corewise_err, lambda x, y: cw.corewise_stack_dot(x, y, 0)):
            f(x, x)
            for pair in ((x, y), (y, x), ((np.ones(2),), (1.0,)), ((np.ones((2, 3)),), (np.ones((1, 3)),))):
                with self.assertRaisesRegex(ValueError, 'different shapes'):
                    f(*pair)
        zeros = cw.corewise_zeros_like((np.array([1.0, np.nan, np.inf]), (2, 3.0)))
        np.testing.assert_array_equal(zeros[0], np.zeros(3))
        self.assertEqual(zeros[1], (0, 0.0))
        self.assertEqual(cw.corewise_stack_dot(X, X, 0), 5.0)
        with self.assertRaisesRegex(ValueError, 'out of range'):
            cw.corewise_stack_sum((np.ones((2, 3)),), 1, 1)


class TestT3s(unittest.TestCase):
    def setUp(self):
        np.random.seed(0)

    def test_a_uniform_stack_has_one_shape(self):
        x, y = (UT3.from_t3(T3.randn(N, (2, 2), (1, 2, 1)), N=7).data for N in ((5, 7), (7, 5)))
        with self.assertRaisesRegex(ValueError, 'one shape'):
            ut3_operations.ut3_stack((x, y))
        self.assertEqual(ut3_operations.ut3_stack((x, x))[0].shape[1], 2)

    def test_the_axes_of_a_sum(self):
        x = T3.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1))
        for axis in (np.array([0, 1]), [0, 1], (0, -2), np.int64(2)):
            over = tuple(int(k) for k in np.atleast_1d(axis))
            np.testing.assert_allclose(x.sum(axis).to_dense(), x.to_dense().sum(axis=over), atol=1e-12)

    def test_the_zero_tensor_is_rounded_to_rank_one(self):
        for x in (T3.zeros((5, 6, 7), (2, 3, 2), (1, 2, 2, 1)), 0.0 * T3.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1))):
            y = x.t3svd(rtol=1e-6)[0]
            self.assertEqual(y.ranks, ((1, 1, 1), (1, 1, 1, 1)))
            np.testing.assert_array_equal(y.to_dense(), np.zeros(x.shape))
            self.assertEqual(x.t3svd(rtol=0.0)[0].ranks, x.t3svd()[0].ranks)            # nothing is asked to be dropped

    def test_one_segment_given_as_lists(self):
        x = T3.randn((5, 6), (2, 3), (1, 2, 1)).data
        self.assertEqual([type(f) for f in t3_operations.t3_concatenate([tuple(map(list, x))])], [tuple, tuple])

    @unittest.skipUnless(common.jax_available, 'jax is not installed')
    def test_a_uniform_t3_times_a_traced_number(self):
        import jax
        x = T3.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1))
        for y in (x, UT3.from_t3(x)):
            got = jax.jit(lambda s: (y * s).to_dense())(jax.numpy.array(2.0))
            np.testing.assert_allclose(got, 2.0 * np.asarray(x.to_dense()), rtol=1e-4)
        self.assertTrue(common.tree_contains_jax(ut3_linalg.ut3_scale(UT3.from_t3(x).data, jax.numpy.array(2.0))[0]))


class TestRanksAndLegs(unittest.TestCase):
    def test_a_boundary_vector_for_each_element_of_a_stack(self):
        """The rank functions read only whether a leg is open."""
        np.random.seed(0)
        x = T3.randn((5, 6, 7), (2, 3, 2), (2, 2, 2, 3), stack_shape=(4,))
        a, b = np.random.randn(4, 2), np.random.randn(4, 3)
        self.assertEqual(x.has_minimal_ranks(left_boundary=a, right_boundary=b), x.has_minimal_ranks())
        self.assertEqual(ranks.compute_minimal_ranks((5, 6), (9, 9), (2, 9, 3), left_boundary=a, right_boundary=b[0]),
                         ((5, 5), (1, 5, 1)))
        with self.assertRaisesRegex(ValueError, 'one stack'):
            ranks.compute_minimal_ranks((5, 6), (2, 2), np.ones((3, 4), int))

    def test_the_zipper_boundary_with_a_vector_for_each_frame(self):
        mask_x, mask_y = np.ones((3, 2, 2), bool), np.ones((2, 2), bool)
        b = np.array([[1.0, 2.0], [3.0, 4.0]])
        got = ut3_linalg.ut3_zipper_boundary(b, mask_x, mask_y, 'left', np.zeros(1))
        np.testing.assert_array_equal(got, np.broadcast_to(np.einsum('ca,cb->cab', b, b), (3, 2, 2, 2)))


class TestSamplingData(unittest.TestCase):
    def test_no_length(self):
        w = [np.ones((2, N)) for N in (3, 4)]
        with self.assertRaisesRegex(ValueError, 'got None'):
            data_preparation.probe_rescale_direction((1,), w, w, None)

    def test_a_uniform_probe_with_an_open_right_leg_unpacked(self):
        """As the docstrings say: the leg moved off the end first."""
        np.random.seed(0)
        x = T3.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 3))
        ux, w = UT3.from_t3(x), [np.random.randn(4, N) for N in x.shape]
        z = ut3_sampling.ut3_probe(ux.data, packing.pack_vectors(w), right_boundary=None)
        ragged = probing.t3_probe(x.data, w, right_boundary=None)
        for got, expected in zip(packing.unpack_vectors(np.moveaxis(z, -1, 1), x.shape), ragged):
            np.testing.assert_allclose(got, np.moveaxis(expected, -1, 0), atol=1e-12)


class TestTangents(unittest.TestCase):
    def setUp(self):
        np.random.seed(0)

    def test_the_pieces_of_a_uniform_tangent_fit_together(self):
        f = M.base_point(UT3.from_t3(T3.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1)))).frame
        V, H = M.randn(f).coordinates
        utv_operations.utv_concatenate([(f.data, (V, H))])
        for bad in ((V[..., :-1, :], H), (V[:-1], H)):
            with self.assertRaisesRegex(ValueError, r'^utv_concatenate: '):
                utv_operations.utv_concatenate([(f.data, bad)])
            with self.assertRaisesRegex(ValueError, r'^utv_stack_frame_stack: '):
                utv_operations.utv_stack_frame_stack(((f.data, bad), (f.data, bad)))
        with self.assertRaisesRegex(ValueError, 'n_tangent = 3'):
            utv_operations.utv_sum_tangent_stack((V, H), 3)

    def test_one_tensor_projected_at_a_stack_of_frames(self):
        """Asked for by an axis of size 1 in the tensor's stack; a tensor with no stack is refused. Beside a stack K of tensors too."""
        x = T3.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1), stack_shape=(3,))
        frames = M.base_point(x).frame, M.base_point(UT3.from_t3(x)).frame
        each = [M.base_point(xk).frame for xk in x.unstack()]
        for K in ((), (2,)):
            z = T3.randn((5, 6, 7), (2, 2, 3), (1, 3, 2, 1), stack_shape=K + (1,))
            z0 = T3(*(tuple(c.reshape(K + c.shape[len(K) + 1:]) for c in f) for f in z.data))
            for frame, zz, z_bare in zip(frames, (z, UT3.from_t3(z)), (z0, UT3.from_t3(z0))):
                with self.subTest(K=K, layer=type(frame).__name__):
                    got = M.project_ambient(frame, zz)
                    self.assertEqual((got.tangent_stack_shape, got.frame_stack_shape), (K, (3,)))
                    dense = np.asarray(got.to_dense())
                    for k, fk in enumerate(each):
                        np.testing.assert_allclose(dense[..., k, :, :, :], M.project_ambient(fk, z0).to_dense(), atol=1e-10)
                    with self.assertRaises(ValueError):
                        M.project_ambient(frame, z_bare)
            z_dense, projected = z.to_dense(), M.project_ambient(frames[0], z)
            np.testing.assert_allclose(M.project_ambient(frames[0], z_dense).to_dense(), projected.to_dense(), atol=1e-10)
            with self.assertRaises(ValueError):
                M.project_ambient(frames[0], z0.to_dense())

    def test_the_shared_retraction_on_raw_data(self):
        """Tied modes keep their real slots in the same places, or are refused; and the up slots may be padded wider than the down ones."""
        S = t3m.shared(M, (0, 0, 1))
        p = S.base_point(T3.randn((6, 6, 5), (2, 2, 2), (1, 2, 2, 1)))
        v = S.randn(p)
        expected = np.asarray(S.retract(p, v).to_dense())
        dense = lambda out: np.asarray(ubv._ut3_from_data(out).to_dense())
        groups = ((0, 1), (2,))
        for nD, nU in ((3, 2), (3, 5), (2, 4), (4, 4)):
            up, uv = ubv.UT3BasePoint.from_t3basepoint(p, nD=nD, nU=nU), ubv.UT3Tangent.from_t3tangent(v, nD=nD, nU=nU)
            aux = sharing.ufv_shared_frame_data(up.frame.data, up.centers, groups)
            with self.subTest(nD=nD, nU=nU):
                out = utv_operations.utv_retract(up.frame.data, up.centers, uv.coordinates, shared_data=aux)
                np.testing.assert_allclose(dense(out), expected, atol=1e-10)
        up, uv = ubv.UT3BasePoint.from_t3basepoint(p, nD=3), ubv.UT3Tangent.from_t3tangent(v, nD=3)
        aux = sharing.ufv_shared_frame_data(up.frame.data, up.centers, groups)
        D, U, L, R, shape, masks = up.frame.data
        D, L, R, down = (np.array(a) for a in (D, L, R, masks[0]))
        (Vc, Hc), (V, H), move = up.centers, uv.coordinates, [0, 2, 1]
        Hc, H = np.array(Hc), np.array(H)
        D[1], down[1] = D[1][move], down[1][move]
        for a in (L, R, Hc, H):
            a[1] = a[1][:, move]
        with self.assertRaisesRegex(ValueError, 'sharing group'):
            utv_operations.utv_retract((D, U, L, R, shape, (down,) + masks[1:]), (Vc, Hc), (V, H), shared_data=aux)


class TestSharedFactors(unittest.TestCase):
    """What a sharing group needs, refused where numpy would repeat, or one companion would serve a stack of frames."""
    GROUPS = ((0, 1), (2,))

    def setUp(self):
        np.random.seed(0)

    def test_a_companion_belongs_to_its_stack_of_frames(self):
        S = t3m.shared(M, (0, 0, 1))
        p = S.base_point(self._tied((4,)))
        first = S.base_point(self._tied(()))
        companion = sharing.fv_shared_frame_data(first.frame.data, first.centers, self.GROUPS)
        with self.assertRaisesRegex(ValueError, 'shared_data'):
            tv_operations.tv_orthogonal_gauge_projection(p.frame.data, M.randn(p.frame).coordinates, shared_data=companion)

    def _tied(self, C):
        x = T3.randn((6, 6, 5), (2, 2, 2), (1, 2, 2, 1), stack_shape=C)
        return T3((x.tucker_cores[0], x.tucker_cores[0], x.tucker_cores[2]), x.tt_cores)

    def test_the_modes_of_a_group_have_one_rank(self):
        V = tuple(np.ones(s) for s in ((1, 6), (3, 6), (2, 5)))
        H = tuple(np.ones(s) for s in ((1, 1, 2), (2, 3, 2), (2, 2, 1)))
        with self.assertRaisesRegex(ValueError, 'equal Tucker ranks'):
            sharing.fv_share_tucker_coordinates_corewise((V, H), self.GROUPS)
        ux = UT3.from_t3(T3((*V[:2], V[2]), H))
        masks = ufv_masking.ufv_corewise_coordinate_masks(ux.data[3])
        with self.assertRaisesRegex(ValueError, 'rank masks'):
            sharing.ufv_share_tucker_coordinates_corewise(ux.supercores, ux.shape, masks, self.GROUPS)

    def test_the_modes_of_a_group_have_their_slots_in_the_same_places(self):
        p = ubv.UT3BasePoint.from_t3basepoint(t3m.shared(M, (0, 0, 1)).base_point(self._tied(())), nD=3)
        D, U, L, R, shape, masks = p.frame.data
        sharing.ufv_shared_frame_data(p.frame.data, p.centers, self.GROUPS)
        down = masks[0].copy()
        down[1] = down[1][[0, 2, 1]]
        with self.assertRaisesRegex(ValueError, 'rank masks'):
            sharing.ufv_shared_frame_data((D, U, L, R, shape, (down,) + masks[1:]), p.centers, self.GROUPS)


if __name__ == '__main__':
    unittest.main()
