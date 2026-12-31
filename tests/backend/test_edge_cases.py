"""Backend functions on inputs that used to be answered wrongly without a word, or refused though they make sense. Found by the
signature audit (2026-12-22)."""
import dataclasses
import functools
import unittest

import numpy as np

from _masking_caller import dense_of, orthogonal_representations, retracted

import t3toolbox.experimental.weights as t3w
import t3toolbox as t3t
import t3toolbox.fitting as t3f
import t3toolbox.manifold as t3m
import t3toolbox.optimizers as t3o
import t3toolbox.uniform_tangent_vectors as ubv
import t3toolbox.corewise_vectors as cv
import t3toolbox.tangent_vectors as bvf
import t3toolbox.uniform as ut3
from t3toolbox.backend.algebra import (fv_conversions, ranks, sharing, stacking, t3_linalg, t3_operations, t3_svd, tv_operations, ufv_conversions, ufv_masking,
                                       ut3_linalg, ut3_masking, ut3_operations, ut3_svd, utv_operations)
from t3toolbox.backend.base import common, corewise as cw, linalg
from t3toolbox.backend.optimization import fitting, geometry
from t3toolbox.backend.sampling import data_preparation, packing, probing, sampling_variables, ut3_sampling

T3, UT3, M = t3t.TuckerTensorTrain, t3t.UniformTuckerTensorTrain, t3m.MANIFOLD
T3Weights, UT3Weights = t3w.T3Weights, t3w.UT3Weights


class TestTrees(unittest.TestCase):
    def test_nothing_of_a_tree_is_dropped(self):
        a, b, c = np.ones(2), 2 * np.ones(2), 3 * np.ones(2)
        np.testing.assert_array_equal(stacking.stack(((a, b), (b, c)), (0, 1)), [[a, b], [b, c]])
        for tree, axes in ((((a,), (b, c)), (0, 1)), (((a,), (b, c)), (0,)), (((a, b), (c, (a,))), (0,))):
            with self.subTest(tree=len(tree)), self.assertRaisesRegex(ValueError, 'stack: '):
                stacking.stack(tree, axes)

    def test_numbers_as_leaves(self):
        """A leaf of shape ``()`` keeps it over no axes, and becomes a vector over one: ``unstack`` and ``stack`` are inverses."""
        for name, two in (('array', np.array(2.5)), ('number', 2.5)):
            with self.subTest(name):
                self.assertEqual(np.shape(stacking.stack(two, ())), ())
                vector, number = stacking.stack((np.ones(3), two), ())
                self.assertEqual((vector.shape, number.shape, float(number)), ((3,), (), 2.5))
        a = np.array([1.0, 2.0, 3.0])
        np.testing.assert_array_equal(stacking.stack(stacking.unstack(a, (0,)), (0,)), a)

    def test_a_tree_with_no_element(self):
        """A stack of nothing has no shape: refused by the name of the method, also where one branch alone is empty."""
        classes = [(T3, 'stack', 'TuckerTensorTrain.stack'), (T3Weights, 'stack', 'T3Weights.stack'), (t3w.T3FrameWeights, 'stack', 'T3FrameWeights.stack'),
                   (bvf.T3Frame, 'stack', 'T3Frame.stack'), (bvf.T3BasePoint, 'stack', 'T3BasePoint.stack')]
        classes += [(c, method, '%s.%s' % (c.__name__, method)) for c in (bvf.T3Tangent, bvf.T3Cotangent) for method in ('stack_tangents', 'stack_frame')]
        classes += [(c, 'stack', '%s.stack' % c.__name__) for c in (cv.T3CorewiseTangent, cv.T3CorewiseCotangent)]
        for cls, method, name in classes:
            for tree in ((), [], ((), ())):
                with self.subTest(name, tree=repr(tree)), self.assertRaisesRegex(ValueError, '^%s: .*no element' % name):
                    getattr(cls, method)(tree)
        x = T3.randn((4, 5), (2, 2), (1, 2, 1))
        with self.assertRaisesRegex(ValueError, '^TuckerTensorTrain.stack: '):
            T3.stack(((x,), ()))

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


class TestIntegers(unittest.TestCase):
    def test_an_array_of_no_axes_is_an_integer(self):
        """``f(np.array(k)) = f(k)``, for functions that read an integer by themselves."""
        np.random.seed(0)
        x, small = T3.randn((5, 6, 5), (3, 3, 3), (1, 3, 3, 1)), T3.randn((5, 6, 5), (2, 2, 2), (1, 2, 2, 1))
        y, y_masks = ut3.from_t3(x)
        P, A = np.linalg.qr(np.random.randn(7, 2))[0], np.random.randn(7, 4)
        target, frame = ((3, 3, 3), (1, 3, 3, 1)), M.base_point(small).frame
        (p, p_masks), widths = ut3.MANIFOLD.base_point(*ut3.from_t3(small)), ufv_masking.ufv_frame_widths(6, 3, 3)

        def project(frame, masks, z):
            return ut3.MANIFOLD.project_ambient(frame, z[0], masks, z[1])

        def movements(**options):                                                    # of the ragged loop and of the uniform one
            return (np.array(bvf.fv_aligned_augmented_frame(frame, *target, x, M.project_ambient, tol=0.0, **options)[1]),
                    np.array(ut3.aligned_augmented_frame(p.frame, p_masks, *target, (y, y_masks), project, widths, tol=0.0, **options)[2]))

        for name, k, f in [
                ('t3svd', 2, lambda k: x.t3svd(max_tucker_ranks=k, max_tt_ranks=k)[0].data),
                ('ut3.t3svd', 2, lambda k: ut3.to_dense(*ut3.t3svd(y, y_masks, max_tucker_ranks=k, max_tt_ranks=k)[:2])),
                ('oversampled_ranks', 1, lambda k: ranks.oversampled_ranks((5, 6, 5), (2, 2, 2), (1, 2, 2, 1), k)),
                ('pinned_completion', 3, lambda k: linalg.pinned_completion(P, A, k)),
                ('pinned_leading_columns', 3, lambda k: linalg.pinned_leading_columns(P, A, k)),
                ('pack_vectors', 8, lambda k: packing.pack_vectors([np.ones(4), np.ones(5)], N=k)),
                ('max_passes', 2, lambda k: movements(max_passes=k)),
                ('oversampled_passes', 1, lambda k: movements(oversampled_passes=k, max_passes=3)),
                ('oversampling', 1, lambda k: movements(oversampling=k, max_passes=3))]:
            with self.subTest(name):
                self.assertLess(cw.corewise_err(f(np.array(k)), f(k)), 1e-10)


class TestT3s(unittest.TestCase):
    def setUp(self):
        np.random.seed(0)

    def test_a_uniform_stack_has_one_shape(self):
        x, y = (UT3.from_t3(T3.randn(N, (2, 2), (1, 2, 1)), N=7) for N in ((5, 7), (7, 5)))
        with self.assertRaisesRegex(ValueError, 'the same static layout'):
            UT3.stack((x, y))
        self.assertEqual(UT3.stack((x, x)).stack_shape, (2,))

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
        self.assertTrue(common.tree_contains_jax(ut3_linalg.ut3_scale(UT3.from_t3(x).supercores, jax.numpy.array(2.0))))


class TestRanksAndLegs(unittest.TestCase):
    def test_ranks_of_different_stacks(self):
        with self.assertRaisesRegex(ValueError, 'one stack'):
            ranks.compute_minimal_ranks((5, 6), (2, 2), np.ones((3, 4), int))

    def test_the_zipper_boundary_with_a_matrix_for_each_frame(self):
        for M in (np.arange(12.0).reshape(2, 2, 3), np.arange(6.0).reshape(2, 3)):            # one for each element of C, or one
            got = ut3_linalg.ut3_zipper_boundary(M, (2,), 2, 3, 'left', np.zeros(1))
            np.testing.assert_array_equal(got, np.broadcast_to(M, (2, 2, 3)))
        with self.assertRaisesRegex(ValueError, r'left_boundary has shape \(2, 3\), where the legs are 3 and 2 slots wide'):
            ut3_linalg.ut3_zipper_boundary(M, (2,), 3, 2, 'left', np.zeros(1))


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
        z = ut3_sampling.ut3_probe(ux.supercores, packing.pack_vectors(w), incoming_right='open')
        ragged = probing.t3_probe(x.data, w, incoming_right='open')
        for got, expected in zip(packing.unpack_vectors(np.moveaxis(z, -1, 1), x.shape), ragged):
            np.testing.assert_allclose(got, np.moveaxis(expected, -1, 0), atol=1e-12)


    def test_a_uniform_frame_has_one_width_for_each_edge(self):
        """A store of width 1 used to be repeated over the other slots."""
        np.random.seed(0)
        x = UT3.from_t3(T3.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1), stack_shape=(2,)), n=4, r=3)
        w = packing.pack_vectors([np.random.randn(4, N) for N in (5, 6, 7)])
        D, U, L, R = M.base_point(x).frame.supercores
        ask = lambda *frame: sampling_variables.sampling_variables('probe', frame, w, ('eta',))
        ask(D, U, L, R)
        for frame in ((D, U[..., :1, :, :], L, R), (D, U, L[..., :1], R), (D, U, L, R[..., :1, :, :])):
            with self.assertRaisesRegex(ValueError, 'disagree on the padded width|is padded'):
                ask(*frame)
        with self.assertRaisesRegex(ValueError, 'disagree on C'):
            ask(D, U, L[:, :1], R)


class TestWideBoundaryLegs(unittest.TestCase):
    def setUp(self):
        np.random.seed(0)

    def test_a_vector_for_each_sample_is_not_taken_for_one_for_each_element(self):
        """As many samples as stack elements: the shapes alone would fit both."""
        x = T3.randn((4, 5, 6), (2, 3, 2), (2, 2, 2, 3), stack_shape=(3,))
        ww, a = [np.random.randn(3, N) for N in x.shape], np.random.randn(3, 2)
        X = x.to_dense(left_boundary='open')                                     # C + (r0, N...)
        for y in (x, UT3.from_t3(x)):
            samples = ww if y is x else t3t.PackedVectors.pack(ww)
            pad = lambda v: v if y is x else np.pad(v, [(0, 0), (0, y.r - 2)])                       # a uniform leg is r wide
            with self.subTest(type(y).__name__):
                with self.assertRaisesRegex(ValueError, 'incoming_left'):
                    y.apply(samples, incoming_left=pad(a))
                got = y.apply(samples, incoming_left=np.broadcast_to(pad(a)[:, None], (3, 3, pad(a).shape[-1])))
                np.testing.assert_allclose(got, np.einsum('wr,crijk,wi,wj,wk->wc', a, X, *ww), atol=1e-11)
                got = y.apply(samples, incoming_left=pad(a)[0])
                np.testing.assert_allclose(got, np.einsum('r,crijk,wi,wj,wk->wc', a[0], X, *ww), atol=1e-11)

    def test_the_scale_of_a_leg_does_not_choose_the_ranks(self):
        """One component of the left leg made small: the stiff edges are held, as the rule on the interior edges alone says."""
        np.random.seed(0)
        B, G = T3.randn((8, 8, 8), (3, 3, 3), (2, 3, 3, 2)).data
        G = [np.array(g) for g in G]
        G[0][:, :, 2] *= 0.02
        G[0][1] *= 1e-4
        x = T3(B, tuple(G))
        _, ss_tucker, ss_tt = x.t3svd()
        kappa = [s[0] / s[-1] for s in (*ss_tucker, *ss_tt)]
        self.assertGreater(kappa[3], 1e3)                                      # the left leg: far above every edge that can grow
        largest = max(kappa[:3] + kappa[4:6])
        grown = lambda k, r: r + 1 if k < largest / 10 else r
        self.assertEqual(x.continuation_ranks(tau=10.0), (tuple(grown(k, 3) for k in kappa[:3]), (2, *(grown(k, 3) for k in kappa[4:6]), 2)))

    def test_the_ranks_to_grow_to_keep_the_tensor(self):
        x = T3.randn((5, 6, 7), (2, 3, 2), (2, 2, 2, 3))
        legs = dict(left_boundary='open', right_boundary='open')
        np.testing.assert_allclose(x.resize(x.shape, *x.continuation_ranks()).to_dense(**legs), x.to_dense(**legs), atol=1e-12)
        y = x.squash_tails()
        np.testing.assert_allclose(y.resize(y.shape, *y.continuation_ranks()).to_dense(), x.to_dense(), atol=1e-11)


class TestLayerGaps(unittest.TestCase):
    """What a user of one layer found missing. Expected values are dense."""
    def setUp(self):
        np.random.seed(0)

    def test_a_number_or_a_dense_tensor_on_the_left(self):
        for C in ((), (2,)):
            x, X = T3.randn((4, 5, 6), (2, 3, 2), (1, 2, 3, 1), stack_shape=C), np.random.randn(*C, 4, 5, 6)
            D = x.to_dense()
            for got, expected in ((X + x, X + D), (X - x, X - D), ((1.5 + x).to_dense(), 1.5 + D), ((1.5 - x).to_dense(), 1.5 - D),
                                  (sum([x, x]).to_dense(), 2 * D), (sum([x], x).to_dense(), 2 * D)):
                np.testing.assert_allclose(got, expected, atol=1e-12)
            self.assertEqual(sum([x], x).tt_ranks, (1, 4, 6, 1))
            if C:
                a = np.array([1.0, 2.0])
                np.testing.assert_allclose((a - x).to_dense(), a[:, None, None, None] - D, atol=1e-12)
            with self.assertRaises(ValueError):
                np.ones((4, 5)) + x
            with self.assertRaises(TypeError):
                UT3.from_t3(x) - x

    def test_uniform_operands_of_other_widths(self):
        for C in ((), (2,)):
            x, y = (T3.randn((4, 5, 6), n, r, stack_shape=C) for n, r in (((2, 3, 2), (2, 2, 3, 1)), ((3, 1, 2), (2, 3, 2, 1))))
            ux = UT3.from_t3(x)
            for uy in (UT3.from_t3(y, N=9), UT3.from_t3(y, N=9, n=5, r=4)):
                uy = UT3(uy.tucker_supercore + 7.0 * (np.arange(9) >= np.array([4, 5, 6]).reshape((3,) + (1,) * (len(C) + 1) + (1,))), uy.tt_supercore, uy.shape, uy.masks)  # junk beyond N[i]
                X, Y, axes = x.to_dense(), y.to_dense(), (-3, -2, -1)
                np.testing.assert_allclose(ux.direct_sum(uy).to_dense(), X + Y, atol=1e-12)
                np.testing.assert_allclose(uy.direct_sum(-ux).to_dense(), Y - X, atol=1e-12)
                for stable in (True, False):
                    np.testing.assert_allclose(ux.inner(uy, use_orthogonalization=stable), (X * Y).sum(axis=axes), atol=1e-11)
                self.assertTrue(np.all(ux.direct_sum(uy).allclose(uy.direct_sum(ux))))
                self.assertFalse(np.any(ux.allclose(uy)))

    def test_uniform_direct_sum_stack_over_some_axes(self):
        """Ranks that differ over the stack, and padding with gaps."""
        parts = [[T3.randn((4, 5, 6), (1 + i, 2, 1 + j), (1, 1 + j, 2, 2)) for j in range(3)] for i in range(2)]
        dense = np.array([[p.to_dense() for p in row] for row in parts])
        x = UT3.stack([[UT3.from_t3(p, n=4, r=3) for p in row] for row in parts])
        x = x.stack([[a.direct_sum(a) for a in row] for row in x.unstack()])
        for axis, expected in ((None, dense.sum(axis=(0, 1))), (0, dense.sum(axis=0)), (-1, dense.sum(axis=1)), ((0, 1), dense.sum(axis=(0, 1))), ((), dense)):
            got = x.direct_sum_stack(axis)
            np.testing.assert_allclose(got.to_dense(), 2 * expected, atol=1e-12)
            total = 1 * x.tt_ranks if axis == () else x.tt_ranks.sum(axis=tuple(range(1, 3)) if axis in (None, (0, 1)) else 1 + axis % 2)
            np.testing.assert_array_equal(got.tt_ranks, total)
        for bad in (2, -3):
            with self.assertRaisesRegex(ValueError, 'out of range'):
                x.direct_sum_stack(bad)

    def test_sizes_count_the_real_entries(self):
        parts = [T3.randn((4, 5, 6), (1 + i, 2, 3), (1, 2, 1 + i, 1)) for i in range(2)]
        x = UT3.stack([UT3.from_t3(p, n=5, r=4) for p in parts])
        self.assertEqual((x.size, x.data_size), (120, sum(p.data_size for p in parts)))

    def test_uniform_weights(self):
        parts = [T3Weights([np.random.rand(1 + i), np.random.rand(3)], [np.random.rand(1), np.random.rand(2 + i), np.random.rand(2)]) for i in range(2)]
        W = UT3Weights.stack([UT3Weights.from_t3weights(p, n=4, r=5) for p in parts])
        self.assertEqual(W.stack_shape, (2,))
        for got, expected in list(zip(W.to_t3weights(), parts)) + [(a.to_t3weights(), b) for a, b in zip(W.unstack(), parts)] \
                + [(a, b.reverse()) for a, b in zip(W.reverse().to_t3weights(), parts)]:
            self.assertTrue(got.corewise_equal(expected))
        with self.assertRaisesRegex(ValueError, 'same padded'):
            UT3Weights.stack([UT3Weights.from_t3weights(p) for p in parts])

    def test_whole_tangents_between_the_layers(self):
        for C in ((), (2,)):
            for K in ((), (3,)):
                frame = M.base_point(T3.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1), stack_shape=C)).frame
                v = M.randn(frame, K)
                uframe, uv, *rest = ufv_conversions.t3tangent_to_ut3tangent(frame.data, v.coordinates, nU=5, rR=4)
                uframe = (*uframe, *rest)
                back = ufv_conversions.ut3tangent_to_t3tangent(uframe[:4], uv, uframe[4], uframe[5])
                for index in np.ndindex(*K, *C):
                    f, w = functools.reduce(lambda tree, i: tree[i], index, back)
                    for got, whole in zip(f, frame.data):
                        for a, b in zip(got, whole):
                            np.testing.assert_array_equal(a, b[index[len(K):]])
                    for got, whole in zip(w, v.coordinates):
                        for a, b in zip(got, whole):
                            np.testing.assert_array_equal(a, b[index])

    def test_trees_to_numpy(self):
        tree = common.tree_to_numpy((np.ones(2, np.float32), [3.0, (np.arange(2),)]))
        self.assertEqual((type(tree), type(tree[1]), tree[0].dtype, tree[1][0].shape), (tuple, list, np.dtype(np.float32), ()))


class TestPrecision(unittest.TestCase):
    def test_single_precision_is_kept(self):
        """No operation makes float64 numbers of numpy T3s in float32."""
        np.random.seed(0)
        single = lambda tree: tuple(tuple(np.asarray(c, np.float32) for c in f) if isinstance(f, tuple) else f.astype(np.float32) for f in tree)
        leaves = lambda o: ([o] if hasattr(o, 'dtype') else [a for q in o for a in leaves(q)] if isinstance(o, (tuple, list))
                            else leaves(o.data) if hasattr(o, 'data') else [])
        for C in ((), (2,)):
            x, y, big = (T3(*single(T3.randn((6, 6, 5), n, r, stack_shape=C).data)) for n, r in
                         [((2, 2, 2), (1, 2, 2, 1))] * 2 + [((3, 3, 3), (1, 3, 3, 1))])
            for x, y, big in ((x, y, big), tuple(UT3.from_t3(z) for z in (x, y, big))):
                p, q = M.base_point(x), M.base_point(y)
                v = M.randn(p.frame)
                v = type(v)(v.frame, single(v.coordinates))
                results = dict(scale=2.0 * x, inner=x.inner(y), norm=x.norm(), dense=x.to_dense(), svd=big.t3svd(max_tt_ranks=2),
                               sweep=big.rank_adjustment_sweep(), point=p, tangent_dense=v.to_dense(), tangent_inner=M.inner(v, v),
                               retract=M.retract(p, v), project=M.project_ambient(p.frame, y), transport=M.transport(v, q.frame))
                if C:
                    results['sum over the stack'] = x.sum_stack() if isinstance(x, T3) else x.direct_sum_stack()
                results.update(dict(add=x + y, sub=x - y) if isinstance(x, T3) else dict(direct_sum=x.direct_sum(y)))
                if isinstance(x, T3):
                    results.update(plus=x + 1.0, times=x * y, t3m=x.t3m(y, max_tt_ranks=3), v=v.to_t3(), from_tt=T3.from_tensor_train(x.tt_cores),
                                   canonical=T3.from_canonical(x.tucker_cores))
                for name, result in results.items():
                    with self.subTest(C=C, layer=type(x).__name__, operation=name):
                        self.assertEqual({a.dtype for a in leaves(result) if a.dtype.kind == 'f'}, {np.dtype(np.float32)})


class TestTheFrontend(unittest.TestCase):
    def setUp(self):
        np.random.seed(0)

    def test_allclose_is_about_the_dense_tensors(self):
        """Whether x.to_dense() - y.to_dense() is small: the legs closed with ones, and of any sizes."""
        for C in ((), (2,)):
            x, y = (T3.randn((5, 6, 7), (2, 3, 2), (2, 2, 2, 3), stack_shape=C) for _ in range(2))
            for f in (lambda z: z, lambda z: UT3.from_t3(z, n=6, r=6)):
                total = f(x + y)
                with self.subTest(C=C, layer=type(f(x)).__name__):
                    self.assertTrue(np.all(total.allclose(total.t3svd()[0])))
                    self.assertTrue(np.all(f(x).allclose(f(x.squash_tails()))))
                    self.assertFalse(np.any(f(x).allclose(f(y))))

    def test_the_difference_of_two_forms_in_single_precision(self):
        """A left- and a right-orthogonal form of one tensor at 7 modes: the norm of the difference is roundoff of the norm."""
        d = 7
        x = T3.randn((5,) * d, (3,) * d, (1,) + (3,) * (d - 1) + (1,))
        x = T3(*(tuple(c.astype(np.float32) for c in cores) for cores in x.data))
        left, right = x.t3svd()[0], x.reverse().t3svd()[0].reverse()
        self.assertLess(float((left - right).norm()), 1e-4 * float(x.norm()))
        self.assertTrue(UT3.from_t3(left).allclose(UT3.from_t3(right), rtol=1e-4))

    def test_the_gradient_of_a_difference_at_a_zero_core(self):
        """The factors that even out the scale are not differentiated: the norm of a zero core has no gradient."""
        try:
            import jax
        except ImportError:
            self.skipTest('jax')
        x, y = T3.randn((4, 5), (2, 2), (1, 2, 1)).to_jax(), T3.randn((4, 5), (2, 2), (1, 2, 1)).to_jax()
        f = lambda B: ((T3((B,) + x.tucker_cores[1:], x.tt_cores) - y).to_dense() ** 2).sum()
        dense = lambda B: ((T3((B,) + x.tucker_cores[1:], x.tt_cores).to_dense() - y.to_dense()) ** 2).sum()
        for B in (0 * x.tucker_cores[0], x.tucker_cores[0]):
            np.testing.assert_allclose(jax.grad(f)(B), jax.grad(dense)(B), rtol=1e-3, atol=1e-3)

    def test_the_gradient_of_the_norm_at_a_column_of_zeros(self):
        """The gradient of the orthogonalized norm, where a column of one core is zero, is that of the dense tensor's norm."""
        try:
            import jax
            import jax.numpy as jnp
        except ImportError:
            self.skipTest('jax')
        x = T3.randn((4, 5, 6), (2, 2, 2), (1, 2, 2, 1))
        x.tt_cores[0][:, :, 1] = 0.0
        x.tucker_cores[1][0] = 0.0
        x = x.to_jax()
        value = jax.grad(lambda data: T3(*data).norm())(x.data)
        expected = jax.grad(lambda data: jnp.sqrt((T3(*data).to_dense() ** 2).sum()))(x.data)
        for a, b in zip(jax.tree_util.tree_leaves(value), jax.tree_util.tree_leaves(expected)):
            np.testing.assert_allclose(a, b, rtol=1e-3, atol=1e-3)

    def test_allclose_of_two_forms_of_a_large_tensor(self):
        """A left- and a right-orthogonal form of one tensor; an element of the stack that is zero."""
        for C in ((), (3,)):
            x = T3.randn((8, 9, 10), (4, 5, 4), (1, 4, 4, 1), stack_shape=C)
            x = x * (np.array([1e8, 0.0, 1e-8]) if C else 1e8)
            left, right = x.t3svd()[0], x.reverse().t3svd()[0].reverse()
            for f in (lambda z: z, lambda z: UT3.from_t3(z, n=6, r=5)):
                with self.subTest(C=C, layer=type(f(x)).__name__):
                    self.assertTrue(np.all(f(left).allclose(f(right))))
                    np.testing.assert_array_equal(f(left).allclose(f(right * 1.001)), np.array([False, True, False]) if C else False)
            even = T3(*t3_linalg.t3_even_out(left.data))
            np.testing.assert_allclose(even.to_dense(), left.to_dense(), rtol=1e-10, atol=1e-6)
            norms = np.array([np.sqrt((c ** 2).reshape(C + (-1,)).sum(axis=-1)) for c in even.tucker_cores + even.tt_cores])
            norms = norms[:, ::2] if C else norms                       # the elements that are not zero
            self.assertLess(np.max(norms.max(axis=0) / norms.min(axis=0)), 4.0)                        # powers of 2: nearly even

    def test_frames_equal_takes_frames(self):
        x = T3.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1))
        for y in (x, UT3.from_t3(x, n=4, r=3)):
            F, G = M.base_point(y).frame, M.base_point(y + y if y is x else y.direct_sum(y)).frame
            self.assertTrue(t3t.safety.frames_equal(F, M.base_point(y).frame))
            self.assertFalse(t3t.safety.frames_equal(F, G))

    def test_checkers_follow_the_precision(self):
        x = T3.randn((20, 21, 22), (8, 9, 8), (1, 8, 8, 1))
        x = T3(*(tuple(c.astype(np.float32) for c in f) for f in x.data))
        for y in (x, UT3.from_t3(x)):
            with self.subTest(type(y).__name__):
                self.assertTrue(y.t3svd()[0].is_left_orthogonal())
                self.assertFalse(y.t3svd()[0].is_left_orthogonal(atol=1e-12))
                self.assertTrue(M.base_point(y).frame.is_orthogonal())
                self.assertTrue(M.randn(M.base_point(y).frame).is_gauged())
        self.assertEqual(T3.randn((5, 6), (5, 6), (1, 9, 1), stack_shape=(3,)).has_numerically_minimal_ranks().shape, (3,))

    def test_a_companion_is_of_this_geometry_and_this_point(self):
        tied = lambda: (lambda x: T3((x.tucker_cores[0],) * 3, x.tt_cores))(T3.randn((6, 6, 6), (2, 2, 2), (1, 2, 2, 1)))
        x, y = tied(), tied()
        for f in (lambda z: z, UT3.from_t3):
            S = t3m.shared(M, (0, 0, 1))
            p = S.base_point(f(x))
            S.randn(p, shared_data=S.shared_frame_data(p))
            for wrong, message in ((t3m.shared(M, (0, 0, 0)).shared_frame_data(p), 'sharing groups'),
                                   (S.shared_frame_data(S.base_point(f(y))), 'another base point')):
                with self.assertRaisesRegex(ValueError, message):
                    S.randn(p, shared_data=wrong)

    def test_a_vector_times_an_array(self):
        x = T3.randn((5, 5, 5), (5, 5, 5), (1, 5, 5, 1))
        for y in (x, UT3.from_t3(x)):
            for v in (t3m.COREWISE.randn(y), M.randn(M.base_point(y).frame)):
                for product in (lambda: v * np.arange(5.0), lambda: np.arange(5.0) * v):
                    with self.subTest(type(v).__name__), self.assertRaisesRegex(TypeError, r'v \* s'):
                        product()
                self.assertIs(type(np.float64(2.0) * v), type(v))

    def test_small_refusals_and_one_mode(self):
        x = T3.randn((5, 6), (2, 2), (1, 2, 1))
        with self.assertRaisesRegex(ValueError, 'method='):
            M.project_ambient(M.base_point(x).frame, x, method='t3svd')
        one, z = T3.randn((5,), (2,), (1, 1)), T3.randn((5,), (3,), (1, 1))
        expected = M.project_ambient(M.base_point(one).frame, z).to_dense()
        got = M.project_ambient(M.base_point(UT3.from_t3(one)).frame, UT3.from_t3(z)).to_t3tangent().to_dense()
        np.testing.assert_allclose(got, expected, atol=1e-12)
        ux = UT3.from_t3(x)
        listed = UT3(ux.tucker_supercore, ux.tt_supercore, list(ux.shape), ux.masks)
        self.assertTrue(listed.corewise_equal(ux))

    def test_legs_of_other_lengths_across_a_stack_closed_with_ones(self):
        parts = [UT3.from_t3(T3.randn((5, 6, 7), (2, 2, 2), (r, 2, 2, 1)), n=3, r=3) for r in (1, 2)]
        x = UT3.stack(parts)
        np.testing.assert_allclose(x.sum(), [p.sum() for p in parts])
        opened = x.entries(np.zeros((3, 4), int), incoming_left='open')                              # (4, 2, r): each as wide as the padding
        np.testing.assert_allclose(opened, np.stack([p.entries(np.zeros((3, 4), int), incoming_left='open') for p in parts], axis=1))

    def test_the_reference_refuses_what_does_not_fit(self):
        import t3toolbox.backend.reference.sampling_definitions as ref
        x = T3.randn((5, 6), (2, 3), (1, 2, 1))
        p = M.base_point(x)
        frame, w = p.frame.data, [np.random.randn(2, 5), np.random.randn(2, 6)]
        D, U, L, R = frame
        ref.z('apply', frame, w, centers=p.centers)
        bad = [lambda: ref.z('apply', ((D[0], D[1][:1]), U, L, R), w, centers=p.centers), lambda: ref.z('apply', frame, [w[0], w[1][:1]], centers=p.centers),
               lambda: ref.y_norm_sq('apply', frame, w, y=np.ones(5)), lambda: ref.nu_tilde('apply', frame, w, w_tilde=np.ones(1)),
               lambda: ref.Jp_norm_sq('apply', frame, w, coordinates=M.randn(p.frame, (2,)).coordinates)]
        for k, f in enumerate(bad):
            with self.subTest(k), self.assertRaises(ValueError):
                f()


class TestNormsWhoseSquareIsNotRepresentable(unittest.TestCase):
    """``norm``, ``x - y``, ``allclose`` and ``t3_even_out`` at any norm that is itself representable. The ground truth is the dense
    tensor of the same cores at norm 1, in double precision."""
    SCALES = ((np.float32, 1e-4, (1e-30, 1e-25, 1e-20, 1.0, 1e18, 1e20, 1e25, 1e30)), (np.float64, 1e-11, (1e-170, 1e-160, 1.0, 1e155, 1e160)))

    @staticmethod
    def scaled(cs, dtype, C=(), seed=0):  # a T3 of norm 1, its cores (B0, B1, B2, G0, G1, G2) times the six numbers cs
        rng = np.random.default_rng(seed)
        tucker = [rng.standard_normal(C + s) for s in ((3, 5), (2, 4), (4, 6))]
        tt = [rng.standard_normal(C + s) for s in ((1, 3, 3), (3, 2, 2), (2, 4, 1))]
        X = T3(tuple(tucker), tuple(tt)).to_dense()
        tt[0] = tt[0] / np.sqrt(np.sum(X ** 2, axis=(-3, -2, -1), keepdims=True))
        cores = tuple((c * A).astype(dtype) for c, A in zip(cs, tucker + tt))
        return T3(cores[:3], cores[3:])

    def cases(self):  # (what the case is, dtype, tolerance, c, x of norm c on either layer, the dense tensor x / c)
        for dtype, rtol, scales in self.SCALES:
            for C in ((), (3,)):
                X = self.scaled((1.0,) * 6, np.float64, C).to_dense()
                for c in scales:
                    for cs in ((c, 1, 1, 1, 1, 1), (1, 1, 1, 1, 1, c), (c ** (1 / 6),) * 6):
                        x = self.scaled(cs, dtype, C)
                        for y in (x, UT3.from_t3(x, n=5, r=4)):
                            yield dict(dtype=dtype.__name__, c=c, C=C, cs=cs, layer=type(y).__name__), dtype, rtol, c, y, X

    @staticmethod
    def dense(x, c):  # x / c as a dense tensor, in double precision
        if isinstance(x, UT3):
            return UT3(x.tucker_supercore.astype(np.float64), x.tt_supercore.astype(np.float64), x.shape, x.masks).to_dense() / c
        return T3(*(tuple(A.astype(np.float64) for A in part) for part in x.data)).to_dense() / c

    def test_norm(self):
        for case, dtype, rtol, c, x, X in self.cases():
            with self.subTest(**case):
                n = x.norm()
                self.assertEqual(n.dtype, dtype)
                np.testing.assert_allclose(n.astype(np.float64) / c, np.ones(x.stack_shape), rtol=rtol)

    def test_difference_and_allclose(self):
        for case, dtype, rtol, c, x, X in self.cases():
            with self.subTest(**case):
                self.assertLess(np.linalg.norm(self.dense(x.direct_sum(-2 * x) if isinstance(x, UT3) else x - 2 * x, c) + X), rtol * np.linalg.norm(X))
                self.assertFalse(np.any(x.allclose(2 * x)))
                self.assertTrue(np.all(x.allclose(x)))

    def test_even_out(self):
        for case, dtype, rtol, c, x, X in self.cases():
            with self.subTest(**case):
                if isinstance(x, UT3):
                    tucker, tt = ut3_linalg.ut3_even_out(x.apply_masks().supercores, x.shape)
                    even, cores = UT3(tucker, tt, x.shape, x.masks), tuple(tucker) + tuple(tt)
                else:
                    even = T3(*t3_linalg.t3_even_out(x.data))
                    cores = even.tucker_cores + even.tt_cores
                self.assertLess(np.linalg.norm(self.dense(even, c) - X), rtol * np.linalg.norm(X))
                norms = np.array([np.linalg.norm(A.astype(np.float64).reshape(x.stack_shape + (-1,)), axis=-1) for A in cores])
                self.assertLess(np.max(norms.max(axis=0) / norms.min(axis=0)), 4.0)                        # powers of 2: nearly even

    def test_zero(self):
        for x in (0.0 * self.scaled((1,) * 6, np.float32, (2,)), T3.zeros((4, 5, 6), (2, 0, 2), (1, 0, 0, 1))):
            for y in (x, UT3.from_t3(x)):
                with self.subTest(ranks=x.ranks, layer=type(y).__name__):
                    for orth in (True, False):
                        np.testing.assert_array_equal(y.norm(use_orthogonalization=orth), np.zeros(x.stack_shape))
                    self.assertTrue(np.all((y.direct_sum(-y) if isinstance(y, UT3) else y - y).norm() == 0) and np.all(y.allclose(y)))

    def test_inner(self):
        def pair(cx, cy):  # their inner product in single precision over the true one, on each layer and by each algorithm
            truth = np.sum(self.scaled(cx, np.float64).to_dense() * self.scaled(cy, np.float64, seed=1).to_dense())
            x, y = self.scaled(cx, np.float32), self.scaled(cy, np.float32, seed=1)
            return [f(x).inner(f(y), use_orthogonalization=orth) / truth for f in (lambda z: z, UT3.from_t3) for orth in (True, False)]
        one = (1,) * 6
        for cx, cy in (((1e30,) + one[1:], one[1:] + (1e-30,)),                          # a large tensor against a small one
                       ((1e25,) + one[2:] + (1e-25,),) * 2, ((1e-25,) + one[2:] + (1e25,),) * 2):   # norm 1, large or small on the way
            with self.subTest(cx=cx, cy=cy):
                np.testing.assert_allclose(pair(cx, cy), np.ones(4), rtol=1e-3)
        x = self.scaled((1e25,) + one[2:] + (1e-25,), np.float32)
        for y in (x, UT3.from_t3(x)):
            np.testing.assert_allclose([y.norm(), y.norm(use_orthogonalization=False)], [1, 1], rtol=1e-4)

    def test_inner_of_a_tensor_with_itself_is_the_square(self):   # 1e40 is not representable in float32: inf is the rounded value
        x = self.scaled((1e20, 1, 1, 1, 1, 1), np.float32)
        for y in (x, UT3.from_t3(x)):
            with np.errstate(over='ignore'):
                self.assertEqual(y.inner(y), np.inf)

    def test_jax(self):   # under jit; and the gradient of the norm does not depend on the scale
        try:
            import jax
        except ImportError:
            self.skipTest('jax')
        for c in (1e-25, 1e25):
            x, one = (self.scaled((1, 1, 1, 1, 1, s), np.float32).to_jax() for s in (c, 1.0))
            for y, y1 in ((x, one), (UT3.from_t3(x), UT3.from_t3(one))):
                with self.subTest(c=c, layer=type(y).__name__):
                    np.testing.assert_allclose(np.float64(jax.jit(lambda z: z.norm())(y)) / c, 1.0, rtol=1e-4)
                    self.assertFalse(bool(jax.jit(lambda z: z.allclose(2 * z))(y)))
                    self.assertTrue(bool(jax.jit(lambda z: z.allclose(z))(y)))
                    if isinstance(y, UT3):   # (the ragged norm is differentiated through its SVDs)
                        g, g1 = (jax.grad(lambda G, z=z: UT3(z.tucker_supercore, G, z.shape, z.masks).norm())(z.tt_supercore)[-1] for z in (y, y1))
                        np.testing.assert_allclose(g, g1, rtol=1e-3, atol=1e-4)


class TestTangentsWhoseNormSquaredIsNotRepresentable(unittest.TestCase):
    """The norm and the gauge conditions of a tangent at any norm that is itself representable. The ground truth: ``v`` of norm 1 in
    double precision, its norm that of its dense tensor and its residual from the definition; then ``c v``, rounded."""
    SCALES = ((np.float32, 1e-4, 1e-5, (1e-30, 1e-25, 1.0, 1e20, 1e25, 1e30)), (np.float64, 1e-10, 1e-9, (1e-170, 1.0, 1e160)))

    @staticmethod
    def tangents(layer, C=()):   # K = (2,): not gauged, and gauged; each of norm 1, in double precision
        np.random.seed(0)
        x = T3.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1), stack_shape=C)
        frame = M.base_point(x if layer == 'ragged' else UT3.from_t3(x, n=4, r=3)).frame
        v = M.randn(frame, (2,), entrywise=True)
        out = []
        for w in (v, v.gauged()):
            n = np.sqrt(np.sum(w.to_dense() ** 2, axis=(-3, -2, -1)))
            ax = (Ellipsis, None, None)
            out.append(type(w)(frame, (tuple(V / n[ax] for V in w.coordinates[0]), tuple(H / n[ax + (None,)] for H in w.coordinates[1]))
                               if layer == 'ragged' else (w.coordinates[0] / n[ax], w.coordinates[1] / n[ax + (None,)])))
        return out

    @staticmethod
    def scaled(v, c, dtype):   # c v, c one number for each of the two of K, the frame and the coordinates rounded to dtype
        C = v.frame.stack_shape
        def go(A, n_core):
            return (A * np.reshape(c, (2,) + (1,) * (len(C) + n_core))).astype(dtype)
        V, H = v.coordinates
        if isinstance(V, tuple):
            frame = type(v.frame)(*(tuple(A.astype(dtype) for A in cores) for cores in v.frame.data))
            return type(v)(frame, (tuple(go(A, 2) for A in V), tuple(go(A, 3) for A in H)))
        frame = dataclasses.replace(v.frame, **{name: getattr(v.frame, name).astype(dtype) for name in (
            'down_tucker_supercore', 'up_tt_supercore', 'left_tt_supercore', 'right_tt_supercore')})
        return type(v)(frame, (go(V, 2), go(H, 3)))

    def test_at_any_norm(self):
        for layer in ('ragged', 'uniform'):
            for C in ((), (3,)):
                v, g = self.tangents(layer, C)
                residual = v.gauge_residual()
                self.assertTrue(np.all(residual > 0.05))
                for dtype, rtol, atol, scales in self.SCALES:
                    for c in scales:
                        with self.subTest(layer=layer, C=C, dtype=dtype.__name__, c=c):
                            each = np.array([c, -1.0])                                      # beside one of norm 1 in the stack
                            size = np.abs(each).reshape((2,) + (1,) * len(C))
                            cv, cg = self.scaled(v, each, dtype), self.scaled(g, each, dtype)
                            for w in (cv, cg):
                                n = M.norm(w)
                                self.assertEqual(n.dtype, dtype)
                                np.testing.assert_allclose(n / size, np.ones((2,) + C), rtol=rtol)
                                np.testing.assert_allclose(M.norm(w.normalized()), np.ones((2,) + C), rtol=rtol)
                                self.assertTrue(np.all(w.allclose(w)) and not np.any(w.allclose(2 * w)))
                            np.testing.assert_allclose(cv.gauge_residual(), residual, rtol=rtol)
                            self.assertFalse(np.any(cv.is_gauged()))
                            self.assertLess(np.max(cg.gauge_residual()), atol)
                            self.assertTrue(np.all(cg.is_gauged()))

    def test_the_residual_is_its_definition(self):   # at norm 1; the coordinate norm of an ungauged tangent is not its tensor's
        v = self.tangents('ragged')[0]
        (D, _, L, _), (V, H) = v.frame.data, v.coordinates
        for k in range(2):
            grams = [D[i] @ V[i][k].T for i in range(3)] + [np.einsum('abi,abj->ij', L[i], H[i][k]) for i in range(2)]
            norm = np.sqrt(sum(np.sum(A[k] ** 2) for A in V + H))
            np.testing.assert_allclose(v.gauge_residual()[k], max(np.abs(A).max() for A in grams) / norm, rtol=1e-12)

    def test_zero(self):
        for layer in ('ragged', 'uniform'):
            z = 0.0 * self.tangents(layer)[0]
            np.testing.assert_array_equal([M.norm(z), z.gauge_residual()], np.zeros((2, 2)))
            self.assertTrue(np.all(z.is_gauged()))

    def test_jit(self):
        try:
            import jax
        except ImportError:
            self.skipTest('jax')
        for layer in ('ragged', 'uniform'):
            for c in (1e-25, 1e25):
                with self.subTest(layer=layer, c=c):
                    v, g = (self.scaled(w, np.array([c, 1.0]), np.float32).to_jax() for w in self.tangents(layer))
                    norm, gauged = jax.jit(lambda w: (M.norm(w), w.is_gauged()))(g)
                    np.testing.assert_allclose(np.asarray(norm, dtype=np.float64) / [c, 1.0], 1.0, rtol=1e-4)
                    self.assertTrue(np.all(gauged) and not np.any(jax.jit(lambda w: w.is_gauged())(v)))


class TestTangents(unittest.TestCase):
    def setUp(self):
        np.random.seed(0)

    def test_the_pieces_of_a_uniform_tangent_fit_together(self):
        f = M.base_point(UT3.from_t3(T3.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1)))).frame
        V, H = M.randn(f).coordinates
        utv_operations.utv_concatenate([(f.supercores, (V, H))])
        for bad in ((V[..., :-1, :], H), (V[:-1], H)):
            with self.assertRaisesRegex(ValueError, r'^utv_concatenate: '):
                utv_operations.utv_concatenate([(f.supercores, bad)])
            with self.assertRaisesRegex(ValueError, r'^utv_stack_frame_stack: '):
                utv_operations.utv_stack_frame_stack(((f.supercores, bad), (f.supercores, bad)))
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
            aux = sharing.ufv_shared_frame_data(up.frame.supercores, up.centers, up.frame.shape, up.frame.masks.data, groups)
            with self.subTest(nD=nD, nU=nU):
                out = retracted(up.frame.data, up.centers, uv.coordinates, shared_data=aux)
                np.testing.assert_allclose(dense(out), expected, atol=1e-10)
        up, uv = ubv.UT3BasePoint.from_t3basepoint(p, nD=3), ubv.UT3Tangent.from_t3tangent(v, nD=3)
        aux = sharing.ufv_shared_frame_data(up.frame.supercores, up.centers, up.frame.shape, up.frame.masks.data, groups)
        D, U, L, R, shape, masks = up.frame.data
        D, L, R, down = (np.array(a) for a in (D, L, R, masks[0]))
        (Vc, Hc), (V, H), move = up.centers, uv.coordinates, [0, 2, 1]
        Hc, H = np.array(Hc), np.array(H)
        D[1], down[1] = D[1][move], down[1][move]
        for a in (L, R, Hc, H):
            a[1] = a[1][:, move]
        with self.assertRaisesRegex(ValueError, 'sharing group'):
            retracted((D, U, L, R, shape, (down,) + masks[1:]), (Vc, Hc), (V, H), shared_data=aux)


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
        sharing.ufv_shared_frame_data(p.frame.supercores, p.centers, p.frame.shape, p.frame.masks.data, self.GROUPS)
        down = masks[0].copy()
        down[1] = down[1][[0, 2, 1]]
        with self.assertRaisesRegex(ValueError, 'rank masks'):
            sharing.ufv_shared_frame_data((D, U, L, R), p.centers, shape, (down,) + masks[1:], self.GROUPS)


class TestSVDs(unittest.TestCase):
    """Inputs that a sweep read wrongly: factors tied only to rounding, real slots with gaps between them, caps of odd forms."""

    def setUp(self):
        np.random.seed(0)

    def assertSameTensor(self, a, b, tol=1e-10):
        self.assertLess(np.linalg.norm(np.asarray(a) - np.asarray(b)), tol * np.linalg.norm(b))

    def test_factors_tied_to_rounding(self):
        """The bases of two orthonormal factors that differ by rounding may differ by a rotation."""
        for eps in (0.0, 1e-15, 1e-12):
            for _ in range(4):
                Q = np.linalg.qr(np.random.randn(6, 2))[0].T
                x = T3.randn((6, 6, 5), (2, 2, 2), (1, 2, 2, 1))
                x = T3((Q, Q + eps * np.random.randn(2, 6), x.tucker_cores[2]), x.tt_cores)
                for y in (x, UT3.from_t3(x)):
                    with self.subTest(eps=eps, layer=type(y).__name__):
                        self.assertSameTensor(y.t3svd(sharing=(0, 0, 1))[0].to_dense(), x.to_dense())

    def _scattered(self, u):
        """The uniform T3 with the slots of each kind of edge in another order: real slots with gaps."""
        tk, tt, shape, (tkm, ttm) = u.data
        n, r = np.random.permutation(tk.shape[-2]), np.random.permutation(tt.shape[-1])
        return tk[..., n, :], tt[..., r, :, :][..., n, :][..., r], shape, (tkm[..., n], ttm[..., r])

    def test_real_slots_with_gaps(self):
        legs = dict(left_boundary='open', right_boundary='open')
        dense = lambda data: ubv._ut3_from_data(data).to_dense(**legs)
        for C in ((), (2,)):
            for _ in range(3):
                x = UT3.from_t3(T3.randn((5, 6, 7), (2, 3, 2), (1, 2, 3, 2), stack_shape=C), n=5, r=5)
                right = self._scattered(x.down_orthogonalize_tucker_cores().right_orthogonalize_tt_cores())
                left = self._scattered(x.down_orthogonalize_tucker_cores().left_orthogonalize_tt_cores())
                cores, masks, _, _ = ut3_svd.ut3svd(right[:2], right[2], right[3], assume_orthogonal=True)
                self.assertSameTensor(dense((*cores, right[2], masks)), dense(right))
                for direction in ('left_to_right', 'right_to_left'):
                    cores, masks = ut3_svd.ut3_rank_adjustment_sweep(right[:2], right[2], right[3], direction)
                    self.assertSameTensor(dense((*cores, right[2], masks)), dense(right))
                frame, centers = orthogonal_representations(left, already_left_orthogonal=True)
                p = ubv.UT3BasePoint(ubv.UT3Frame(*frame[:5], ubv.UT3FrameMasks(*frame[5])), centers)
                self.assertLess(np.max(p.frame.orthogonality_residual), 1e-10)
                self.assertSameTensor(p.to_ut3().to_dense(**legs), dense(left))
        x, y = (UT3.from_t3(T3.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1)), n=4, r=3) for _ in range(2))
        self.assertSameTensor(x.direct_sum(y).rank_adjustment_sweep().to_dense(), x.to_dense() + y.to_dense())

    def test_the_exact_product_at_a_frame_with_other_paddings(self):
        """The engine reads the right bonds in the left padded width, the geometry in the larger of the two."""
        x = T3.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1))
        p, ww = M.base_point(x), [np.random.randn(30, N) for N in x.shape]
        batch, v = t3t.ApplyBatch((), ww, np.random.randn(30)), M.randn(p.frame)
        expected = fitting.local_model(geometry.ManifoldGeometryOps(), batch.data, x.data, hessian='exact',
                                       base_point=(p.frame.data, p.centers)).quadratic(v.coordinates)
        for rL, rR in ((3, 5), (5, 3), (3, 3)):
            widths = dict(nD=4, nU=3, rL=rL, rR=rR)
            up, uv = ubv.UT3BasePoint.from_t3basepoint(p, **widths), ubv.UT3Tangent.from_t3tangent(v, **widths)
            ux = up.to_ut3()
            geom = geometry.UniformManifoldGeometryOps.from_frame(up.frame.data, ux.masks.data)
            lm = fitting.local_model(geom, batch.pack(N=7).data, ux.supercores, hessian='exact',
                                     base_point=(up.frame.data, up.centers))
            with self.subTest(rL=rL, rR=rR):
                got = cw.corewise_dot(lm.hvp(uv.coordinates), uv.coordinates)
                self.assertAlmostEqual(float(got) / float(expected), 1.0, delta=1e-9)

    def test_the_metric_and_the_pairing(self):
        """Dense: the metric at an orthonormal frame of gauged vectors; a derivative with respect to coordinates applied to a vector."""
        x = T3.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1), stack_shape=(2,))
        p = M.base_point(x)
        u, v = M.randn(p.frame, tangent_stack_shape=(3,)), M.randn(p.frame, tangent_stack_shape=(3,))
        metric = geometry.ManifoldGeometryOps().inner(p.frame.data, u.coordinates, v.coordinates)
        np.testing.assert_allclose(metric, np.einsum('kcxyz,kcxyz->kc', u.to_dense(), v.to_dense()), rtol=1e-10)
        ww = [np.random.randn(20, N) for N in x.shape]
        batch = t3t.ApplyBatch((), ww, np.random.randn(20, 2))
        lm = fitting.local_model(geometry.ManifoldGeometryOps(), batch.data, x.data)
        g = tuple(tuple(np.broadcast_to(c, (3,) + c.shape) for c in f) for f in lm.gradient)
        residual = np.einsum('cxyz,sx,sy,sz->sc', x.to_dense(), *ww) - batch.y
        expected = np.einsum('sc,skc->kc', residual, np.einsum('kcxyz,sx,sy,sz->skc', v.to_dense(), *ww))
        np.testing.assert_allclose(lm.geom.pair(lm.frame, g, v.coordinates), expected, rtol=1e-9)

    def test_the_model_of_a_stack_of_trial_vectors(self):
        x = T3.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1))
        ww = [np.random.randn(20, N) for N in x.shape]
        batch = t3t.ApplyBatch((), ww, np.random.randn(20))
        for y, b in ((x, batch), (UT3.from_t3(x), batch.pack(N=7))):
            for geom in (M, t3m.COREWISE):
                model = t3f.local_model(geom, b, y)
                p = geom.randn(model.frame if geom is M else model.base_point, (3,))
                each = p.unstack_tangents() if geom is M else p.unstack()
                with self.subTest(layer=type(y).__name__, geometry=type(geom).__name__):
                    np.testing.assert_allclose(model.evaluate(p), [model.evaluate(q) for q in each], rtol=1e-9)

    def test_the_refusals_of_a_fit(self):
        x = T3.randn((5, 6, 7), (2, 2, 2), (1, 2, 2, 1))
        ww = [np.random.randn(20, N) for N in x.shape]
        batch = t3t.ApplyBatch((), ww, np.random.randn(20))
        wide = T3.randn((5, 6, 7), (2, 2, 2), (2, 2, 2, 1))
        for f in (lambda y: t3o.gradient_descent(t3m.COREWISE, batch, y, n_iter=1), lambda y: t3f.local_model(t3m.COREWISE, batch, y),
                  lambda y: fitting.point_objective(geometry.CorewiseGeometryOps(), batch.data, y.data)):
            f(x)
            with self.assertRaisesRegex(ValueError, 'boundary legs of sizes 2 and 1'):
                f(wide)
        with self.assertRaisesRegex(ValueError, 'x0.* has shape(.|\\n)*a point with no stack'):
            t3o.gradient_descent(M, batch, T3.randn((5, 6, 7), (2, 2, 2), (1, 2, 2, 1), stack_shape=(2,)))
        untied = UT3.from_t3(T3.randn((6, 6, 5), (2, 2, 2), (1, 2, 2, 1)))
        batch = t3t.ApplyBatch((), [np.random.randn(20, N) for N in untied.shape], np.random.randn(20)).pack(N=untied.N)
        with self.assertRaisesRegex(ValueError, 'tied'):
            t3f.augmented_start(t3m.shared(M, (0, 0, 1)), batch, untied, (3, 3, 3), (1, 3, 3, 1))

    def test_a_stack_is_refused_by_the_function_that_was_called(self):
        '''Where the signature says that a stack is empty, C=() or K=(): the refusal names the function and the argument, also where the data of a fit
        has the same stack.'''
        x = T3.randn((5, 6, 7), (2, 2, 2), (1, 2, 2, 1), stack_shape=(2,))
        ww = [np.random.randn(20, N) for N in x.shape]
        batch = t3t.ApplyBatch((), ww, x.apply(ww))
        frame = t3t.T3BasePoint.augmented(x, (3, 3, 3), (1, 3, 3, 1)).frame
        old = (2, 2, 2), (1, 2, 2, 1)
        M.randn(frame).align_augmented(*old)
        cases = [('gradient_descent: x0', lambda: t3o.gradient_descent(M, batch, x)), ('newton_cg: x0', lambda: t3o.newton_cg(M, batch, x)),
                 ('T3Tangent.align_augmented: self.coordinates', lambda: M.randn(frame, (3,)).align_augmented(*old)),
                 ('T3Tangent.align_augmented: self.coordinates', lambda: M.randn(frame, (1,)).align_augmented(*old))]
        cases += [('TuckerTensorTrain.%s: self' % name, lambda name=name: getattr(x, name)(1, rtol=0.1))
                  for name in ('down_svd_tucker_core', 'left_svd_tt_core', 'right_svd_tt_core', 'up_svd_tt_core')]
        for who, call in cases:
            with self.subTest(who), self.assertRaisesRegex(ValueError, '^' + who.replace('.', r'\.')):
                call()

    def test_a_curvature_damping_for_each_element(self):
        x = T3.randn((5, 6, 7), (2, 2, 2), (1, 2, 2, 1), stack_shape=(2,))
        p, g = M.base_point(x), geometry.ManifoldGeometryOps()
        grad = M.randn(p.frame).coordinates
        ask = lambda damping: g.curvature_precompute(p.frame.data, p.centers, grad, None, damping).lift_factors
        both = ask(np.array([1e-3, 1e-1]))
        for k, damping in enumerate((1e-3, 1e-1)):
            one = ask(damping)
            for a, b in zip(both.tucker_pinvs + both.bond_pinvs, one.tucker_pinvs + one.bond_pinvs):
                np.testing.assert_allclose(a[k], b[k], atol=1e-12)
        with self.assertRaisesRegex(ValueError, 'must be >= 0'):
            ask(np.array([1e-3, -1.0]))

    def test_a_fit_does_not_depend_on_where_the_real_slots_are(self):
        x = UT3.from_t3(T3.randn((5, 6, 7), (2, 2, 2), (1, 2, 2, 1)), n=4, r=4)
        gaps = ubv._ut3_from_data(self._scattered(x))
        ww = [np.random.randn(40, N) for N in x.shape]
        batch = t3t.ApplyBatch((), ww, T3.randn((5, 6, 7), (2, 2, 2), (1, 2, 2, 1)).apply(ww)).pack(N=7)
        a, b = (t3t.newton_cg(M, batch, start, max_newton=3)[0] for start in (x, gaps))
        self.assertSameTensor(b.to_dense(), a.to_dense(), 1e-6)
        self.assertFalse(gaps.masks.tt_edge_mask[0][0] and gaps.masks.tt_edge_mask[-1][0])
        np.testing.assert_array_equal(b.masks.tt_edge_mask[[0, -1]], gaps.masks.tt_edge_mask[[0, -1]])      # a leg's slot stays

    def test_tied_modes_with_slots_in_different_places(self):
        x = T3.randn((6, 6, 5), (2, 2, 2), (1, 2, 2, 1))
        tk, tt, shape, (tkm, ttm) = UT3.from_t3(T3((x.tucker_cores[0],) * 2 + x.tucker_cores[2:], x.tt_cores), n=3).data
        tk, tt, tkm = tk.copy(), tt.copy(), tkm.copy()
        order = [0, 2, 1]
        tk[1], tt[1], tkm[1] = tk[1][order], tt[1][:, order], tkm[1][order]
        for f in (ut3_svd.ut3svd, ut3_svd.ut3_rank_adjustment_sweep):
            with self.assertRaisesRegex(ValueError, 'rank masks'):
                f((tk, tt), shape, (tkm, ttm), sharing=(0, 0, 1))

    def test_caps(self):
        x = T3.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1), stack_shape=(3, 3))
        ux = UT3.from_t3(x)
        with self.assertRaisesRegex(ValueError, 'one per element of the stack'):
            ux.t3svd(max_tucker_ranks=np.ones((3, 3), int))
        self.assertEqual(ux.t3svd(max_tucker_ranks=np.ones((3, 3, 3), int))[0].tucker_ranks.max(), 1)
        for y in (x, ux):                                   # a cap of 0 gives the zero tensor, its legs kept
            for caps in (dict(max_tt_ranks=0), dict(max_tucker_ranks=0), dict(max_tt_ranks=(1, 0, 2, 1))):
                z = y.t3svd(**caps)[0]
                self.assertEqual(np.max(np.abs(z.to_dense())), 0.0)
                self.assertEqual([np.max(k) for k in z.tt_ranks], [1, 0, 0, 1])
        zero = T3.zeros((5, 6, 7), (2, 3, 2), (1, 2, 2, 1))
        self.assertEqual(zero.t3svd(rtol=1e-10)[0].tt_ranks, (1, 1, 1, 1))     # a tolerance keeps rank 1
        T = np.random.randn(5, 6, 7)
        self.assertEqual([B.shape[0] for B in t3_svd.dense_tucker_svd(T, max_ranks=2)[0][0]], [2, 2, 2])
        self.assertEqual([G.shape[2] for G in t3_svd.dense_ttsvd(T, max_ranks=2)[0]], [2, 2, 1])
        self.assertEqual([B.shape[0] for B in t3_svd.dense_tucker_svd(T, max_ranks=0)[0][0]], [0, 0, 0])
        self.assertEqual([G.shape[2] for G in t3_svd.dense_ttsvd(T, max_ranks=0)[0]], [0, 0, 1])

    def test_masks_hold_their_ranks(self):
        with self.assertRaisesRegex(ValueError, 'too small'):
            ut3_masking.ut3_make_masks(np.array([5, 2]), np.array([1, 2, 1]), 3, 2)
        with self.assertRaisesRegex(ValueError, 'too small'):
            ufv_masking.ufv_make_frame_masks(*(np.array(r) for r in ([5, 2], [2, 2], [1, 2, 1], [1, 2, 1])), 3, 2, 2, 2)

    def test_a_term_of_a_frame_with_edges_of_different_widths(self):
        x = T3.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1))
        p = ubv.UT3BasePoint.from_t3basepoint(M.base_point(x), nD=4, nU=3, rL=3, rR=5)
        for index in ((True, 1), (False, 0), (False, 2)):
            tucker, tt = fv_conversions.fv_to_t3(index, p.frame.data[:4], p.centers)
            got = dense_of((tucker, tt, x.shape, ut3_masking.ut3_make_masks(
                np.full(3, tucker.shape[-2]), np.array([1] + [tt.shape[-1]] * 2 + [1]), tucker.shape[-2], tt.shape[-1])))
            self.assertSameTensor(got, x.to_dense())


if __name__ == '__main__':
    unittest.main()
