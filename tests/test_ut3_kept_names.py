# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""Names carried over from the uniform classes that hold their masks: parts by name, core-space vectors stacked, compared and converted, frames like another,
and the padding of a random vector."""
import unittest

import numpy as np

import t3toolbox as t3t
import t3toolbox.manifold as t3m
import t3toolbox.uniform as ut3
import t3toolbox.uniform_tangent_vectors as ubv

SHAPE = (5, 6, 7)


def point(stack=(), seed=0):
    np.random.seed(seed)
    x, masks = ut3.randn(SHAPE, (2, 3, 2), (2, 2, 3, 1), stack_shape=stack)
    return x.widened(n=5, r=4), masks.widened(n=5, r=4)


def real_part(v, masks):
    return ut3.corewise_apply_masks(v, masks).coordinates


class TestParts(unittest.TestCase):

    def test_by_name(self):
        x, m = point((2,))
        p, masks = ut3.MANIFOLD.base_point(x, m)
        v, w = ut3.MANIFOLD.randn(p.frame, masks, (3,)), ut3.COREWISE.randn(x, m, (3,))
        self.assertTrue(p.tucker_centers is p.centers[0] and p.tt_centers is p.centers[1])
        for u in (v, w):
            self.assertTrue(u.tucker_coordinates is u.coordinates[0] and u.tt_coordinates is u.coordinates[1])
        shapes = p.frame.coordinate_shapes
        self.assertEqual(tuple(A.shape[:1] + A.shape[3:] for A in v.coordinates), shapes)
        self.assertEqual(shapes, ubv.UT3Frame(*p.frame.supercores, SHAPE, masks).coordinate_shapes)

    def test_zeros_like(self):
        x, m = point((2,))
        p, masks = ut3.MANIFOLD.base_point(x, m)
        v = ut3.MANIFOLD.randn(p.frame, masks, (3,))
        z = ut3.UT3CotangentSupercores.zeros_like(v)
        self.assertIsInstance(z, ut3.UT3CotangentSupercores)
        self.assertIs(z.frame, v.frame)
        self.assertEqual([A.shape for A in z.coordinates], [A.shape for A in v.coordinates])
        self.assertFalse(any(A.any() for A in z.coordinates))

    def test_groups(self):
        geom = ut3.shared(ut3.MANIFOLD, ('a', 'b', 'a'))
        self.assertEqual(geom.groups((5, 6, 5)), ((0, 2), (1,)))
        with self.assertRaises(ValueError):
            geom.groups((5, 6, 7))


class TestCorewiseVectors(unittest.TestCase):

    def test_stack_and_unstack(self):
        x, m = point((2,))
        v = ut3.COREWISE.randn(x, m, (3,))
        for u in (v, ut3.UT3CorewiseCotangentSupercores(v.coordinates, v.shape)):
            tree = u.unstack()
            self.assertEqual((len(tree), len(tree[0])), (3, 2))
            np.testing.assert_array_equal(tree[1][0].coordinates[1], u.coordinates[1][:, 1, 0])
            back = type(u).stack(tree)
            self.assertIs(type(back), type(u))
            for a, b in zip(back.coordinates, u.coordinates):
                np.testing.assert_array_equal(a, b)
        with self.assertRaisesRegex(ValueError, 'one shape'):
            ut3.UT3CorewiseTangentSupercores.stack((v, ut3.COREWISE.randn(x, m)))
        with self.assertRaises(TypeError):
            ut3.UT3CorewiseTangentSupercores.stack((v, x))

    def test_vectors_at_one_point_stacked(self):
        """They share the masks of the point."""
        x, m = point()
        vs = [ut3.COREWISE.randn(x, m) for _ in range(3)]
        v = ut3.UT3CorewiseTangentSupercores.stack(tuple(vs))
        np.testing.assert_allclose(ut3.coordinate_norm(v, m), [ut3.coordinate_norm(u, m) for u in vs])

    def test_allclose(self):
        """By the real entries, whatever the padding holds, for each element; against the entries read one by one."""
        x, m = point((2,))
        v = ut3.COREWISE.randn(x, m, (3,), zero_padding=False)
        noise = ut3.COREWISE.randn(x, m, (3,), zero_padding=False)
        other = [np.array(A) for A in v.coordinates]
        real = [np.asarray(A) != 0 for A in real_part(noise, m)]
        for A, slots, z in zip(other, real, noise.coordinates):
            A[~slots] = z[~slots]                                                       # junk differs, nothing else
        w = ut3.UT3CorewiseTangentSupercores(tuple(other), SHAPE)
        self.assertTrue(np.all(ut3.corewise_allclose(v, w, m)))
        self.assertFalse(np.any(ut3.corewise_allclose(v, w, None)))
        step = np.array([1e-12, 1e-3, 1.0])[:, None]                                    # one size for each of K
        scaled = ut3.UT3CorewiseTangentSupercores(tuple(A * (1 + step.reshape((1, 3, 1) + (1,) * (A.ndim - 3))) for A in v.coordinates), SHAPE)
        np.testing.assert_array_equal(ut3.corewise_allclose(v, scaled, m), [[True] * 2, [False] * 2, [False] * 2])
        np.testing.assert_array_equal(ut3.corewise_allclose(v, scaled, m, rtol=1e-2), [[True] * 2, [True] * 2, [False] * 2])
        size = np.sqrt(sum(np.sum(np.asarray(A) ** 2, axis=(0,) + tuple(range(3, A.ndim))) for A in real_part(v, m)))
        self.assertTrue(np.all(ut3.corewise_allclose(v, scaled, m, rtol=0.0, atol=1.001 * size.max())))
        g = ut3.UT3CorewiseCotangentSupercores(v.coordinates, SHAPE)
        self.assertTrue(np.all(ut3.corewise_allclose(g, g, m)))
        with self.assertRaisesRegex(TypeError, 'one class'):
            ut3.corewise_allclose(v, g, m)

    def test_conversions(self):
        """With a stack whose elements have different ranks, and a stack of vectors at each."""
        np.random.seed(3)
        a, b = t3t.TuckerTensorTrain.randn(SHAPE, (2, 3, 2), (1, 2, 2, 1)), t3t.TuckerTensorTrain.randn(SHAPE, (3, 1, 2), (1, 3, 2, 1))
        (x, xm), (y, ym) = (ut3.from_t3(c, n=4, r=4) for c in (a, b))
        z, zm = ut3.UT3Supercores.stack((x, y)), ut3.UT3Masks.stack((xm, ym))
        v = ut3.COREWISE.randn(z, zm, (3,), zero_padding=False)
        for u, convert, back, cls in ((v, ut3.to_t3corewisetangent, ut3.from_t3corewisetangent, t3t.T3CorewiseTangent),
                                      (ut3.UT3CorewiseCotangentSupercores(v.coordinates, SHAPE), ut3.to_t3corewisecotangent, ut3.from_t3corewisecotangent, t3t.T3CorewiseCotangent)):
            tree = convert(u, zm)
            self.assertEqual((len(tree), len(tree[0])), (3, 2))
            for k in range(3):
                for c, (point_, point_masks, ragged) in enumerate(((x, xm, a), (y, ym, b))):
                    leaf = tree[k][c]
                    self.assertIsInstance(leaf, cls)
                    self.assertEqual([A.shape for A in leaf.coordinates[1]], [A.shape for A in ragged.tt_cores])
                    np.testing.assert_array_equal(leaf.coordinates[0][1], u.coordinates[0][1, k, c][point_masks.tucker_edge_mask[1]][:, :SHAPE[1]])
                    again = back(leaf, point_, point_masks)
                    self.assertTrue(ut3.corewise_allclose(again, u.unstack()[k][c], point_masks))
        self.assertIsInstance(ut3.to_t3corewisetangent(ut3.COREWISE.randn(*ut3.randn(SHAPE, (2, 2, 2), (2, 2, 2, 2))), None), t3t.T3CorewiseTangent)


class TestRandom(unittest.TestCase):

    def test_a_frame_like_another(self):
        for stack in ((), (2,)):
            x, m = point(stack)
            p, masks = ut3.MANIFOLD.base_point(x, m)
            np.random.seed(5)
            frame, new_masks = ut3.random_orthogonal_frame_like(p.frame, masks)
            self.assertTrue(np.all(ut3.frame_is_orthogonal(frame, new_masks)))
            for name in ('down_ranks', 'up_ranks', 'left_ranks', 'right_ranks'):
                np.testing.assert_array_equal(getattr(new_masks, name), getattr(masks, name))
            np.random.seed(5)
            want = ubv.UT3Frame.random_orthogonal_like(ubv.UT3Frame(*p.frame.supercores, SHAPE, masks))
            for a, b in zip(ut3.frame_apply_masks(frame, new_masks).supercores, want.apply_masks().supercores):
                np.testing.assert_array_equal(a, b)

    def test_the_padding(self):
        """Zero unless asked, as in the old classes, and the same real entries either way."""
        x, m = point((2,))
        tied = ut3.shared(ut3.MANIFOLD, (0, 1, 2))
        p, masks = ut3.MANIFOLD.base_point(x, m)
        old_frame = ubv.UT3Frame(*p.frame.supercores, SHAPE, masks)
        for name, draw, clean in (
                ('manifold', lambda **k: ut3.MANIFOLD.randn(p.frame, masks, (3,), **k), lambda v: ut3.tangent_apply_masks(v, masks)),
                ('entrywise', lambda **k: ut3.MANIFOLD.randn(p.frame, masks, (3,), entrywise=True, **k), lambda v: ut3.tangent_apply_masks(v, masks)),
                ('shared', lambda **k: tied.randn(p, masks, (3,), **k), lambda v: ut3.tangent_apply_masks(v, masks)),
                ('corewise', lambda **k: ut3.COREWISE.randn(x, m, (3,), **k), lambda v: ut3.corewise_apply_masks(v, m))):
            with self.subTest(name):
                np.random.seed(7)
                zero = draw()
                np.random.seed(7)
                raw = draw(zero_padding=False)
                for a, b, c in zip(zero.coordinates, clean(zero).coordinates, clean(raw).coordinates):
                    np.testing.assert_array_equal(a, b)
                    np.testing.assert_allclose(a, c, atol=1e-14)
                self.assertTrue(any(np.any(a != b) for a, b in zip(raw.coordinates, clean(raw).coordinates)))
        np.random.seed(7)
        want = t3m.MANIFOLD.randn(old_frame, (3,), entrywise=True, zero_padding=False)
        np.random.seed(7)
        got = ut3.MANIFOLD.randn(p.frame, masks, (3,), entrywise=True, zero_padding=False)
        for a, b in zip(got.coordinates, want.coordinates):
            np.testing.assert_array_equal(a, b)


if __name__ == '__main__':
    unittest.main()
