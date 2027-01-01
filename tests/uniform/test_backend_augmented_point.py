# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""A frame at larger ranks on raw arrays: where its new slots go, its cores, the messages to its environment, and the centers of a point at it.

``ufv_augment_frame`` keeps the old frame and adds directions to each of its cores ``(D, U, L, R)``. In the slots of the old frame a core is the old one,
padded with zeros, and all of it is orthonormal over its own axis: the rows of ``D``, the middle axis of ``U``, the last of ``L`` and the first of ``R``.
"""
import unittest

import numpy as np

import t3toolbox.uniform as ut3
from _alignment_reference import after_the_last
from _uniform_reference import assert_close, chain, coordinate_blocks, frame_blocks, random_frame, random_masks, random_tangent
from t3toolbox.backend.algebra.ranks import compute_orthogonal_representation_ranks
from t3toolbox.backend.algebra.uniform_augmented_frames import (ufv_augment_frame, ufv_augment_masks, ufv_augmented_centers, ufv_empty_frame,
                                                                ufv_oversample_masks)

SHAPE = (4, 5, 6)
AXES = 0, 1, 2, 0                                                               # the axis of its own of D, U, L and R


def padded(A, shape):
    """``A`` in the leading corner of an array of zeros."""
    out = np.zeros(shape)
    out[tuple(slice(n) for n in A.shape)] = A
    return out


def frame_masks_of(rng, ranks, widths, stack):
    """Masks with gaps for the four kinds of edges, ``down, up, left, right``, of the given ranks and padded widths."""
    return ut3.UT3FrameMasks(*(random_masks(rng, len(r), stack, w, np.asarray(r)) for r, w in zip(ranks, widths)))


class TestUfvEmptyFrame(unittest.TestCase):
    def test_definition(self):
        """No Tucker slots, and no real bond but the two boundary legs, which are one slot or as given."""
        left, right = np.array([[False, True, False], [True, False, False]]), np.array([[False, True], [False, True]])
        for name, shape, stack, options, N, legs in [('default', SHAPE, (), {}, 6, None), ('N, two stack axes', SHAPE, (2, 3), dict(N=8), 8, None),
                                                     ('legs', SHAPE, (2,), dict(left_leg=left, right_leg=right), 6, (left, right)), ('one mode', (4,), (2,), {}, 4, None)]:
            with self.subTest(name):
                d = len(shape)
                frame, masks = ufv_empty_frame(shape, **{'N': max(shape), 'stack_shape': stack, **options})
                left_leg, right_leg = legs or (np.ones(stack + (1,), dtype=bool),) * 2
                rL, rR = left_leg.shape[-1], right_leg.shape[-1]
                self.assertEqual([A.shape for A in frame], [(d,) + stack + core for core in ((0, N), (rL, 0, rR), (rL, 0, rL), (rR, 0, rR))])
                self.assertEqual([m.shape for m in masks], [(d,) + stack + (0,), (d,) + stack + (0,), (d + 1,) + stack + (rL,), (d + 1,) + stack + (rR,)])
                np.testing.assert_array_equal(masks[2], np.stack([left_leg] + [0 * left_leg] * d))
                np.testing.assert_array_equal(masks[3], np.stack([0 * right_leg] * d + [right_leg]))

    def test_use_jax(self):
        """Numpy arrays by default."""
        try:
            import jax
        except ImportError:
            self.skipTest('jax is not installed')
        for options, array_type in [({}, np.ndarray), (dict(use_jax=True), jax.Array)]:
            self.assertTrue(all(isinstance(A, array_type) for A in ufv_empty_frame(SHAPE, 6, **options)[0]))

    def test_refuses_a_mode_axis_too_short(self):
        with self.assertRaises(ValueError):
            ufv_empty_frame(SHAPE, N=5)


# Old frames ``(down, up, left, right)``, larger Tucker and TT ranks, and the ranks of the frame there, all by hand. In the first there are two elements, one in
# each column. In the second the TT ranks asked for are not minimal: r_1 = 5 has 1 * 4 to its left, and r_2 = 6 has 4 * 1 to its right, which lowers it on that side.
OLD = [[2, 1], [3, 2], [2, 2]], [[2, 1], [3, 2], [2, 2]], [[1, 1], [2, 1], [2, 2], [1, 1]], [[1, 1], [2, 1], [2, 2], [1, 1]]
LARGER = np.array([[3, 2], [4, 3], [3, 3]]), np.array([[1, 1], [3, 2], [3, 3], [1, 1]])
OLD_PLAIN = (2, 2, 2), (2, 2, 2), (1, 2, 2, 1), (1, 2, 2, 1)
CASES = [('ranks for each element', SHAPE, (2,), OLD, *LARGER, (LARGER[0], LARGER[0], LARGER[1], LARGER[1])),
         ('ranks that are not minimal', SHAPE, (2, 3), OLD_PLAIN, (4, 4, 4), (1, 5, 6, 1), ((4, 4, 4), (4, 4, 4), (1, 4, 6, 1), (1, 4, 4, 1))),
         ('only one bond grows', SHAPE, (), OLD_PLAIN, (2, 2, 3), (1, 2, 3, 1), ((2, 2, 3), (2, 2, 3), (1, 2, 3, 1), (1, 2, 3, 1))),
         ('one mode', (4,), (2,), ((1,), (1,), (1, 1), (1, 1)), (1,), (1, 1), ((1,), (1,), (1, 1), (1, 1)))]


def rows(ranks, stack):
    """The ranks of a store for every element of a stack."""
    ranks = np.asarray(ranks)
    return np.broadcast_to(ranks.reshape(ranks.shape + (1,) * (1 + len(stack) - ranks.ndim)), ranks.shape[:1] + stack)


class TestUfvAugmentMasks(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def test_definition(self):
        """On every edge the old slots, and the new ones right after the last of them, as many as the ranks say."""
        for name, shape, stack, old_ranks, _, _, ranks in CASES:
            old_masks = frame_masks_of(self.rng, old_ranks, (4, 5, 6, 7), stack)
            with self.subTest(name):
                masks = ufv_augment_masks(shape, old_masks.data, *ranks, 9, 10, 13, 14)
                for mask, old_mask, store, width in zip(masks, old_masks.data, ranks, (9, 10, 13, 14)):
                    self.assertEqual(mask.shape, old_mask.shape[:-1] + (width,))
                    for index in np.ndindex(*mask.shape[:-1]):
                        np.testing.assert_array_equal(mask[index], after_the_last(old_mask[index], rows(store, stack)[index], width))

    def test_ranks_that_do_not_fit_are_lowered(self):
        """To the largest that an orthonormal frame has: from an empty frame, 9 left vectors beside a leg of 1 and 3 down vectors are 3."""
        empty, empty_masks = ufv_empty_frame(SHAPE, 6)
        asked = (3, 9, 3), (9, 9, 9), (1, 9, 4, 1), (1, 4, 9, 1)
        masks = ufv_augment_masks(SHAPE, empty_masks, *asked, 9, 9, 9, 9)
        for mask, ranks in zip(masks, ((3, 5, 3), (4, 9, 4), (1, 3, 4, 1), (1, 4, 3, 1))):               # up: 1 * 4, 3 * 3, 4 * 1 at most
            np.testing.assert_array_equal(mask.sum(axis=-1), ranks)

    def test_refusals(self):
        """Ranks below the old ones, in one element; no room after the last real slot, though there are gaps; and ranks that are not one for each edge."""
        old_masks = [m.copy() for m in frame_masks_of(self.rng, OLD_PLAIN, (4, 4, 4, 4), (2,)).data]
        for m in old_masks[:2]:
            m[1, 1] = [True, False, False, True]                                        # two gaps, and no slot after the last
        good = [(3, 4, 3), (3, 4, 3), (1, 3, 3, 1), (1, 3, 3, 1)]
        ufv_augment_masks(SHAPE, old_masks, *good, 6, 6, 8, 8)
        for k, name in enumerate(('down', 'up', 'left', 'right')):
            low = [rows(r, (2,)).copy() for r in good]
            low[k][1, 1] = 1
            with self.subTest('%s, below' % name), self.assertRaisesRegex(ValueError, 'below'):       # a lower rank may lower another
                ufv_augment_masks(SHAPE, old_masks, *low, 6, 6, 8, 8)
        with self.subTest('no room'), self.assertRaisesRegex(ValueError, 'width of 6'):
            ufv_augment_masks(SHAPE, old_masks, *good, 5, 6, 8, 8)
        for name, error, down in [('one mode short', ValueError, (3, 4)), ('not integers', ValueError, np.array([3.0, 4.0, 3.0])), ('one for all', TypeError, 3)]:
            with self.subTest(name), self.assertRaises(error):
                ufv_augment_masks(SHAPE, old_masks, down, *good[1:], 6, 6, 8, 8)


class TestUfvOversampleMasks(unittest.TestCase):
    def test_definition(self):
        """The same masks at widths that are larger by the oversampling, and more vectors in the slots this adds, from the first. There are at most ``p`` more at an edge, none on
        the two incoming legs, and no more than can be: those of the frame of a T3 whose ranks are larger by ``p``."""
        rng = np.random.default_rng(0)
        for p in (0, 1, 3):
            for name, n, r in [('small ranks', (2, 2, 2), (1, 2, 2, 1)), ('ranks near the largest', (4, 5, 3), (1, 4, 3, 1)), ('ranks for each element', *LARGER)]:
                with self.subTest(name, p=p):
                    n, r = rows(n, (2,)), rows(r, (2,))
                    ranks = compute_orthogonal_representation_ranks(SHAPE, n, r)
                    target = frame_masks_of(rng, ranks, (6, 5, 7, 6), (2,)).data
                    old = tuple(m & (np.cumsum(m, axis=-1) <= 1) for m in target)
                    got_old, got_target, more = ufv_oversample_masks(SHAPE, old, target, p)
                    larger = compute_orthogonal_representation_ranks(SHAPE, n + p, r + p * np.array([0, 1, 1, 0])[:, None])
                    for a, b, c, x, y, rank in zip(got_old, got_target, more, old, target, larger):
                        np.testing.assert_array_equal(a, padded(x, c.shape))
                        np.testing.assert_array_equal(b, padded(y, c.shape))
                        self.assertEqual(c.shape[-1], y.shape[-1] + p)
                        np.testing.assert_array_equal(c[..., :y.shape[-1]], y)
                        extra = c[..., y.shape[-1]:]
                        np.testing.assert_array_equal(extra, np.arange(p) < extra.sum(axis=-1, keepdims=True))
                        np.testing.assert_array_equal(c.sum(axis=-1), np.maximum(rank, y.sum(axis=-1)))

    def test_sharing(self):
        """Tied modes get the same extra down vectors, in the same slots."""
        target = tuple(np.ones((n, 2), dtype=bool) for n in (3, 3, 4, 4))
        target[2][[0, 3]] = target[3][[0, 3]] = [True, False]
        _, _, more = ufv_oversample_masks((8, 3, 8), target, target, 3, 'aba')
        np.testing.assert_array_equal(more[0][0], more[0][2])
        self.assertGreater(more[0][0].sum(), 2)

    def test_refusals(self):
        full, half = (tuple(np.arange(4)[None] < np.array(r)[:, None] for r in ranks) for ranks in (((3, 3, 3), (3, 3, 3), (1, 3, 3, 1), (1, 3, 3, 1)), OLD_PLAIN))
        with self.subTest('a target that lacks an old slot'), self.assertRaisesRegex(ValueError, 'down'):
            ufv_oversample_masks(SHAPE, full, half)
        with self.subTest('negative'), self.assertRaisesRegex(ValueError, 'oversampling'):
            ufv_oversample_masks(SHAPE, half, full, -1)


class TestUfvAugmentFrame(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def assert_orthonormal(self, frame, masks, c):
        for cores, axis in zip(frame_blocks(frame, masks, c), AXES):
            for core in cores:
                M = np.moveaxis(core, axis, 0).reshape(core.shape[axis], -1)
                assert_close(M @ M.T, np.eye(len(M)), scale=1.0)

    def test_cores(self):
        """Each core is orthonormal, and in the old slots it is the old core, padded with zeros. The padding of the old frame is junk, and its slots have gaps."""
        for name, shape, stack, old_ranks, _, _, ranks in CASES:
            old, old_masks = random_frame(self.rng, shape, masks=frame_masks_of(self.rng, old_ranks, (4, 5, 6, 7), stack), orthonormal=True)
            new_masks = ufv_augment_masks(shape, old_masks.data, *ranks, 9, 10, 13, 14)
            supercores, _, _ = ufv_augment_frame(old.supercores, shape, old_masks.data, new_masks)
            frame, masks = ut3.UT3FrameSupercores(*supercores, shape), ut3.UT3FrameMasks(*new_masks)
            for c in np.ndindex(*stack):
                with self.subTest(name, element=str(c)):
                    self.assert_orthonormal(frame, masks, c)
                    for new_cores, old_cores, axis in zip(frame_blocks(frame, masks, c), frame_blocks(old, old_masks, c), AXES):
                        for A, B in zip(new_cores, old_cores):
                            in_old_slots = np.take(A, range(B.shape[axis]), axis=axis)
                            assert_close(in_old_slots, padded(B, in_old_slots.shape), scale=1.0)

    def test_from_the_zero_tensor(self):
        """From no directions at all, with boundary legs of one slot or as given: an orthonormal frame of the ranks asked for."""
        legs = np.array([[False, True, False], [True, False, False]]), np.array([[False, True, False], [False, False, True]])
        for name, shape, options, (n, r) in [('one slot', SHAPE, {}, ((3, 4, 3), (1, 3, 3, 1))), ('legs', SHAPE, dict(left_leg=legs[0], right_leg=legs[1]), LARGER),
                                             ('one mode', (4,), {}, ((1,), (1, 1)))]:
            with self.subTest(name):
                empty, empty_masks = ufv_empty_frame(shape, max(shape), (2,), **options)
                masks = ufv_augment_masks(shape, empty_masks, n, n, r, r, 4, 4, 6, 6)
                supercores, _, _ = ufv_augment_frame(empty, shape, empty_masks, masks)
                for c in range(2):
                    self.assert_orthonormal(ut3.UT3FrameSupercores(*supercores, shape), ut3.UT3FrameMasks(*masks), (c,))

    def test_new_directions_are_uniform(self):
        """Over the seeds, each new direction ``q`` is uniform on the sphere of the ``p``-dimensional complement of the old ones ``Q``: ``E q = 0`` and
        ``E q q^T = (I - Q^T Q) / p``."""
        old, old_masks = random_frame(self.rng, SHAPE, masks=frame_masks_of(self.rng, OLD_PLAIN, (2, 2, 3, 3), ()), orthonormal=True)
        masks = ufv_augment_masks(SHAPE, old_masks.data, (4, 4, 4), (4, 4, 4), (1, 4, 4, 1), (1, 4, 4, 1), 4, 4, 5, 5)
        draws = [[], [], [], []]
        count = 200
        for seed in range(count):
            supercores, _, _ = ufv_augment_frame(old.supercores, SHAPE, old_masks.data, masks, seed=seed)
            blocks = frame_blocks(ut3.UT3FrameSupercores(*supercores, SHAPE), ut3.UT3FrameMasks(*masks))
            for draw, cores, axis in zip(draws, blocks, AXES):
                draw.append(np.moveaxis(cores[1], axis, 0).reshape(4, -1))      # mode 1: two old directions and two new ones, as rows
        for name, draw in zip('DULR', draws):
            Q = draw[0][:2]
            p = Q.shape[1] - 2
            room = 5 / np.sqrt(count * p)                                       # an entry of q has variance at most 1 / p, one of q q^T less: five deviations
            for k in (2, 3):
                with self.subTest(name, direction=k):
                    q = np.stack(draw)[:, k]
                    assert_close(q.mean(axis=0), np.zeros(p + 2), rtol=room, scale=1.0)
                    assert_close(q.T @ q / count, (np.eye(p + 2) - Q.T @ Q) / p, rtol=room, scale=1.0)

    def test_messages(self):
        """With wide legs that grow, in a stack: the old left chain closed with any vectors is the new one closed with what the messages make of them, and so the right one."""
        old_ranks = (2, 2, 2), (2, 2, 2), (2, 3, 3, 2), (2, 3, 2, 1)
        old, old_masks = random_frame(self.rng, SHAPE, masks=frame_masks_of(self.rng, old_ranks, (4, 5, 6, 7), (2,)), orthonormal=True)
        masks = ufv_augment_masks(SHAPE, old_masks.data, (3, 4, 3), (3, 4, 3), (3, 4, 4, 4), (4, 4, 4, 2), 9, 10, 13, 14)
        supercores, left, right = ufv_augment_frame(old.supercores, SHAPE, old_masks.data, masks)
        frame = ut3.UT3FrameSupercores(*supercores, SHAPE)
        for c in range(2):
            F, G = frame_blocks(old, old_masks, (c,)), frame_blocks(frame, ut3.UT3FrameMasks(*masks), (c,))
            for k, X, Y in zip((2, 3), left, right):
                X = X[c][np.ix_(old_masks.data[k][0, c], masks[k][0, c])]
                Y = Y[c][np.ix_(masks[k][-1, c], old_masks.data[k][-1, c])]
                assert_close(np.einsum('ax,x...y,yb->a...b', X, chain(G[0], G[k]), Y), chain(F[0], F[k]))

    def test_sharing(self):
        """Modes of one label have one down core, orthonormal, that keeps the old one. Labels are any that can be compared."""
        shape = (4, 5, 4)
        old_masks = frame_masks_of(self.rng, OLD_PLAIN, (4, 5, 6, 7), ())
        down = old_masks.down_mask[[0, 1, 0]]
        old, old_masks = random_frame(self.rng, shape, masks=ut3.UT3FrameMasks(down, *old_masks.data[1:]), orthonormal=True)
        D = old.supercores[0][[0, 1, 0]]
        masks = ufv_augment_masks(shape, old_masks.data, (3, 4, 3), (3, 4, 3), (1, 3, 3, 1), (1, 3, 3, 1), 9, 10, 13, 14)
        for sharing in ('aba', (0, 1, 0), (None, 'x', None)):
            supercores, _, _ = ufv_augment_frame((D,) + old.supercores[1:], shape, old_masks.data, masks, sharing=sharing)
            frame = ut3.UT3FrameSupercores(*supercores, shape)
            with self.subTest(sharing=sharing):
                self.assert_orthonormal(frame, ut3.UT3FrameMasks(*masks), ())
                new_D = frame_blocks(frame, ut3.UT3FrameMasks(*masks))[0]
                assert_close(new_D[2], new_D[0])
                for i in range(3):
                    self.assertEqual(len(new_D[i]), (3, 4, 3)[i])
                    assert_close(new_D[i][:2], D[i][down[i], :shape[i]])

    def test_sharing_needs_one_layout(self):
        """Modes of one label with other real slots, other new ones, or other sizes are refused."""
        old, old_masks = random_frame(self.rng, (4, 5, 4), masks=frame_masks_of(self.rng, OLD_PLAIN, (4, 5, 6, 7), ()), orthonormal=True)
        old_masks = (old_masks.down_mask[[0, 1, 0]],) + old_masks.data[1:]
        masks = ufv_augment_masks((4, 5, 4), old_masks, (3, 3, 3), (3, 3, 3), (1, 3, 3, 1), (1, 3, 3, 1), 9, 10, 13, 14)
        other = masks[0].copy()
        other[2] = np.roll(other[2] & ~padded(old_masks[0][2], other[2].shape).astype(bool), 1) | padded(old_masks[0][2], other[2].shape).astype(bool)      # the next slot
        for name, a, b, sharing in [('new slots', old_masks[0], other, 'aba'), ('old slots', old_masks[0] & (np.arange(3) < 2)[:, None], masks[0], 'aba'),
                                    ('sizes', old_masks[0], masks[0], 'aab')]:
            with self.subTest(name), self.assertRaisesRegex(ValueError, 'ufv_augment_frame: .*shar'):
                ufv_augment_frame(old.supercores, (4, 5, 4), (a,) + old_masks[1:], (b,) + masks[1:], sharing=sharing)

    def test_refuses_masks(self):
        """New masks that are narrower, that lack an old slot in one element, or that have more vectors at an edge than fit in the space they lie in."""
        stacked = [rows(r, (2,)) for r in OLD_PLAIN]
        old, old_masks = random_frame(self.rng, SHAPE, (2,), masks=frame_masks_of(self.rng, stacked, (4, 4, 4, 4), (2,)), orthonormal=True)
        masks = ufv_augment_masks(SHAPE, old_masks.data, (3, 4, 3), (3, 4, 3), (1, 3, 3, 1), (1, 3, 3, 1), 9, 9, 9, 9)
        for k, (name, edge) in enumerate((('down', 1), ('up', 0), ('left', 1), ('right', 2))):
            lacks, too_many = ([m.copy() for m in masks] for _ in range(2))
            lacks[k][edge, 1] = False
            too_many[k][edge, 1] = True                                         # 9, of a space of 5, 1 * 3, 1 * 3 and 3 * 1 dimensions
            for what, new in (('lacks a slot', lacks), ('too many', too_many), ('narrower', [m[..., :1] if j == k else m for j, m in enumerate(masks)])):
                with self.subTest(name, what=what), self.assertRaisesRegex(ValueError, name):
                    ufv_augment_frame(old.supercores, SHAPE, old_masks.data, tuple(new))


class TestUfvAugmentedCenters(unittest.TestCase):
    def test_definition(self):
        """The old centers where they were, and zeros elsewhere, also where the old arrays had junk. The widths may stay. Of the empty frame: zeros."""
        rng = np.random.default_rng(1)
        for shape, stack, widths in [(SHAPE, (), (5, 6, 6, 7)), (SHAPE, (2, 3), (3, 4, 5, 4)), ((4,), (2,), (5, 5, 6, 7)), ((1, 2, 6), (2, 3), (6, 5, 7, 5))]:
            with self.subTest(shape=shape, stack=stack):
                old, old_masks = random_frame(rng, shape, stack, nD=3, nU=4, rL=5, rR=4, legs=(2, 3))
                p = random_tangent(rng, old, old_masks, cls=ut3.UT3BasePointSupercores)
                V, H = ufv_augmented_centers(p.centers, shape, old_masks.data, *widths)
                for c in np.ndindex(*stack):
                    a, b, l, r = (m[(slice(None),) + c] for m in old_masks.data)
                    old_V, old_H = coordinate_blocks(p, old_masks, c)
                    for i, N in enumerate(shape):
                        expected = np.zeros((widths[1], old.N)), np.zeros((widths[2], widths[0], widths[3]))
                        expected[0][np.ix_(np.flatnonzero(b[i]), range(N))] = old_V[i]
                        expected[1][np.ix_(*map(np.flatnonzero, (l[i], a[i], r[i + 1])))] = old_H[i]
                        assert_close(V[(i,) + c], expected[0], scale=1.0)
                        assert_close(H[(i,) + c], expected[1], scale=1.0)
        frame, masks = ufv_empty_frame(SHAPE, 6, (2,))
        for A in ufv_augmented_centers((np.zeros((3, 2, 0, 6)), np.zeros((3, 2, 1, 0, 1))), SHAPE, masks, 2, 3, 4, 5):
            self.assertFalse(A.any())


if __name__ == '__main__':
    unittest.main()
