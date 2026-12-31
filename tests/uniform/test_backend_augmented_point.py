# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""A frame at larger ranks on raw arrays, and the centers of a point at it.

``ufv_augmented_frame`` keeps the old frame and adds directions to each of its cores ``(D, U, L, R)``. In the slots of the old frame a core is the old one,
padded with zeros, and all of it is orthonormal over its own axis: the rows of ``D``, the middle axis of ``U``, the last of ``L`` and the first of ``R``.
"""
import unittest

import numpy as np

import t3toolbox.uniform as ut3
from _uniform_reference import assert_close, coordinate_blocks, frame_blocks, random_frame, random_masks, random_tangent
from t3toolbox.backend.algebra.ufv_masking import ufv_coordinate_masks
from t3toolbox.backend.algebra.uniform_augmented_frames import ufv_augmented_centers, ufv_augmented_frame, ufv_empty_frame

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
                                                     ('legs', SHAPE, (2,), dict(legs=(left, right)), 6, (left, right)), ('one mode', (4,), (2,), {}, 4, None)]:
            with self.subTest(name):
                d = len(shape)
                frame, masks = ufv_empty_frame(shape, stack_shape=stack, **options)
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
            self.assertTrue(all(isinstance(A, array_type) for A in ufv_empty_frame(SHAPE, **options)[0]))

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


class TestUfvAugmentedFrame(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def assert_orthonormal(self, frame, masks, c):
        for cores, axis in zip(frame_blocks(frame, masks, c), AXES):
            for core in cores:
                M = np.moveaxis(core, axis, 0).reshape(core.shape[axis], -1)
                assert_close(M @ M.T, np.eye(len(M)), scale=1.0)

    def cases(self):
        """``(name, old, old_masks, result, ranks)``: an old frame of random orthonormal cores, the result, and the ranks expected."""
        for name, shape, stack, old_ranks, tucker_ranks, tt_ranks, ranks in CASES:
            old, old_masks = random_frame(self.rng, shape, masks=frame_masks_of(self.rng, old_ranks, (4, 5, 6, 7), stack), orthonormal=True)
            yield name, old, old_masks, ufv_augmented_frame(old.supercores, shape, old_masks.data, tucker_ranks, tt_ranks), ranks

    def test_masks(self):
        """The slots are those of the old frame, then the new ones, the real ones first, as many as the ranks say."""
        for name, _, old_masks, (_, masks, split), ranks in self.cases():
            with self.subTest(name):
                self.assertEqual(split, (5, 7))
                for mask, old_mask, rank, w in zip(masks, old_masks.data, ranks, (5, 5, 7, 7)):
                    np.testing.assert_array_equal(mask[..., :w], padded(old_mask, old_mask.shape[:-1] + (w,)))
                    np.testing.assert_array_equal(mask[..., w:], np.sort(mask[..., w:], axis=-1)[..., ::-1])
                    rank = np.asarray(rank)
                    expected = np.broadcast_to(rank.reshape(rank.shape + (1,) * (mask.ndim - 1 - rank.ndim)), mask.shape[:-1])
                    np.testing.assert_array_equal(mask.sum(axis=-1), expected)

    def test_cores(self):
        """Each core is orthonormal, and in the old slots it is the old core, padded with zeros."""
        for name, old, old_masks, (supercores, masks, _), _ in self.cases():
            frame, masks = ut3.UT3FrameSupercores(*supercores, old.shape), ut3.UT3FrameMasks(*masks)
            for c in np.ndindex(*old.stack_shape):
                with self.subTest(name, element=str(c)):
                    self.assert_orthonormal(frame, masks, c)
                    for new_cores, old_cores, axis in zip(frame_blocks(frame, masks, c), frame_blocks(old, old_masks, c), AXES):
                        for A, B in zip(new_cores, old_cores):
                            in_old_slots = np.take(A, range(B.shape[axis]), axis=axis)
                            assert_close(in_old_slots, padded(B, in_old_slots.shape), scale=1.0)

    def test_from_the_zero_tensor(self):
        """From no directions at all, with boundary legs of one slot or as given: an orthonormal frame of the ranks asked for."""
        legs = np.array([[False, True, False], [True, False, False]]), np.array([[False, True, False], [False, False, True]])
        for name, shape, options, ranks in [('one slot', SHAPE, {}, ((3, 4, 3), (1, 3, 3, 1))), ('legs', SHAPE, dict(legs=legs), LARGER),
                                            ('one mode', (4,), {}, ((1,), (1, 1)))]:
            with self.subTest(name):
                empty, empty_masks = ufv_empty_frame(shape, stack_shape=(2,), **options)
                supercores, masks, split = ufv_augmented_frame(empty, shape, empty_masks, *ranks, tucker_block=4, tt_block=3)
                self.assertEqual(split, (0, empty_masks[2].shape[-1]))
                for mask, rank in zip(masks, (ranks[0], ranks[0], ranks[1], ranks[1])):
                    np.testing.assert_array_equal(mask.sum(axis=-1).T, np.broadcast_to(np.transpose(rank), mask.shape[1::-1]))
                left_leg, right_leg = options.get('legs', (np.ones((2, 1), dtype=bool),) * 2)
                np.testing.assert_array_equal(masks[2][0][..., :split[1]], left_leg)
                np.testing.assert_array_equal(masks[3][-1][..., :split[1]], right_leg)
                for c in range(2):
                    self.assert_orthonormal(ut3.UT3FrameSupercores(*supercores, shape), ut3.UT3FrameMasks(*masks), (c,))

    def test_widths(self):
        """``nD = nU = Na + Ka`` and ``rL = rR = Rb + Kb``, where a new block is as wide as the old one or as given, whatever the ranks."""
        old, old_masks = random_frame(self.rng, SHAPE, masks=frame_masks_of(self.rng, OLD_PLAIN, (5, 4, 7, 6), ()), N=8, orthonormal=True)
        for options, Ka, Kb in [({}, 5, 7), (dict(tucker_block=2), 2, 7), (dict(tt_block=3), 5, 3)]:
            for ranks in [((2, 2, 2), (1, 2, 2, 1)), ((3, 4, 3), (1, 3, 3, 1))]:
                with self.subTest(ranks=ranks, **options):
                    frame, masks, split = ufv_augmented_frame(old.supercores, SHAPE, old_masks.data, *ranks, **options)
                    n, r = 5 + Ka, 7 + Kb
                    self.assertEqual(split, (5, 7))
                    self.assertEqual([A.shape for A in frame], [(3, n, 8), (3, r, n, r), (3, r, n, r), (3, r, n, r)])
                    self.assertEqual([m.shape for m in masks], [(3, n), (3, n), (4, r), (4, r)])

    def test_new_directions_are_uniform(self):
        """Over the seeds, each new direction ``q`` is uniform on the sphere of the ``p``-dimensional complement of the old ones ``Q``: ``E q = 0`` and
        ``E q q^T = (I - Q^T Q) / p``."""
        old, old_masks = random_frame(self.rng, SHAPE, masks=frame_masks_of(self.rng, OLD_PLAIN, (2, 2, 3, 3), ()), orthonormal=True)
        draws = [[], [], [], []]
        count = 200
        for seed in range(count):
            supercores, masks, _ = ufv_augmented_frame(old.supercores, SHAPE, old_masks.data, (4, 4, 4), (1, 4, 4, 1), seed=seed)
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

    def test_sharing(self):
        """Modes of one label have one down core, orthonormal, that keeps the old one."""
        shape = (4, 5, 4)
        old_masks = frame_masks_of(self.rng, OLD_PLAIN, (4, 5, 6, 7), ())
        down = old_masks.down_mask[[0, 1, 0]]
        old, old_masks = random_frame(self.rng, shape, masks=ut3.UT3FrameMasks(down, *old_masks.data[1:]), orthonormal=True)
        D = old.supercores[0][[0, 1, 0]]
        supercores, masks, _ = ufv_augmented_frame((D,) + old.supercores[1:], shape, old_masks.data, (3, 4, 3), (1, 3, 3, 1), sharing='aba')
        frame, masks = ut3.UT3FrameSupercores(*supercores, shape), ut3.UT3FrameMasks(*masks)
        self.assert_orthonormal(frame, masks, ())
        new_D = frame_blocks(frame, masks)[0]
        assert_close(new_D[2], new_D[0])
        for i in range(3):
            self.assertEqual(len(new_D[i]), (3, 4, 3)[i])
            assert_close(new_D[i][:2], D[i][down[i], :shape[i]])

    def test_sharing_needs_one_layout(self):
        """Modes of one label with other real slots, other ranks asked for, or other sizes are refused."""
        old, old_masks = random_frame(self.rng, (4, 5, 4), masks=frame_masks_of(self.rng, OLD_PLAIN, (4, 5, 6, 7), ()), orthonormal=True)
        down = old_masks.down_mask[[0, 1, 0]]
        other = down.copy()
        other[2] = np.roll(other[2], 1)
        for name, mask, tucker_ranks, sharing in [('slots', other, (3, 3, 3), 'aba'), ('ranks', down, (3, 3, 2), 'aba'), ('sizes', down[[0, 0, 0]], (3, 3, 3), 'aab')]:
            with self.subTest(name), self.assertRaisesRegex(ValueError, 'ufv_augmented_frame: .*sharing group'):
                ufv_augmented_frame(old.supercores, (4, 5, 4), (mask,) + old_masks.data[1:], tucker_ranks, (1, 3, 3, 1), sharing=sharing)

    def test_refuses_a_block_too_small(self):
        """One of the four kinds of edges alone gains more slots than the block has. A block of as many is enough, and one less is refused."""
        for name, old_ranks, tucker_ranks, tt_ranks, option, gain in [
                ('down',  ((2, 2, 2), (1, 1, 1), (1, 1, 1, 1), (1, 1, 1, 1)), (2, 3, 2), (1, 1, 1, 1), 'tucker_block', 1),
                ('up',    ((2, 2, 2), (1, 2, 2), (1, 1, 2, 1), (1, 1, 2, 1)), (2, 2, 2), (1, 2, 2, 1), 'tucker_block', 1),
                ('left',  ((2, 2, 1), (2, 2, 1), (1, 2, 1, 1), (1, 2, 1, 1)), (2, 2, 1), (1, 2, 3, 1), 'tt_block',     2),
                ('right', ((2, 2, 1), (2, 2, 1), (1, 2, 3, 1), (1, 2, 1, 1)), (2, 2, 3), (1, 2, 3, 1), 'tt_block',     2)]:
            old, old_masks = random_frame(self.rng, SHAPE, masks=frame_masks_of(self.rng, old_ranks, (4, 4, 4, 4), ()), orthonormal=True)
            with self.subTest(name):
                ufv_augmented_frame(old.supercores, SHAPE, old_masks.data, tucker_ranks, tt_ranks, **{option: gain})
                with self.assertRaisesRegex(ValueError, option):
                    ufv_augmented_frame(old.supercores, SHAPE, old_masks.data, tucker_ranks, tt_ranks, **{option: gain - 1})

    def test_refuses_ranks(self):
        """Ranks below the old ones, and ranks that are not integers or not one for each edge or element."""
        old, old_masks = random_frame(self.rng, SHAPE, (2,), masks=frame_masks_of(self.rng, OLD_PLAIN, (4, 4, 4, 4), (2,)), orthonormal=True)
        good = dict(tucker_ranks=(3, 4, 3), tt_ranks=(1, 3, 3, 1))
        ufv_augmented_frame(old.supercores, SHAPE, old_masks.data, **good)
        for name, error, options in [('a Tucker rank below', ValueError, dict(tucker_ranks=(3, 1, 3))),
                                     ('a TT rank below', ValueError, dict(tt_ranks=(1, 3, 1, 1))),
                                     ('a Tucker rank below, in one element', ValueError, dict(tucker_ranks=np.array([[3, 3], [4, 1], [3, 3]]))),
                                     ('one mode short', ValueError, dict(tucker_ranks=(3, 4))),
                                     ('another stack', ValueError, dict(tt_ranks=np.array([[1], [3], [3], [1]]) * np.ones((1, 3), dtype=int))),
                                     ('not integers', TypeError, dict(tucker_ranks=np.array([3.0, 4.0, 3.0])))]:
            with self.subTest(name), self.assertRaises(error):
                ufv_augmented_frame(old.supercores, SHAPE, old_masks.data, **{**good, **options})

    def test_refuses_ranks_of_no_orthonormal_frame(self):
        """An old frame with more up, left or right vectors than fit in the space they lie in, of dimension two, in one element of the stack."""
        for k, i in [(1, 0), (2, 1), (3, 2)]:
            ranks = [np.repeat(np.array(r)[:, None], 2, axis=1) for r in OLD_PLAIN]
            ranks[k][i, 1] = 3
            old, old_masks = random_frame(self.rng, SHAPE, (2,), masks=frame_masks_of(self.rng, ranks, (4, 4, 4, 4), (2,)))
            with self.subTest(kind=('down', 'up', 'left', 'right')[k], edge=i), self.assertRaisesRegex(ValueError, 'old_frame_masks'):
                ufv_augmented_frame(old.supercores, SHAPE, old_masks.data, (3, 4, 3), (1, 3, 3, 1))

    def test_limitation_boundary_legs(self):
        """The boundary legs have rank one, those of the old frame and those asked for."""
        for name, old_ranks, tt_ranks in [('left', ((2, 2, 2), (2, 2, 2), (2, 2, 2, 1), (2, 2, 2, 1)), (1, 3, 3, 1)),
                                          ('right', ((2, 2, 2), (2, 2, 2), (1, 2, 2, 2), (1, 2, 2, 2)), (1, 3, 3, 1)),
                                          ('left, asked for', OLD_PLAIN, (2, 3, 3, 1)), ('right, asked for', OLD_PLAIN, (1, 3, 3, 2))]:
            old, old_masks = random_frame(self.rng, SHAPE, masks=frame_masks_of(self.rng, old_ranks, (4, 4, 4, 4), ()), orthonormal=True)
            with self.subTest(name), self.assertRaisesRegex(ValueError, 'limitation'):
                ufv_augmented_frame(old.supercores, SHAPE, old_masks.data, (3, 3, 3), tt_ranks)


class TestUfvAugmentedCenters(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1)

    def old_and_new(self, shape, stack, widths):
        """Any centers, their masks, and any frame with the same legs whose other edges have the rank there or one more."""
        old, old_masks = random_frame(self.rng, shape, stack, nD=3, nU=4, rL=5, rR=4, legs=(2, 3), N=max(shape))
        ranks = [m.sum(axis=-1) + self.rng.integers(0, 2, m.shape[:-1]) for m in old_masks.data]
        new = [random_masks(self.rng, len(r), stack, w, r) for r, w in zip(ranks, widths)]
        new[2][0], new[3][-1] = padded(old_masks.frame_left_mask[0], new[2][0].shape), padded(old_masks.frame_right_mask[-1], new[3][-1].shape)
        return random_tangent(self.rng, old, old_masks, cls=ut3.UT3BasePointSupercores), old_masks, *random_frame(self.rng, shape, N=9, masks=ut3.UT3FrameMasks(*new))

    def test_definition(self):
        """The old centers in the first real slots of every rank axis, and zeros in the others."""
        for shape, stack, widths in [(SHAPE, (), (5, 6, 6, 7)), (SHAPE, (2, 3), (6, 5, 7, 5)), ((4,), (2,), (5, 5, 6, 7)),
                                     ((1, 2, 6), (2, 3), (6, 5, 7, 5))]:                                # down ranks above the modes
            with self.subTest(shape=shape, stack=stack):
                p, old_masks, frame, masks = self.old_and_new(shape, stack, widths)
                centers = ufv_augmented_centers(p.centers, frame.supercores, shape, ufv_coordinate_masks(old_masks.data), masks.data)
                q = ut3.UT3BasePointSupercores(frame, centers)
                for c in np.ndindex(*stack):
                    for new, old in zip(coordinate_blocks(q, masks, c), coordinate_blocks(p, old_masks, c)):
                        for A, B in zip(new, old):
                            assert_close(A, padded(B, A.shape), scale=1.0)

    def test_zero_tensor(self):
        """``None`` for the centers of the zero tensor: zeros."""
        frame, masks = random_frame(self.rng, SHAPE, (2,))
        q = ut3.UT3BasePointSupercores(frame, ufv_augmented_centers(None, frame.supercores, SHAPE, None, masks.data))
        for c in range(2):
            for A in sum(coordinate_blocks(q, masks, (c,)), []):
                assert_close(A, np.zeros(A.shape), scale=1.0)

    def test_refuses(self):
        """In one element of the stack, an edge with fewer real slots than the old centers have, or a boundary leg with other slots."""
        p, old_masks, frame, masks = self.old_and_new(SHAPE, (2,), (5, 6, 6, 7))
        fewer = lambda row: 0 * row
        moved = lambda row: np.roll(row, 1)
        for name, k, i, change in [('down', 0, 1, fewer), ('up', 1, 1, fewer), ('left', 2, 1, fewer), ('right', 3, 1, fewer), ('left', 2, 0, moved), ('right', 3, -1, moved)]:
            for c in range(2):
                new = [m.copy() for m in masks.data]
                new[k][i, c] = change(new[k][i, c])
                with self.subTest(name, edge=i, element=c), self.assertRaisesRegex(ValueError, name):
                    ufv_augmented_centers(p.centers, frame.supercores, SHAPE, ufv_coordinate_masks(old_masks.data), tuple(new))


if __name__ == '__main__':
    unittest.main()
