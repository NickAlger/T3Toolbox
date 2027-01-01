# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""The new vectors of a frame turned towards a hint: ``aligned_augmented_frame``, which takes and returns objects.

What the vectors should be is in ``_alignment_reference.py``, and that the passes do this is tested in ``test_backend_alignment.py``."""
import unittest

import numpy as np

import t3toolbox.safety as safety
import t3toolbox.uniform as ut3
from _alignment_reference import (FREE, FREE_NEW, NEW_MINIMAL, NEW_SHARED, NEW_TIED, NEW_ZERO, OLD, OLD_ONES, OLD_TIED, OLD_ZERO, SHAPE, after_the_last, assert_holds_the_span,
                                  augmented_frame, bases, cuts, old_frame, projection, values_at)
from _uniform_reference import assert_close, frame_blocks, random_frame, random_masks


def covector_at(frame, masks, hint):
    """The covector that pairs a tensor with the dense ``hint``, at a frame: its values on the vectors there."""
    return ut3.UT3CotangentSupercores(frame, values_at(frame, masks, hint[None, ..., None]))


class TestAlignedAugmentedFrame(unittest.TestCase):
    """The iteration on objects. What its passes are is tested in ``test_backend_alignment.py``."""

    # From the ranks of old to those of a T3 with n = (2, 3, 2), r = (1, 2, 2, 1).
    OLD, TARGET, TARGET_T3 = OLD_TIED, NEW_ZERO, ((2, 3, 2), (1, 2, 2, 1))
    WIDTHS = (7, 8, 9, 9)                                                             # room after the last old slot, wherever it is

    def setUp(self):
        self.rng = np.random.default_rng(2)

    def run_it(self, frame, masks, hint, ranks=TARGET_T3, widths=WIDTHS, hint_values=covector_at, **options):
        """The result, and the frames and masks that ``hint_values`` was given, one for each pass."""
        seen = []

        def recorded(at, at_masks, hint):
            seen.append((at, at_masks))
            return hint_values(at, at_masks, hint)

        return (*ut3.aligned_augmented_frame(frame, masks, *ranks, hint, recorded, widths, **options), seen)

    def assert_holds(self, after, new_masks, frame, masks, ranks, widths=WIDTHS):
        """``after`` is an orthonormal frame of these ranks and widths, with the vectors of ``frame`` in the slots where they were and the new ones after them."""
        self.assertEqual((after.nD, after.nU, after.rL, after.rR), widths)
        for mask, old_mask, edge_ranks, width in zip(new_masks.data, masks.data, ranks, widths):
            np.testing.assert_array_equal(mask, [after_the_last(m, r, width) for m, r in zip(old_mask, edge_ranks)])
        F, G = bases(frame_blocks(frame, masks)), bases(frame_blocks(after, new_masks))
        for key in F:
            assert_close(G[key].T @ G[key], np.eye(G[key].shape[1]), scale=1.0)
            assert_close(G[key][:, :F[key].shape[1]], F[key], scale=1.0)
        return F, G

    def test_passes(self):
        """``hint_values`` is called once in each pass, at a frame and its masks: two at larger ranks, the cut, and two at the target. ``movements`` has one number for each."""
        frame, masks = old_frame(self.rng, self.OLD)
        _, _, movements, seen = self.run_it(frame, masks, self.rng.standard_normal(SHAPE), oversampling=1, oversampled_passes=2, max_passes=5, tol=0.0)
        self.assertEqual((len(seen), np.shape(movements)), (5, (5,)))
        for k, (at, at_masks) in enumerate(seen):
            self.assertIsInstance(at, ut3.UT3FrameSupercores)
            for mask, ranks in zip(at_masks.data, NEW_TIED if k < 3 else self.TARGET):
                np.testing.assert_array_equal(mask.sum(axis=-1), ranks)

    def test_refuses_a_vector(self):
        """The hint is a covector. The vector that represents it is another thing, and is refused."""
        frame, masks = old_frame(self.rng, self.OLD)
        with self.assertRaisesRegex(TypeError, 'UT3CotangentSupercores'):
            self.run_it(frame, masks, self.rng.standard_normal(SHAPE), hint_values=projection)

    def test_result(self):
        """An orthonormal frame of the ranks and widths asked for, with the old one in it."""
        hint = self.rng.standard_normal(SHAPE)
        every_slot = random_frame(self.rng, masks=ut3.UT3FrameMasks(*(np.ones((k, 1), dtype=bool) for k in (3, 3, 4, 4))), orthonormal=True)
        for name, (frame, masks), given in [('from the zero tensor', old_frame(self.rng, OLD_ZERO), True), ('no masks: every slot is real', every_slot, False)]:
            with self.subTest(name):
                after, new_masks, _ = ut3.aligned_augmented_frame(frame, masks if given else None, *self.TARGET_T3, hint, covector_at, self.WIDTHS)
                self.assert_holds(after, new_masks, frame, masks, self.TARGET)

    def test_ranks_that_no_manifold_has(self):
        """They are lowered, with a warning: of a bond of 5 beside a mode of Tucker rank 2 and a leg of 1, 2 are left."""
        frame, masks = old_frame(self.rng, self.OLD)
        with self.assertWarnsRegex(RuntimeWarning, 'aligned_augmented_frame'):
            after, new_masks, _, _ = self.run_it(frame, masks, self.rng.standard_normal(SHAPE), ranks=((2, 3, 2), (1, 2, 5, 1)))
        self.assert_holds(after, new_masks, frame, masks, self.TARGET)

    def test_from_ranks_of_one(self):
        frame, masks = old_frame(self.rng, OLD_ONES)
        after, new_masks, _, _ = self.run_it(frame, masks, self.rng.standard_normal(SHAPE), ranks=((2, 2, 2), (1, 2, 2, 1)))
        self.assert_holds(after, new_masks, frame, masks, ((2, 2, 2), (2, 2, 2), (1, 2, 2, 1), (1, 2, 2, 1)))

    def test_refuses_one_rank_for_all(self):
        """Ranks are a sequence: one integer in its place is a ``TypeError`` that names the argument."""
        frame, masks = old_frame(self.rng, OLD_ONES)
        for name, ranks in [('tucker_ranks', (2, (1, 2, 2, 1))), ('tt_ranks', ((2, 2, 2), 2))]:
            with self.subTest(name), self.assertRaisesRegex(TypeError, name):
                self.run_it(frame, masks, self.rng.standard_normal(SHAPE), ranks=ranks)

    def test_old_ranks_that_are_not_minimal(self):
        """The old frame may have any ranks: here bond 2 has 3 beside a mode of Tucker rank 2 and a leg of 1, and only mode 1 gains a vector."""
        frame, masks = old_frame(self.rng, OLD)
        after, new_masks, _, _ = self.run_it(frame, masks, self.rng.standard_normal(SHAPE), ranks=((2, 4, 2), (1, 2, 3, 1)))
        self.assert_holds(after, new_masks, frame, masks, ((2, 4, 2), (2, 4, 2), (1, 2, 3, 1), (1, 2, 2, 1)))

    def test_stop(self):
        """The iteration ends after two passes in a row that both move less than ``tol``, and ``movements`` has no more than the passes that were made."""
        frame, masks = old_frame(self.rng, self.OLD)
        _, _, movements, seen = self.run_it(frame, masks, self.rng.standard_normal(SHAPE), oversampling=1, oversampled_passes=1, tol=0.1, max_passes=200)
        self.assertEqual(len(movements), len(seen))
        self.assertLess(len(movements), 200)
        self.assertLess(max(movements[-2:]), 0.1)

    def test_captures_a_hint_that_fits(self):
        """A hint whose ranks are the ranks gained, n = (1, 1, 1) and r = (1, 1, 1, 1): in the end every basis spans it.

        This rests on the default oversampling, 5, which at these sizes makes the working ranks full. The first projections are then the hint itself, and the pass that lowers
        the ranks finds its one direction at each cut. With less oversampling the hint may be missed by a little."""
        frame, masks = old_frame(self.rng, self.OLD)
        hint = np.einsum('i,j,k->ijk', *(self.rng.standard_normal(N) for N in SHAPE))
        after, new_masks, _, _ = self.run_it(frame, masks, hint)
        F, G = self.assert_holds(after, new_masks, frame, masks, self.TARGET)
        for key, (_, M) in cuts(hint[None, ..., None]).items():
            self.assertGreater(np.linalg.norm(M - F[key] @ (F[key].T @ M)), 0.1 * np.linalg.norm(M))        # the old frame does not
            assert_close(G[key] @ (G[key].T @ M), M)

    def test_sharing(self):
        """Modes 0 and 2 share D, in the old frame and in the result."""
        shape, widths = (5, 6, 5), (10, 10, 11, 11)
        frame, masks = augmented_frame(self.rng, OLD_ZERO, self.OLD, shape=shape, sharing='aba')
        after, new_masks, _, _ = self.run_it(frame, masks, self.rng.standard_normal(shape), widths=widths, sharing='aba')
        self.assert_holds(after, new_masks, frame, masks, self.TARGET, widths)
        D = frame_blocks(after, new_masks)[0]
        assert_close(D[2], D[0])

    def test_ranks_that_only_a_shared_factor_has(self):
        """Modes 0 and 2 share D and fill its rank 3 together. Alone, between bonds of 1 and 2, each could fill 2: ranks that are not to be lowered here."""
        frame, masks = augmented_frame(self.rng, OLD_ZERO, OLD_ONES, shape=(8, 3, 8), sharing='aba')
        widths = (10, 10, 11, 11)
        after, new_masks, _, _ = self.run_it(frame, masks, self.rng.standard_normal((8, 3, 8)), ranks=((3, 2, 3), (1, 2, 2, 1)), widths=widths, sharing='aba')
        self.assert_holds(after, new_masks, frame, masks, NEW_SHARED, widths)

    def test_no_passes(self):
        """``max_passes=0``: the random completion, from ``seed``, and the hint is not looked at."""
        frame, masks = old_frame(self.rng, self.OLD)
        G = {}
        for seed in (1, 2):
            after, new_masks, movements, seen = self.run_it(frame, masks, None, max_passes=0, seed=seed)
            self.assertEqual((np.shape(movements), seen), ((0,), []))
            _, G[seed] = self.assert_holds(after, new_masks, frame, masks, self.TARGET)
        for key in cuts(np.zeros((1,) + SHAPE + (1,))):
            self.assertGreater(np.abs(G[1][key] @ G[1][key].T - G[2][key] @ G[2][key].T).max(), 1e-3)

    def test_nothing_to_complete(self):
        """The target has the ranks of the old frame: that frame comes back, and no pass is made."""
        frame, masks = old_frame(self.rng, self.TARGET)
        after, new_masks, movements, seen = self.run_it(frame, masks, None)
        self.assertEqual((np.shape(movements), seen), ((0,), []))
        self.assert_holds(after, new_masks, frame, masks, self.TARGET)

    def test_refuses_masks_that_do_not_fit(self):
        """Masks of another width or number of modes: also in unsafe mode."""
        frame, masks = old_frame(self.rng, self.OLD)
        cases = [('the width of ' + name, masks.data[:k] + (masks.data[k][..., 1:],) + masks.data[k + 1:]) for k, name in enumerate(('down', 'up', 'left', 'right'))]
        for name, m in cases + [('d', tuple(m[1:] for m in masks.data))]:
            with self.subTest(name), safety.unsafe(), self.assertRaisesRegex(ValueError, 'aligned_augmented_frame'):
                self.run_it(frame, ut3.UT3FrameMasks(*m), None, max_passes=0)

    def test_a_frame_that_is_not_orthonormal(self):
        """The result is an orthonormal frame of the target's ranks that holds the old one all the same."""
        frame, masks = old_frame(self.rng, self.OLD)
        D, U, L, R = frame.supercores
        frame = ut3.UT3FrameSupercores(1.5 * D, U, L, R, SHAPE)
        after, new_masks, _, _ = self.run_it(frame, masks, self.rng.standard_normal(SHAPE))
        for mask, ranks in zip(new_masks.data, self.TARGET):
            np.testing.assert_array_equal(mask.sum(axis=-1), ranks)
        assert_holds_the_span(frame_blocks(after, new_masks), frame_blocks(frame, masks), self.OLD)

    def test_shared_modes_that_are_not_tied(self):
        """They are refused, or the result is an orthonormal frame that holds the old one all the same."""
        frame, masks = augmented_frame(self.rng, OLD_ZERO, self.OLD, shape=(5, 6, 5), sharing='aba')
        frame.down_tucker_supercore[2, :, :5] = np.roll(frame.down_tucker_supercore[2, :, :5], 1, axis=-1)            # still orthonormal
        try:
            after, new_masks, _, _ = self.run_it(frame, masks, self.rng.standard_normal((5, 6, 5)), widths=(10, 10, 11, 11), sharing='aba')
        except ValueError:
            return
        assert_holds_the_span(frame_blocks(after, new_masks), frame_blocks(frame, masks), self.OLD)

    def test_space_of_an_old_frame_of_any_cores(self):
        """The old frame has normal cores. The result is orthonormal, and each basis contains the span of the old one's: so does its space. Also where no pass is made, and
        where nothing is to complete."""
        old = ut3.UT3FrameMasks(*(random_masks(self.rng, len(r), (), width, np.array(r)) for r, width in zip(self.OLD, (4, 5, 5, 6))))
        frame, masks = random_frame(self.rng, masks=old)
        for name, ranks, options in [('passes', self.TARGET_T3, {}), ('no passes', self.TARGET_T3, dict(max_passes=0)), ('nothing to complete', ((1, 2, 1), (1, 1, 1, 1)), {})]:
            with self.subTest(name):
                after, new_masks, _, _ = self.run_it(frame, masks, self.rng.standard_normal(SHAPE), ranks=ranks, **options)
                assert_holds_the_span(frame_blocks(after, new_masks), frame_blocks(frame, masks), self.OLD)

    def test_old_ranks_of_the_frame_of_no_t3(self):
        """The old frame has other ranks than the frame of a T3 has: at an edge either of its two bases can be the larger. The result has those of the target's frame, and each
        old vector in its place; without passes too."""
        for old in (FREE, FREE_NEW):
            frame, masks = old_frame(self.rng, old)
            for passes in (0, 9, 10):
                with self.subTest(old=str(old), passes=passes):
                    after, new_masks, _, _ = self.run_it(frame, masks, self.rng.standard_normal(SHAPE), ranks=((3, 4, 4), (1, 3, 4, 1)), widths=(8, 9, 10, 10), max_passes=passes)
                    self.assert_holds(after, new_masks, frame, masks, NEW_MINIMAL, (8, 9, 10, 10))

    def test_refuses_a_target_below_an_old_rank(self):
        """One store of the old frame has more than the frame of the target: the right chain at bond 1, where three vectors do not fit beside a mode of Tucker rank 2."""
        frame, masks = old_frame(self.rng, ((1, 2, 2), (1, 1, 1), (1, 1, 1, 1), (1, 3, 2, 1)))
        with self.assertRaisesRegex(ValueError, 'right'):
            self.run_it(frame, masks, None, ranks=((2, 4, 3), (1, 3, 3, 1)), widths=(8, 9, 10, 10), max_passes=0)
        self.run_it(frame, masks, None, ranks=((3, 4, 3), (1, 3, 3, 1)), widths=(8, 9, 10, 10), max_passes=0)

    def test_sharing_is_checked(self):
        """In safe mode, a frame whose down cores are not tied is refused."""
        frame, masks = augmented_frame(self.rng, OLD_ZERO, self.OLD, shape=(5, 6, 5), sharing='aba')
        frame.down_tucker_supercore[2] *= 1.1
        options = dict(widths=(10, 10, 11, 11), sharing='aba', max_passes=0)
        with self.assertRaisesRegex(ValueError, 'aligned_augmented_frame'):
            self.run_it(frame, masks, None, **options)
        with safety.unsafe():
            self.run_it(frame, masks, None, **options)


if __name__ == '__main__':
    unittest.main()
