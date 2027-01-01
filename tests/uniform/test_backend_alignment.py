# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""The new vectors of a frame turned towards a hint, on raw arrays: one step, the iteration, all of it in one call, and the compaction of a frame.

What a step is, is in ``_alignment_reference.py``: ``assert_step``."""
import unittest

import numpy as np

import t3toolbox.uniform as ut3
from _alignment_reference import (CUT, CUT_ZERO, NEW, NEW_TIED, NEW_ZERO, OLD, OLD_TIED, OLD_ZERO, ONES_5, SHAPE, STORES, TWOS_5, after_the_last, assert_step, augmented_frame,
                                  bases, cuts, fewer, old_frame, old_masks_of, projection, stacked, values_at)
from _uniform_reference import assert_close, chain, dense_tangent_element, frame_blocks, random_frame, random_masks, random_tangent
from t3toolbox.backend.algebra.ufv_operations import ufv_compact_frame
from t3toolbox.backend.algebra.uniform_augmented_frames import _align_loop, _align_step, ufv_align_frame, ufv_aligned_augmented_frame
from t3toolbox.backend.base import common
from t3toolbox.backend.sampling.utv_sampling import utv_apply_transpose

DOWN_LEFT, UP_RIGHT = ('D', 'L'), ('U', 'R')


class TestAlignStep(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def check(self, old, new, out=None, update=STORES, stack=(), sharing=None, size=1.0, **options):
        """One step from a frame of ranks ``new`` with an old one of ranks ``old`` in it, to the ranks ``out``, with the values of a random tangent's tensor."""
        frame, masks = augmented_frame(self.rng, old, new, stack=stack, sharing=sharing, **options)
        old_masks = old_masks_of(masks)
        new_masks = masks if out is None else fewer(old_masks, masks, out)
        v = random_tangent(self.rng, frame, masks)
        Z, given = {}, None
        for c in np.ndindex(*stack):
            Z[c] = size * dense_tangent_element(v, masks, c, 'open', 'open')
            given = values_at(frame, masks, Z[c], c, given)
        cores, movement = _align_step(frame.supercores, given, (None, None), frame.shape, old_masks.data, masks.data, new_masks.data, tuple(s in update for s in STORES), sharing)
        after = ut3.UT3FrameSupercores(*cores, frame.shape)
        self.assertEqual(np.shape(movement), stack)
        for c in np.ndindex(*stack):
            here = [np.asarray(o)[(slice(None),) + c] for o in old]
            assert_step(frame_blocks(frame, masks, c), frame_blocks(after, new_masks, c), Z[c], here, np.asarray(movement)[c], update, sharing)

    def test_definition(self):
        """All edges aligned, at the ranks of the frame."""
        for name, old, new, options in [
                ('three modes', OLD, NEW, dict()),
                ('from the zero tensor', OLD_ZERO, NEW_ZERO, dict()),
                ('a very small hint', OLD, NEW, dict(size=1e-10)),
                ('two modes', ((2, 2), (2, 2), (1, 2, 1), (1, 2, 1)), ((3, 3), (3, 3), (1, 3, 1), (1, 3, 1)), dict(shape=(5, 6))),
                ('one mode, from the zero tensor', ((0,), (0,), (1, 0), (0, 1)), ((1,), (1,), (1, 1), (1, 1)), dict(shape=(5,))),
                ('a stack of different ranks', stacked(OLD, OLD_ZERO, OLD_TIED), stacked(NEW, NEW_ZERO, NEW_TIED), dict(stack=(2, 3)))]:
            with self.subTest(name):
                self.check(old, new, **options)

    def test_lower_ranks(self):
        """The cut: fewer new vectors are kept, the leading ones."""
        for name, old, new, out, stack in [
                ('three modes', OLD, NEW, CUT, ()),
                ('from the zero tensor', OLD_ZERO, NEW_ZERO, CUT_ZERO, ()),
                ('a stack', stacked(OLD, OLD_ZERO, OLD_TIED), stacked(NEW, NEW_ZERO, NEW_TIED), stacked(CUT, CUT_ZERO, NEW_TIED), (2, 3))]:
            with self.subTest(name):
                self.check(old, new, out, stack=stack)

    def test_update(self):
        """Only some edges are aligned. One that is can lose vectors at the same time."""
        for update in ('D', 'U', 'L', 'R', 'DL', 'RU'):
            with self.subTest(update):
                self.check(OLD, NEW, update=tuple(update))
        with self.subTest('L loses a vector'):
            self.check(OLD, NEW, (NEW[0], NEW[1], (1, 3, 4, 1), NEW[3]), update=('L', 'D'))

    def test_sharing(self):
        """Modes of one label get one new D, from their matrices side by side."""
        for name, old, new, options in [
                ('a group and a single mode', OLD_TIED, NEW_TIED, dict(shape=(5, 6, 5), sharing='aba')),
                ('groups of three and of two', ONES_5, TWOS_5, dict(shape=(5, 4, 5, 5, 4), sharing='abaab')),
                ('a stack', stacked(OLD_TIED, OLD_ZERO, OLD_TIED), stacked(NEW_TIED, NEW_ZERO, NEW_ZERO), dict(shape=(5, 6, 5), sharing='aba', stack=(2, 3)))]:
            with self.subTest(name):
                self.check(old, new, **options)

    def test_a_hint_with_nothing_new(self):
        """A hint of zero has no directions to offer. The result is an orthonormal frame with the old one in it all the same."""
        self.check(OLD, NEW, size=0.0)

    def test_a_hint_that_is_almost_old(self):
        """What the hint has in new directions may be as small as rounding beside what it has in old ones: the frame stays orthonormal."""
        frame, masks = augmented_frame(self.rng, OLD, NEW)
        old_masks = old_masks_of(masks)
        D, _, L, _ = frame_blocks(frame, old_masks)                                  # a tensor in the span of the old left and down vectors
        Z = np.einsum('xa,y->xy', chain(D[:2], L[:2]).reshape(SHAPE[0] * SHAPE[1], -1)[:, :1], D[2][0]).reshape((1,) + SHAPE + (1,))
        for noise in (0.0, 1e-16, 1e-13):
            noisy = Z + noise * self.rng.standard_normal(Z.shape)
            cores, _ = _align_step(frame.supercores, values_at(frame, masks, noisy), (None, None), SHAPE, old_masks.data, masks.data, masks.data)
            with self.subTest(noise=noise):
                for A in bases(frame_blocks(ut3.UT3FrameSupercores(*cores, SHAPE), masks)).values():
                    assert_close(A.T @ A, np.eye(A.shape[1]), scale=1.0)

    def test_a_piece_in_its_environment(self):
        """Cut the last mode off a chain. Its vectors stay, so to the modes before it is an environment that stands still, and the step on these is that of the whole chain.
        What the hint has beyond the vectors of the environment is given with the values."""
        old, new = ((2, 2, 6), (2, 2, 1), (1, 2, 2, 1), (1, 2, 2, 1)), ((3, 4, 6), (3, 4, 1), (1, 3, 4, 1), (1, 4, 2, 1))             # all of D[2], and no new R[2]
        frame, masks = augmented_frame(self.rng, old, new, split=(7, 4))
        old_masks = old_masks_of(masks, (7, 4))
        Z = dense_tangent_element(random_tangent(self.rng, frame, masks), masks, (), 'open', 'open')
        V, H = values_at(frame, masks, Z)
        whole, _ = _align_step(frame.supercores, (V, H), (None, None), SHAPE, old_masks.data, masks.data, masks.data)

        D, _, L, R = frame_blocks(frame, masks)
        h_L = np.einsum('xk,xe->ke', bases(frame_blocks(frame, masks))['L', 2], Z.reshape(SHAPE[0] * SHAPE[1], SHAPE[2]))                # h(L_k, e_o), o in the last mode
        b = np.einsum('kna,no->ko', R[2], D[2])
        beyond_b = np.zeros((frame.rL, SHAPE[2]))
        beyond_b[masks.frame_left_mask[2]] = h_L - (h_L @ b.T) @ b
        piece = lambda m: tuple(a[:2] if k < 2 else a[:3] for k, a in enumerate(m.data))
        cut, _ = _align_step(tuple(A[:2] for A in frame.supercores), (V[:2], H[:2]), (None, beyond_b), SHAPE[:2], piece(old_masks), piece(masks), piece(masks))

        for A, B in zip(cut[0], whole[0]):                                            # the down vectors of each mode
            assert_close(A.T @ A, B.T @ B, scale=1.0)
        chains = lambda cores: (lambda blocks: chain(blocks[0], blocks[2]))(frame_blocks(ut3.UT3FrameSupercores(*cores, SHAPE[:2]), ut3.UT3FrameMasks(*piece(masks))))
        X, Y = (chains(cores).reshape(SHAPE[0] * SHAPE[1], -1) for cores in (cut, tuple(A[:2] for A in whole)))                          # the left vectors at the cut
        assert_close(X @ X.T, Y @ Y.T, scale=1.0)

        without, _ = _align_step(tuple(A[:2] for A in frame.supercores), (V[:2], H[:2]), (None, None), SHAPE[:2], piece(old_masks), piece(masks), piece(masks))
        W = chains(without).reshape(SHAPE[0] * SHAPE[1], -1)
        self.assertGreater(np.linalg.norm(W @ W.T - Y @ Y.T), 1e-2)                   # it matters


class TestUfvCompactFrame(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1)

    def test_definition(self):
        """The same cores, at the widths asked for. The real slots of every edge come first, but those of the two boundary legs stay where they are."""
        legs = np.array([False, True, False, True, False, False]), np.array([True, False, True, False, False, False])
        for name, options, widths in [
                ('no stack',        dict(), (3, 4, 4, 5)),
                ('two stack axes',  dict(stack=(2, 3)), (3, 4, 4, 5)),
                ('one mode',        dict(shape=(4,)), (5, 2, 7, 5)),
                ('all narrower',    dict(nD=6, nU=5, rL=6, rR=6, stack=(2,)), (5, 4, 5, 5)),
                ('all wider',       dict(stack=(2,)), (6, 5, 8, 9)),
                ('the widths kept', dict(rL=6, stack=(2,)), (4, 3, 6, 6))]:
            with self.subTest(name):
                frame, masks = random_frame(self.rng, legs=(legs[0][:options.get('rL', 5)], legs[1]), **options)
                cores, new_masks = ufv_compact_frame(frame.supercores, frame.shape, masks.data, widths)
                after, new_masks = ut3.UT3FrameSupercores(*cores, frame.shape), ut3.UT3FrameMasks(*new_masks)
                self.assertEqual((after.nD, after.nU, after.rL, after.rR), widths)
                for k, (mask, new_mask) in enumerate(zip(masks.data, new_masks.data)):
                    for index in np.ndindex(*mask.shape[:-1]):
                        slots = np.flatnonzero(mask[index]).tolist()
                        leg = (k, index[0]) in ((2, 0), (3, frame.d))
                        self.assertEqual(np.flatnonzero(new_mask[index]).tolist(), slots if leg else list(range(len(slots))))
                for c in np.ndindex(*frame.stack_shape):
                    for store, new_store in zip(frame_blocks(frame, masks, c), frame_blocks(after, new_masks, c)):
                        for core, new_core in zip(store, new_store):
                            assert_close(new_core, core)

    def test_refuses_widths_that_do_not_hold_the_frame(self):
        """A width below the rank of an edge of its store, in one element of a stack; a leg with a real slot past the width, though its rank would fit."""
        ranks = [np.array(r)[:, None] + [[0, 1]] for r in ((2, 3, 2), (2, 1, 2), (1, 2, 3, 1), (1, 2, 2, 1))]                 # the largest: 4, 3, 4, 3
        masks = [random_masks(self.rng, len(r), (2,), 6, r) for r in ranks]
        masks[2][0], masks[3][-1] = np.arange(6) < 1, np.arange(6) < 1
        masks = ut3.UT3FrameMasks(*masks)
        frame, _ = random_frame(self.rng, masks=masks)
        ufv_compact_frame(frame.supercores, SHAPE, masks.data, (4, 3, 4, 3))
        for k, name in enumerate(('down', 'up', 'left', 'right')):
            widths = [4, 3, 4, 3]
            widths[k] -= 1
            with self.subTest(name), self.assertRaisesRegex(ValueError, name):
                ufv_compact_frame(frame.supercores, SHAPE, masks.data, tuple(widths))
        for name, k, end in [('left', 2, 0), ('right', 3, -1)]:
            wrong = [m.copy() for m in masks.data]
            wrong[k][end] = np.arange(6) == 5
            with self.subTest('the %s leg' % name), self.assertRaisesRegex(ValueError, name + ' boundary leg'):
                ufv_compact_frame(frame.supercores, SHAPE, wrong, (4, 3, 4, 3))


class TestAlignedAugmentedFrame(unittest.TestCase):
    """The iteration, through the function that prepares it and runs it."""

    # From the ranks of old to those of a T3 with n = (2, 3, 2), r = (1, 2, 2, 1). One more of each: n = (3, 4, 3), r = (1, 3, 3, 1).
    OLD, TARGET, ABOVE = OLD_TIED, NEW_ZERO, NEW_TIED
    WIDTHS = (7, 8, 9, 9)                                                             # room after the last old slot, wherever it is

    def setUp(self):
        self.rng = np.random.default_rng(2)

    def run_it(self, frame, masks, hint, ranks=TARGET, widths=WIDTHS, **options):
        """The result as objects, and the frames and masks that ``hint_values`` was given, one for each pass."""
        seen = []

        def recorded(cores, hint, shape, frame_masks):
            at, at_masks = ut3.UT3FrameSupercores(*(np.array(A) for A in cores), shape), ut3.UT3FrameMasks(*frame_masks)
            seen.append((at, at_masks))
            return values_at(at, at_masks, hint[None, ..., None]), (None, None)

        cores, new_masks, left, right, movements = ufv_aligned_augmented_frame(frame.supercores, frame.shape, masks.data, *ranks, *widths, hint, recorded, **options)
        return ut3.UT3FrameSupercores(*cores, frame.shape), ut3.UT3FrameMasks(*new_masks), movements, seen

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
        """Each pass is one step from the frame that ``hint_values`` got: at the oversampled ranks up to the cut, which aligns every edge, and then at the target. The others
        align D, L and U, R by turns. ``max_passes`` counts them all, and no pass moves less than ``tol = 0``."""
        hint = self.rng.standard_normal(SHAPE)
        for name, old, options, updates, above in [
                ('before and after the cut', self.OLD, dict(oversampled_passes=2, max_passes=6), [DOWN_LEFT, UP_RIGHT, STORES, DOWN_LEFT, UP_RIGHT, DOWN_LEFT], 3),
                ('the cut first',            self.OLD, dict(oversampled_passes=0, max_passes=3), [STORES, DOWN_LEFT, UP_RIGHT], 1),
                ('the cut last',             self.OLD, dict(oversampled_passes=3, max_passes=4), [DOWN_LEFT, UP_RIGHT, DOWN_LEFT, STORES], 4),
                ('no oversampling',          self.OLD, dict(oversampled_passes=1, max_passes=2, oversampling=0), [DOWN_LEFT, STORES], 0),
                ('from the zero tensor',     OLD_ZERO, dict(oversampled_passes=1, max_passes=4), [DOWN_LEFT, STORES, DOWN_LEFT, UP_RIGHT], 2)]:
            with self.subTest(name):
                frame, masks = old_frame(self.rng, old)
                after, new_masks, movements, seen = self.run_it(frame, masks, hint, tol=0.0, **{'oversampling': 1, **options})
                self.assertEqual((len(seen), np.shape(movements)), (len(updates), (len(updates),)))
                self.assert_passes(seen, after, new_masks, hint, old, movements, updates, above)

    def assert_passes(self, seen, after, new_masks, hint, old, movements, updates, above, sharing=None):
        frames = seen + [(after, new_masks)]
        for k, (at, m) in enumerate(seen):
            for mask, ranks in zip(m.data, self.ABOVE if k < above else self.TARGET):
                np.testing.assert_array_equal(mask.sum(axis=-1), ranks)
            Z = dense_tangent_element(projection(at, m, hint), m, (), 'open', 'open')
            assert_step(frame_blocks(at, m), frame_blocks(*frames[k + 1]), Z, old, movements[k], updates[k], sharing)

    def test_result(self):
        """An orthonormal frame of the ranks and widths asked for, with the old one in it."""
        hint = self.rng.standard_normal(SHAPE)
        for name, old, target in [('from the zero tensor', OLD_ZERO, self.TARGET), ('old ranks that are not minimal', OLD, NEW)]:
            with self.subTest(name):
                frame, masks = old_frame(self.rng, old)
                after, new_masks, _, _ = self.run_it(frame, masks, hint, ranks=target)
                self.assert_holds(after, new_masks, frame, masks, target)

    def test_stop(self):
        """Each stage ends after the first two passes in a row that both move less than ``tol``, and what was not needed is ``nan``."""
        frame, masks = old_frame(self.rng, self.OLD)
        _, _, movements, seen = self.run_it(frame, masks, self.rng.standard_normal(SHAPE), oversampling=1, oversampled_passes=60, tol=0.1, max_passes=200)
        passes = len(seen)
        self.assertTrue(np.all(np.isnan(movements[passes:])) and not np.any(np.isnan(movements[:passes])))
        cut = next(k for k in range(passes) if all(mask.sum() == np.sum(r) for mask, r in zip(seen[k + 1][1].data, self.TARGET)))         # the first at the target follows it
        for stage in (movements[:cut], movements[cut + 1:passes]):
            small = stage < 0.1
            self.assertGreater(len(stage), 2)
            np.testing.assert_array_equal(small[1:] & small[:-1], np.arange(len(stage) - 1) == len(stage) - 2)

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
        """Modes 0 and 2 share D, in the old frame and in the result. Each pass gives them one new D, from their two matrices side by side."""
        shape = (5, 6, 5)
        frame, masks = augmented_frame(self.rng, OLD_ZERO, self.OLD, shape=shape, sharing='aba')
        hint = self.rng.standard_normal(shape)
        after, new_masks, movements, seen = self.run_it(frame, masks, hint, widths=(10, 10, 11, 11), sharing='aba', oversampling=1, oversampled_passes=2, max_passes=4, tol=0.0)
        self.assert_passes(seen, after, new_masks, hint, self.OLD, movements, [DOWN_LEFT, UP_RIGHT, STORES, DOWN_LEFT], 3, 'aba')

    def test_no_passes(self):
        """``max_passes=0``: random new vectors, from ``seed``, and the hint is not looked at."""
        frame, masks = old_frame(self.rng, self.OLD)
        G = {}
        for seed in (1, 2):
            after, new_masks, movements, seen = self.run_it(frame, masks, None, max_passes=0, seed=seed)
            self.assertEqual((np.shape(movements), seen), ((0,), []))
            _, G[seed] = self.assert_holds(after, new_masks, frame, masks, self.TARGET)
        for key in cuts(np.zeros((1,) + SHAPE + (1,))):
            self.assertGreater(np.abs(G[1][key] @ G[1][key].T - G[2][key] @ G[2][key].T).max(), 1e-3)

    def test_nothing_to_complete(self):
        """The ranks of the old frame are asked for: that frame comes back, at the new widths, and no pass is made."""
        frame, masks = old_frame(self.rng, self.OLD)
        after, new_masks, movements, seen = self.run_it(frame, masks, None, ranks=self.OLD)
        self.assertEqual((np.shape(movements), seen), ((0,), []))
        self.assert_holds(after, new_masks, frame, masks, self.OLD)

    def test_a_stack_and_wide_legs(self):
        """Of an old frame of any cores, in an environment that varies: the messages carry it over, also where a leg has more vectors than can be orthonormal. Every old tangent is the
        same tensor at the new frame, whose spans hold those of the old one. Without a hint, and with one that is zero."""
        ranks = [np.array(r)[:, None] + [[0, 1]] for r in ((1, 2, 1), (1, 2, 1), (2, 2, 2, 3), (2, 2, 2, 1))]                                # rL[3] = 4 from 3 * 2 or less
        ranks[2][3] = [3, 5]
        masks = ut3.UT3FrameMasks(*(random_masks(self.rng, len(r), (2,), w, r) for r, w in zip(ranks, (4, 4, 6, 6))))
        frame, _ = random_frame(self.rng, SHAPE, masks=masks, junk=1.0)
        nothing = lambda cores, hint, shape, m: ((np.zeros(m[1].shape + cores[0].shape[-1:]), np.zeros(cores[2].shape[:-1] + cores[3].shape[-1:])), (None, None))
        target = (3, 4, 3), (3, 4, 3), (3, 4, 4, 6), (4, 4, 4, 2)
        for passes in (0, 2):
            with self.subTest(passes=passes):
                cores, new_masks, (X_L, X_R), (Y_L, Y_R), _ = ufv_aligned_augmented_frame(frame.supercores, SHAPE, masks.data, *target, 9, 9, 13, 13, None, nothing, max_passes=passes,
                                                                                           oversampled_passes=max(passes - 1, 0), oversampling=2)
                for c in range(2):
                    F, G = frame_blocks(frame, masks, (c,)), frame_blocks(ut3.UT3FrameSupercores(*cores, SHAPE), ut3.UT3FrameMasks(*new_masks), (c,))
                    at = lambda M, k, end, transpose: (lambda M: M[np.ix_(masks.data[k][end, c], new_masks[k][end, c])])(M[c].T if transpose else M[c])
                    for k, x, y in ((2, X_L, Y_L), (3, X_R, Y_R)):                    # the left chain and the right one, which the variation b' or a' closes
                        A, B = chain(F[0], F[k]), chain(G[0], G[k])
                        assert_close(np.einsum('ax,x...y,by->a...b', at(x, k, 0, False), B, at(y, k, -1, True)), A)

    def test_refusals(self):
        """Ranks, widths and numbers that do not fit, each in one respect, and values that are not of the frame's widths."""
        frame, masks = old_frame(self.rng, self.OLD)
        hint = self.rng.standard_normal(SHAPE)
        for name, options, error in [
                ('below the old ranks',         dict(ranks=((2, 1, 2),) + self.TARGET[1:]), 'down'),
                ('no room',                     dict(widths=(7, 2, 9, 9)), 'up'),
                ('no pass for the cut',         dict(max_passes=3, oversampled_passes=3), 'max_passes'),
                ('a negative oversampling',     dict(oversampling=-1), 'oversampling'),
                ('a negative number of passes', dict(oversampled_passes=-1), 'oversampled_passes')]:
            with self.subTest(name), self.assertRaisesRegex(ValueError, error):
                self.run_it(frame, masks, hint, **options)
        tied_frame, tied_masks = augmented_frame(self.rng, OLD_ZERO, self.OLD, sharing='aba')
        with self.subTest('modes of two sizes, shared'), self.assertRaisesRegex(ValueError, 'shar'):
            self.run_it(tied_frame, tied_masks, None, widths=(10, 10, 11, 11), max_passes=0, sharing='aba')
        cut_short = lambda cores, h, shape, m: (tuple(A[..., 1:] for A in values_at(ut3.UT3FrameSupercores(*cores, shape), ut3.UT3FrameMasks(*m), h[None, ..., None])), (None, None))
        with self.subTest('values cut short'), self.assertRaises(ValueError):
            ufv_aligned_augmented_frame(frame.supercores, SHAPE, masks.data, *self.TARGET, *self.WIDTHS, hint, cut_short)


class TestAlignFrame(unittest.TestCase):
    """What the masks of ``ufv_align_frame`` have to be to each other."""

    def test_refuses_masks_that_do_not_contain_each_other(self):
        frame, oversampled = augmented_frame(np.random.default_rng(0), OLD, NEW)
        old = old_masks_of(oversampled)
        target = fewer(old, oversampled, CUT)

        def but(masks, k, edge, source, real):
            """``masks`` with one slot changed to ``real``: the last that ``source`` has there."""
            out = [m.copy() for m in masks.data]
            out[k][edge, np.flatnonzero(source.data[k][edge])[-1]] = real
            return tuple(out)
        hint_values = lambda *_: self.fail('the masks are looked at first')
        for name, masks in [('the target lacks an old vector', (old.data, but(target, 0, 1, old, False), oversampled.data)),
                            ('a target that is not in the oversampled masks', (old.data, oversampled.data, target.data)),
                            ('more left vectors than fit', (old.data, fewer(old, oversampled, ((2, 4, 3), CUT[1], (1, 3, 5, 1), CUT[3])).data, oversampled.data))]:
            with self.subTest(name), self.assertRaises(ValueError):
                ufv_align_frame(frame.supercores, SHAPE, masks[0], masks[1], None, hint_values, masks[2])
        wider = [m.copy() for m in oversampled.data]
        wider[2][0, np.flatnonzero(~wider[2][0])[0]] = True
        with self.subTest('another leg'), self.assertRaisesRegex(ValueError, 'left'):
            ufv_align_frame(frame.supercores, SHAPE, old.data, target.data, None, hint_values, tuple(wider))


class TestUnderJit(unittest.TestCase):
    """``use_jit=True``: the whole iteration is one program."""

    def setUp(self):
        try:
            import jax
        except ImportError:
            self.skipTest('jax is not installed')
        self.jax = jax
        x64 = jax.config.jax_enable_x64
        jax.config.update('jax_enable_x64', True)
        self.addCleanup(jax.config.update, 'jax_enable_x64', x64)
        self.rng = np.random.default_rng(3)
        self.hint = self.rng.standard_normal((20, 3, 7)) * (np.arange(7) < np.array(SHAPE)[:, None]), 0.8 ** np.arange(20)

    @staticmethod
    def hint_values(cores, hint, shape, masks):
        """``h(x) = sum_s c[s] x(w[s, 0], w[s, 1], w[s, 2])``."""
        w, c = hint
        return utv_apply_transpose(cores, w.swapaxes(0, 1), c), (None, None)

    def run_it(self, old, target, **options):
        frame, masks = old_frame(self.rng, old, N=7)
        call = lambda **more: ufv_aligned_augmented_frame(frame.supercores, SHAPE, masks.data, *target, 7, 8, 9, 9, self.hint, self.hint_values, **{**options, **more})
        return call, call(use_jit=True)

    def test_the_numbers_of_numpy(self):
        """From an old point and from the zero tensor: the same passes, the same spans, and everything on jax."""
        for name, old in [('an old point', OLD_TIED), ('the zero tensor', OLD_ZERO)]:
            with self.subTest(name):
                call, (cores, masks, left, right, movements) = self.run_it(old, NEW_ZERO, oversampling=2, oversampled_passes=3, max_passes=6, tol=0.0)
                self.assertTrue(all(isinstance(A, self.jax.Array) for A in (*cores, *masks, *left, *right, movements)))
                expected, expected_masks, _, _, expected_movements = call()
                self.assertTrue(all(isinstance(A, np.ndarray) for A in (*expected, *expected_masks)))
                np.testing.assert_allclose(movements, expected_movements, atol=1e-8)
                F, G = (bases(frame_blocks(ut3.UT3FrameSupercores(*map(np.asarray, A), SHAPE), ut3.UT3FrameMasks(*map(np.asarray, m)))) for A, m in ((cores, masks), (expected, expected_masks)))
                for key in F:
                    assert_close(F[key] @ F[key].T, G[key] @ G[key].T, rtol=1e-8, scale=1.0)

    def test_one_program_for_all_ranks(self):
        """At the same widths, other ranks, other numbers and another ``tol`` compile nothing."""
        program = common.jitted(_align_loop, (4, 5, 6))
        if not hasattr(program, '_cache_size'):
            self.skipTest('this jax has no jit _cache_size()')
        counts = []
        for old, target, tol in [(OLD_TIED, NEW_ZERO, 0.05), (OLD_TIED, NEW_TIED, 0.05), (OLD_ZERO, NEW_ZERO, 0.5)]:
            before = program._cache_size()
            self.run_it(old, target, oversampling=3, tol=tol)
            counts.append(program._cache_size() - before)
        self.assertEqual(counts[1:], [0, 0])


if __name__ == '__main__':
    unittest.main()
