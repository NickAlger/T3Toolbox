# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""A point at larger ranks: the same tensor, with more directions in its frame.

A frame is ``(D, U, L, R)`` and the centers of the point are ``(Vc, Hc)``. Each of the ``2d`` centers, alone in its slot, gives the tensor of the point::

    L[0] ... L[j-1]  Hc[j]  R[j+1] ... R[d-1]   over the D's
    L[0] ... L[j-1]  U[j]   R[j+1] ... R[d-1]   over the D's, with Vc[j] in place of D[j]

The new directions are free, so ``augmented_base_point`` is tested by this, by the ranks, and by the frame being orthonormal. The centers at a given frame are
unique: the old ones, padded with zeros.
"""
import unittest
import warnings

import numpy as np

import t3toolbox.safety as safety
import t3toolbox.uniform as ut3
from _uniform_reference import (assert_close, chain, coordinate_blocks, dense_element, frame_blocks, random_frame, random_masks, random_t3, random_tangent,
                                tied)

SHAPE = (4, 5, 6)


def padded(A, shape):
    """``A`` in the leading corner of an array of zeros."""
    out = np.zeros(shape)
    out[tuple(slice(n) for n in A.shape)] = A
    return out


def assert_point(p, masks, c, T):
    """In stack element ``c`` the frame is orthonormal, and each of the ``2d`` centers gives the tensor ``T``, whose legs are open."""
    D, U, L, R = frame_blocks(p.frame, masks, c)
    V, H = coordinate_blocks(p, masks, c)
    size = np.abs(T).max(initial=0.0) or 1.0                                    # its own size, unless it is zero
    for j in range(p.d):
        for core, axis in ((D[j], 0), (U[j], 1), (L[j], 2), (R[j], 0)):
            others = [a for a in range(core.ndim) if a != axis]
            assert_close(np.tensordot(core, core, (others, others)), np.eye(core.shape[axis]), scale=1.0)
        assert_close(chain(D, L[:j] + [H[j]] + R[j + 1:]), T, scale=size)
        assert_close(chain(D[:j] + [V[j]] + D[j + 1:], L[:j] + [U[j]] + R[j + 1:]), T, scale=size)


def assert_ranks(masks, tucker_ranks, tt_ranks):
    """The ranks of a frame at minimal ranks ``(n, r)``: ``n`` down and up, ``r`` left and right. One for all elements, or one for each."""
    for mask, ranks in zip(masks.data, (tucker_ranks, tucker_ranks, tt_ranks, tt_ranks)):
        counts, ranks = mask.sum(axis=-1), np.asarray(ranks)
        np.testing.assert_array_equal(counts, np.broadcast_to(ranks.reshape(ranks.shape + (1,) * (counts.ndim - ranks.ndim)), counts.shape))


# Two elements of different ranks, one in each column, and larger ranks for each
STACKED = dict(stack=(2,), tucker_ranks=np.array([[2, 1], [3, 2], [2, 2]]), tt_ranks=np.array([[1, 1], [2, 1], [2, 2], [1, 1]]))
LARGER = np.array([[3, 2], [4, 3], [3, 3]]), np.array([[1, 1], [3, 2], [3, 3], [1, 1]])


def augmentations(rng):
    """``(name, x, masks, tucker_ranks, tt_ranks)``: T3s whose legs have rank one, and larger ranks for them."""
    yield ('ranks for each element', *random_t3(rng, SHAPE, **STACKED), *LARGER)
    yield ('two stack axes, one set of ranks', *random_t3(rng, SHAPE, (2, 3), tucker_ranks=2, tt_ranks=np.array([1, 2, 2, 1])), (3, 2, 3), (1, 3, 3, 1))
    yield ('TT ranks for each element, Tucker ranks for all', *random_t3(rng, (4, 5, 6, 4), (2,), tucker_ranks=2, tt_ranks=np.array([1, 2, 2, 2, 1])),
           (3, 3, 3, 3), np.array([[1, 1], [3, 3], [3, 4], [3, 3], [1, 1]]))
    yield ('the same Tucker rank at every mode', *random_t3(rng, SHAPE, (2,), tucker_ranks=2, tt_ranks=np.array([1, 2, 2, 1])), (3, 3, 3), (1, 3, 3, 1))
    yield ('one mode, with a stack', *random_t3(rng, (5,), (2,), tucker_ranks=1, legs=(1, 1)), (1,), (1, 1))
    yield ('ranks of x not minimal', *random_t3(rng, SHAPE, n=6, tucker_ranks=np.array([5, 3, 3]), tt_ranks=np.array([1, 4, 3, 1])), (4, 4, 4), (1, 4, 4, 1))
    x, masks = random_t3(rng, SHAPE, **STACKED, junk=0.0)
    yield ('cores of zeros', ut3.UT3Supercores(*(0.0 * A for A in x.supercores), SHAPE), masks, *LARGER)
    yield ('rank zero', *random_t3(rng, SHAPE, (2,), tucker_ranks=0, tt_ranks=np.array([1, 0, 0, 1])), *LARGER)
    yield ('rank zero at one bond', *random_t3(rng, SHAPE, tucker_ranks=2, tt_ranks=np.array([1, 2, 0, 1])), (3, 4, 3), (1, 3, 3, 1))
    yield ('one mode', *random_t3(rng, (5,), tucker_ranks=1, legs=(1, 1)), (1,), (1, 1))
    yield ('one mode, rank zero', *random_t3(rng, (5,), tucker_ranks=0, legs=(1, 1)), (1,), (1, 1))
    yield 'every slot real', random_t3(rng, (5, 5, 5), n=1, r=1, N=5, legs=(1, 1), tucker_ranks=1, tt_ranks=1)[0], None, (2, 2, 2), (1, 2, 2, 1)


class TestAugmentedBasePoint(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def test_definition(self):
        """An orthonormal frame of the ranks asked for, with the legs of ``x``, and ``2d`` centers that each give its tensor."""
        for name, x, masks, tucker_ranks, tt_ranks in augmentations(self.rng):
            with self.subTest(name):
                p, frame_masks, _ = ut3.augmented_base_point(x, masks, tucker_ranks, tt_ranks)
                assert_ranks(frame_masks, tucker_ranks, tt_ranks)
                legs = np.ones((2,) + x.stack_shape + (x.r,), dtype=bool) if masks is None else masks.tt_edge_mask[[0, -1]]
                for leg, of_x in ((frame_masks.frame_left_mask[0], legs[0]), (frame_masks.frame_right_mask[-1], legs[1])):
                    np.testing.assert_array_equal(leg, padded(of_x, leg.shape).astype(bool))
                for c in np.ndindex(*x.stack_shape):
                    assert_point(p, frame_masks, c, dense_element(x, masks, c, 'open', 'open'))

    def test_split(self):
        """The slots before ``split`` hold a point of ``x`` by themselves, of the ranks of ``x``. The centers are zero at the others."""
        x, masks = random_t3(self.rng, SHAPE, **STACKED)
        p, frame_masks, (Na, Rb) = ut3.augmented_base_point(x, masks, *LARGER)
        old_masks = ut3.UT3FrameMasks(*(m & (np.arange(m.shape[-1]) < w) for m, w in zip(frame_masks.data, (Na, Na, Rb, Rb))))
        assert_ranks(old_masks, STACKED['tucker_ranks'], STACKED['tt_ranks'])
        for c in np.ndindex(2):
            assert_point(p, old_masks, c, dense_element(x, masks, c, 'open', 'open'))
            for old, new in zip(coordinate_blocks(p, old_masks, c), coordinate_blocks(p, frame_masks, c)):
                for A, B in zip(old, new):
                    assert_close(B, padded(A, B.shape))

    def test_widths(self):
        """The old blocks are ``n`` and ``r`` wide, the widths of the point, also where a mode is narrower than ``n``; the new ones as wide or as given,
        whatever the ranks; and the mode axis keeps its width. The zero tensor has no old Tucker block."""
        for n, N, old in [(4, 7, 4), (8, 6, 8)]:
            x, masks = random_t3(self.rng, SHAPE, n=n, N=N, r=5, tucker_ranks=2, tt_ranks=np.array([1, 2, 2, 1]))
            zero, zero_masks = random_t3(self.rng, SHAPE, n=n, N=N, r=5, tucker_ranks=0, tt_ranks=np.array([1, 0, 0, 1]))
            for y, y_masks, Na in ((x, masks, old), (zero, zero_masks, 0)):
                for options, tucker, tt in [({}, old, 5), (dict(tucker_block=3), 3, 5), (dict(tt_block=7), old, 7)]:
                    for ranks in [((2, 3, 2), (1, 2, 2, 1)), ((3, 3, 3), (1, 3, 3, 1))]:
                        with self.subTest(n=n, zero=Na == 0, ranks=ranks, **options):
                            p, _, split = ut3.augmented_base_point(y, y_masks, *ranks, **options)
                            self.assertEqual(split, (Na, 5))
                            self.assertEqual((p.frame.N, p.frame.nD, p.frame.nU, p.frame.rL, p.frame.rR), (N, Na + tucker, Na + tucker, 5 + tt, 5 + tt))

    def test_refuses_one_rank_for_all(self):
        """Ranks are a sequence: one integer in its place is a ``TypeError`` that names the argument."""
        x, masks = random_t3(self.rng, SHAPE, **STACKED)
        for name, ranks in [('tucker_ranks', (3, (1, 3, 3, 1))), ('tt_ranks', ((3, 3, 3), 3))]:
            with self.subTest(name), self.assertRaisesRegex(TypeError, name):
                ut3.augmented_base_point(x, masks, *ranks)

    def test_refuses_a_block_too_small(self):
        """Mode 1 gains two Tucker slots, and bond 1 two TT slots: a block of two is enough, and one of one is not."""
        x, masks = random_t3(self.rng, SHAPE, tucker_ranks=np.array([2, 2, 2]), tt_ranks=np.array([1, 1, 2, 1]))
        ranks = (3, 4, 3), (1, 3, 3, 1)
        ut3.augmented_base_point(x, masks, *ranks, tucker_block=2, tt_block=2)
        for option in ('tucker_block', 'tt_block'):
            with self.subTest(option), self.assertRaisesRegex(ValueError, 'augmented_base_point: .*' + option):
                ut3.augmented_base_point(x, masks, *ranks, **{option: 1})

    def test_seed(self):
        """One seed gives one frame. Another gives other new directions, at the same point."""
        x, masks = random_t3(self.rng, SHAPE, tucker_ranks=2, tt_ranks=np.array([1, 2, 2, 1]))
        first, again, other = (ut3.augmented_base_point(x, masks, (3, 3, 3), (1, 3, 3, 1), **options) for options in ({}, {}, dict(seed=5)))
        assert_point(*other[:2], (), dense_element(x, masks, (), 'open', 'open'))
        for i in range(3):
            P, Q, S = (D[i].T @ D[i] for D in (frame_blocks(p.frame, m)[0] for p, m, _ in (first, again, other)))
            assert_close(Q, P)
            self.assertGreater(np.linalg.norm(S - P), 1e-3)

    def test_ranks_of_no_manifold_are_lowered(self):
        """With a warning: ``n_0`` to the mode size 3, and then ``r_1`` to ``1 * 3``."""
        x, masks = random_t3(self.rng, (3, 6, 7), n=5, tucker_ranks=1, tt_ranks=1)
        with self.assertWarnsRegex(RuntimeWarning, 'augmented_base_point'):
            p, frame_masks, _ = ut3.augmented_base_point(x, masks, (5, 5, 5), (1, 5, 5, 1))
        assert_ranks(frame_masks, (3, 5, 5), (1, 3, 5, 1))
        assert_point(p, frame_masks, (), dense_element(x, masks, (), 'open', 'open'))

    def test_sharing(self):
        """Modes of one label keep one down core. Such a core may have more rows than the bonds beside one of its modes allow: here 4, with 1 * 2 at mode 0."""
        for name, tucker_ranks, tt_ranks in [('ranks for each element', np.array([[2, 1], [2, 3], [2, 1]]), (1, 2, 2, 1)), ('rank zero', 0, (1, 0, 0, 1))]:
            x, masks = random_t3(self.rng, (4, 5, 4), (2,), tucker_ranks=tucker_ranks, tt_ranks=np.array(tt_ranks), junk=1.0)
            x, masks = tied(x, masks, 'aba')
            p, frame_masks, _ = ut3.augmented_base_point(x, masks, (4, 4, 4), (1, 2, 2, 1), sharing='aba')
            with self.subTest(name):
                for mask, ranks in zip(frame_masks.data, [(4, 4, 4), (2, 4, 2), (1, 2, 2, 1), (1, 2, 2, 1)]):
                    np.testing.assert_array_equal(mask.sum(axis=-1), np.stack([ranks, ranks], axis=1))
                for c in np.ndindex(2):
                    assert_point(p, frame_masks, c, dense_element(x, masks, c, 'open', 'open'))
                    D = frame_blocks(p.frame, frame_masks, c)[0]
                    assert_close(D[2], D[0])

    def test_sharing_is_checked(self):
        """In safe mode, factors that are not tied are refused, in each element of the stack."""
        x, masks = random_t3(self.rng, (4, 5, 4), (2,), tucker_ranks=2, tt_ranks=np.array([1, 2, 2, 1]), junk=1.0)
        x, masks = tied(x, masks, 'aba')
        for c in range(2):
            B = x.tucker_supercore.copy()
            B[2, c] *= 1.1
            y = ut3.UT3Supercores(B, x.tt_supercore, x.shape)
            with self.subTest(element=c):
                with self.assertRaisesRegex(ValueError, 'augmented_base_point'):
                    ut3.augmented_base_point(y, masks, (3, 3, 3), (1, 3, 3, 1), sharing='aba')
                with safety.unsafe():
                    ut3.augmented_base_point(y, masks, (3, 3, 3), (1, 3, 3, 1), sharing='aba')

    def test_ranks_of_x_not_minimal_from_the_right(self):
        """Bond 2 of ``x`` has rank 5 beside a mode of rank 3. Every rank asked for is at least that of ``x``."""
        x, masks = random_t3(self.rng, SHAPE, r=6, tucker_ranks=3, tt_ranks=np.array([1, 3, 5, 1]))
        with self.assertWarns(RuntimeWarning):
            p, frame_masks, _ = ut3.augmented_base_point(x, masks, (4, 4, 4), (1, 4, 6, 1))
        assert_point(p, frame_masks, (), dense_element(x, masks, (), 'open', 'open'))

    def test_refuses_ranks_below_those_of_x(self):
        """At one Tucker edge or one bond, in one element of the stack."""
        x, masks = random_t3(self.rng, SHAPE, **STACKED)
        for k, i, c, rank in [(0, 1, 0, 2), (0, 2, 1, 1), (1, 2, 0, 1), (1, 2, 1, 1)]:
            ranks = [STACKED['tucker_ranks'].copy(), STACKED['tt_ranks'].copy()]
            ranks[k][i, c] = rank
            with self.subTest(kind=('Tucker', 'TT')[k], edge=i, element=c), self.assertRaisesRegex(ValueError, 'target'), warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)                 # a lower rank may lower its neighbors
                ut3.augmented_base_point(x, masks, *ranks)

    def test_limitations(self):
        """Boundary legs have rank one, those of ``x`` and those asked for, and a stack does not mix rank zero with others."""
        ranks = (3, 3, 3), (1, 3, 3, 1)
        for name, tt_ranks in [('left leg', (2, 2, 2, 1)), ('right leg', (1, 2, 2, 2))]:
            x, masks = random_t3(self.rng, SHAPE, tucker_ranks=2, tt_ranks=np.array(tt_ranks))
            with self.subTest(name), self.assertRaisesRegex(ValueError, 'augmented_base_point'):
                ut3.augmented_base_point(x, masks, *ranks)
        for name, tt_ranks in [('left leg of rank 0', (0, 2, 2, 1)), ('right leg of rank 0', (1, 2, 2, 0))]:
            x, masks = random_t3(self.rng, SHAPE, tucker_ranks=2, tt_ranks=np.array(tt_ranks))
            with self.subTest(name), self.assertRaisesRegex(ValueError, 'augmented_base_point: a boundary leg'):
                ut3.augmented_base_point(x, masks, *ranks)
        x, masks = random_t3(self.rng, SHAPE, tucker_ranks=2, tt_ranks=np.array([1, 2, 2, 1]))
        for tt_ranks in [(2, 3, 3, 1), (1, 3, 3, 2)]:
            with self.subTest(asked_for=tt_ranks), self.assertRaisesRegex(ValueError, 'augmented_base_point: .*boundary'):
                ut3.augmented_base_point(x, masks, (3, 3, 3), tt_ranks)
        for name, tucker_ranks, tt_ranks in [('Tucker rank zero', [[2, 2], [2, 0], [2, 2]], [[1, 1], [2, 2], [2, 2], [1, 1]]),
                                             ('TT rank zero', [[2, 2], [2, 2], [2, 2]], [[1, 1], [2, 0], [2, 2], [1, 1]])]:
            x, masks = random_t3(self.rng, SHAPE, (2,), tucker_ranks=np.array(tucker_ranks), tt_ranks=np.array(tt_ranks))
            with self.subTest(name), self.assertRaisesRegex(ValueError, 'augmented_base_point'):
                ut3.augmented_base_point(x, masks, *ranks)

    def test_refuses_masks_that_do_not_fit(self):
        """Masks of another width, stack or number of modes: also in unsafe mode."""
        x, _ = random_t3(self.rng, SHAPE, (2,), legs=(1, 1))
        for name, options in [('n', dict(n=5)), ('r', dict(r=6)), ('stack', dict(stack=(3,))), ('d', dict(shape=(4, 5)))]:
            _, masks = random_t3(self.rng, **{'stack': (2,), 'legs': (1, 1), **options})
            with self.subTest(name), safety.unsafe(), self.assertRaisesRegex(ValueError, 'augmented_base_point'):
                ut3.augmented_base_point(x, masks, (4, 5, 6), (1, 4, 6, 1))


def larger_frame(rng, p, masks, widths, N=None):
    """A frame with the boundary legs of ``p`` whose every other edge has the rank of ``p``'s there or one more, at the padded ``widths`` ``(nD, nU, rL, rR)``."""
    new = [random_masks(rng, len(m), p.frame.stack_shape, w, m.sum(axis=-1) + rng.integers(0, 2, m.shape[:-1])) for m, w in zip(masks.data, widths)]
    for k, end in ((2, 0), (3, -1)):
        leg = masks.data[k][end][..., :widths[k]]
        new[k][end] = padded(leg, new[k][end].shape)
    return random_frame(rng, p.shape, N=N, masks=ut3.UT3FrameMasks(*new))


def any_point(rng, **options):
    """A point with any frame and any centers, and its masks."""
    frame, masks = random_frame(rng, **options)
    return random_tangent(rng, frame, masks, cls=ut3.UT3BasePointSupercores), masks


class TestBasePointAtAugmentedFrame(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1)

    def assert_padded(self, p, p_masks, frame, masks, passed=None):
        """The result is ``frame``, with the centers of ``p`` in the first real slots of every edge and zeros in the others. ``passed``: the two masks as the
        function is given them, where ``None`` stands for masks that are all real."""
        q = ut3.base_point_at_augmented_frame(p, frame, *(passed or (p_masks, masks)))
        for c in np.ndindex(*frame.stack_shape):
            for cores, expected in zip(frame_blocks(q.frame, masks, c), frame_blocks(frame, masks, c)):
                for A, B in zip(cores, expected):
                    assert_close(A, B, scale=1.0)
            for new, old in zip(coordinate_blocks(q, masks, c), coordinate_blocks(p, p_masks, c)):
                for A, B in zip(new, old):
                    assert_close(A, padded(B, A.shape), scale=1.0)

    def test_definition(self):
        """The old centers, padded with zeros on every rank axis. The arrays may be wider or narrower than before."""
        for name, options, padding, widths, N in [('wider', dict(stack=(2, 3), nD=3, nU=4, rL=4, rR=3, legs=(2, 3), N=6), 0, (5, 6, 7, 5), 8),
                                                  ('narrower', dict(stack=(2,), nD=4, nU=5, rL=5, rR=6, legs=(2, 3), N=8), 3, (4, 5, 5, 6), 6),
                                                  ('no stack', dict(legs=(1, 2)), 0, (5, 5, 6, 7), None),
                                                  ('one mode', dict(shape=(4,), stack=(2,), legs=(2, 3)), 0, (5, 4, 6, 7), None)]:
            with self.subTest(name):
                drawn = random_frame(self.rng, **options)[1]                    # the masks of p, but for slots of padding at the end of every edge
                p_masks = ut3.UT3FrameMasks(*(padded(m, m.shape[:-1] + (m.shape[-1] + padding,)).astype(bool) for m in drawn.data))
                p, _ = any_point(self.rng, **options, masks=p_masks)
                self.assert_padded(p, p_masks, *larger_frame(self.rng, p, p_masks, widths, N))

    def test_without_masks(self):
        """``None``: every slot is real, of the old frame, of the new one, or of both."""
        shape = (5, 5, 5)
        full = lambda *widths: ut3.UT3FrameMasks(*(np.ones((n, w), dtype=bool) for n, w in zip((3, 3, 4, 4), widths)))
        frame, p_masks = random_frame(self.rng, shape, N=5, masks=full(2, 2, 3, 3))
        p = random_tangent(self.rng, frame, p_masks, cls=ut3.UT3BasePointSupercores)
        larger, masks = random_frame(self.rng, shape, N=5, masks=full(4, 3, 3, 3))
        with self.subTest('both'):
            self.assert_padded(p, p_masks, larger, masks, passed=(None, None))
        with self.subTest('p'):
            frame, frame_masks = larger_frame(self.rng, p, p_masks, (4, 4, 5, 5))
            self.assert_padded(p, p_masks, frame, frame_masks, passed=(None, frame_masks))
        with self.subTest('frame'):
            p, p_masks = any_point(self.rng, shape=shape, nD=4, nU=3, rL=4, rR=4, legs=(np.ones(3, dtype=bool), np.ones(3, dtype=bool)))
            self.assert_padded(p, p_masks, larger, masks, passed=(p_masks, None))

    def test_refuses_smaller_ranks(self):
        """One edge of the frame with fewer real slots than that of ``p``, in one element of the stack: each of the four kinds."""
        p, p_masks = any_point(self.rng, stack=(2,), legs=(2, 3))
        frame, masks = larger_frame(self.rng, p, p_masks, (5, 5, 6, 7))
        for k, name in enumerate(('down', 'up', 'left', 'right')):
            for c in range(2):
                new = [m.copy() for m in masks.data]
                new[k][1, c] = False
                with self.subTest(name, element=c), safety.unsafe(), self.assertRaisesRegex(ValueError, name):
                    ut3.base_point_at_augmented_frame(p, frame, p_masks, ut3.UT3FrameMasks(*new))

    def test_refuses_other_legs(self):
        """As many real slots at a boundary leg, and not the same ones, in one element of the stack."""
        p, p_masks = any_point(self.rng, stack=(2,), legs=(2, 3))
        frame, masks = larger_frame(self.rng, p, p_masks, (5, 5, 6, 7))
        for k, end, name in ((2, 0, 'left'), (3, -1, 'right')):
            for c in range(2):
                new = [m.copy() for m in masks.data]
                new[k][end, c] = np.roll(new[k][end, c], 1)
                with self.subTest(name, element=c), safety.unsafe(), self.assertRaisesRegex(ValueError, name):
                    ut3.base_point_at_augmented_frame(p, frame, p_masks, ut3.UT3FrameMasks(*new))

    def test_refuses_what_does_not_fit(self):
        """A frame of another shape or stack, and masks of another width, of ``p`` and of the frame: also in unsafe mode."""
        p, p_masks = any_point(self.rng, stack=(2,), legs=(2, 3))
        frame, masks = larger_frame(self.rng, p, p_masks, (5, 5, 6, 7))
        other, other_masks = random_frame(self.rng, stack=(3,))
        cases = [('mode sizes', (random_frame(self.rng, (4, 5, 3), masks=masks)[0], p_masks, masks)), ('stack', (other, p_masks, other_masks))]
        for k, name in enumerate(('down', 'up', 'left', 'right')):
            narrower = lambda m: ut3.UT3FrameMasks(*(a[..., :-1] if j == k else a for j, a in enumerate(m.data)))
            cases += [('the %s masks of p' % name, (frame, narrower(p_masks), masks)), ('the %s masks of the frame' % name, (frame, p_masks, narrower(masks)))]
        for name, args in cases:
            with self.subTest(name), safety.unsafe(), self.assertRaisesRegex(ValueError, 'base_point_at_augmented_frame'):
                ut3.base_point_at_augmented_frame(p, *args)


if __name__ == '__main__':
    unittest.main()
