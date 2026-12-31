# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""The two stacks of what stands at a frame, and the nested tuples of their elements, on raw arrays.

A frame is four arrays ``(d,) + C + core``, its masks four arrays ``(edges,) + C + (width,)``, and coordinates at it a pair ``(V, H)`` of arrays
``(d,) + K + C + core``: ``C`` is a stack of frames, and ``K`` a stack of vectors at each. Element ``c`` of a stack is at place ``c`` of those axes, and at
``tree[c_1]...[c_k]`` of the nested tuple, where it is a tuple of arrays.

The functions of the supercores take no masks, and every slot keeps its place on its edge: a caller who knows the real slots finds them there again. So
the inputs here have masks, and arrays are compared at the real slots.
"""
import unittest

import numpy as np

import t3toolbox.uniform as ut3
from t3toolbox.backend.algebra.ufv_masking import ufv_stack_masks, ufv_unstack_masks
from t3toolbox.backend.algebra.ufv_operations import ufv_coordinates_sum_stack, ufv_stack, ufv_unstack
from t3toolbox.backend.algebra.utv_operations import (utv_stack_frame_stack, utv_stack_tangent_stack, utv_sum_tangent_stack, utv_unstack_frame_stack,
                                                      utv_unstack_tangent_stack)
from _uniform_reference import assert_close, coordinate_real_slots, frame_real_slots, random_frame, random_tangent

CASES = [  # mode sizes, K, C
    ((4, 5, 6), (), ()),
    ((4,), (4, 2), ()),
    ((4, 5, 6), (1,), (1,)),
    ((4, 5, 6), (), (3,)),
    ((4, 5, 6), (4, 2), (1, 2, 3)),
    ((4, 5), (2,), (2,)),
    ((4,), (4,), (3,)),
    ((1, 2, 6), (2,), (2, 3)),      # down ranks above the modes
]
CORES = ((4, 7), (5, 3, 6), (5, 4, 5), (6, 4, 6))       # of D, U, L, R as drawn here: nD = 4, nU = 3, rL = 5, rR = 6, N = 7
SLOTS = ((3, 7), (5, 4, 6))                             # of V, H
OTHER_FRAMES = {'modes': dict(shape=(4, 5, 6, 3)), 'N': dict(N=8), 'nD': dict(nD=5), 'nU': dict(nU=4), 'rL': dict(rL=6), 'rR': dict(rR=5)}


def at(tree, c):
    """``tree[c_1]...[c_k]``"""
    for k in c:
        tree = tree[k]
    return tree


def nested(elements, stack, c=()):
    """The nested tuple shaped like ``stack`` whose entry at place ``c`` is ``elements[c]``."""
    return elements[c] if len(c) == len(stack) else tuple(nested(elements, stack, c + (k,)) for k in range(stack[len(c)]))


def trees_of_two_by_three(a, b, c, d, e, f):
    return {'a list of tuples': [(a, b, c), (d, e, f)], 'a tuple of lists': ([a, b, c], [d, e, f]), 'a list of a list and a tuple': [[a, b, c], (d, e, f)]}


def uneven_trees(a):
    return {'a leaf beside a branch': (a, (a, a)), 'a branch beside a leaf': ((a, a), a), 'a short branch': ((a, a), (a,)), 'a long branch': ((a,), (a, a))}


def assert_nested_like(tree, stack, leaf):
    """At each level, a tuple with as many entries as the axis of the stack is long, and tuples of ``leaf`` things below."""
    for level, size in enumerate(stack + (leaf,)):
        for c in np.ndindex(*stack[:level]):
            assert isinstance(at(tree, c), tuple) and len(at(tree, c)) == size, 'the tree is not nested like a stack %s' % (stack,)


def draw(rng, **options):
    """The arrays of a frame, its masks and its mode sizes. ``N = 7``, and the left leg has rank 0 in some stack elements."""
    frame, masks = random_frame(rng, **{'N': 7, 'legs': (rng.integers(0, 3, options.get('stack', ())), None), **options})
    return frame.supercores, masks.data, frame.shape


def draw_pair(rng, frame, masks, shape, K=()):
    """Coordinates at that frame, ``(V, H)``."""
    return random_tangent(rng, ut3.UT3FrameSupercores(*frame, shape), ut3.UT3FrameMasks(*masks), K).coordinates


def element(arrays, c, before=0):
    """Element ``c`` of a stack that stands after the mode axis and ``before`` more axes, of each array."""
    return tuple(A[(slice(None),) * (1 + before) + c] for A in arrays)


def shapes(arrays):
    return [A.shape for A in arrays]


def assert_same(arrays, expected, real):
    assert shapes(arrays) == shapes(expected), 'the shapes are %s, expected %s' % (shapes(arrays), shapes(expected))
    for A, B, where in zip(arrays, expected, real):
        assert_close(A[where], B[where])


def assert_same_frame(frame, expected, masks, shape):
    """The same numbers at the real slots of a frame."""
    assert_same(frame, expected, frame_real_slots(shape, expected[0].shape[-1], ut3.UT3FrameMasks(*masks)))


def assert_same_pair(pair, expected, masks, shape):
    """The same numbers at the real slots of coordinates at a frame with those masks."""
    K = expected[0].shape[1:-masks[0].ndim]
    assert_same(pair, expected, coordinate_real_slots(shape, expected[0].shape[-1], ut3.UT3FrameMasks(*masks), K))


def assert_same_masks(actual, expected):
    for a, b in zip(actual, expected):
        assert a.dtype == bool, 'a mask is boolean'
        np.testing.assert_array_equal(a, b)


def refuses_coordinates_of_another_frame(test, function):
    """``function(frame, pair)`` refuses a pair at a frame of another stack, number of modes or width."""
    frame, _, _ = draw(test.rng, stack=(2,))
    for name, options in {**OTHER_FRAMES, 'stack': dict(stack=(3,))}.items():
        pair = draw_pair(test.rng, *draw(test.rng, **{'stack': (2,), **options}))
        with test.subTest(name), test.assertRaises(ValueError):
            function(frame, pair)


# --------------------------------------------------------------------------------------------------
# A stack C of frames, and of their masks
# --------------------------------------------------------------------------------------------------
class TestUfvUnstack(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def test_definition(self):
        """Entry c of the nested tuple is the four supercores of frame c."""
        for shape, _, C in CASES:
            frame, masks, _ = draw(self.rng, shape=shape, stack=C)
            tree = ufv_unstack(frame)
            assert_nested_like(tree, C, 4)
            for c in np.ndindex(*C):
                with self.subTest(shape=shape, C=C, element=c):
                    assert_same_frame(at(tree, c), element(frame, c), element(masks, c), shape)

    def test_refuses_arrays_that_do_not_fit(self):
        """One of the four arrays has another stack, number of modes or width than the others."""
        frame, _, _ = draw(self.rng, stack=(2, 3))
        for name, k, options in [('the stack of D', 0, dict(stack=(3, 2))), ('the stack of R', 3, dict(stack=(3, 2))), ('the modes of U', 1, dict(shape=(4, 5))),
                                 ('nD of D', 0, dict(nD=5)), ('rL of U', 1, dict(rL=6)), ('rL of L', 2, dict(rL=6)), ('rR of R', 3, dict(rR=5))]:
            other, _, _ = draw(self.rng, **{'stack': (2, 3), **options})
            with self.subTest(name), self.assertRaises(ValueError):
                ufv_unstack(frame[:k] + (other[k],) + frame[k + 1:])


class TestUfvStack(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1)

    def test_definition(self):
        """Frame c of the stack is entry c of the nested tuple."""
        for shape, _, C in CASES:
            drawn = {c: draw(self.rng, shape=shape) for c in np.ndindex(*C)}
            y = ufv_stack(nested({c: frame for c, (frame, _, _) in drawn.items()}, C))
            self.assertEqual(shapes(y), [(len(shape),) + C + core for core in CORES])
            for c, (frame, masks, _) in drawn.items():
                with self.subTest(shape=shape, C=C, element=c):
                    assert_same_frame(element(y, c), frame, masks, shape)

    def test_lists_and_tuples(self):
        """The tree is nested sequences, lists or tuples or both: element (j, k) of the stack is entry [j][k]."""
        drawn = [draw(self.rng) for _ in range(6)]
        for name, tree in trees_of_two_by_three(*[frame for frame, _, _ in drawn]).items():
            y = ufv_stack(tree)
            for j, k in np.ndindex(2, 3):
                with self.subTest(name, element=(j, k)):
                    assert_same_frame(element(y, (j, k)), *drawn[3 * j + k])

    def test_elements_with_a_stack(self):
        """Frames that have a stack are stacked further: the axes of the tree come before theirs."""
        drawn = [draw(self.rng, stack=(2,)) for _ in range(3)]
        y = ufv_stack([frame for frame, _, _ in drawn])
        self.assertEqual(shapes(y), [(3, 3, 2) + core for core in CORES])
        for k in range(3):
            with self.subTest(entry=k):
                assert_same_frame(element(y, (k,)), *drawn[k])

    def test_refuses_elements_that_do_not_fit(self):
        """Another number of modes or width in the last element of the last branch alone."""
        frame, _, _ = draw(self.rng)
        for name, options in OTHER_FRAMES.items():
            other, _, _ = draw(self.rng, **options)
            with self.subTest(name), self.assertRaises(ValueError):
                ufv_stack(((frame, frame), (frame, other)))

    def test_refuses_uneven_nesting(self):
        for name, tree in uneven_trees(draw(self.rng)[0]).items():
            with self.subTest(name), self.assertRaisesRegex(ValueError, 'stack'):
                ufv_stack(tree)

    def test_refuses_a_stack_of_no_element(self):
        for name, tree in [('no element', ()), ('two empty branches', ((), ()))]:
            with self.subTest(name), self.assertRaisesRegex(ValueError, 'ufv_stack: '):
                ufv_stack(tree)

    def test_refuses_an_element_whose_arrays_do_not_fit_each_other(self):
        """Every element alike, so that they fit one another: one of its arrays without its first mode. Without a stack too."""
        arrays, _, _ = draw(self.rng)
        for k in range(len(arrays)):
            bad = arrays[:k] + (arrays[k][1:],) + arrays[k + 1:]
            for name, tree in [('no stack', bad), ('a stack', (bad, bad))]:
                with self.subTest(name, array=k), self.assertRaisesRegex(ValueError, 'ufv_stack'):
                    ufv_stack(tree)


class TestUfvUnstackMasks(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(2)

    def test_definition(self):
        """Entry c of the nested tuple is the four masks of frame c, slot by slot."""
        for shape, _, C in CASES:
            _, masks, _ = draw(self.rng, shape=shape, stack=C)
            tree = ufv_unstack_masks(masks)
            assert_nested_like(tree, C, 4)
            for c in np.ndindex(*C):
                with self.subTest(shape=shape, C=C, element=c):
                    assert_same_masks(at(tree, c), element(masks, c))

    def test_refuses_arrays_that_do_not_fit(self):
        """One of the four masks has another stack, or is for another number of modes."""
        _, masks, _ = draw(self.rng, stack=(2, 3))
        for name, options in [('stack', dict(stack=(3, 2))), ('modes', dict(shape=(4, 5)))]:
            _, other, _ = draw(self.rng, **{'stack': (2, 3), **options})
            for k in range(4):
                with self.subTest(name, mask=k), self.assertRaises(ValueError):
                    ufv_unstack_masks(masks[:k] + (other[k],) + masks[k + 1:])


class TestUfvStackMasks(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(3)

    def test_definition(self):
        """The masks of frame c of the stack are entry c of the nested tuple, slot by slot."""
        for shape, _, C in CASES:
            masks = {c: draw(self.rng, shape=shape)[1] for c in np.ndindex(*C)}
            y = ufv_stack_masks(nested(masks, C))
            d = len(shape)
            self.assertEqual(shapes(y), [(d,) + C + (4,), (d,) + C + (3,), (d + 1,) + C + (5,), (d + 1,) + C + (6,)])
            for c in np.ndindex(*C):
                with self.subTest(shape=shape, C=C, element=c):
                    assert_same_masks(element(y, c), masks[c])

    def test_lists_and_tuples(self):
        """The tree is nested sequences, lists or tuples or both: element (j, k) of the stack is entry [j][k]."""
        masks = [draw(self.rng)[1] for _ in range(6)]
        for name, tree in trees_of_two_by_three(*masks).items():
            y = ufv_stack_masks(tree)
            for j, k in np.ndindex(2, 3):
                with self.subTest(name, element=(j, k)):
                    assert_same_masks(element(y, (j, k)), masks[3 * j + k])

    def test_elements_with_a_stack(self):
        """Masks that have a stack are stacked further: the axes of the tree come before theirs."""
        masks = [draw(self.rng, stack=(2,))[1] for _ in range(3)]
        y = ufv_stack_masks(masks)
        self.assertEqual(shapes(y), [(3, 3, 2, 4), (3, 3, 2, 3), (4, 3, 2, 5), (4, 3, 2, 6)])
        for k in range(3):
            with self.subTest(entry=k):
                assert_same_masks(element(y, (k,)), masks[k])

    def test_refuses_elements_that_do_not_fit(self):
        """Another number of modes or width in the last element of the last branch alone."""
        _, masks, _ = draw(self.rng)
        for name in ('modes', 'nD', 'nU', 'rL', 'rR'):
            _, other, _ = draw(self.rng, **OTHER_FRAMES[name])
            with self.subTest(name), self.assertRaises(ValueError):
                ufv_stack_masks(((masks, masks), (masks, other)))

    def test_refuses_uneven_nesting(self):
        for name, tree in uneven_trees(draw(self.rng)[1]).items():
            with self.subTest(name), self.assertRaisesRegex(ValueError, 'stack'):
                ufv_stack_masks(tree)

    def test_refuses_a_stack_of_no_element(self):
        for name, tree in [('no element', ()), ('two empty branches', ((), ()))]:
            with self.subTest(name), self.assertRaisesRegex(ValueError, 'ufv_stack_masks: '):
                ufv_stack_masks(tree)

    def test_refuses_an_element_whose_arrays_do_not_fit_each_other(self):
        """Every element alike, so that they fit one another: one of its arrays without its first mode. Without a stack too."""
        _, arrays, _ = draw(self.rng)
        for k in range(len(arrays)):
            bad = arrays[:k] + (arrays[k][1:],) + arrays[k + 1:]
            for name, tree in [('no stack', bad), ('a stack', (bad, bad))]:
                with self.subTest(name, array=k), self.assertRaisesRegex(ValueError, 'ufv_stack_masks'):
                    ufv_stack_masks(tree)

    def test_refuses_masks_of_integers(self):
        _, arrays, _ = draw(self.rng)
        for k in range(len(arrays)):
            bad = arrays[:k] + (arrays[k].astype(int),) + arrays[k + 1:]
            for name, tree in [('no stack', bad), ('a stack', (bad, bad))]:
                with self.subTest(name, mask=k), self.assertRaisesRegex(ValueError, 'ufv_stack_masks'):
                    ufv_stack_masks(tree)


# --------------------------------------------------------------------------------------------------
# The stack C of frames, with coordinates at them
# --------------------------------------------------------------------------------------------------
class TestUtvUnstackFrameStack(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(4)

    def test_definition(self):
        """Entry c of the nested tuple is a pair: frame c, and the coordinates there with their stack K."""
        for shape, K, C in CASES:
            frame, masks, _ = draw(self.rng, shape=shape, stack=C)
            pair = draw_pair(self.rng, frame, masks, shape, K)
            tree = utv_unstack_frame_stack(frame, pair)
            assert_nested_like(tree, C, 2)
            for c in np.ndindex(*C):
                with self.subTest(shape=shape, K=K, C=C, element=c):
                    frame_c, pair_c = at(tree, c)
                    assert_same_frame(frame_c, element(frame, c), element(masks, c), shape)
                    assert_same_pair(pair_c, element(pair, c, before=len(K)), element(masks, c), shape)

    def test_refuses_coordinates_of_another_frame(self):
        """V and H of a frame of another stack, number of modes or width."""
        refuses_coordinates_of_another_frame(self, utv_unstack_frame_stack)


class TestUtvStackFrameStack(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(5)

    def draw_leaf(self, K=(), **options):
        """A frame and coordinates at it, ``(frame, (V, H))``, and what says which slots are real: the masks and the mode sizes."""
        frame, masks, shape = draw(self.rng, **options)
        return (frame, draw_pair(self.rng, frame, masks, shape, K)), (masks, shape)

    def test_definition(self):
        """Frame c of the stack and its coordinates are entry c of the nested tuple. The stack K stays before C."""
        for shape, K, C in CASES:
            drawn = {c: self.draw_leaf(K, shape=shape) for c in np.ndindex(*C)}
            frames, pairs = utv_stack_frame_stack(nested({c: leaf for c, (leaf, _) in drawn.items()}, C))
            self.assertEqual(shapes(frames), [(len(shape),) + C + core for core in CORES])
            self.assertEqual(shapes(pairs), [(len(shape),) + K + C + slot for slot in SLOTS])
            for c, ((frame, pair), real) in drawn.items():
                with self.subTest(shape=shape, K=K, C=C, element=c):
                    assert_same_frame(element(frames, c), frame, *real)
                    assert_same_pair(element(pairs, c, before=len(K)), pair, *real)

    def test_lists_and_tuples(self):
        """The tree is nested sequences, lists or tuples or both: element (j, k) of the stack is entry [j][k]."""
        drawn = [self.draw_leaf((4,)) for _ in range(6)]
        for name, tree in trees_of_two_by_three(*[leaf for leaf, _ in drawn]).items():
            frames, pairs = utv_stack_frame_stack(tree)
            for j, k in np.ndindex(2, 3):
                with self.subTest(name, element=(j, k)):
                    (frame, pair), real = drawn[3 * j + k]
                    assert_same_frame(element(frames, (j, k)), frame, *real)
                    assert_same_pair(element(pairs, (j, k), before=1), pair, *real)

    def test_elements_with_a_stack_of_frames(self):
        """Elements at a stack of frames are stacked further: the axes of the tree come before C, in the frames and in the coordinates, and after K."""
        for how_many in (2, 3):
            drawn = [self.draw_leaf((4,), stack=(2,)) for _ in range(how_many)]
            frames, pairs = utv_stack_frame_stack([leaf for leaf, _ in drawn])
            for k, ((frame, pair), real) in enumerate(drawn):
                assert_same_frame(element(frames, (k,)), frame, *real)
                assert_same_pair(element(pairs, (k,), before=1), pair, *real)

    def test_refuses_elements_that_do_not_fit(self):
        """Another number of modes, width or stack K in the last element of the last branch alone."""
        leaf, _ = self.draw_leaf()
        for name, options in {**OTHER_FRAMES, 'K': dict(K=(2,))}.items():
            other, _ = self.draw_leaf(**options)
            with self.subTest(name), self.assertRaises(ValueError):
                utv_stack_frame_stack(((leaf, leaf), (leaf, other)))

    def test_refuses_coordinates_of_another_frame(self):
        """The pair of every element is at a frame of another number of modes or another width."""
        (frame, _), _ = self.draw_leaf()
        for name, options in OTHER_FRAMES.items():
            (_, pair), _ = self.draw_leaf(**options)
            with self.subTest(name), self.assertRaises(ValueError):
                utv_stack_frame_stack(((frame, pair), (frame, pair)))

    def test_refuses_uneven_nesting(self):
        for name, tree in uneven_trees(self.draw_leaf()[0]).items():
            with self.subTest(name), self.assertRaisesRegex(ValueError, 'stack'):
                utv_stack_frame_stack(tree)

    def test_refuses_a_stack_of_no_element(self):
        for name, tree in [('no element', ()), ('two empty branches', ((), ()))]:
            with self.subTest(name), self.assertRaisesRegex(ValueError, 'utv_stack_frame_stack: '):
                utv_stack_frame_stack(tree)


# --------------------------------------------------------------------------------------------------
# The stack K of coordinates at one frame
# --------------------------------------------------------------------------------------------------
class TestUtvUnstackTangentStack(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(6)

    def test_definition(self):
        """Entry k of the nested tuple is the pair (V, H) of vector k, with the stack C."""
        for shape, K, C in CASES:
            frame, masks, _ = draw(self.rng, shape=shape, stack=C)
            pair = draw_pair(self.rng, frame, masks, shape, K)
            tree = utv_unstack_tangent_stack(frame, pair)
            assert_nested_like(tree, K, 2)
            for k in np.ndindex(*K):
                with self.subTest(shape=shape, K=K, C=C, element=k):
                    assert_same_pair(at(tree, k), element(pair, k), masks, shape)

    def test_refuses_coordinates_of_another_frame(self):
        """V and H of a frame of another stack, number of modes or width."""
        refuses_coordinates_of_another_frame(self, utv_unstack_tangent_stack)


class TestUtvStackTangentStack(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(7)

    def test_definition(self):
        """Vector k of the stack is entry k of the nested tuple. The stack C of the pairs stays after K."""
        for shape, K, C in CASES:
            frame, masks, _ = draw(self.rng, shape=shape, stack=C)
            pairs = {k: draw_pair(self.rng, frame, masks, shape) for k in np.ndindex(*K)}
            y = utv_stack_tangent_stack(nested(pairs, K))
            self.assertEqual(shapes(y), [(len(shape),) + K + C + slot for slot in SLOTS])
            for k in np.ndindex(*K):
                with self.subTest(shape=shape, K=K, C=C, element=k):
                    assert_same_pair(element(y, k), pairs[k], masks, shape)

    def test_lists_and_tuples(self):
        """The tree is nested sequences, lists or tuples or both: element (j, k) of the stack is entry [j][k]."""
        frame, masks, shape = draw(self.rng)
        pairs = [draw_pair(self.rng, frame, masks, shape) for _ in range(6)]
        for name, tree in trees_of_two_by_three(*pairs).items():
            y = utv_stack_tangent_stack(tree)
            for j, k in np.ndindex(2, 3):
                with self.subTest(name, element=(j, k)):
                    assert_same_pair(element(y, (j, k)), pairs[3 * j + k], masks, shape)

    def test_elements_with_a_stack(self):
        """Pairs that have a stack K are stacked further: the axes of the tree come before theirs."""
        frame, masks, shape = draw(self.rng, stack=(2,))
        pairs = [draw_pair(self.rng, frame, masks, shape, (4,)) for _ in range(3)]
        y = utv_stack_tangent_stack(pairs)
        self.assertEqual(shapes(y), [(3, 3, 4, 2) + slot for slot in SLOTS])
        for k in range(3):
            with self.subTest(entry=k):
                assert_same_pair(element(y, (k,)), pairs[k], masks, shape)

    def test_refuses_elements_that_do_not_fit(self):
        """Another number of modes, width or stack in the last element of the last branch alone."""
        pair = draw_pair(self.rng, *draw(self.rng))
        for name, options in {**OTHER_FRAMES, 'stack': dict(stack=(2,))}.items():
            other = draw_pair(self.rng, *draw(self.rng, **options))
            with self.subTest(name), self.assertRaises(ValueError):
                utv_stack_tangent_stack(((pair, pair), (pair, other)))

    def test_refuses_uneven_nesting(self):
        for name, tree in uneven_trees(draw_pair(self.rng, *draw(self.rng))).items():
            with self.subTest(name), self.assertRaisesRegex(ValueError, 'stack'):
                utv_stack_tangent_stack(tree)

    def test_refuses_a_stack_of_no_element(self):
        for name, tree in [('no element', ()), ('two empty branches', ((), ()))]:
            with self.subTest(name), self.assertRaisesRegex(ValueError, 'utv_stack_tangent_stack: '):
                utv_stack_tangent_stack(tree)

    def test_refuses_an_element_whose_arrays_do_not_fit_each_other(self):
        """Every element alike, so that they fit one another: one of its arrays without its first mode. Without a stack too."""
        arrays = draw_pair(self.rng, *draw(self.rng))
        for k in range(len(arrays)):
            bad = arrays[:k] + (arrays[k][1:],) + arrays[k + 1:]
            for name, tree in [('no stack', bad), ('a stack', (bad, bad))]:
                with self.subTest(name, array=k), self.assertRaisesRegex(ValueError, 'utv_stack_tangent_stack'):
                    utv_stack_tangent_stack(tree)


# --------------------------------------------------------------------------------------------------
# Sums of coordinates
# --------------------------------------------------------------------------------------------------
class TestUtvSumTangentStack(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(8)

    def test_definition(self):
        """The sums of the coordinates over axes of K, the first ``n_tangent`` of the stack. The stack C stays."""
        for sizes, K, C, axes in [
                ((4, 5, 6), (4, 2), (3,), [(None, (0, 1)), (0, (0,)), (1, (1,)), (-1, (1,)), (-2, (0,)), ((0, 1), (0, 1)), ([1], (1,)),
                                           (range(2), (0, 1)), ((-1, 0), (0, 1)), ((), ())]),
                ((4, 5, 6), (4,), (2, 3), [(None, (0,)), (0, (0,)), (-1, (0,))]),
                ((4, 5, 6), (4, 2), (), [(None, (0, 1)), (-1, (1,))]),
                ((4, 5, 6), (), (2, 3), [(None, ())]),
                ((4, 5, 6), (), (), [(None, ()), ((), ())]),
                ((1, 2, 6), (4,), (2, 3), [(None, (0,))])]:                             # down ranks above the modes
            frame, masks, shape = draw(self.rng, shape=sizes, stack=C)
            pair = draw_pair(self.rng, frame, masks, shape, K)
            for axis, summed in axes:
                with self.subTest(shape=shape, K=K, C=C, axis=str(axis)):
                    expected = tuple(A.sum(axis=tuple(1 + k for k in summed)) for A in pair)
                    assert_same_pair(utv_sum_tangent_stack(pair, len(K), axis), expected, masks, shape)

    def test_refuses_what_is_not_an_axis_of_K(self):
        """An axis of the frames, the axis of the modes, and an axis given twice."""
        pair = draw_pair(self.rng, *draw(self.rng, stack=(3,)), (4, 2))
        for axis in (2, -3, (0, 2), (0, 0), (0, -2)):
            with self.subTest(axis=str(axis)), self.assertRaises(ValueError):
                utv_sum_tangent_stack(pair, 2, axis)

    def test_a_refusal_names_the_function(self):
        with self.assertRaisesRegex(ValueError, 'utv_sum_tangent_stack'):
            utv_sum_tangent_stack(draw_pair(self.rng, *draw(self.rng), (4, 2)), 2, 2)

    def test_refuses_what_is_not_a_number_of_axes(self):
        """More axes in K than the stack has, and fewer than none."""
        pair = draw_pair(self.rng, *draw(self.rng, stack=(3,)), (4, 2))
        for n_tangent in (4, -1):
            with self.subTest(n_tangent=n_tangent), self.assertRaises(ValueError):
                utv_sum_tangent_stack(pair, n_tangent)

    def test_refuses_arrays_that_do_not_fit(self):
        """V and H of two stacks, or of two numbers of modes."""
        V, _ = draw_pair(self.rng, *draw(self.rng), (4, 2))
        for name, K, options in [('stack', (4, 3), {}), ('modes', (4, 2), dict(shape=(4, 5)))]:
            _, H = draw_pair(self.rng, *draw(self.rng, **options), K)
            with self.subTest(name), self.assertRaises(ValueError):
                utv_sum_tangent_stack((V, H), 2)


class TestUfvCoordinatesSumStack(unittest.TestCase):
    """Here each element of the stack has masks of its own: of the four legs of its coordinates, one of each for each mode."""

    def setUp(self):
        self.rng = np.random.default_rng(9)

    def draw_summands(self, stack, **options):
        """Coordinates with one stack, the masks of their legs, the mode sizes, and which entries are real."""
        frame, masks, shape = draw(self.rng, stack=stack, **options)
        real = coordinate_real_slots(shape, 7, ut3.UT3FrameMasks(*masks))
        return draw_pair(self.rng, frame, masks, shape), (masks[0], masks[1], masks[2][:-1], masks[3][1:]), shape, real

    def test_definition(self):
        """The sum of the elements, each zero where it is not real; a slot of a leg is real where it is in one of them."""
        for sizes, stack, axes in [((4, 5, 6), (4, 2), [(None, (1, 2)), (0, (1,)), (1, (2,)), (-1, (2,)), (-2, (1,))]),
                                   ((4,), (3,), [(None, (1,)), (0, (1,))]),
                                   ((4, 5), (), [(None, ())]),
                                   ((1, 2, 6), (3, 2), [(None, (1, 2))])]:                              # down ranks above the modes
            pair, masks, shape, real = self.draw_summands(stack, shape=sizes)
            for axis, summed in axes:
                with self.subTest(shape=shape, stack=stack, axis=str(axis)):
                    (V, H), (down, up, left, right) = ufv_coordinates_sum_stack(pair, shape, masks, axis=axis)
                    assert_same_masks((down, up, left, right), [m.any(axis=summed) for m in masks])
                    expected = [np.where(where, A, 0.0).sum(axis=summed) for A, where in zip(pair, real)]
                    in_mode = np.arange(7) < np.reshape(shape, (-1,) + (1,) * up.ndim)
                    real_V = up[..., :, None] & in_mode
                    real_H = left[..., :, None, None] & down[..., None, :, None] & right[..., None, None, :]
                    assert_same((V, H), expected, (real_V, real_H))

    def test_refuses_what_is_not_an_axis_of_the_stack(self):
        """The axis of a core, and the axis of the modes."""
        pair, masks, shape, _ = self.draw_summands((4, 2))
        for axis in (2, -3):
            with self.subTest(axis=axis), self.assertRaisesRegex(ValueError, 'axis'):
                ufv_coordinates_sum_stack(pair, shape, masks, axis=axis)

    def test_refuses_arrays_that_do_not_fit(self):
        """One of the four masks has another stack, or is for another number of modes; and mode sizes for another number of modes."""
        pair, masks, shape, _ = self.draw_summands((4, 2))
        for name, stack, options in [('stack', (4, 3), {}), ('modes', (4, 2), dict(shape=(4, 5)))]:
            _, other, _, _ = self.draw_summands(stack, **options)
            for k in range(4):
                with self.subTest(name, mask=k), self.assertRaises(ValueError):
                    ufv_coordinates_sum_stack(pair, shape, masks[:k] + (other[k],) + masks[k + 1:])
        with self.subTest('mode sizes'), self.assertRaises(ValueError):
            ufv_coordinates_sum_stack(pair, (4, 5), masks)


if __name__ == '__main__':
    unittest.main()
