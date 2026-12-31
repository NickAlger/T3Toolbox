# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""The two stacks of what stands at a frame, and the nested tuples of their elements.

``C`` is a stack of frames, and it is in every array. ``K`` is a stack of vectors, or of covectors, at one frame, and it is in the coordinates only, before
``C``: a coordinate array is ``(d,) + K + C + core``.

- ``unstack`` and ``stack`` are about ``C``. Entry ``c`` of the nested tuple is the frame ``c`` and all that stands there, its stack ``K`` included.
- ``unstack_tangents`` and ``stack_tangents`` are about ``K``. Entry ``k`` is the vector ``k``, at the one frame, whose stack ``C`` it keeps.
- ``sum_tangents`` adds up vectors, over axes of ``K``.

An element keeps its cores, and every slot its place on its edge: so arrays are compared at the real slots, and the elements are taken out in numpy.
"""
import unittest

import numpy as np

import t3toolbox.safety as safety
import t3toolbox.uniform as ut3
from _uniform_reference import assert_close, coordinate_real_slots, dense_tangent, frame_real_slots, random_frame, random_tangent

FRAME, MASKS = ut3.UT3FrameSupercores, ut3.UT3FrameMasks
POINT, VECTOR, COVECTOR = AT_A_FRAME = (ut3.UT3BasePointSupercores, ut3.UT3TangentSupercores, ut3.UT3CotangentSupercores)

CASES = [  # mode sizes, K (a point has none), C
    ((4, 5, 6), (), ()),
    ((4,), (4, 2), ()),
    ((4, 5, 6), (1,), (1,)),
    ((4, 5, 6), (), (3,)),
    ((4, 5, 6), (4, 2), (1, 2, 3)),
    ((4, 5), (2,), (2,)),
    ((4,), (4,), (3,)),
    ((1, 2, 6), (2,), (2, 3)),      # down ranks above the modes
]
OTHER_FRAMES = {  # a frame that does not fit beside one of the mode sizes (4, 5, 6), N = 7, nD = 4, nU = 3, rL = 5, rR = 6, and no stack
    'mode sizes': dict(shape=(5, 4, 6)), 'modes': dict(shape=(4, 5, 6, 3)), 'N': dict(N=8), 'nD': dict(nD=5), 'nU': dict(nU=4), 'rL': dict(rL=6),
    'rR': dict(rR=5), 'stack': dict(stack=(2,)),
}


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


def not_a_stack(a):
    return {'a leaf beside a branch': (a, (a, a)), 'a branch beside a leaf': ((a, a), a), 'a short branch': ((a, a), (a,)), 'a long branch': ((a,), (a, a)),
            'no element': (), 'branches without an element': ((), ())}


def assert_nested_like(tree, stack):
    """At each level, a tuple with as many entries as the axis of the stack is long."""
    for level, size in enumerate(stack):
        for c in np.ndindex(*stack[:level]):
            assert isinstance(at(tree, c), tuple) and len(at(tree, c)) == size, 'the tree is not nested like a stack %s' % (stack,)


def draw_frame(rng, **options):
    """A frame and its masks. ``N = 7``, and the left leg has rank 0 in some stack elements."""
    return random_frame(rng, **{'N': 7, 'legs': (rng.integers(0, 3, options.get('stack', ())), None), **options})


def draw_at(rng, cls, frame, masks, K=()):
    """A point, or a stack ``K`` of vectors or covectors, at that frame. A point has no ``K``, and none is given to it."""
    return random_tangent(rng, frame, masks, () if cls is POINT else K, cls=cls)


def draw(rng, cls, K=(), **options):
    """The same at a frame of its own, and the masks."""
    frame, masks = draw_frame(rng, **options)
    return draw_at(rng, cls, frame, masks, K), masks


def pair_of(p):
    """The two arrays that stand at the frame of ``p``."""
    return p.centers if isinstance(p, POINT) else p.coordinates


def frame_element(frame, c):
    """Frame ``c`` of the stack ``C``."""
    return FRAME(*(S[(slice(None),) + c] for S in frame.supercores), frame.shape)


def masks_element(masks, c):
    return MASKS(*(m[(slice(None),) + c] for m in masks.data))


def element(p, c):
    """Frame ``c`` and what stands there: the centers, or all of the stack ``K``."""
    K = p.stack_shape[:len(p.stack_shape) - len(p.frame.stack_shape)]
    return type(p)(frame_element(p.frame, c), tuple(A[(slice(None),) * (1 + len(K)) + c] for A in pair_of(p)))


def vector_element(v, k):
    """The vector ``k`` of the stack ``K``, at the same frame."""
    return type(v)(v.frame, tuple(A[(slice(None),) + k] for A in v.coordinates))


def assert_same_arrays(arrays, expected, real):
    for A, B, where in zip(arrays, expected, real):
        assert A.shape == B.shape, 'shapes differ: %s, expected %s' % (A.shape, B.shape)
        assert_close(A[where], B[where])


def assert_same_frame(frame, expected, masks):
    """Two frames have the same mode sizes, widths and stack, and the same numbers at the real slots."""
    assert type(frame) is FRAME and frame.shape == expected.shape
    assert_same_arrays(frame.supercores, expected.supercores, frame_real_slots(expected.shape, expected.N, masks))


def assert_same(p, expected, masks):
    """Two points, vectors or covectors are of one class and at the same frame, and have the same stacks and the same numbers at the real slots."""
    assert type(p) is type(expected), 'a %s, not a %s' % (type(p).__name__, type(expected).__name__)
    assert_same_frame(p.frame, expected.frame, masks)
    K = expected.stack_shape[:len(expected.stack_shape) - len(expected.frame.stack_shape)]
    assert_same_arrays(pair_of(p), pair_of(expected), coordinate_real_slots(expected.shape, expected.frame.N, masks, K))


def assert_same_masks(actual, expected):
    for a, b in zip(actual.data, expected.data):
        np.testing.assert_array_equal(a, b)


# --------------------------------------------------------------------------------------------------
# The stack C of frames
# --------------------------------------------------------------------------------------------------
class TestFrameSupercoresUnstack(unittest.TestCase):
    def test_definition(self):
        """Entry c of the nested tuple is frame c."""
        rng = np.random.default_rng(0)
        for shape, _, C in CASES:
            frame, masks = draw_frame(rng, shape=shape, stack=C)
            tree = frame.unstack()
            assert_nested_like(tree, C)
            for c in np.ndindex(*C):
                with self.subTest(shape=shape, C=C, element=c):
                    assert_same_frame(at(tree, c), frame_element(frame, c), masks_element(masks, c))


class TestFrameSupercoresStack(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1)

    def test_definition(self):
        """Frame c of the stack is entry c of the nested tuple."""
        for shape, _, C in CASES:
            drawn = {c: draw_frame(self.rng, shape=shape) for c in np.ndindex(*C)}
            y = FRAME.stack(nested({c: frame for c, (frame, _) in drawn.items()}, C))
            self.assertEqual(y.stack_shape, C)
            for c, (frame, masks) in drawn.items():
                with self.subTest(shape=shape, C=C, element=c):
                    assert_same_frame(frame_element(y, c), frame, masks)

    def test_lists_and_tuples(self):
        """The tree is nested sequences, lists or tuples or both: element (j, k) of the stack is entry [j][k]."""
        drawn = [draw_frame(self.rng) for _ in range(6)]
        for name, tree in trees_of_two_by_three(*[frame for frame, _ in drawn]).items():
            y = FRAME.stack(tree)
            self.assertEqual(y.stack_shape, (2, 3))
            for j, k in np.ndindex(2, 3):
                with self.subTest(name, element=(j, k)):
                    assert_same_frame(frame_element(y, (j, k)), *drawn[3 * j + k])

    def test_elements_with_a_stack(self):
        """Frames that have a stack are stacked further: the axes of the tree come before theirs."""
        drawn = [draw_frame(self.rng, stack=(2,)) for _ in range(3)]
        y = FRAME.stack([frame for frame, _ in drawn])
        self.assertEqual(y.stack_shape, (3, 2))
        for k, (frame, masks) in enumerate(drawn):
            with self.subTest(entry=k):
                assert_same_frame(frame_element(y, (k,)), frame, masks)

    def test_refuses_elements_of_different_layouts(self):
        """One size or the stack is another, in the last element of the last branch alone. The mode sizes are the same ones in another order."""
        x, _ = draw_frame(self.rng)
        for name, options in OTHER_FRAMES.items():
            y, _ = draw_frame(self.rng, **options)
            with self.subTest(name), self.assertRaisesRegex(ValueError, 'stack'):
                FRAME.stack(((x, x), (x, y)))

    def test_refuses_what_is_not_a_stack(self):
        """Uneven nesting, and no element."""
        for name, tree in not_a_stack(draw_frame(self.rng)[0]).items():
            with self.subTest(name), self.assertRaisesRegex(ValueError, 'stack'):
                FRAME.stack(tree)

    def test_refuses_another_class(self):
        """Masks, or a vector, among the frames."""
        v, masks = draw(self.rng, VECTOR)
        for other in (masks, v):
            with self.subTest(type(other).__name__), self.assertRaisesRegex(TypeError, 'stack'):
                FRAME.stack((v.frame, other))


class TestFrameMasksUnstack(unittest.TestCase):
    def test_definition(self):
        """Entry c of the nested tuple is the masks of frame c, slot by slot."""
        rng = np.random.default_rng(2)
        for shape, _, C in CASES:
            _, masks = draw_frame(rng, shape=shape, stack=C)
            tree = masks.unstack()
            assert_nested_like(tree, C)
            for c in np.ndindex(*C):
                with self.subTest(shape=shape, C=C, element=c):
                    assert_same_masks(at(tree, c), masks_element(masks, c))


class TestFrameMasksStack(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(3)

    def test_definition(self):
        """The masks of frame c of the stack are entry c of the nested tuple, slot by slot."""
        for shape, _, C in CASES:
            masks = {c: draw_frame(self.rng, shape=shape)[1] for c in np.ndindex(*C)}
            y = MASKS.stack(nested(masks, C))
            self.assertEqual(y.stack_shape, C)
            for c in np.ndindex(*C):
                with self.subTest(shape=shape, C=C, element=c):
                    assert_same_masks(masks_element(y, c), masks[c])

    def test_lists_and_tuples(self):
        """The tree is nested sequences, lists or tuples or both: element (j, k) of the stack is entry [j][k]."""
        masks = [draw_frame(self.rng)[1] for _ in range(6)]
        for name, tree in trees_of_two_by_three(*masks).items():
            y = MASKS.stack(tree)
            self.assertEqual(y.stack_shape, (2, 3))
            for j, k in np.ndindex(2, 3):
                with self.subTest(name, element=(j, k)):
                    assert_same_masks(masks_element(y, (j, k)), masks[3 * j + k])

    def test_elements_with_a_stack(self):
        """Masks that have a stack are stacked further: the axes of the tree come before theirs."""
        masks = [draw_frame(self.rng, stack=(2,))[1] for _ in range(3)]
        y = MASKS.stack(masks)
        self.assertEqual(y.stack_shape, (3, 2))
        for k in range(3):
            with self.subTest(entry=k):
                assert_same_masks(masks_element(y, (k,)), masks[k])

    def test_refuses_elements_of_different_layouts(self):
        """One width, the number of modes or the stack is another, in the last element of the last branch alone."""
        _, masks = draw_frame(self.rng)
        for name in ('modes', 'nD', 'nU', 'rL', 'rR', 'stack'):
            _, other = draw_frame(self.rng, **OTHER_FRAMES[name])
            with self.subTest(name), self.assertRaisesRegex(ValueError, 'stack'):
                MASKS.stack(((masks, masks), (masks, other)))

    def test_refuses_what_is_not_a_stack(self):
        """Uneven nesting, and no element."""
        for name, tree in not_a_stack(draw_frame(self.rng)[1]).items():
            with self.subTest(name), self.assertRaisesRegex(ValueError, 'stack'):
                MASKS.stack(tree)

    def test_refuses_another_class(self):
        """A frame among the masks."""
        frame, masks = draw_frame(self.rng)
        with self.assertRaisesRegex(TypeError, 'stack'):
            MASKS.stack((masks, frame))


class TestAtAFrameUnstack(unittest.TestCase):
    """The method of points, vectors and covectors."""

    def test_definition(self):
        """Entry c of the nested tuple is frame c, with what stands there: the centers, or the whole stack K."""
        rng = np.random.default_rng(4)
        for cls in AT_A_FRAME:
            for shape, K, C in CASES:
                x, masks = draw(rng, cls, K, shape=shape, stack=C)
                tree = x.unstack()
                assert_nested_like(tree, C)
                for c in np.ndindex(*C):
                    with self.subTest(cls.__name__, shape=shape, K=K, C=C, element=c):
                        assert_same(at(tree, c), element(x, c), masks_element(masks, c))


class TestAtAFrameStack(unittest.TestCase):
    """The method of points, vectors and covectors."""

    def setUp(self):
        self.rng = np.random.default_rng(5)

    def test_definition(self):
        """Element c of the stack is entry c of the nested tuple, frame and all. The stack K stays before C."""
        for cls in AT_A_FRAME:
            for shape, K, C in CASES:
                drawn = {c: draw(self.rng, cls, K, shape=shape) for c in np.ndindex(*C)}
                y = cls.stack(nested({c: x for c, (x, _) in drawn.items()}, C))
                self.assertEqual((y.frame.stack_shape, y.stack_shape), (C, C if cls is POINT else K + C))
                for c, (x, masks) in drawn.items():
                    with self.subTest(cls.__name__, shape=shape, K=K, C=C, element=c):
                        assert_same(element(y, c), x, masks)

    def test_lists_and_tuples(self):
        """The tree is nested sequences, lists or tuples or both: element (j, k) of the stack is entry [j][k]."""
        for cls in AT_A_FRAME:
            drawn = [draw(self.rng, cls, (4,)) for _ in range(6)]
            for name, tree in trees_of_two_by_three(*[x for x, _ in drawn]).items():
                y = cls.stack(tree)
                self.assertEqual(y.frame.stack_shape, (2, 3))
                for j, k in np.ndindex(2, 3):
                    with self.subTest(cls.__name__, tree=name, element=(j, k)):
                        assert_same(element(y, (j, k)), *drawn[3 * j + k])

    def test_elements_with_a_stack_of_frames(self):
        """Elements at a stack of frames are stacked further: the axes of the tree come before C, in the frames and in the coordinates, and after K."""
        for cls in AT_A_FRAME:
            for how_many in (2, 3):
                drawn = [draw(self.rng, cls, (4,), stack=(2,)) for _ in range(how_many)]
                y = cls.stack([x for x, _ in drawn])
                self.assertEqual(y.frame.stack_shape, (how_many, 2))
                for k, (x, masks) in enumerate(drawn):
                    for c in range(2):
                        assert_same(element(y, (k, c)), element(x, (c,)), masks_element(masks, (c,)))

    def test_refuses_elements_of_different_layouts(self):
        """One size or a stack is another, in the last element of the last branch alone. The mode sizes are the same ones in another order."""
        for cls in AT_A_FRAME:
            x, _ = draw(self.rng, cls)
            for name, options in OTHER_FRAMES.items():
                y, _ = draw(self.rng, cls, **options)
                with self.subTest(cls.__name__, other=name), self.assertRaisesRegex(ValueError, 'stack'):
                    cls.stack(((x, x), (x, y)))

    def test_refuses_elements_of_different_stacks_of_vectors(self):
        """Three vectors beside two; and two vectors at one frame beside one at each of two frames, whose coordinates have the same shapes."""
        for cls in (VECTOR, COVECTOR):
            x, _ = draw(self.rng, cls, (2,))
            for name, (y, _) in {'three': draw(self.rng, cls, (3,)), 'at two frames': draw(self.rng, cls, (), stack=(2,))}.items():
                with self.subTest(cls.__name__, other=name), self.assertRaisesRegex(ValueError, 'stack'):
                    cls.stack(((x, x), (x, y)))

    def test_refuses_what_is_not_a_stack(self):
        """Uneven nesting, and no element."""
        for cls in AT_A_FRAME:
            for name, tree in not_a_stack(draw(self.rng, cls)[0]).items():
                with self.subTest(cls.__name__, tree=name), self.assertRaisesRegex(ValueError, 'stack'):
                    cls.stack(tree)

    def test_refuses_another_class(self):
        """A frame, or one of the two other classes: beside an element of the right class, and in every place."""
        frame, masks = draw_frame(self.rng)
        everything = [frame] + [draw_at(self.rng, cls, frame, masks) for cls in AT_A_FRAME]
        for x in everything[1:]:
            for other in everything:
                if type(other) is not type(x):
                    for name, tree in {'beside': (x, other), 'in every place': (other, other)}.items():
                        with self.subTest(name, cls=type(x).__name__, other=type(other).__name__), self.assertRaisesRegex(TypeError, 'stack'):
                            type(x).stack(tree)


# --------------------------------------------------------------------------------------------------
# The stack K of vectors, or of covectors, at one frame
# --------------------------------------------------------------------------------------------------
class TestUnstackTangents(unittest.TestCase):
    def test_definition(self):
        """Entry k of the nested tuple is vector k at the same frame, with the stack C of both."""
        rng = np.random.default_rng(6)
        for cls in (VECTOR, COVECTOR):
            for shape, K, C in CASES:
                v, masks = draw(rng, cls, K, shape=shape, stack=C)
                tree = v.unstack_tangents()
                assert_nested_like(tree, K)
                for k in np.ndindex(*K):
                    with self.subTest(cls.__name__, shape=shape, K=K, C=C, element=k):
                        assert_same(at(tree, k), vector_element(v, k), masks)


class TestStackTangents(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(7)

    def test_definition(self):
        """Vector k of the stack is entry k of the nested tuple. The frame stays, with its stack C, which comes after K."""
        for cls in (VECTOR, COVECTOR):
            for shape, K, C in CASES:
                frame, masks = draw_frame(self.rng, shape=shape, stack=C)
                vectors = {k: draw_at(self.rng, cls, frame, masks) for k in np.ndindex(*K)}
                y = ut3.stack_tangents(nested(vectors, K), masks)
                self.assertEqual((y.tangent_stack_shape, y.frame.stack_shape), (K, C))
                for k in np.ndindex(*K):
                    with self.subTest(cls.__name__, shape=shape, K=K, C=C, element=k):
                        assert_same(vector_element(y, k), vectors[k], masks)

    def test_lists_and_tuples(self):
        """The tree is nested sequences, lists or tuples or both: vector (j, k) of the stack is entry [j][k]."""
        frame, masks = draw_frame(self.rng)
        vectors = [draw_at(self.rng, VECTOR, frame, masks) for _ in range(6)]
        for name, tree in trees_of_two_by_three(*vectors).items():
            y = ut3.stack_tangents(tree, masks)
            self.assertEqual(y.tangent_stack_shape, (2, 3))
            for j, k in np.ndindex(2, 3):
                with self.subTest(name, element=(j, k)):
                    assert_same(vector_element(y, (j, k)), vectors[3 * j + k], masks)

    def test_elements_with_a_stack(self):
        """Stacks K of vectors are stacked further: the axes of the tree come before theirs."""
        frame, masks = draw_frame(self.rng, stack=(2,))
        vectors = [draw_at(self.rng, VECTOR, frame, masks, (4,)) for _ in range(3)]
        y = ut3.stack_tangents(vectors, masks)
        self.assertEqual((y.tangent_stack_shape, y.frame.stack_shape), ((3, 4), (2,)))
        for k in range(3):
            with self.subTest(entry=k):
                assert_same(vector_element(y, (k,)), vectors[k], masks)

    def test_one_frame_is_one_at_the_real_slots(self):
        """Frames that differ in their padding are one frame. With ``masks=None`` every slot is real, and they are two."""
        u, masks = draw(self.rng, VECTOR, stack=(2,))
        other_junk = (np.where(real, S, -S) for S, real in zip(u.frame.supercores, frame_real_slots(u.shape, u.frame.N, masks)))
        v = VECTOR(FRAME(*other_junk, u.shape), u.coordinates)
        assert_same(vector_element(ut3.stack_tangents((u, v), masks), (1,)), v, masks)
        self.assertEqual(ut3.stack_tangents((u, u), None).tangent_stack_shape, (2,))
        with self.assertRaisesRegex(ValueError, 'stack_tangents'):
            ut3.stack_tangents((u, v), None)

    def test_refuses_vectors_at_different_frames(self):
        """One of the four cores of the middle mode is another, at the last frame of the stack, in the last element of the last branch alone. In unsafe mode the
        coordinates are stacked."""
        for cls in (VECTOR, COVECTOR):
            u, masks = draw(self.rng, cls, stack=(2,), legs=(2, 3))
            for k, name in enumerate(('down', 'up', 'left', 'right')):
                cores = [S.copy() for S in u.frame.supercores]
                cores[k][1, 1] *= 2.0
                v = cls(FRAME(*cores, u.shape), u.coordinates)
                with self.subTest(cls.__name__, core=name):
                    with self.assertRaisesRegex(ValueError, 'stack_tangents'):
                        ut3.stack_tangents(((u, u), (u, v)), masks)
                    with safety.unsafe():
                        y = ut3.stack_tangents(((u, u), (u, v)), masks)
                    assert_same_arrays(vector_element(y, (1, 1)).coordinates, v.coordinates, coordinate_real_slots(u.shape, u.frame.N, masks))

    def test_refuses_elements_of_different_layouts(self):
        """Another size of the frame, another stack C or K, in the last element of the last branch alone. In unsafe mode too."""
        u, masks = draw(self.rng, VECTOR)
        others = {name: draw(self.rng, VECTOR, **options)[0] for name, options in OTHER_FRAMES.items()}
        others['K'] = draw_at(self.rng, VECTOR, u.frame, masks, (2,))
        for name, v in others.items():
            for mode in (safety.safe, safety.unsafe):
                with self.subTest(name, mode=mode.__name__), mode(), self.assertRaisesRegex(ValueError, 'stack_tangents'):
                    ut3.stack_tangents(((u, u), (u, v)), masks)

    def test_refuses_masks_that_do_not_fit(self):
        """The masks of a stack of two frames, for vectors at one. In unsafe mode too."""
        u, _ = draw(self.rng, VECTOR)
        _, masks_of_two = draw_frame(self.rng, stack=(2,))
        for mode in (safety.safe, safety.unsafe):
            with self.subTest(mode=mode.__name__), mode(), self.assertRaisesRegex(ValueError, 'stack_tangents'):
                ut3.stack_tangents((u, u), masks_of_two)

    def test_refuses_what_is_not_a_stack(self):
        """Uneven nesting, and no element."""
        u, masks = draw(self.rng, VECTOR)
        for name, tree in not_a_stack(u).items():
            with self.subTest(name), self.assertRaisesRegex((TypeError, ValueError), 'stack'):
                ut3.stack_tangents(tree, masks)

    def test_refuses_no_element(self):
        """With the error of the ``stack`` methods."""
        _, masks = draw(self.rng, VECTOR)
        for name, tree in [('no element', ()), ('a branch without an element', ((),))]:
            with self.subTest(name), self.assertRaisesRegex(ValueError, 'stack_tangents'):
                ut3.stack_tangents(tree, masks)

    def test_refuses_another_class(self):
        """A vector beside a covector, a point beside a vector, and points, of which there is one at a frame."""
        v, masks = draw(self.rng, VECTOR)
        p, w = (draw_at(self.rng, cls, v.frame, masks) for cls in (POINT, COVECTOR))
        for name, tree in {'a covector': (v, w), 'a vector': (w, v), 'a point': (v, p), 'points': (p, p), 'a frame': (v, v.frame)}.items():
            with self.subTest(name), self.assertRaisesRegex(TypeError, 'stack_tangents'):
                ut3.stack_tangents(tree, masks)


class TestSumTangents(unittest.TestCase):
    AXES = [  # K, and the argument with the axes of K that it means
        ((4, 2), [(None, (0, 1)), (0, (0,)), (1, (1,)), (-1, (1,)), (-2, (0,)), ((0, 1), (0, 1)), ([1], (1,)), (range(2), (0, 1)), ((-1, 0), (0, 1)), ((), ())]),
        ((3,), [(None, (0,)), (0, (0,)), (-1, (0,))]),
        ((), [(None, ())]),
    ]

    def setUp(self):
        self.rng = np.random.default_rng(8)

    def test_vectors(self):
        """The tensor of the sum is the sum of the tensors, at each frame, and the frame stays."""
        for K, axes in self.AXES:
            for shape, C in [((4, 5, 6), ()), ((4, 5, 6), (3,)), ((1, 2, 6), (2, 3))]:             # the last: down ranks above the modes
                v, masks = draw(self.rng, VECTOR, K, shape=shape, stack=C, legs=(2, 3))
                tensors = dense_tangent(v, masks)
                for axis, summed in axes:
                    with self.subTest(shape=shape, K=K, C=C, axis=str(axis)):
                        y = v.sum_tangents(axis=axis)
                        assert_same_frame(y.frame, v.frame, masks)
                        assert_close(dense_tangent(y, masks), tensors.sum(axis=summed))

    def test_covectors(self):
        """The coordinates of the sum are the sums of the coordinates, since the dot with any vector is linear; and the frame stays."""
        for K, axes in self.AXES:
            for shape, C in [((4, 5, 6), ()), ((4, 5, 6), (3,)), ((1, 2, 6), (2, 3))]:             # the last: down ranks above the modes
                w, masks = draw(self.rng, COVECTOR, K, shape=shape, stack=C)
                for axis, summed in axes:
                    with self.subTest(shape=shape, K=K, C=C, axis=str(axis)):
                        expected = tuple(A.sum(axis=tuple(1 + k for k in summed)) for A in w.coordinates)
                        assert_same(w.sum_tangents(axis=axis), COVECTOR(w.frame, expected), masks)

    def test_refuses_what_is_not_an_axis_of_K(self):
        """An axis of the frames, the axis of the modes, and an axis given twice."""
        v, _ = draw(self.rng, VECTOR, (4, 2), stack=(3,))
        for axis in (2, -3, (0, 2), (0, 0), (0, -2)):
            with self.subTest(axis=str(axis)), self.assertRaises(ValueError):
                v.sum_tangents(axis=axis)

    def test_a_refusal_names_the_method(self):
        for cls in (VECTOR, COVECTOR):
            v, _ = draw(self.rng, cls, (4, 2))
            for axis, error in [(2, ValueError), (1.0, TypeError)]:
                with self.subTest(cls.__name__, axis=axis), self.assertRaisesRegex(error, cls.__name__ + '.sum_tangents'):
                    v.sum_tangents(axis=axis)


if __name__ == '__main__':
    unittest.main()
