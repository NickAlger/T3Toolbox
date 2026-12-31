# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""One uniform T3 with a stack, and the nested tuple of its elements.

Element ``c = (c_1, ..., c_k)`` of a stack is at ``[:, c_1, ..., c_k]`` of every array, after the axis of the modes or edges, and at
``tree[c_1]...[c_k]`` of the nested tuple. ``unstack`` takes the first to the second, and ``stack`` the second to the first.

Each is a method of the arrays and one of the masks. An element keeps its cores, and every slot its place on its edge: so the arrays are compared core by
core, at the real slots of the element's masks, which the tests take out of the stack in numpy.
"""
import unittest

import numpy as np

import t3toolbox.uniform as ut3
from _uniform_reference import assert_close, random_t3, real_blocks

CASES = [  # mode sizes, stack
    ((4, 5, 6), ()),
    ((4, 5, 6), (3,)),
    ((4, 5, 6), (1, 2, 3)),
    ((4, 5), (2, 3)),
    ((4,), (3,)),
    ((1, 2, 6), (2, 3)),            # Tucker ranks above the modes
]


def at(tree, c):
    """``tree[c_1]...[c_k]``"""
    for k in c:
        tree = tree[k]
    return tree


def nested(elements, stack, c=()):
    """The nested tuple shaped like ``stack`` whose entry at place ``c`` is ``elements[c]``."""
    return elements[c] if len(c) == len(stack) else tuple(nested(elements, stack, c + (k,)) for k in range(stack[len(c)]))


def uneven_trees(a):
    return {'a leaf beside a branch': (a, (a, a)), 'a branch beside a leaf': ((a, a), a), 'a short branch': ((a, a), (a,)), 'a long branch': ((a,), (a, a))}


def assert_nested_like(tree, stack):
    """At each level, a tuple with as many entries as the axis of the stack is long."""
    for level, size in enumerate(stack):
        for c in np.ndindex(*stack[:level]):
            assert isinstance(at(tree, c), tuple) and len(at(tree, c)) == size, 'the tree is not nested like a stack %s' % (stack,)


def element(x, c):
    """Element ``c`` of the stack of ``x``, arrays or masks."""
    i = (slice(None),) + c
    if isinstance(x, ut3.UT3Masks):
        return ut3.UT3Masks(x.tucker_edge_mask[i], x.tt_edge_mask[i])
    return ut3.UT3Supercores(x.tucker_supercore[i], x.tt_supercore[i], x.shape)


def assert_same_cores(x, y, masks):
    """Two T3s without a stack have the same shape and widths, and the same cores at the real slots."""
    assert (x.shape, x.N, x.n, x.r, x.stack_shape) == (y.shape, y.N, y.n, y.r, ()), '%s is not laid out as %s' % (x, y)
    for x_cores, y_cores in zip(real_blocks(x, masks), real_blocks(y, masks)):
        for A, B in zip(x_cores, y_cores):
            assert_close(A, B)


def assert_same_masks(actual, expected):
    np.testing.assert_array_equal(actual.tucker_edge_mask, expected.tucker_edge_mask)
    np.testing.assert_array_equal(actual.tt_edge_mask, expected.tt_edge_mask)


class TestSupercoresUnstack(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def test_definition(self):
        """Entry c of the nested tuple has the cores of element c, and its shape and widths."""
        for shape, stack in CASES:
            x, masks = random_t3(self.rng, shape, stack)
            tree = x.unstack()
            assert_nested_like(tree, stack)
            for c in np.ndindex(*stack):
                with self.subTest(shape=shape, stack=stack, element=c):
                    assert_same_cores(at(tree, c), element(x, c), element(masks, c))


class TestSupercoresStack(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1)

    def test_definition(self):
        """Element c of the stack has the cores of entry c of the nested tuple."""
        for shape, stack in CASES:
            drawn = {c: random_t3(self.rng, shape, N=7) for c in np.ndindex(*stack)}
            y = ut3.UT3Supercores.stack(nested({c: x for c, (x, _) in drawn.items()}, stack))
            self.assertEqual(y.stack_shape, stack)
            for c, (x, masks) in drawn.items():
                with self.subTest(shape=shape, stack=stack, element=c):
                    assert_same_cores(element(y, c), x, masks)

    def test_lists_and_tuples(self):
        """The tree is nested sequences, lists or tuples or both: element (j, k) of the stack has the cores of entry [j][k]."""
        drawn = [[random_t3(self.rng, N=7) for _ in range(3)] for _ in range(2)]
        (a, b, c), (d, e, f) = [[x for x, _ in row] for row in drawn]
        for name, tree in [('a list of tuples', [(a, b, c), (d, e, f)]), ('a tuple of lists', ([a, b, c], [d, e, f])), ('a list of a list and a tuple', [[a, b, c], (d, e, f)])]:
            y = ut3.UT3Supercores.stack(tree)
            self.assertEqual(y.stack_shape, (2, 3))
            for j, k in np.ndindex(2, 3):
                with self.subTest(name, element=(j, k)):
                    assert_same_cores(element(y, (j, k)), *drawn[j][k])

    def test_elements_with_a_stack(self):
        """Elements that have a stack themselves are stacked further: the axes of the tree come before theirs."""
        leaves, masks = zip(*[random_t3(self.rng, stack=(2,), N=7) for _ in range(3)])
        y = ut3.UT3Supercores.stack(leaves)
        self.assertEqual(y.stack_shape, (3, 2))
        for k, c in np.ndindex(3, 2):
            with self.subTest(entry=k, element=c):
                assert_same_cores(element(y, (k, c)), element(leaves[k], (c,)), element(masks[k], (c,)))

    def test_refuses_elements_of_different_layouts(self):
        """The same mode sizes in another order, another number of modes, N, n, r or stack, in the last element of the last branch alone."""
        x, _ = random_t3(self.rng, N=7)
        for name, options in [('mode sizes', dict(shape=(5, 4, 6))), ('modes', dict(shape=(4, 5, 6, 3))), ('N', dict(N=8)), ('n', dict(n=5)), ('r', dict(r=6)),
                              ('stack', dict(stack=(2,)))]:
            y, _ = random_t3(self.rng, **{'N': 7, **options})
            with self.subTest(name), self.assertRaisesRegex(ValueError, 'stack'):
                ut3.UT3Supercores.stack(((x, x), (x, y)))

    def test_refuses_what_is_not_a_stack(self):
        """Uneven nesting, and no element."""
        x, _ = random_t3(self.rng)
        for name, tree in [*uneven_trees(x).items(), ('no element', ()), ('branches without an element', ((), ()))]:
            with self.subTest(name), self.assertRaisesRegex(ValueError, 'stack'):
                ut3.UT3Supercores.stack(tree)

    def test_refuses_another_class(self):
        """An element that is not a UT3Supercores."""
        x, masks = random_t3(self.rng)
        with self.assertRaisesRegex(TypeError, 'stack'):
            ut3.UT3Supercores.stack((x, masks))


class TestMasksUnstack(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(2)

    def test_definition(self):
        """Entry c of the nested tuple has the masks of element c, slot by slot."""
        for shape, stack in CASES:
            _, masks = random_t3(self.rng, shape, stack, legs=(0, 3))
            tree = masks.unstack()
            assert_nested_like(tree, stack)
            for c in np.ndindex(*stack):
                with self.subTest(shape=shape, stack=stack, element=c):
                    assert_same_masks(at(tree, c), element(masks, c))


class TestMasksStack(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(3)

    def test_definition(self):
        """Element c of the stack has the masks of entry c of the nested tuple, slot by slot."""
        for shape, stack in CASES:
            masks = {c: random_t3(self.rng, shape, legs=(0, 3))[1] for c in np.ndindex(*stack)}
            y = ut3.UT3Masks.stack(nested(masks, stack))
            self.assertEqual(y.stack_shape, stack)
            for c in np.ndindex(*stack):
                with self.subTest(shape=shape, stack=stack, element=c):
                    assert_same_masks(element(y, c), masks[c])

    def test_lists_and_tuples(self):
        """The tree is nested sequences, lists or tuples or both: element (j, k) of the stack has the masks of entry [j][k]."""
        (a, b, c), (d, e, f) = drawn = [[random_t3(self.rng)[1] for _ in range(3)] for _ in range(2)]
        for name, tree in [('a list of tuples', [(a, b, c), (d, e, f)]), ('a tuple of lists', ([a, b, c], [d, e, f])), ('a list of a list and a tuple', [[a, b, c], (d, e, f)])]:
            y = ut3.UT3Masks.stack(tree)
            self.assertEqual(y.stack_shape, (2, 3))
            for j, k in np.ndindex(2, 3):
                with self.subTest(name, element=(j, k)):
                    assert_same_masks(element(y, (j, k)), drawn[j][k])

    def test_elements_with_a_stack(self):
        """Elements that have a stack themselves are stacked further: the axes of the tree come before theirs."""
        leaves = tuple(random_t3(self.rng, stack=(2,))[1] for _ in range(3))
        y = ut3.UT3Masks.stack(leaves)
        self.assertEqual(y.stack_shape, (3, 2))
        for k, c in np.ndindex(3, 2):
            with self.subTest(entry=k, element=c):
                assert_same_masks(element(y, (k, c)), element(leaves[k], (c,)))

    def test_refuses_elements_of_different_layouts(self):
        """Another number of modes, n, r or stack, in the last element of the last branch alone."""
        _, masks = random_t3(self.rng)
        for name, options in [('modes', dict(shape=(4, 5, 6, 3))), ('n', dict(n=5)), ('r', dict(r=6)), ('stack', dict(stack=(2,)))]:
            _, other = random_t3(self.rng, **options)
            with self.subTest(name), self.assertRaisesRegex(ValueError, 'stack'):
                ut3.UT3Masks.stack(((masks, masks), (masks, other)))

    def test_refuses_what_is_not_a_stack(self):
        """Uneven nesting, and no element."""
        _, masks = random_t3(self.rng)
        for name, tree in [*uneven_trees(masks).items(), ('no element', ()), ('branches without an element', ((), ()))]:
            with self.subTest(name), self.assertRaisesRegex(ValueError, 'stack'):
                ut3.UT3Masks.stack(tree)

    def test_refuses_another_class(self):
        """An element that is not a UT3Masks."""
        x, masks = random_t3(self.rng)
        with self.assertRaisesRegex(TypeError, 'stack'):
            ut3.UT3Masks.stack((masks, x))


if __name__ == '__main__':
    unittest.main()
