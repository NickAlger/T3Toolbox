# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""One uniform T3 with a stack, and the nested tuple of its elements, on raw arrays.

Element ``c = (c_1, ..., c_k)`` of a stack is at ``[:, c_1, ..., c_k]`` of every array, after the axis of the modes or edges, and at
``tree[c_1]...[c_k]`` of the nested tuple, where it is a pair of arrays. Unstacking takes the first to the second, and stacking the second to the first.

The functions of the supercores take no masks, and every slot keeps its place on its edge: a caller who knows the real slots finds them there again. So
the inputs here have masks, and the cores are compared at the real slots of the element, which the tests take out of the stack in numpy.
"""
import unittest

import numpy as np

import t3toolbox.uniform as ut3
from t3toolbox.backend.algebra.ut3_masking import ut3_stack_masks, ut3_unstack_masks
from t3toolbox.backend.algebra.ut3_operations import tree_depth_of_tree_over_leaf, ut3_stack, ut3_unstack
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
    """At each level, a tuple with as many entries as the axis of the stack is long, and pairs of arrays below."""
    for level, size in enumerate(stack + (2,)):
        for c in np.ndindex(*stack[:level]):
            assert isinstance(at(tree, c), tuple) and len(at(tree, c)) == size, 'the tree is not nested like a stack %s of pairs' % (stack,)


def element(pair, c):
    """Element ``c`` of the stack of a pair of arrays."""
    return tuple(A[(slice(None),) + c] for A in pair)


def assert_same_cores(cores, expected, masks, shape):
    """Two pairs of supercores without a stack have the same shapes, and the same cores at the real slots."""
    assert [A.shape for A in cores] == [A.shape for A in expected], 'the shapes differ'
    blocks, expected_blocks = (real_blocks(ut3.UT3Supercores(*pair, shape), ut3.UT3Masks(*masks)) for pair in (cores, expected))
    for A, B in zip(blocks[0] + blocks[1], expected_blocks[0] + expected_blocks[1]):
        assert_close(A, B)


def assert_same_masks(actual, expected):
    for a, b in zip(actual, expected):
        assert a.dtype == bool, 'a mask is boolean'
        np.testing.assert_array_equal(a, b)


class TestUt3Unstack(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def test_definition(self):
        """Entry c of the nested tuple is the pair of supercores of element c."""
        for shape, stack in CASES:
            x, masks = random_t3(self.rng, shape, stack)
            tree = ut3_unstack(x.supercores)
            assert_nested_like(tree, stack)
            for c in np.ndindex(*stack):
                with self.subTest(shape=shape, stack=stack, element=c):
                    assert_same_cores(at(tree, c), element(x.supercores, c), element(masks.data, c), shape)

    def test_refuses_arrays_that_do_not_fit(self):
        """A TT supercore with another stack, number of modes or n than the Tucker supercore."""
        x, _ = random_t3(self.rng, stack=(2, 3))
        for name, options in [('stack', dict(stack=(3, 2))), ('modes', dict(shape=(4, 5))), ('n', dict(n=5))]:
            y, _ = random_t3(self.rng, **{'stack': (2, 3), **options})
            with self.subTest(name), self.assertRaises(ValueError):
                ut3_unstack((x.tucker_supercore, y.tt_supercore))


class TestUt3Stack(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1)

    def test_definition(self):
        """Element c of the stack is entry c of the nested tuple."""
        for shape, stack in CASES:
            drawn = {c: random_t3(self.rng, shape, N=7) for c in np.ndindex(*stack)}
            y = ut3_stack(nested({c: x.supercores for c, (x, _) in drawn.items()}, stack))
            self.assertEqual([A.shape for A in y], [(len(shape),) + stack + (4, 7), (len(shape),) + stack + (5, 4, 5)])
            for c, (x, masks) in drawn.items():
                with self.subTest(shape=shape, stack=stack, element=c):
                    assert_same_cores(element(y, c), x.supercores, masks.data, shape)

    def test_lists_and_tuples(self):
        """The tree is nested sequences, lists or tuples or both, over pairs of arrays: element (j, k) of the stack is entry [j][k]."""
        drawn = [[random_t3(self.rng, N=7) for _ in range(3)] for _ in range(2)]
        (a, b, c), (d, e, f) = [[x.supercores for x, _ in row] for row in drawn]
        for name, tree in [('a list of tuples', [(a, b, c), (d, e, f)]), ('a tuple of lists', ([a, b, c], [d, e, f])), ('a list of a list and a tuple', [[a, b, c], (d, e, f)])]:
            y = ut3_stack(tree)
            self.assertEqual([A.shape for A in y], [(3, 2, 3, 4, 7), (3, 2, 3, 5, 4, 5)])
            for j, k in np.ndindex(2, 3):
                with self.subTest(name, element=(j, k)):
                    x, masks = drawn[j][k]
                    assert_same_cores(element(y, (j, k)), x.supercores, masks.data, x.shape)

    def test_elements_with_a_stack(self):
        """Elements that have a stack themselves are stacked further: the axes of the tree come before theirs."""
        drawn = [random_t3(self.rng, stack=(2,), N=7) for _ in range(3)]
        y = ut3_stack(tuple(x.supercores for x, _ in drawn))
        self.assertEqual([A.shape for A in y], [(3, 3, 2, 4, 7), (3, 3, 2, 5, 4, 5)])
        for k, c in np.ndindex(3, 2):
            with self.subTest(entry=k, element=c):
                x, masks = drawn[k]
                assert_same_cores(element(y, (k, c)), element(x.supercores, (c,)), element(masks.data, (c,)), x.shape)

    def test_refuses_elements_that_do_not_fit(self):
        """Another number of modes, N, n or r in the last element of the last branch alone."""
        x, _ = random_t3(self.rng, N=7)
        for name, options in [('modes', dict(shape=(4, 5, 6, 3))), ('N', dict(N=8)), ('n', dict(n=5)), ('r', dict(r=6))]:
            y, _ = random_t3(self.rng, **{'N': 7, **options})
            with self.subTest(name), self.assertRaises(ValueError):
                ut3_stack(((x.supercores, x.supercores), (x.supercores, y.supercores)))

    def test_refuses_uneven_nesting(self):
        x, _ = random_t3(self.rng)
        for name, tree in uneven_trees(x.supercores).items():
            with self.subTest(name), self.assertRaisesRegex(ValueError, 'stack'):
                ut3_stack(tree)

    def test_refuses_a_stack_of_no_element(self):
        for name, tree in [('no element', ()), ('two empty branches', ((), ()))]:
            with self.subTest(name), self.assertRaisesRegex(ValueError, 'ut3_stack: '):
                ut3_stack(tree)

    def test_refuses_an_element_whose_arrays_do_not_fit_each_other(self):
        """Every element alike, so that they fit one another: one of its arrays without its first mode. Without a stack too."""
        arrays = random_t3(self.rng)[0].supercores
        for k in range(len(arrays)):
            bad = arrays[:k] + (arrays[k][1:],) + arrays[k + 1:]
            for name, tree in [('no stack', bad), ('a stack', (bad, bad))]:
                with self.subTest(name, array=k), self.assertRaisesRegex(ValueError, 'ut3_stack'):
                    ut3_stack(tree)


class TestUt3UnstackMasks(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(2)

    def test_definition(self):
        """Entry c of the nested tuple is the pair of masks of element c, slot by slot."""
        for shape, stack in CASES:
            _, masks = random_t3(self.rng, shape, stack, legs=(0, 3))
            tree = ut3_unstack_masks(masks.data)
            assert_nested_like(tree, stack)
            for c in np.ndindex(*stack):
                with self.subTest(shape=shape, stack=stack, element=c):
                    assert_same_masks(at(tree, c), element(masks.data, c))

    def test_refuses_arrays_that_do_not_fit(self):
        """Bond masks with another stack than the Tucker edge masks, or not one more of them than there are modes."""
        _, masks = random_t3(self.rng, stack=(2, 3))
        for name, options in [('stack', dict(stack=(3, 2))), ('modes', dict(shape=(4, 5)))]:
            _, other = random_t3(self.rng, **{'stack': (2, 3), **options})
            with self.subTest(name), self.assertRaises(ValueError):
                ut3_unstack_masks((masks.tucker_edge_mask, other.tt_edge_mask))


class TestUt3StackMasks(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(3)

    def test_definition(self):
        """Element c of the stack is entry c of the nested tuple, slot by slot."""
        for shape, stack in CASES:
            masks = {c: random_t3(self.rng, shape, legs=(0, 3))[1].data for c in np.ndindex(*stack)}
            y = ut3_stack_masks(nested(masks, stack))
            self.assertEqual([m.shape for m in y], [(len(shape),) + stack + (4,), (len(shape) + 1,) + stack + (5,)])
            for c in np.ndindex(*stack):
                with self.subTest(shape=shape, stack=stack, element=c):
                    assert_same_masks(element(y, c), masks[c])

    def test_lists_and_tuples(self):
        """The tree is nested sequences, lists or tuples or both, over pairs of masks: element (j, k) of the stack is entry [j][k]."""
        (a, b, c), (d, e, f) = drawn = [[random_t3(self.rng)[1].data for _ in range(3)] for _ in range(2)]
        for name, tree in [('a list of tuples', [(a, b, c), (d, e, f)]), ('a tuple of lists', ([a, b, c], [d, e, f])), ('a list of a list and a tuple', [[a, b, c], (d, e, f)])]:
            y = ut3_stack_masks(tree)
            self.assertEqual([m.shape for m in y], [(3, 2, 3, 4), (4, 2, 3, 5)])
            for j, k in np.ndindex(2, 3):
                with self.subTest(name, element=(j, k)):
                    assert_same_masks(element(y, (j, k)), drawn[j][k])

    def test_elements_with_a_stack(self):
        """Elements that have a stack themselves are stacked further: the axes of the tree come before theirs."""
        leaves = tuple(random_t3(self.rng, stack=(2,))[1].data for _ in range(3))
        y = ut3_stack_masks(leaves)
        self.assertEqual([m.shape for m in y], [(3, 3, 2, 4), (4, 3, 2, 5)])
        for k, c in np.ndindex(3, 2):
            with self.subTest(entry=k, element=c):
                assert_same_masks(element(y, (k, c)), element(leaves[k], (c,)))

    def test_refuses_elements_that_do_not_fit(self):
        """Another number of modes, n or r in the last element of the last branch alone."""
        _, masks = random_t3(self.rng)
        for name, options in [('modes', dict(shape=(4, 5, 6, 3))), ('n', dict(n=5)), ('r', dict(r=6))]:
            _, other = random_t3(self.rng, **options)
            with self.subTest(name), self.assertRaises(ValueError):
                ut3_stack_masks(((masks.data, masks.data), (masks.data, other.data)))

    def test_refuses_uneven_nesting(self):
        _, masks = random_t3(self.rng)
        for name, tree in uneven_trees(masks.data).items():
            with self.subTest(name), self.assertRaisesRegex(ValueError, 'stack'):
                ut3_stack_masks(tree)

    def test_refuses_a_stack_of_no_element(self):
        for name, tree in [('no element', ()), ('two empty branches', ((), ()))]:
            with self.subTest(name), self.assertRaisesRegex(ValueError, 'ut3_stack_masks: '):
                ut3_stack_masks(tree)

    def test_refuses_an_element_whose_arrays_do_not_fit_each_other(self):
        """Every element alike, so that they fit one another: one of its arrays without its first mode. Without a stack too."""
        arrays = random_t3(self.rng)[1].data
        for k in range(len(arrays)):
            bad = arrays[:k] + (arrays[k][1:],) + arrays[k + 1:]
            for name, tree in [('no stack', bad), ('a stack', (bad, bad))]:
                with self.subTest(name, array=k), self.assertRaisesRegex(ValueError, 'ut3_stack_masks'):
                    ut3_stack_masks(tree)

    def test_refuses_masks_of_integers(self):
        arrays = random_t3(self.rng)[1].data
        for k in range(len(arrays)):
            bad = arrays[:k] + (arrays[k].astype(int),) + arrays[k + 1:]
            for name, tree in [('no stack', bad), ('a stack', (bad, bad))]:
                with self.subTest(name, mask=k), self.assertRaisesRegex(ValueError, 'ut3_stack_masks'):
                    ut3_stack_masks(tree)


class TestTreeDepthOfTreeOverLeaf(unittest.TestCase):
    def test_definition(self):
        """How many levels of nesting stand above the leaves, which are tuples of arrays: here pairs, and a tuple of four."""
        for leaf in [(np.ones(3), np.ones((2, 2))), (np.ones(3),) * 4]:
            for stack in [(), (3,), (1, 2, 3)]:
                with self.subTest(arrays=len(leaf), levels=len(stack)):
                    tree = nested({c: leaf for c in np.ndindex(*stack)}, stack)
                    self.assertEqual(tree_depth_of_tree_over_leaf(tree), len(stack))


if __name__ == '__main__':
    unittest.main()
