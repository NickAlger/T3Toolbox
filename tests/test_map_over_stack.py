# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""``map_over_stack``: a function of each element of a stack."""
import unittest

import numpy as np

import t3toolbox as t3t
import t3toolbox.uniform as ut3


class Stacked:
    """Something with a stack, for these tests: ``unstack()`` returns the nested tuples it was made with."""

    def __init__(self, tree):
        self.tree = tree

    def unstack(self):
        return self.tree


class TestMapOverStack(unittest.TestCase):

    def test_definition(self):
        """``map_over_stack(f, a, b)[c] = f(a[c], b[c])`` at every place ``c`` of the stack, in nested tuples shaped like the stack."""
        a, b = Stacked(((1, 2, 3), (4, 5, 6))), Stacked(((10, 20, 30), (40, 50, 60)))
        self.assertEqual(t3t.map_over_stack(lambda p, q: p + q, a, b), ((11, 22, 33), (44, 55, 66)))
        self.assertEqual(t3t.map_over_stack(lambda p: -p, Stacked((1, 2))), (-1, -2))

    def test_without_a_stack(self):
        """Without a stack it is the function of the arguments."""
        self.assertEqual(t3t.map_over_stack(lambda p, q: p + q, Stacked(1), Stacked(10)), 11)

    def test_nested_tuples_are_taken_as_they_are(self):
        """An argument that is nested tuples already is not unstacked."""
        self.assertEqual(t3t.map_over_stack(lambda p, q: p * q, Stacked((1, 2)), (3, 4)), (3, 8))

    def test_the_objects_of_both_layers(self):
        """The elements of a T3 of either layer are those of its stack: their dense tensors are the slices of the dense tensor of the stack."""
        np.random.seed(0)
        ragged = t3t.TuckerTensorTrain.randn((3, 4, 5), (2, 2, 2), (1, 2, 2, 1), stack_shape=(2, 3))
        x, masks = ut3.randn((3, 4, 5), (2, 2, 2), (1, 2, 2, 1), stack_shape=(2, 3))
        self.assertIs(ut3.map_over_stack, t3t.map_over_stack)
        for name, tree, whole in [('ragged', t3t.map_over_stack(lambda a: a.to_dense(), ragged), ragged.to_dense()),
                                  ('uniform', ut3.map_over_stack(ut3.to_dense, x, masks), ut3.to_dense(x, masks))]:
            with self.subTest(name):
                self.assertEqual(np.shape(tree), whole.shape)
                np.testing.assert_allclose(np.array(tree), whole, rtol=0.0, atol=1e-9 * np.abs(whole).max())

    def test_what_is_refused(self):
        """Nothing to map over, an argument without ``unstack()``, and arguments that do not have one stack."""
        with self.assertRaisesRegex(TypeError, 'map_over_stack'):
            t3t.map_over_stack(lambda: 0)
        with self.assertRaisesRegex(TypeError, 'unstack'):
            t3t.map_over_stack(lambda p: p, np.ones(3))
        for name, other in [('another size', Stacked((1, 2, 3))), ('no stack', Stacked(1)), ('another depth', Stacked(((1, 2), (3, 4))))]:
            with self.subTest(name), self.assertRaisesRegex(ValueError, 'same stack'):
                t3t.map_over_stack(lambda p, q: p, Stacked((1, 2)), other)


if __name__ == '__main__':
    unittest.main()
