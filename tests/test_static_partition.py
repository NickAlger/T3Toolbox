"""``partition_static`` and ``rebuild_static`` (backend/base/common.py): the split of a raw data tuple into the arrays jax
traces and the static structure it keeps, behind every pytree of raw backend data (a model, a geometry's member)."""
import gc
import unittest
import weakref

import numpy as np

from t3toolbox.backend.base.common import partition_static, rebuild_static


class _Array(np.ndarray):
    """A plain ndarray that a weak reference can point to."""


class TestStaticPartition(unittest.TestCase):

    def test_round_trip(self):
        """The arrays are the dynamic leaves, in order; Python integers and booleans, host boolean masks and the nesting come
        back as they were."""
        a, b, mask = np.arange(3.0), np.ones((2, 2)), np.array([True, False])
        tree = (a, [b, (4, 5)], (mask, True))
        leaves, skeleton = partition_static(tree)
        self.assertEqual(len(leaves), 2)
        self.assertIs(leaves[0], a)
        self.assertIs(leaves[1], b)
        back = rebuild_static([2 * a, 2 * b], skeleton)
        np.testing.assert_array_equal(back[0], 2 * a)
        self.assertIsInstance(back[1], list)
        np.testing.assert_array_equal(back[1][0], 2 * b)
        self.assertEqual(back[1][1], (4, 5))
        self.assertIs(back[2][0], mask)
        self.assertIs(back[2][1], True)

    def test_the_arrays_are_let_go_with_their_last_name(self):
        """Neither function keeps an array alive after it returns: with the collector off, an array dies when its last name
        does. (A walk written as a closure that calls itself holds its arrays in a reference cycle; a finished model's arrays
        then stayed in memory until Python's collector ran, and fits went over their memory budget.)"""
        for name, use in (('partition_static', partition_static),
                          ('partition_static, then rebuild_static', lambda tree: rebuild_static(*partition_static(tree)))):
            with self.subTest(use=name):
                gc.collect()
                gc.disable()
                try:
                    a = np.zeros(3).view(_Array)
                    alive = weakref.ref(a)
                    out = use((a, (1, 2)))
                    del a, out
                    self.assertIsNone(alive())
                finally:
                    gc.enable()


if __name__ == '__main__':
    unittest.main()
