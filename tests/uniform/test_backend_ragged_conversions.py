# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""The arrays of Tucker tensor trains and of the directions in which their cores move, from ragged to uniform and back.

A uniform object is, for each element of its stack, its *real blocks*: the entries of its supercores at the real slots, in order. A conversion keeps them:
the real blocks are the ragged cores, core by core and number by number.
"""
import re
import unittest

import numpy as np

import t3toolbox.uniform as ut3
from t3toolbox.backend.algebra.ut3_conversions import t3_to_ut3, ut3_corewise_from_t3, ut3_to_t3
from _uniform_reference import assert_close, random_t3, real_blocks

SHAPE = (4, 6, 5)
TUCKER_RANKS, TT_RANKS = (2, 3, 1), (4, 2, 3, 1)        # the largest TT rank is at a boundary leg


def random_cores(rng, shape, tucker_ranks, tt_ranks, stack=()):
    """Standard normal arrays in the shapes of a ragged T3's cores."""
    return (tuple(rng.standard_normal(stack + (n, N)) for n, N in zip(tucker_ranks, shape)),
            tuple(rng.standard_normal(stack + (a, n, b)) for a, n, b in zip(tt_ranks[:-1], tucker_ranks, tt_ranks[1:])))


def blocks(cores, shape, masks, c=()):
    return real_blocks(ut3.UT3Supercores(*cores, shape), ut3.UT3Masks(*masks), c)


def assert_same_cores(actual, expected):
    """The two are pairs (Tucker cores, TT cores) of the same shapes and numbers."""
    assert len(actual) == len(expected) == 2
    for cores, expected_cores in zip(actual, expected):
        assert len(cores) == len(expected_cores)
        for A, B in zip(cores, expected_cores):
            assert_close(A, B)


def elements(tree, stack):
    """The leaves of nested tuples of shape ``stack``, by their index."""
    if not stack:
        return {(): tree}
    assert isinstance(tree, tuple) and len(tree) == stack[0]
    return {(k,) + c: leaf for k, branch in enumerate(tree) for c, leaf in elements(branch, stack[1:]).items()}


class TestT3ToUt3(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def test_definition(self):
        """The real blocks are the cores, for each element of the stack. The first slots of each edge are real, as many as its rank, and by default the widths are
        the largest sizes, a rank axis at least 1."""
        for name, shape, tucker_ranks, tt_ranks, stack in [
            ('no stack',         SHAPE, TUCKER_RANKS, TT_RANKS, ()),
            ('two stack axes',   SHAPE, TUCKER_RANKS, TT_RANKS, (2, 3)),
            ('one mode',         (4,), (3,), (2, 5), ()),
            ('some ranks zero',  SHAPE, (2, 0, 1), (2, 1, 0, 3), (2,)),
            ('every rank zero',  SHAPE, (0, 0, 0), (0, 0, 0, 0), ()),
            ('Tucker ranks above the modes', SHAPE, (5, 3, 7), TT_RANKS, (2,)),
        ]:
            x = random_cores(self.rng, shape, tucker_ranks, tt_ranks, stack)
            N, n, r = max(shape), max(1, *tucker_ranks), max(1, *tt_ranks)
            with self.subTest(name):
                cores, mode_sizes, masks = t3_to_ut3(x)
                self.assertEqual(mode_sizes, shape)
                self.assertEqual([A.shape for A in cores], [(len(shape),) + stack + (n, N), (len(shape),) + stack + (r, n, r)])
                for mask, ranks in zip(masks, (tucker_ranks, tt_ranks)):
                    for i, rank in enumerate(ranks):
                        np.testing.assert_array_equal(mask[i], np.broadcast_to(np.arange(mask.shape[-1]) < rank, stack + mask.shape[-1:]))
                for c in np.ndindex(*stack):
                    assert_same_cores(blocks(cores, shape, masks, c), [[A[c] for A in family] for family in x])

    def test_widths(self):
        """Each padded width can be given, alone or with the others, and the T3s of the stack stay the same."""
        x = random_cores(self.rng, SHAPE, TUCKER_RANKS, TT_RANKS, (2,))
        for widths in [dict(N=8), dict(n=5), dict(r=7), dict(N=8, n=5, r=7)]:
            with self.subTest(**widths):
                cores, shape, masks = t3_to_ut3(x, **widths)
                N, n, r = {**dict(N=6, n=3, r=4), **widths}.values()
                self.assertEqual([A.shape for A in cores], [(3, 2, n, N), (3, 2, r, n, r)])
                for c in np.ndindex(2):
                    assert_same_cores(blocks(cores, shape, masks, c), [[A[c] for A in family] for family in x])

    def test_refuses_a_width_that_would_truncate(self):
        """One less than the largest mode size, Tucker rank or TT rank."""
        x = random_cores(self.rng, SHAPE, TUCKER_RANKS, TT_RANKS)
        for name, width in dict(N=5, n=2, r=3).items():
            with self.subTest(name), self.assertRaisesRegex(ValueError, r'\b%s\b' % name):
                t3_to_ut3(x, **{name: width})


class TestUt3ToT3(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1)

    def test_definition(self):
        """The cores are the real blocks. A stack, whose elements differ in rank, gives nested tuples of its shape."""
        for name, options in [
            ('no stack',         dict()),
            ('two stack axes',   dict(stack=(2, 3))),
            ('one mode',         dict(shape=(4,), stack=(2,))),
            ('some ranks zero',  dict(tucker_ranks=[2, 0, 1], tt_ranks=[2, 1, 0, 3])),
            ('Tucker ranks above the modes', dict(shape=(2, 5, 6), tucker_ranks=(3, 2, 3))),
        ]:
            x, masks = random_t3(self.rng, **options)
            with self.subTest(name):
                for c, cores in elements(ut3_to_t3(x.supercores, x.shape, masks.data), x.stack_shape).items():
                    assert_same_cores(cores, real_blocks(x, masks, c))

    def test_refuses_masks_of_another_layout(self):
        """Masks of another stack, or of another width on the Tucker edges or on the bonds."""
        x, _ = random_t3(self.rng, stack=(2,))
        for name, options in [('stack', dict(stack=(3,))), ('n', dict(stack=(2,), n=x.n + 1)), ('r', dict(stack=(2,), r=x.r + 1))]:
            _, masks = random_t3(self.rng, **options)
            with self.subTest(name), self.assertRaisesRegex(ValueError, 'ut3_to_t3'):
                ut3_to_t3(x.supercores, x.shape, masks.data)

    def test_refuses_a_mode_wider_than_the_arrays(self):
        x, masks = random_t3(self.rng, SHAPE, N=6)
        with self.assertRaisesRegex(ValueError, 'ut3_to_t3'):
            ut3_to_t3(x.supercores, (4, 7, 5), masks.data)


class TestUt3CorewiseFromT3(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(2)

    def directions(self, shape=SHAPE, tucker_ranks=TUCKER_RANKS, tt_ranks=TT_RANKS, stack=()):
        return random_cores(self.rng, shape, tucker_ranks, tt_ranks, stack)

    def point(self, C=(), shape=SHAPE, tucker_ranks=TUCKER_RANKS, tt_ranks=TT_RANKS):
        return random_t3(self.rng, shape, C, n=5, r=6, tucker_ranks=tucker_ranks, tt_ranks=tt_ranks)

    def test_definition(self):
        """The arrays stand in the real slots of the point, in order, for each direction of a stack K at each point of a stack C. The points have one set of ranks, each
        at slots of its own, with gaps. The result has the widths of the point."""
        for K, C, options in [((), (), {}), ((3,), (), {}), ((), (2, 3), {}), ((4,), (2, 3), {}), ((3, 2), (2,), {}),
                            ((3,), (2,), dict(tucker_ranks=(2, 0, 1), tt_ranks=(2, 1, 0, 3))),
                            ((3,), (2, 3), dict(shape=(4,), tucker_ranks=(3,), tt_ranks=(2, 3))),
                            ((3,), (2,), dict(shape=(2, 6, 5), tucker_ranks=(3, 2, 4)))]:                # a Tucker rank above mode 0
            v = self.directions(stack=K + C, **options)
            x, masks = self.point(C, **options)
            self.assertTrue(np.any(masks.tucker_edge_mask[..., 1:] & ~masks.tucker_edge_mask[..., :-1]))
            self.assertTrue(np.any(masks.tt_edge_mask[..., 1:] & ~masks.tt_edge_mask[..., :-1]))
            with self.subTest(K=K, C=C, **options):
                dB, dG = ut3_corewise_from_t3(x.supercores, v, x.shape, masks.data)
                self.assertEqual((dB.shape, dG.shape), ((x.d,) + K + C + (x.n, x.N), (x.d,) + K + C + (x.r, x.n, x.r)))
                for s in np.ndindex(*K + C):
                    k, c = s[:len(K)], s[len(K):]
                    at_k = tuple(A[(slice(None),) + k] for A in (dB, dG))               # in the layout of x, so its masks read it
                    assert_same_cores(blocks(at_k, x.shape, masks.data, c), [[A[s] for A in family] for family in v])

    def test_refuses_directions_that_do_not_fit_the_point(self):
        """Another mode size, another rank at a Tucker edge, at a bond or at a boundary leg, or a stack that does not end with that of the point."""
        x, masks = self.point(C=(2,))
        ut3_corewise_from_t3(x.supercores, self.directions(stack=(2,)), SHAPE, masks.data)
        for name, options in [('mode size', dict(shape=(4, 6, 4))), ('Tucker rank', dict(tucker_ranks=(2, 2, 1))), ('bond', dict(tt_ranks=(4, 3, 3, 1))),
                              ('left leg', dict(tt_ranks=(3, 2, 3, 1))), ('right leg', dict(tt_ranks=(4, 2, 3, 2))), ('stack', dict(stack=(2, 3)))]:
            v = self.directions(**{'stack': (2,), **options})
            with self.subTest(name), self.assertRaisesRegex(ValueError, 'ut3_corewise_from_t3'):
                ut3_corewise_from_t3(x.supercores, v, SHAPE, masks.data)

    def test_refuses_points_of_different_ranks(self):
        """Arrays in a stack have one set of ranks, so the points of the stack must have these, each of them: here the second has a lower rank at one edge. The error shows
        the ranks of that one."""
        v = self.directions(stack=(2,))
        for name, ranks in [('Tucker edge', dict(tucker_ranks=np.array([[2, 2], [3, 2], [1, 1]]))),
                            ('left leg', dict(tt_ranks=np.array([[4, 3], [2, 2], [3, 3], [1, 1]]))),
                            ('bond', dict(tt_ranks=np.array([[4, 4], [2, 2], [3, 2], [1, 1]]))),
                            ('right leg', dict(tt_ranks=np.array([[4, 4], [2, 2], [3, 3], [1, 0]])))]:
            x, masks = self.point(C=(2,), **ranks)
            of_the_second = re.escape('%s, %s' % (masks.tucker_ranks[:, 1].tolist(), masks.tt_ranks[:, 1].tolist()))
            with self.subTest(name), self.assertRaisesRegex(ValueError, 'ut3_corewise_from_t3: .*' + of_the_second):
                ut3_corewise_from_t3(x.supercores, v, SHAPE, masks.data)


if __name__ == '__main__':
    unittest.main()
