# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""Tucker tensor trains, and the vectors and covectors of their core space, from ragged to uniform and back.

A uniform object is, for each element of its stack, its *real blocks*: the entries of its arrays at the real slots, in order. A conversion keeps them. The
real blocks of the uniform object are the cores of the ragged one, core by core and number by number, and so its tensor is the same too.
"""
import unittest

import numpy as np

import t3toolbox as t3t
import t3toolbox.uniform as ut3
from _uniform_reference import assert_close, random_t3, real_blocks

SHAPE = (4, 6, 5)
TUCKER_RANKS, TT_RANKS = (2, 3, 1), (4, 2, 3, 1)        # the largest TT rank is at a boundary leg


def random_cores(rng, shape, tucker_ranks, tt_ranks, stack=()):
    """Standard normal arrays in the shapes of a ragged T3's cores."""
    return (tuple(rng.standard_normal(stack + (n, N)) for n, N in zip(tucker_ranks, shape)),
            tuple(rng.standard_normal(stack + (a, n, b)) for a, n, b in zip(tt_ranks[:-1], tucker_ranks, tt_ranks[1:])))


def vector_blocks(v, masks, s):
    """The arrays of the vector or covector ``v`` at place ``s`` of its stack ``K + C``, without their padding; ``masks`` are those of its point, of stack ``C``."""
    c = s[len(s) - len(masks.stack_shape):]                                  # s = k + c
    dB, dG = (A[(slice(None),) + s] for A in v.coordinates)
    mn, mr = (m[(slice(None),) + c] for m in masks.data)
    return [dB[i][mn[i], :N_i] for i, N_i in enumerate(v.shape)], [dG[i][np.ix_(mr[i], mn[i], mr[i + 1])] for i in range(v.d)]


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


class TestFromT3(unittest.TestCase):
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
            cores = random_cores(self.rng, shape, tucker_ranks, tt_ranks, stack)
            with self.subTest(name):
                x, masks = ut3.from_t3(t3t.TuckerTensorTrain(*cores))
                self.assertEqual((x.shape, x.stack_shape), (shape, stack))
                self.assertEqual((x.N, x.n, x.r), (max(shape), max(1, *tucker_ranks), max(1, *tt_ranks)))
                for mask, ranks in zip(masks.data, (tucker_ranks, tt_ranks)):
                    for i, rank in enumerate(ranks):
                        np.testing.assert_array_equal(mask[i], np.broadcast_to(np.arange(mask.shape[-1]) < rank, stack + mask.shape[-1:]))
                for c in np.ndindex(*stack):
                    assert_same_cores(real_blocks(x, masks, c), [[A[c] for A in family] for family in cores])

    def test_widths(self):
        """Each padded width can be given, alone or with the others, and the T3s of the stack stay the same."""
        cores = random_cores(self.rng, SHAPE, TUCKER_RANKS, TT_RANKS, (2,))
        for widths in [dict(N=8), dict(n=5), dict(r=7), dict(N=8, n=5, r=7)]:
            with self.subTest(**widths):
                x, masks = ut3.from_t3(t3t.TuckerTensorTrain(*cores), **widths)
                self.assertEqual(dict(N=x.N, n=x.n, r=x.r), {**dict(N=6, n=3, r=4), **widths})
                for c in np.ndindex(2):
                    assert_same_cores(real_blocks(x, masks, c), [[A[c] for A in family] for family in cores])

    def test_refuses_a_width_that_would_truncate(self):
        """One less than the largest mode size, Tucker rank or TT rank."""
        a = t3t.TuckerTensorTrain(*random_cores(self.rng, SHAPE, TUCKER_RANKS, TT_RANKS))
        for name, width in dict(N=5, n=2, r=3).items():
            with self.subTest(name), self.assertRaisesRegex(ValueError, r'\b%s\b' % name):
                ut3.from_t3(a, **{name: width})

    def test_refuses_what_is_not_a_ragged_t3(self):
        x, _ = random_t3(self.rng)
        with self.assertRaisesRegex(TypeError, 'from_t3'):
            ut3.from_t3(x)


class TestToT3(unittest.TestCase):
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
                for c, a in elements(ut3.to_t3(x, masks), x.stack_shape).items():
                    self.assertIsInstance(a, t3t.TuckerTensorTrain)
                    assert_same_cores(a.data, real_blocks(x, masks, c))

    def test_without_masks_every_slot_is_real(self):
        for stack in [(), (2, 3)]:
            x, _ = random_t3(self.rng, stack=stack, junk=1.0)
            for c, a in elements(ut3.to_t3(x, None), stack).items():
                with self.subTest(element=c):
                    assert_same_cores(a.data, real_blocks(x, None, c))

    def test_refuses_masks_of_another_layout(self):
        """Masks of another stack, or of another width on the Tucker edges or on the bonds."""
        x, _ = random_t3(self.rng, stack=(2,))
        for name, options in [('stack', dict(stack=(3,))), ('n', dict(stack=(2,), n=x.n + 1)), ('r', dict(stack=(2,), r=x.r + 1))]:
            _, masks = random_t3(self.rng, **options)
            with self.subTest(name), self.assertRaisesRegex(ValueError, 'to_t3'):
                ut3.to_t3(x, masks)


class _FromRagged:
    """The tests of ``from_t3corewisetangent`` and ``from_t3corewisecotangent``, which differ in the classes they convert between."""

    def setUp(self):
        self.rng = np.random.default_rng(2)

    def ragged(self, shape=SHAPE, tucker_ranks=TUCKER_RANKS, tt_ranks=TT_RANKS, stack=()):
        return self.ragged_class(random_cores(self.rng, shape, tucker_ranks, tt_ranks, stack))

    def point(self, C=(), shape=SHAPE, tucker_ranks=TUCKER_RANKS, tt_ranks=TT_RANKS):
        return random_t3(self.rng, shape, C, n=5, r=6, tucker_ranks=tucker_ranks, tt_ranks=tt_ranks)

    def test_definition(self):
        """The arrays stand in the real slots of the point, in order, for each vector of a stack K at each point of a stack C. The points have one set of ranks, each at
        slots of its own, with gaps. The result has the widths of the point."""
        for K, C, options in [((), (), {}), ((3,), (), {}), ((), (2, 3), {}), ((4,), (2, 3), {}), ((3, 2), (2,), {}),
                            ((3,), (2,), dict(tucker_ranks=(2, 0, 1), tt_ranks=(2, 1, 0, 3))),
                            ((3,), (2, 3), dict(shape=(4,), tucker_ranks=(3,), tt_ranks=(2, 3))),
                            ((3,), (2,), dict(shape=(2, 6, 5), tucker_ranks=(3, 2, 4)))]:                # a Tucker rank above mode 0
            v = self.ragged(stack=K + C, **options)
            x, masks = self.point(C, **options)
            self.assertTrue(np.any(masks.tucker_edge_mask[..., 1:] & ~masks.tucker_edge_mask[..., :-1]))
            self.assertTrue(np.any(masks.tt_edge_mask[..., 1:] & ~masks.tt_edge_mask[..., :-1]))
            with self.subTest(K=K, C=C, **options):
                u = self.convert(v, x, masks)
                self.assertIs(type(u), self.uniform_class)
                self.assertEqual(u.shape, x.shape)
                self.assertEqual([A.shape for A in u.coordinates], [(x.d,) + K + C + (x.n, x.N), (x.d,) + K + C + (x.r, x.n, x.r)])
                for s in np.ndindex(*K + C):
                    assert_same_cores(vector_blocks(u, masks, s), [[A[s] for A in family] for family in v.coordinates])

    def test_without_masks_every_slot_is_real(self):
        """The ranks of the vector are then the widths of the point."""
        x, _ = self.point(C=(2,))
        v = self.ragged(tucker_ranks=(5,) * 3, tt_ranks=(6,) * 4, stack=(3, 2))
        every_slot = ut3.UT3Masks(np.ones((3, 2, 5), dtype=bool), np.ones((4, 2, 6), dtype=bool))
        u = self.convert(v, x, None)
        for s in np.ndindex(3, 2):
            with self.subTest(element=s):
                assert_same_cores(vector_blocks(u, every_slot, s), [[A[s] for A in family] for family in v.coordinates])

    def test_refuses_a_vector_that_does_not_fit_the_point(self):
        """Another mode size, another rank at a Tucker edge, at a bond or at a boundary leg, or a stack that does not end with that of the point."""
        x, masks = self.point(C=(2,))
        self.convert(self.ragged(stack=(2,)), x, masks)
        for name, options in [('mode size', dict(shape=(4, 6, 4))), ('Tucker rank', dict(tucker_ranks=(2, 2, 1))), ('bond', dict(tt_ranks=(4, 3, 3, 1))),
                              ('left leg', dict(tt_ranks=(3, 2, 3, 1))), ('right leg', dict(tt_ranks=(4, 2, 3, 2))), ('stack', dict(stack=(2, 3)))]:
            with self.subTest(name), self.assertRaises(ValueError):
                self.convert(self.ragged(**{'stack': (2,), **options}), x, masks)

    def test_refuses_points_of_different_ranks(self):
        """A ragged stack has one set of ranks, so the points of the stack must have these, each of them: here the second has a lower rank at one edge."""
        v = self.ragged(stack=(2,))
        for name, ranks in [('Tucker edge', dict(tucker_ranks=np.array([[2, 2], [3, 2], [1, 1]]))),
                            ('left leg', dict(tt_ranks=np.array([[4, 3], [2, 2], [3, 3], [1, 1]]))),
                            ('bond', dict(tt_ranks=np.array([[4, 4], [2, 2], [3, 2], [1, 1]]))),
                            ('right leg', dict(tt_ranks=np.array([[4, 4], [2, 2], [3, 3], [1, 0]])))]:
            with self.subTest(name), self.assertRaises(ValueError):
                self.convert(v, *self.point(C=(2,), **ranks))

    def test_refuses_the_dual(self):
        """A vector is not a covector, although the arrays are alike."""
        with self.assertRaisesRegex(TypeError, self.convert.__name__):
            self.convert(self.dual_class(random_cores(self.rng, SHAPE, TUCKER_RANKS, TT_RANKS)), *self.point())


class TestFromT3CorewiseTangent(_FromRagged, unittest.TestCase):
    convert = staticmethod(ut3.from_t3corewisetangent)
    ragged_class, uniform_class, dual_class = t3t.T3CorewiseTangent, ut3.UT3CorewiseTangentSupercores, t3t.T3CorewiseCotangent


class TestFromT3CorewiseCotangent(_FromRagged, unittest.TestCase):
    convert = staticmethod(ut3.from_t3corewisecotangent)
    ragged_class, uniform_class, dual_class = t3t.T3CorewiseCotangent, ut3.UT3CorewiseCotangentSupercores, t3t.T3CorewiseTangent


class _ToRagged:
    """The tests of ``to_t3corewisetangent`` and ``to_t3corewisecotangent``, which differ in the classes they convert between."""

    def setUp(self):
        self.rng = np.random.default_rng(3)

    def uniform(self, cls, stack, shape=SHAPE, n=4, r=5):
        """Standard normal numbers at every slot, real or not."""
        d = len(shape)
        return cls((self.rng.standard_normal((d,) + stack + (n, 7)), self.rng.standard_normal((d,) + stack + (r, n, r))), shape)

    def test_definition(self):
        """The arrays are the entries at the real slots of the point. A stack gives nested tuples of its shape K + C, since the points can differ in rank."""
        for K, C, shape in [((), (), SHAPE), ((3,), (), SHAPE), ((), (2, 3), SHAPE), ((4,), (2, 3), SHAPE), ((3, 2), (2,), SHAPE), ((3,), (2,), (4,)),
                            ((3,), (2, 3), (1, 2, 5))]:                                 # Tucker ranks above the modes
            _, masks = random_t3(self.rng, shape, C)
            u = self.uniform(self.uniform_class, K + C, shape)
            with self.subTest(K=K, C=C, shape=shape):
                for s, v in elements(self.convert(u, masks), K + C).items():
                    self.assertIs(type(v), self.ragged_class)
                    assert_same_cores(v.coordinates, vector_blocks(u, masks, s))

    def test_without_masks_every_slot_is_real(self):
        u = self.uniform(self.uniform_class, (3, 2))
        every_slot = ut3.UT3Masks(np.ones((3, 4), dtype=bool), np.ones((4, 5), dtype=bool))
        for s, v in elements(self.convert(u, None), (3, 2)).items():
            with self.subTest(element=s):
                assert_same_cores(v.coordinates, vector_blocks(u, every_slot, s))

    def test_refuses_masks_of_another_layout(self):
        """The stack of the masks ends that of the vector, and their widths are its own."""
        _, masks = random_t3(self.rng, SHAPE, (2,))
        self.convert(self.uniform(self.uniform_class, (3, 2)), masks)
        for name, stack, widths in [('stack', (2, 3), {}), ('no stack', (), {}), ('n', (3, 2), dict(n=5)), ('r', (3, 2), dict(r=6))]:
            with self.subTest(name), self.assertRaises(ValueError):
                self.convert(self.uniform(self.uniform_class, stack, **widths), masks)

    def test_refuses_the_dual(self):
        """A vector is not a covector, although the arrays are alike."""
        _, masks = random_t3(self.rng, SHAPE)
        with self.assertRaisesRegex(TypeError, self.convert.__name__):
            self.convert(self.uniform(self.dual_class, ()), masks)


class TestToT3CorewiseTangent(_ToRagged, unittest.TestCase):
    convert = staticmethod(ut3.to_t3corewisetangent)
    ragged_class, uniform_class, dual_class = t3t.T3CorewiseTangent, ut3.UT3CorewiseTangentSupercores, ut3.UT3CorewiseCotangentSupercores


class TestToT3CorewiseCotangent(_ToRagged, unittest.TestCase):
    convert = staticmethod(ut3.to_t3corewisecotangent)
    ragged_class, uniform_class, dual_class = t3t.T3CorewiseCotangent, ut3.UT3CorewiseCotangentSupercores, ut3.UT3CorewiseTangentSupercores


class TestRaggedWithUniform(unittest.TestCase):
    def test_a_ragged_method_refuses_a_uniform_t3(self):
        """Also where a number or an array would be taken."""
        a = t3t.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1))
        x, _ = ut3.from_t3(a)
        for name, call in [('+', lambda: a + x), ('-', lambda: a - x), ('*', lambda: a * x), ('/', lambda: a / x), ('inner', lambda: a.inner(x)),
                           ('direct_sum', lambda: a.direct_sum(x)), ('t3m', lambda: a.t3m(x)), ('allclose', lambda: a.allclose(x))]:
            with self.subTest(name), self.assertRaisesRegex(TypeError, 'UT3Supercores'):
                call()


if __name__ == '__main__':
    unittest.main()
