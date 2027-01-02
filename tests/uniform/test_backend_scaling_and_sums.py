# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""The backend's linear operations on uniform T3s: scaling by numbers, unscaling the modes, the direct sum of two and that over a stack.

The functions of supercores take no masks and no mode sizes, so every entry of the arrays is real, and the tensor has mode size ``N`` in every mode.
With ``T_ab`` that tensor at slot ``a`` of the left boundary leg and slot ``b`` of the right one:

- ``ut3_scale`` is ``s T_ab``, with one number or one for each element of a stack;
- ``ut3_unscale_modes`` is ``T_ab[j_0, ..., j_(d-1)] * scales[0, j_0] * ... * scales[d-1, j_(d-1)]``;
- ``ut3_direct_sum`` has the two legs joined end to end, and is block diagonal in them; ``ut3_direct_sum_stack`` is the same for the elements of a stack.

As in the frontend's tests, the legs are closed with random vectors, which shows the claim for every ``a`` and ``b``.

The functions of masks join them end to end.
"""
import unittest

import numpy as np

import t3toolbox.uniform as ut3
import _uniform_reference as ref
from _uniform_reference import assert_close
from t3toolbox.backend.algebra.ut3_linalg import ut3_direct_sum, ut3_direct_sum_stack, ut3_kronecker, ut3_scale
from t3toolbox.backend.algebra.ut3_masking import ut3_direct_sum_masks, ut3_direct_sum_stack_masks, ut3_kronecker_masks
from t3toolbox.backend.sampling.data_preparation import ut3_unscale_modes

INPUTS = {
    'no stack':       dict(),
    'two stack axes': dict(stack=(2, 3)),
    'one mode':       dict(d=1, stack=(2,)),
}

# The stack (2, 3, 4) summed over some of its axes: axis=, and the axes it names
AXES = {
    'the whole stack':    (None, (0, 1, 2)),
    'first axis':         (0, (0,)),
    'middle axis':        (1, (1,)),
    'last, from the end': (-1, (2,)),
    'two axes, turned':   ((2, 0), (0, 2)),
    'no axis':            ((), ()),
}


def random_cores(rng, d=3, stack=(), n=3, N=4, r=5):
    """``(tucker_supercore, tt_supercore)`` of shapes ``(d,) + stack + (n, N)`` and ``(d,) + stack + (r, n, r)``."""
    return rng.standard_normal((d,) + stack + (n, N)), rng.standard_normal((d,) + stack + (r, n, r))


def random_edge_masks(rng, d=3, stack=(), n=3, r=5):
    """``(tucker_edge_mask, tt_edge_mask)`` of shapes ``(d,) + stack + (n,)`` and ``(d+1,) + stack + (r,)``, with gaps."""
    return ref.random_masks(rng, d, stack, n), ref.random_masks(rng, d + 1, stack, r)


def dense(cores, left, right, masks=None):
    """The tensors of the stack with the legs closed by ``left`` and ``right``: every entry of the cores is real, or the slots that ``masks`` select."""
    d, N = cores[0].shape[0], cores[0].shape[-1]
    return ref.dense(ut3.UT3Supercores(*cores, (N,) * d), None if masks is None else ut3.UT3Masks(*masks), left, right)


def closing_vectors(rng, cores):
    """A vector for the left leg and one for the right leg of each element of the stack."""
    return rng.standard_normal((2,) + cores[1].shape[1:-3] + cores[1].shape[-1:])


def joined(A, axes):
    """The vectors on the last axis of ``A`` joined end to end over ``axes``, which are counted from 0 in ``A`` itself: in a mask the mode axis is 0, and
    the stack begins at 1. The last of the axes varies fastest: vectors ``[[p, q], [s, t]]`` joined over ``(0, 1)`` are ``p, q, s, t``. So it is joined
    first, to ``[pq, st]``, and then the one before it."""
    for axis in sorted(axes, reverse=True):
        A = np.concatenate(np.moveaxis(A, axis, 0), axis=-1)
    return A


class TestUt3Scale(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def test_definition(self):
        """s[c] X[c] for each element c of the stack."""
        for name, options in INPUTS.items():
            with self.subTest(name):
                cores = random_cores(self.rng, **options)
                a, b = closing_vectors(self.rng, cores)
                X = dense(cores, a, b)
                s = self.rng.standard_normal(a.shape[:-1])
                scaled = ut3_scale(cores, s)
                assert_close(dense(scaled, a, b), s.reshape(s.shape + (1,) * (X.ndim - s.ndim)) * X)

    def test_one_number(self):
        """One number multiplies every element of the stack."""
        cores = random_cores(self.rng, stack=(2, 3))
        a, b = closing_vectors(self.rng, cores)
        X = dense(cores, a, b)
        for name, s in [('float', -2.5), ('zero', 0.0), ('array without axes', np.array(1.5))]:
            with self.subTest(name):
                scaled = ut3_scale(cores, s)
                assert_close(dense(scaled, a, b), float(s) * X, scale=np.abs(X).max())

    def test_only_the_last_tt_core_changes(self):
        """So what is orthogonal toward it stays so, and tied Tucker factors stay tied."""
        B, G = random_cores(self.rng, stack=(2,))
        for name, s in [('one number', -3.0), ('one for each element', np.array([2.0, -0.5]))]:
            with self.subTest(name):
                B_new, G_new = ut3_scale((B, G), s)
                assert_close(B_new, B)
                assert_close(G_new[:-1], G[:-1])

    def test_refuses_numbers_that_are_not_one_for_each_element(self):
        """An array has the shape of the stack; one that numpy would broadcast to it is refused."""
        cores = random_cores(self.rng, stack=(2, 3))
        for shape in [(3,), (2, 1), (3, 2)]:
            with self.subTest(shape=shape), self.assertRaisesRegex(ValueError, 'ut3_scale'):
                ut3_scale(cores, np.ones(shape))


class TestUt3UnscaleModes(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1)

    def test_definition(self):
        """Entry (j_0, ..., j_(d-1)) of every element times scales[0, j_0] * ... * scales[d-1, j_(d-1)]. The TT cores stay."""
        for name, options in INPUTS.items():
            with self.subTest(name):
                cores = random_cores(self.rng, **options)
                d, N = cores[0].shape[0], cores[0].shape[-1]
                scales = self.rng.standard_normal((d, N))
                a, b = closing_vectors(self.rng, cores)
                unscaled = ut3_unscale_modes(cores, scales)
                factor = 1.0
                for scales_i in scales:
                    factor = np.multiply.outer(factor, scales_i)
                assert_close(dense(unscaled, a, b), factor * dense(cores, a, b))
                assert_close(unscaled[1], cores[1])

    def test_refuses_what_does_not_fit(self):
        """The scales are one array (d, N), and the cores two supercores that fit together."""
        B, G = random_cores(self.rng)                                           # d = 3, N = 4
        for name, cores, scales, error in [('another width', (B, G), np.ones((3, 5)), ValueError),
                                           ('one for all modes', (B, G), np.ones((1, 4)), ValueError),
                                           ('a stack of scales', (B, G), np.ones((3, 2, 4)), ValueError),
                                           ('a list of scales', (B, G), [np.ones(4)] * 3, TypeError),
                                           ('ragged cores', (tuple(B), tuple(G)), np.ones((3, 4)), TypeError),
                                           ('cores of two Tucker widths', (B[:, 1:], G), np.ones((3, 4)), ValueError)]:
            with self.subTest(name), self.assertRaisesRegex(error, 'unscale_modes'):
                ut3_unscale_modes(cores, scales)


class TestUt3DirectSum(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(2)

    def test_definition(self):
        """Closed with (a_x, a_y) and (b_x, b_y), it is X closed with a_x, b_x plus Y closed with a_y, b_y. The widths n and r of x and y differ."""
        for name, options in INPUTS.items():
            with self.subTest(name):
                x, y = random_cores(self.rng, **options), random_cores(self.rng, **options, n=2, r=3)
                a_x, b_x = closing_vectors(self.rng, x)
                a_y, b_y = closing_vectors(self.rng, y)
                z = ut3_direct_sum(x, y)
                Z = dense(z, np.concatenate([a_x, a_y], axis=-1), np.concatenate([b_x, b_y], axis=-1))
                assert_close(Z, dense(x, a_x, b_x) + dense(y, a_y, b_y))

    def test_the_slots_of_x_come_first(self):
        """On every edge, those inside the chain too. So the definition holds too with x and y read through masks, here random ones, and the sum
        through these joined."""
        x, y = random_cores(self.rng, stack=(2,)), random_cores(self.rng, stack=(2,), n=2, r=3)
        x_masks, y_masks = random_edge_masks(self.rng, stack=(2,)), random_edge_masks(self.rng, stack=(2,), n=2, r=3)
        a_x, b_x = closing_vectors(self.rng, x)
        a_y, b_y = closing_vectors(self.rng, y)
        z_masks = [np.concatenate(pair, axis=-1) for pair in zip(x_masks, y_masks)]
        Z = dense(ut3_direct_sum(x, y), np.concatenate([a_x, a_y], axis=-1), np.concatenate([b_x, b_y], axis=-1), z_masks)
        assert_close(Z, dense(x, a_x, b_x, x_masks) + dense(y, a_y, b_y, y_masks))

    def test_refuses_what_does_not_fit(self):
        """Two mode widths, two numbers of modes, and stacks of two shapes, also where numpy would broadcast."""
        x = random_cores(self.rng, stack=(2,))
        for name, options in [('N', dict(stack=(2,), N=6)), ('d', dict(stack=(2,), d=2)), ('stack', dict(stack=(3,))),
                              ('a stack of one', dict(stack=(1,))), ('no stack', dict())]:
            with self.subTest(name), self.assertRaisesRegex(ValueError, 'ut3_direct_sum'):
                ut3_direct_sum(x, random_cores(self.rng, **options))


class TestUt3Kronecker(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(6)

    def test_definition(self):
        """Closed with the Kronecker products of the closing vectors, it is the elementwise product of x and y, each closed with its own. So too with x and y read
        through masks, and the product through their Kronecker products: that is which slots belong together. The widths n and r of x and y differ."""
        kron = lambda u, v: (u[..., :, None] * v[..., None, :]).reshape(u.shape[:-1] + (-1,))
        for name, options in INPUTS.items():
            x, y = random_cores(self.rng, **options), random_cores(self.rng, **options, n=2, r=3)
            a_x, b_x = closing_vectors(self.rng, x)
            a_y, b_y = closing_vectors(self.rng, y)
            z = ut3_kronecker(x, y)
            with self.subTest(name):
                assert_close(dense(z, kron(a_x, a_y), kron(b_x, b_y)), dense(x, a_x, b_x) * dense(y, a_y, b_y))
            with self.subTest(name, masks=True):
                d, stack = len(x[0]), x[0].shape[1:-2]
                x_masks = random_edge_masks(self.rng, d=d, stack=stack, n=x[1].shape[-2], r=x[1].shape[-1])
                y_masks = random_edge_masks(self.rng, d=d, stack=stack, n=2, r=3)
                z_masks = [kron(mx, my) for mx, my in zip(x_masks, y_masks)]
                for m, expected in zip(ut3_kronecker_masks(x_masks, y_masks), z_masks):
                    np.testing.assert_array_equal(m, expected)
                product = dense(x, a_x, b_x, x_masks) * dense(y, a_y, b_y, y_masks)
                assert_close(dense(z, kron(a_x, a_y), kron(b_x, b_y), z_masks), product, scale=np.max(np.abs(dense(x, a_x, b_x) * dense(y, a_y, b_y))))

    def test_refuses_what_does_not_fit(self):
        """Two mode widths, two numbers of modes, and stacks of two shapes, also where numpy would broadcast; of masks the last two."""
        x, x_masks = random_cores(self.rng, stack=(2,)), random_edge_masks(self.rng, stack=(2,))
        for name, options in [('N', dict(stack=(2,), N=6)), ('d', dict(stack=(2,), d=2)), ('stack', dict(stack=(3,))),
                              ('a stack of one', dict(stack=(1,))), ('no stack', dict())]:
            with self.subTest(name), self.assertRaisesRegex(ValueError, 'ut3_kronecker'):
                ut3_kronecker(x, random_cores(self.rng, **options))
            if name != 'N':
                with self.subTest(name, of='masks'), self.assertRaisesRegex(ValueError, 'ut3_kronecker_masks'):
                    ut3_kronecker_masks(x_masks, random_edge_masks(self.rng, **options))


class TestUt3DirectSumStack(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(3)

    def check(self, cores, axis, axes):
        """Closed with the vectors of the elements joined end to end: the sum over ``axes`` of the elements, each closed with its own vectors."""
        a, b = closing_vectors(self.rng, cores)
        summed = ut3_direct_sum_stack(cores, axis)
        assert_close(dense(summed, joined(a, axes), joined(b, axes)), dense(cores, a, b).sum(axis=axes))

    def test_definition(self):
        """The sum over the whole stack; without a stack, the tensor itself."""
        for name, options in INPUTS.items():
            with self.subTest(name):
                cores = random_cores(self.rng, **options)
                self.check(cores, None, tuple(range(cores[0].ndim - 3)))

    def test_axes(self):
        """The sum over the axes given, one or more, counted from either end and in any order; the rest of the stack is kept."""
        cores = random_cores(self.rng, d=2, stack=(2, 3, 4), n=2, N=3, r=3)
        for name, (axis, axes) in AXES.items():
            with self.subTest(name):
                self.check(cores, axis, axes)

    def test_the_order_of_the_slots(self):
        """On every edge the slots of the elements stand in the order of the summed axes, the last fastest. So the definition holds too with the
        elements read through masks, here random ones, and the sum through these joined."""
        cores, masks = random_cores(self.rng, d=2, stack=(2, 3)), random_edge_masks(self.rng, d=2, stack=(2, 3))
        a, b = closing_vectors(self.rng, cores)
        for name, axis, axes in [('the whole stack', None, (0, 1)), ('first axis', 0, (0,))]:
            with self.subTest(name):
                Y = dense(ut3_direct_sum_stack(cores, axis), joined(a, axes), joined(b, axes), [joined(m, [1 + k for k in axes]) for m in masks])
                assert_close(Y, dense(cores, a, b, masks).sum(axis=axes))

    def test_refuses_an_axis_that_is_not_there(self):
        """The axes are those of the stack; the mode axis and the cores' own axes are none."""
        cores = random_cores(self.rng, stack=(2, 3))
        for axis in (2, -3, (0, 2)):
            with self.subTest(axis=axis), self.assertRaisesRegex(ValueError, 'ut3_direct_sum_stack'):
                ut3_direct_sum_stack(cores, axis)

    def test_refuses_an_axis_given_twice(self):
        """Also where it is counted once from each end."""
        cores = random_cores(self.rng, stack=(2, 3))
        for axis in ((0, 0), (0, -2)):
            with self.subTest(axis=axis), self.assertRaisesRegex(ValueError, 'axis'):
                ut3_direct_sum_stack(cores, axis)

    def test_refuses_a_fraction(self):
        """An axis is an integer."""
        cores = random_cores(self.rng, stack=(2, 3))
        for axis in (1.5, 0.7):
            with self.assertRaises((TypeError, ValueError)):
                ut3_direct_sum_stack(cores, axis)


class TestUt3DirectSumMasks(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(4)

    def test_definition(self):
        """On every edge of every element the mask of x, then that of y; an edge of rank 0 stays one."""
        for stack in [(), (2, 3)]:
            with self.subTest(stack=stack):
                x, y = random_edge_masks(self.rng, stack=stack), random_edge_masks(self.rng, stack=stack, n=4, r=2)
                x[0][0], x[1][1] = False, False                                 # a Tucker edge and a bond of rank 0
                tucker_edge_mask, tt_edge_mask = ut3_direct_sum_masks(x, y)
                np.testing.assert_array_equal(tucker_edge_mask, np.concatenate([x[0], y[0]], axis=-1))
                np.testing.assert_array_equal(tt_edge_mask, np.concatenate([x[1], y[1]], axis=-1))
                self.assertEqual((tucker_edge_mask.dtype, tt_edge_mask.dtype), (bool, bool))

    def test_refuses_what_does_not_fit(self):
        """Masks for two numbers of modes, and for stacks of two shapes."""
        x = random_edge_masks(self.rng, stack=(2,))
        for name, options in [('d', dict(d=2, stack=(2,))), ('stack', dict(stack=(3,))), ('no stack', dict())]:
            with self.subTest(name), self.assertRaisesRegex(ValueError, 'ut3_direct_sum_masks'):
                ut3_direct_sum_masks(x, random_edge_masks(self.rng, **options))


class TestUt3DirectSumStackMasks(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(5)

    def check(self, masks, axis, axes):
        tucker_edge_mask, tt_edge_mask = ut3_direct_sum_stack_masks(masks, axis)
        np.testing.assert_array_equal(tucker_edge_mask, joined(masks[0], [1 + k for k in axes]))
        np.testing.assert_array_equal(tt_edge_mask, joined(masks[1], [1 + k for k in axes]))
        self.assertEqual((tucker_edge_mask.dtype, tt_edge_mask.dtype), (bool, bool))

    def test_definition(self):
        """On every edge the masks of the elements summed, end to end, the last axis summed varying fastest; the rest of the stack is kept."""
        masks = random_edge_masks(self.rng, stack=(2, 3, 4))
        for name, (axis, axes) in AXES.items():
            with self.subTest(name):
                self.check(masks, axis, axes)

    def test_without_a_stack(self):
        """There is one element, and the masks stay."""
        self.check(random_edge_masks(self.rng), None, ())

    def test_refuses_an_axis_that_is_not_there(self):
        """The axes are those of the stack."""
        masks = random_edge_masks(self.rng, stack=(2, 3))
        for axis in (2, -3, (0, 2)):
            with self.subTest(axis=axis), self.assertRaisesRegex(ValueError, 'ut3_direct_sum_stack_masks'):
                ut3_direct_sum_stack_masks(masks, axis)

    def test_refuses_an_axis_given_twice(self):
        """Also where it is counted once from each end."""
        masks = random_edge_masks(self.rng, stack=(2, 3))
        for axis in ((0, 0), (0, -2)):
            with self.subTest(axis=axis), self.assertRaisesRegex(ValueError, 'axis'):
                ut3_direct_sum_stack_masks(masks, axis)

    def test_refuses_a_fraction(self):
        """An axis is an integer."""
        masks = random_edge_masks(self.rng, stack=(2, 3))
        for axis in (1.5, 0.7):
            with self.assertRaises((TypeError, ValueError)):
                ut3_direct_sum_stack_masks(masks, axis)


if __name__ == '__main__':
    unittest.main()
