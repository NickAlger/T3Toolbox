# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""The linear operations on uniform T3s: a tensor times numbers, its modes rescaled, the sum of two tensors, and the sum over a stack.

With ``T_ab`` the tensor at slot ``a`` of the left boundary leg and slot ``b`` of the right one:

- ``x * s``, ``x / s`` and ``-x`` are ``s T_ab``, ``T_ab / s`` and ``-T_ab``, with one number or one for each element of a stack;
- ``x.unscale_modes(scales)`` is ``T_ab[j_0, ..., j_(d-1)] * scales[0][j_0] * ... * scales[d-1][j_(d-1)]``;
- ``x.direct_sum(y)`` has the legs of ``x`` and ``y`` joined end to end, and is block diagonal in them: ``X_ab`` and ``Y_ab``, and zero between.
  ``x.direct_sum_stack(axis)`` is the same for the elements of a stack.

These hold for every ``a`` and ``b``. The tests close the legs with random vectors: two sides linear in each vector that agree there agree for every
``a`` and ``b``, with probability one.
"""
import unittest

import numpy as np

import t3toolbox.uniform as ut3
import _uniform_reference as ref
from _uniform_reference import assert_close

INPUTS = {
    'no stack':                      dict(),
    'two stack axes':                dict(stack=(2, 3)),
    'one mode':                      dict(shape=(4,), stack=(2,)),
    'two modes, a wide mode axis':   dict(shape=(4, 5), N=10),
    'a bond of rank 0 in element 0': dict(stack=(2,), tt_ranks=np.array([[2, 2], [0, 3], [3, 2], [3, 1]])),
    'single precision':              dict(stack=(2,), dtype=np.float32),
}

WRONG_SHAPE = (TypeError, ValueError)      # an array of numbers of another shape than the stack: ``x * s`` raises the one today and ``x / s`` the other


def closing_vectors(rng, x):
    """A vector for the left leg and one for the right leg of each element of the stack."""
    return rng.standard_normal((2,) + x.stack_shape + (x.r,))


def each_times(s, X):
    """``s[c] * X[c]`` for each element ``c`` of the stack; ``s`` has the shape of the stack."""
    return np.reshape(s, np.shape(s) + (1,) * (X.ndim - np.ndim(s))) * X


def joined(A, axes):
    """The vectors on the last axis of ``A`` joined end to end over ``axes``, which are counted from 0 in ``A`` itself: in a mask the mode axis is 0, and
    the stack begins at 1. The last of the axes varies fastest: vectors ``[[p, q], [s, t]]`` joined over ``(0, 1)`` are ``p, q, s, t``. So it is joined
    first, to ``[pq, st]``, and then the one before it."""
    for axis in sorted(axes, reverse=True):
        A = np.concatenate(np.moveaxis(A, axis, 0), axis=-1)
    return A


class TestMul(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def test_definition(self):
        """x * s and s * x are s[c] X[c] for each element c of the stack, in the precision of x."""
        for name, options in INPUTS.items():
            with self.subTest(name):
                x, masks = ref.random_t3(self.rng, **options)
                s = np.asarray(self.rng.standard_normal(x.stack_shape), dtype=x.tt_supercore.dtype)
                a, b = closing_vectors(self.rng, x)
                expected = each_times(s, ref.dense(x, masks, a, b))
                for y in (x * s, s * x):
                    assert_close(ref.dense(y, masks, a, b), expected)
                    self.assertEqual([A.dtype for A in y.supercores], [x.tt_supercore.dtype] * 2)

    def test_one_number(self):
        """One number multiplies every element of the stack, whatever kind of number it is. A Python number has no precision: single stays single."""
        x, masks = ref.random_t3(self.rng, stack=(2, 3), dtype=np.float32)
        X = ref.dense(x, masks)
        for name, s in [('float', -2.5), ('int', 3), ('zero', 0.0), ('numpy number', np.float32(0.5)), ('array without axes', np.array(1.5, np.float32))]:
            for y in (x * s, s * x):
                with self.subTest(name):
                    assert_close(ref.dense(y, masks), float(s) * X, scale=np.abs(X).max())
                    self.assertEqual([A.dtype for A in y.supercores], [np.float32] * 2)

    def test_refuses_what_is_not_a_number_or_one_for_each_element(self):
        """An array has the shape of the stack: one that numpy would broadcast to it is refused. A product of two tensors is not this operation."""
        x, _ = ref.random_t3(self.rng, stack=(2, 3))
        for name, s, error in [('one stack axis of two', np.ones(3), WRONG_SHAPE), ('a stack axis of size one', np.ones((2, 1)), WRONG_SHAPE),
                               ('turned', np.ones((3, 2)), WRONG_SHAPE), ('a tensor', x, TypeError), ('a list', [1.0, 2.0, 3.0], TypeError)]:
            with self.subTest(name), self.assertRaisesRegex(error, 'UT3Supercores'):
                x * s


class TestTruediv(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1)

    def test_definition(self):
        """x / s is X[c] / s[c] for each element c of the stack, in the precision of x."""
        for name, options in INPUTS.items():
            with self.subTest(name):
                x, masks = ref.random_t3(self.rng, **options)
                s = np.asarray(self.rng.uniform(0.5, 2.0, x.stack_shape), dtype=x.tt_supercore.dtype)
                a, b = closing_vectors(self.rng, x)
                y = x / s
                assert_close(ref.dense(y, masks, a, b), each_times(1 / s, ref.dense(x, masks, a, b)))
                self.assertEqual([A.dtype for A in y.supercores], [x.tt_supercore.dtype] * 2)

    def test_one_number(self):
        """One number divides every element of the stack; an integer is not divided as one. A Python number has no precision: single stays single."""
        x, masks = ref.random_t3(self.rng, stack=(2, 3), dtype=np.float32)
        for name, s in [('float', -2.5), ('int', 4), ('numpy number', np.float32(0.5)), ('array without axes', np.array(1.5, np.float32))]:
            with self.subTest(name):
                y = x / s
                assert_close(ref.dense(y, masks), ref.dense(x, masks) / float(s))
                self.assertEqual([A.dtype for A in y.supercores], [np.float32] * 2)

    def test_refuses_what_is_not_a_number_or_one_for_each_element(self):
        """An array has the shape of the stack, and a tensor is no divisor."""
        x, _ = ref.random_t3(self.rng, stack=(2, 3))
        for name, s, error in [('one stack axis of two', np.ones(3), WRONG_SHAPE), ('a stack axis of size one', np.ones((2, 1)), WRONG_SHAPE),
                               ('a tensor', x, TypeError)]:
            with self.subTest(name), self.assertRaisesRegex(error, '__truediv__'):
                x / s

    @unittest.expectedFailure   # x / s is computed as x * (1 / s), and 1 / s overflows where the quotient is an ordinary number
    def test_a_tiny_divisor(self):
        """The quotient of two tiny numbers is an ordinary one: (1e-305 x) / 1e-310 is 1e5 x."""
        x, masks = ref.random_t3(self.rng)
        with np.errstate(over='ignore', invalid='ignore'):
            y = (x * 1e-305) / 1e-310
            Y = ref.dense(y, masks)
        assert_close(Y, 1e5 * ref.dense(x, masks))


class TestNeg(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(2)

    def test_definition(self):
        """-x is -X, in the precision of x. A sign in every TT core would be wrong for an even number of modes."""
        for name, options in INPUTS.items():
            with self.subTest(name):
                x, masks = ref.random_t3(self.rng, **options)
                a, b = closing_vectors(self.rng, x)
                y = -x
                assert_close(ref.dense(y, masks, a, b), -ref.dense(x, masks, a, b))
                self.assertEqual([A.dtype for A in y.supercores], [x.tt_supercore.dtype] * 2)



class TestWhatScalingKeeps(unittest.TestCase):
    """A property of x that x * s, x / s and -x all have."""
    def setUp(self):
        self.rng = np.random.default_rng(8)

    def scaled(self, x):
        s = np.array([2.0, -0.5])                                               # one for each element of a stack of two
        return [('x * number', x * -3.0), ('x * array', x * s), ('x / array', x / s), ('-x', -x)]

    def test_orthogonal_toward_the_last_core(self):
        """If every core of x but the last TT core is orthonormal, so are they after the scaling."""
        x, masks = ref.random_t3(self.rng, stack=(2,), tucker_ranks=2, tt_ranks=[2, 3, 2, 3])
        for name, y in self.scaled(ref.orthogonal_t3(x, masks, toward=2)):
            for c in range(2):
                with self.subTest(name, c=c):
                    tucker_cores, tt_cores = ref.real_blocks(y, masks, (c,))
                    for B in tucker_cores:
                        assert_close(B @ B.T, np.eye(2))
                    for G in tt_cores[:-1]:
                        assert_close(np.einsum('anb,anc->bc', G, G), np.eye(G.shape[-1]))

    def test_tied_factors(self):
        """If modes 0 and 2 of x have one Tucker factor, so do they after the scaling. A sign in one Tucker core would untie them, in the right tensor."""
        x, masks = ref.random_t3(self.rng, shape=(5, 4, 5), stack=(2,), junk=1.0)
        x, masks = ref.tied(x, masks, (0, 1, 0))
        for name, y in self.scaled(x):
            for c in range(2):
                with self.subTest(name, c=c):
                    tucker_cores, _ = ref.real_blocks(y, masks, (c,))
                    assert_close(tucker_cores[2], tucker_cores[0])


class TestUnscaleModes(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(3)

    def packed_scales(self, x):
        """Random scales for each mode, with junk past the mode sizes."""
        array = self.rng.standard_normal((x.d, x.N))
        for i, N_i in enumerate(x.shape):
            array[i, N_i:] *= 1e3
        return ut3.PackedVectors(array.astype(x.tt_supercore.dtype), x.shape)

    def test_definition(self):
        """Entry (j_0, ..., j_(d-1)) of every element is multiplied by scales[0][j_0] * ... * scales[d-1][j_(d-1)], in the precision of x."""
        for name, options in INPUTS.items():
            with self.subTest(name):
                x, masks = ref.random_t3(self.rng, **options)
                scales = self.packed_scales(x)
                a, b = closing_vectors(self.rng, x)
                y = x.unscale_modes(scales)
                factor = 1.0
                for i, N_i in enumerate(x.shape):
                    factor = np.multiply.outer(factor, scales.array[i, :N_i])
                assert_close(ref.dense(y, masks, a, b), factor * ref.dense(x, masks, a, b))
                self.assertEqual([A.dtype for A in y.supercores], [x.tt_supercore.dtype] * 2)

    def test_refuses_scales_of_another_layout(self):
        """The scales are packed vectors, one for each mode, of the mode sizes and the width of x."""
        x, _ = ref.random_t3(self.rng)                                          # shape (4, 5, 6)
        for name, scales, error in [('mode sizes', ut3.PackedVectors(np.ones((3, x.N)), (4, 5, 5)), ValueError),
                                    ('width', ut3.PackedVectors(np.ones((3, x.N + 1)), (4, 5, 6)), ValueError),
                                    ('number of modes', ut3.PackedVectors(np.ones((2, x.N)), (4, 5)), ValueError),
                                    ('a stack of scales', ut3.PackedVectors(np.ones((3, 2, x.N)), (4, 5, 6)), ValueError),
                                    ('a plain array', np.ones((3, x.N)), TypeError)]:
            with self.subTest(name), self.assertRaisesRegex(error, 'scales'):
                x.unscale_modes(scales)


class TestDirectSum(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(4)

    def test_definition(self):
        """Closed with (a_x, a_y) and (b_x, b_y), and read through the joined masks, x.direct_sum(y) is X closed with a_x, b_x plus Y closed with a_y, b_y.
        The ranks and all padded widths of x and y differ. The mode axis is as wide as the wider of the two."""
        for name, options in INPUTS.items():
            with self.subTest(name):
                x, x_masks = ref.random_t3(self.rng, **options)
                y, y_masks = ref.random_t3(self.rng, x.shape, x.stack_shape, n=3, r=6, N=9, legs=(3, 1), dtype=x.tt_supercore.dtype)
                a_x, b_x = closing_vectors(self.rng, x)
                a_y, b_y = closing_vectors(self.rng, y)
                z = x.direct_sum(y)
                z_masks = ut3.UT3Masks(*(np.concatenate(pair, axis=-1) for pair in zip(x_masks.data, y_masks.data)))
                Z = ref.dense(z, z_masks, np.concatenate([a_x, a_y], axis=-1), np.concatenate([b_x, b_y], axis=-1))
                assert_close(Z, ref.dense(x, x_masks, a_x, b_x) + ref.dense(y, y_masks, a_y, b_y))
                self.assertEqual(z.N, max(x.N, y.N))
                self.assertEqual([A.dtype for A in z.supercores], [x.tt_supercore.dtype] * 2)

    def test_refuses_what_does_not_fit(self):
        """Tensors of two shapes, of two numbers of modes, and stacks of two shapes, also where numpy would broadcast."""
        x, _ = ref.random_t3(self.rng, stack=(2,), N=8)
        for name, options in [('shape', dict(shape=(4, 5, 7), stack=(2,))), ('number of modes', dict(shape=(4, 5), stack=(2,))),
                              ('stack', dict(stack=(3,))), ('a stack of one', dict(stack=(1,))), ('no stack', dict())]:
            y, _ = ref.random_t3(self.rng, N=8, **options)
            with self.subTest(name), self.assertRaisesRegex(ValueError, 'direct_sum'):
                x.direct_sum(y)


# The stack (2, 3, 4) summed over some of its axes: axis=, and the axes it names
AXES = {
    'the whole stack':        (None, (0, 1, 2)),
    'first axis':             (0, (0,)),
    'middle axis':            (1, (1,)),
    'last, from the end':     (-1, (2,)),
    'two axes':               ((0, 2), (0, 2)),
    'two axes, turned':       ((-1, 1), (1, 2)),
    'no axis':                ((), ()),
}


class TestDirectSumStack(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(5)

    def check(self, x, masks, axis, axes):
        """Closed with the vectors of the elements joined end to end, and read through the joined masks: the sum over ``axes`` of the elements, each
        closed with its own vectors."""
        a, b = closing_vectors(self.rng, x)
        y = x.direct_sum_stack(axis)
        y_masks = ut3.UT3Masks(*(joined(m, [1 + k for k in axes]) for m in masks.data))
        assert_close(ref.dense(y, y_masks, joined(a, axes), joined(b, axes)), ref.dense(x, masks, a, b).sum(axis=axes))
        self.assertEqual(y.N, x.N)
        self.assertEqual([A.dtype for A in y.supercores], [x.tt_supercore.dtype] * 2)

    def test_definition(self):
        """The sum over the whole stack; without a stack, the tensor itself."""
        for name, options in INPUTS.items():
            with self.subTest(name):
                x, masks = ref.random_t3(self.rng, **options)
                self.check(x, masks, None, tuple(range(len(x.stack_shape))))

    def test_axes(self):
        """The sum over the axes given, one or more, counted from either end and in any order; the rest of the stack is kept."""
        x, masks = ref.random_t3(self.rng, shape=(3, 2), stack=(2, 3, 4), n=3, r=4)
        for name, (axis, axes) in AXES.items():
            with self.subTest(name):
                self.check(x, masks, axis, axes)

    def test_refuses_an_axis_that_is_not_there(self):
        """The axes are those of the stack; the mode axis and the cores' own axes are none."""
        x, _ = ref.random_t3(self.rng, stack=(2, 3))
        for axis in (2, -3, (0, 2)):
            with self.subTest(axis=axis), self.assertRaisesRegex(ValueError, 'axis'):
                x.direct_sum_stack(axis)

    @unittest.expectedFailure   # 1.5 is read as 1, 0.7 as 0, and an axis given twice is summed once
    def test_refuses_a_fraction_and_an_axis_given_twice(self):
        """An axis is an integer, and is given once."""
        x, _ = ref.random_t3(self.rng, stack=(2, 3))
        for axis in (1.5, 0.7, (0, 0)):
            with self.assertRaises((TypeError, ValueError)):
                x.direct_sum_stack(axis)


class TestMasksDirectSum(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(6)

    def test_definition(self):
        """On every edge of every element the mask of x, then that of y."""
        for name in ('no stack', 'two stack axes', 'a bond of rank 0 in element 0'):
            with self.subTest(name):
                x, x_masks = ref.random_t3(self.rng, **INPUTS[name])
                _, y_masks = ref.random_t3(self.rng, x.shape, x.stack_shape, n=3, r=6, legs=(3, 1))
                z_masks = x_masks.direct_sum(y_masks)
                np.testing.assert_array_equal(z_masks.tucker_edge_mask, np.concatenate([x_masks.tucker_edge_mask, y_masks.tucker_edge_mask], axis=-1))
                np.testing.assert_array_equal(z_masks.tt_edge_mask, np.concatenate([x_masks.tt_edge_mask, y_masks.tt_edge_mask], axis=-1))

    def test_refuses_what_does_not_fit(self):
        """Masks for two numbers of modes, and for stacks of two shapes."""
        _, x_masks = ref.random_t3(self.rng, stack=(2,))
        for name, options in [('number of modes', dict(shape=(4, 5), stack=(2,))), ('stack', dict(stack=(3,))), ('a stack of one', dict(stack=(1,))),
                              ('no stack', dict())]:
            _, y_masks = ref.random_t3(self.rng, **options)
            with self.subTest(name), self.assertRaisesRegex(ValueError, 'direct_sum'):
                x_masks.direct_sum(y_masks)


class TestMasksDirectSumStack(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(7)

    def check(self, masks, axis, axes):
        summed = masks.direct_sum_stack(axis)
        np.testing.assert_array_equal(summed.tucker_edge_mask, joined(masks.tucker_edge_mask, [1 + k for k in axes]))
        np.testing.assert_array_equal(summed.tt_edge_mask, joined(masks.tt_edge_mask, [1 + k for k in axes]))

    def test_definition(self):
        """On every edge the masks of the elements summed, end to end, the last axis summed varying fastest; the rest of the stack is kept."""
        _, masks = ref.random_t3(self.rng, stack=(2, 3, 4))
        for name, (axis, axes) in AXES.items():
            with self.subTest(name):
                self.check(masks, axis, axes)

    def test_without_a_stack(self):
        """There is one element, and the masks stay."""
        _, masks = ref.random_t3(self.rng)
        self.check(masks, None, ())

    def test_refuses_an_axis_that_is_not_there(self):
        """The axes are those of the stack."""
        _, masks = ref.random_t3(self.rng, stack=(2, 3))
        for axis in (2, -3, (0, 2)):
            with self.subTest(axis=axis), self.assertRaisesRegex(ValueError, 'axis'):
                masks.direct_sum_stack(axis)

    @unittest.expectedFailure   # 1.5 is read as 1, 0.7 as 0, and an axis given twice is summed once
    def test_refuses_a_fraction_and_an_axis_given_twice(self):
        """An axis is an integer, and is given once."""
        _, masks = ref.random_t3(self.rng, stack=(2, 3))
        for axis in (1.5, 0.7, (0, 0)):
            with self.assertRaises((TypeError, ValueError)):
                masks.direct_sum_stack(axis)


if __name__ == '__main__':
    unittest.main()
