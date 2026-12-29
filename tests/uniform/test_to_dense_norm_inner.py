# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""The dense tensor of a uniform T3, the norm of one, and the inner product of two.

With ``T_ab`` the tensor at slot ``a`` of the left boundary leg and slot ``b`` of the right one, zero where a slot is not real:

- ``to_dense`` is ``sum_ab u_a T_ab v_b``, or keeps ``a`` or ``b`` as an axis over the real slots;
- ``norm`` is the root of the sum of the squares of that array;
- ``inner`` is ``sum_abpq L_ap R_bq <X_ab, Y_pq>``.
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
    'Tucker ranks above the modes':  dict(shape=(3, 2, 4), n=7, tucker_ranks=6),
    'a bond of rank 0 in element 0': dict(stack=(2,), tt_ranks=np.array([[2, 2], [0, 3], [3, 2], [3, 1]])),
    'single precision':              dict(stack=(2,), dtype=np.float32),
}

UNEVEN_LEGS = np.array([[2, 3], [3, 2], [2, 4], [4, 1]])      # tt_ranks for a stack of two whose elements have legs of different ranks


def is_open(boundary):
    return isinstance(boundary, str) and boundary == 'open'


def dense(x, masks, left='ones', right='ones'):
    """The reference's dense tensor, where an open leg is an axis over all ``r`` slots: slot ``k`` is the leg closed with the unit vector ``e_k``."""
    if is_open(left):
        return np.stack([dense(x, masks, e, right) for e in np.eye(x.r)], axis=len(x.stack_shape))
    if is_open(right):
        return np.stack([ref.dense(x, masks, left, e) for e in np.eye(x.r)], axis=-1)
    return ref.dense(x, masks, left, right)


def dense_norm(T, stack):
    return np.sqrt(np.sum(T ** 2, axis=tuple(range(len(stack), T.ndim))))


def nearly_cancelling(delta):
    """``delta * outer(u, v)`` with ``|u| = |v| = 1``, stored as the difference of two tensors of norm about 1: ``outer(u, (1 + delta) v) - outer(u, v)``."""
    u, v = np.array([0.6, 0.0, 0.8]), np.array([0.0, 0.8, -0.6])
    G = np.zeros((2, 2, 3, 2))
    G[0, 0] = np.stack([u, -u], axis=-1)
    G[1, :, :, 0] = np.stack([(1 + delta) * v, v])
    return ut3.UT3Supercores(np.stack([np.eye(3), np.eye(3)]), G, (3, 3))


def scaled(x, factors):
    """``x`` with TT core ``i`` multiplied by ``factors[i]``, a number or one for each element of the stack."""
    G = np.stack([G_i * np.reshape(s, np.shape(s) + (1, 1, 1)) for G_i, s in zip(x.tt_supercore, factors)])
    return ut3.UT3Supercores(x.tucker_supercore, G.astype(x.tt_supercore.dtype), x.shape)


class TestToDense(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def test_definition(self):
        """to_dense(x) is the contraction of the real blocks, in the precision of x."""
        for name, options in INPUTS.items():
            with self.subTest(name):
                x, masks = ref.random_t3(self.rng, **options)
                X = ut3.to_dense(x, masks)
                assert_close(X, ref.dense(x, masks))
                self.assertEqual(X.dtype, x.tt_supercore.dtype)

    def test_boundary_legs(self):
        """Each leg is closed with ones, or with a vector, one for all elements or one for each."""
        x, masks = ref.random_t3(self.rng, stack=(2,), tt_ranks=UNEVEN_LEGS)
        a, a_C = self.rng.standard_normal(x.r), self.rng.standard_normal((2, x.r))
        for name, left, right in [('left vector', a, 'ones'), ('right vector', 'ones', a), ('a vector for each element', a_C, 2 * a_C)]:
            with self.subTest(name):
                assert_close(ut3.to_dense(x, masks, left, right), dense(x, masks, left, right))

    def test_open_legs(self):
        """An open leg is an axis over the leg's real slots, in the order of the slots: the left one before the modes, the right one after them."""
        x, masks = ref.random_t3(self.rng, legs=(2, 3))
        a = self.rng.standard_normal(x.r)
        for name, left, right in [('left open', 'open', a), ('right open', a, 'open'), ('both open', 'open', 'open')]:
            with self.subTest(name):
                assert_close(ut3.to_dense(x, masks, left, right), ref.dense_element(x, masks, (), left, right))

    def test_refuses_a_stack_with_an_open_leg(self):
        """The legs of the elements of a stack can differ in rank, so a stack with an open leg has no dense array."""
        x, masks = ref.random_t3(self.rng, stack=(2,))
        for left, right in [('open', 'ones'), ('ones', 'open')]:
            with self.subTest(left=left, right=right), self.assertRaisesRegex(ValueError, 'to_dense'):
                ut3.to_dense(x, masks, left, right)

    def test_without_masks_every_slot_is_real(self):
        """masks=None: the contraction of the whole supercores."""
        x, _ = ref.random_t3(self.rng, stack=(2,), junk=1.0)
        assert_close(ut3.to_dense(x, None), ref.dense(x, None))

    def test_refuses_a_vector_of_another_width(self):
        """A closing vector has an entry for each of the r slots, real or not; as many as the leg has real slots do not do."""
        x, masks = ref.random_t3(self.rng, legs=(2, 3))
        with self.assertRaisesRegex(ValueError, 'left'):
            ut3.to_dense(x, masks, np.ones(2))
        with self.assertRaisesRegex(ValueError, 'right'):
            ut3.to_dense(x, masks, 'ones', np.ones(3))


class TestNorm(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1)

    def test_definition(self):
        """norm(x) = |to_dense(x)| for each element of the stack, by either algorithm, in the precision of x."""
        for name, options in INPUTS.items():
            x, masks = ref.random_t3(self.rng, **options)
            for orthogonalize in (True, False):
                with self.subTest(name, use_orthogonalization=orthogonalize):
                    value = ut3.norm(x, masks, use_orthogonalization=orthogonalize)
                    assert_close(value, dense_norm(ref.dense(x, masks), x.stack_shape))
                    self.assertEqual(value.dtype, x.tt_supercore.dtype)

    def test_boundary_legs(self):
        """The norm of the tensor whose legs are closed or open as given; an open leg is one more axis."""
        x, masks = ref.random_t3(self.rng, stack=(2,), tt_ranks=UNEVEN_LEGS)
        a, a_C = self.rng.standard_normal(x.r), self.rng.standard_normal((2, x.r))
        for name, left, right in [('left vector', a, 'ones'), ('right vector for each element', 'ones', a_C),
                                  ('left open', 'open', a), ('right open', a_C, 'open'), ('both open', 'open', 'open')]:
            expected = dense_norm(dense(x, masks, left, right), (2,))
            for orthogonalize in (True, False):
                with self.subTest(name, use_orthogonalization=orthogonalize):
                    assert_close(ut3.norm(x, masks, left, right, use_orthogonalization=orthogonalize), expected)

    def test_without_masks_every_slot_is_real(self):
        """masks=None: the norm of the whole supercores' tensor."""
        x, _ = ref.random_t3(self.rng, stack=(2,), junk=1.0)
        assert_close(ut3.norm(x, None), dense_norm(ref.dense(x, None), (2,)))

    def test_accurate_under_cancellation(self):
        """By default the error is of the order eps |A| when x = A - B is small. The root of <x, x> has error sqrt(eps) |A|, here larger than x."""
        x = nearly_cancelling(1e-10)
        assert_close(ut3.norm(x, None), 1e-10, rtol=1e-4)             # eps |A| / |x| is 1e-6

    def test_accurate_at_any_scale(self):
        """|s x| = |s| |x|, also where the square of the norm overflows or underflows."""
        for dtype, s in [(np.float64, np.array([1e200, 1e-200])), (np.float32, np.array([1e25, 1e-25]))]:
            with self.subTest(dtype.__name__):
                x, masks = ref.random_t3(self.rng, stack=(2,), dtype=dtype)
                assert_close(ut3.norm(scaled(x, (1.0, s, 1.0)), masks) / s, dense_norm(ref.dense(x, masks), (2,)))

    def test_cores_of_extreme_scale(self):
        """A norm of ordinary size is right by either algorithm, whatever the sizes of the single cores."""
        x, masks = ref.random_t3(self.rng)
        for orthogonalize in (True, False):
            with self.subTest(use_orthogonalization=orthogonalize):
                value = ut3.norm(scaled(x, (1e200, 1e-200, 1.0)), masks, use_orthogonalization=orthogonalize)
                assert_close(value, dense_norm(ref.dense(x, masks), ()))

    def test_refuses_a_vector_of_another_width(self):
        """A closing vector has an entry for each of the r slots, real or not."""
        x, masks = ref.random_t3(self.rng, legs=(2, 3))
        with self.assertRaisesRegex(ValueError, 'left'):
            ut3.norm(x, masks, np.ones(2))
        with self.assertRaisesRegex(ValueError, 'right'):
            ut3.norm(x, masks, 'ones', np.ones(3))


class TestInner(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(2)

    def test_definition(self):
        """inner(x, y) = sum(X * Y) for each element of the stack, by either algorithm; the ranks and all padded widths of x and y differ."""
        for name, options in INPUTS.items():
            x, x_masks = ref.random_t3(self.rng, **options)
            y, y_masks = ref.random_t3(self.rng, x.shape, x.stack_shape, n=3, r=6, N=9, legs=(3, 1), dtype=x.tt_supercore.dtype)
            X, Y = ref.dense(x, x_masks), ref.dense(y, y_masks)
            stack = x.stack_shape
            expected = np.sum(X * Y, axis=tuple(range(len(stack), X.ndim)))
            scale = np.max(dense_norm(X, stack) * dense_norm(Y, stack))        # an inner product can be small by cancellation
            for orthogonalize in (True, False):
                with self.subTest(name, use_orthogonalization=orthogonalize):
                    value = ut3.inner(x, y, x_masks, y_masks, use_orthogonalization=orthogonalize)
                    assert_close(value, expected, scale=scale)
                    self.assertEqual(value.dtype, x.tt_supercore.dtype)

    def test_boundary_legs(self):
        """inner = sum_abpq L_ap R_bq <X_ab, Y_pq>: a matrix as given, 'ones' the matrix of ones, 'open' the identity, slot k with slot k.
        And inner(y, x) is the same with the matrices transposed."""
        x, x_masks = ref.random_t3(self.rng, stack=(2,), tt_ranks=UNEVEN_LEGS)
        y, y_masks = ref.random_t3(self.rng, stack=(2,), n=3, r=6, N=9, junk=1.0)
        tt_edge_mask = y_masks.tt_edge_mask.copy()                             # the legs of y: the slots of x, in legs one slot wider
        tt_edge_mask[[0, -1]] = np.pad(x_masks.tt_edge_mask[[0, -1]], [(0, 0), (0, 0), (0, 1)])
        y_masks = ut3.UT3Masks(y_masks.tucker_edge_mask, tt_edge_mask)

        X, Y = dense(x, x_masks, 'open', 'open'), dense(y, y_masks, 'open', 'open')
        M, M_C = self.rng.standard_normal((x.r, y.r)), self.rng.standard_normal((2, x.r, y.r))
        matrix = {'ones': np.ones((x.r, y.r)), 'open': np.eye(x.r, y.r)}
        for name, left, right in [('left matrix', M, 'ones'), ('right matrix', 'ones', M), ('a matrix for each element', M_C, 2 * M_C),
                                  ('left open', 'open', 'ones'), ('right open', 'ones', 'open'), ('both open', 'open', 'open'),
                                  ('open and a matrix', 'open', M)]:
            L, R = (np.broadcast_to(matrix[b] if isinstance(b, str) else b, (2, x.r, y.r)) for b in (left, right))
            expected = np.einsum('Caijkb,Cap,Cbq,Cpijkq->C', X, L, R, Y)
            for orthogonalize in (True, False):
                with self.subTest(name, use_orthogonalization=orthogonalize):
                    assert_close(ut3.inner(x, y, x_masks, y_masks, left, right, use_orthogonalization=orthogonalize), expected)
                    turned = [b if isinstance(b, str) else np.swapaxes(b, -1, -2) for b in (left, right)]
                    assert_close(ut3.inner(y, x, y_masks, x_masks, *turned, use_orthogonalization=orthogonalize), expected)

    def test_without_masks_every_slot_is_real(self):
        """x_masks=None and y_masks=None: the whole supercores."""
        x, _ = ref.random_t3(self.rng, junk=1.0)
        y, _ = ref.random_t3(self.rng, n=3, r=6, junk=1.0)
        assert_close(ut3.inner(x, y, None, None), np.sum(ref.dense(x, None) * ref.dense(y, None)))

    def test_accurate_under_cancellation(self):
        """By default <x, x> = |x|^2 also where x = A - B is so small that |x|^2 is below eps |A|^2, the error of a plain contraction."""
        x = nearly_cancelling(1e-10)
        assert_close(ut3.inner(x, x, None, None), 1e-20, rtol=1e-4)   # eps |A| / |x| is 1e-6

    def test_cores_of_extreme_scale(self):
        """<s x, y / s> = <x, y>, by either algorithm."""
        x, x_masks = ref.random_t3(self.rng)
        y, y_masks = ref.random_t3(self.rng)
        expected = np.sum(ref.dense(x, x_masks) * ref.dense(y, y_masks))
        for orthogonalize in (True, False):
            with self.subTest(use_orthogonalization=orthogonalize):
                value = ut3.inner(scaled(x, (1e200, 1.0, 1.0)), scaled(y, (1.0, 1e-200, 1.0)), x_masks, y_masks, use_orthogonalization=orthogonalize)
                assert_close(value, expected)

    def test_refuses_open_legs_with_different_real_slots(self):
        """An open leg joins slot k with slot k, so two legs do not fit if as many slots are real but others, or if a slot past the width of x is real."""
        x, x_masks = ref.random_t3(self.rng)
        y, y_masks = ref.random_t3(self.rng, r=x.r + 1)
        for side, end, boundaries in [('left', 0, ('open', 'ones')), ('right', -1, ('ones', 'open'))]:
            leg = x_masks.tt_edge_mask[end]
            for name, y_leg in [('other slots', np.append(np.roll(leg, 1), False)), ('a slot past the width', np.append(leg, True))]:
                tt_edge_mask = y_masks.tt_edge_mask.copy()
                tt_edge_mask[end] = y_leg
                with self.subTest(name, side=side), self.assertRaisesRegex(ValueError, side):
                    ut3.inner(x, y, x_masks, ut3.UT3Masks(y_masks.tucker_edge_mask, tt_edge_mask), *boundaries)

    def test_refuses_what_does_not_fit(self):
        """Tensors of two shapes, stacks of two sizes, and a matrix that has not the widths (x.r, y.r)."""
        x, x_masks = ref.random_t3(self.rng, stack=(2,))
        for name, options in [('shape', dict(shape=(4, 5, 7), stack=(2,))), ('stack', dict(stack=(3,)))]:
            y, y_masks = ref.random_t3(self.rng, **options)
            with self.subTest(name), self.assertRaisesRegex(ValueError, 'inner'):
                ut3.inner(x, y, x_masks, y_masks)
        y, y_masks = ref.random_t3(self.rng, stack=(2,), r=6)
        with self.assertRaisesRegex(ValueError, 'left'):
            ut3.inner(x, y, x_masks, y_masks, np.ones((y.r, x.r)))
        with self.assertRaisesRegex(ValueError, 'right'):
            ut3.inner(x, y, x_masks, y_masks, 'ones', np.ones((y.r, x.r)))


if __name__ == '__main__':
    unittest.main()
