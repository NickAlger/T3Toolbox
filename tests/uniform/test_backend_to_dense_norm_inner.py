# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""The backend's dense tensor of a uniform T3, norm of one, and inner product of two.

These functions take ``(tucker_supercore, tt_supercore)`` and the mode sizes ``shape``, and no masks: every rank slot is real, and only what lies past a
mode size is padding. So the masks of the reference module's inputs are dropped here, and its ``dense`` is given ``None``. With ``T_ab`` the tensor at
slot ``a`` of the left boundary leg and slot ``b`` of the right one:

- ``ut3_to_dense`` is ``sum_ab u_a T_ab v_b``, or keeps ``a`` or ``b`` as an axis;
- ``ut3_norm`` is the root of the sum of the squares of that array;
- ``ut3_inner`` is ``sum_abpq L_ap R_bq <X_ab, Y_pq>``.
"""
import unittest

import numpy as np

from t3toolbox.backend.algebra.ut3_conversions import ut3_to_dense
from t3toolbox.backend.algebra.ut3_linalg import ut3_inner, ut3_norm
import _uniform_reference as ref
from _uniform_reference import assert_close

INPUTS = {
    'no stack':                  dict(),
    'two stack axes':            dict(stack=(2, 3)),
    'one mode':                  dict(shape=(4,), stack=(2,)),
    'more slots than the modes': dict(shape=(3, 2, 4), n=7),
    'single precision':          dict(stack=(2,), dtype=np.float32),
}


def random_t3(rng, **options):
    """A uniform T3 on which every rank slot is real. The entries past the mode sizes are as large as the others."""
    x, _ = ref.random_t3(rng, junk=1.0, **options)
    return x


def is_open(boundary):
    return isinstance(boundary, str) and boundary == 'open'


def dense(x, left='ones', right='ones'):
    """The reference's dense tensor, where an open leg is an axis over the ``r`` slots: slot ``k`` is the leg closed with the unit vector ``e_k``."""
    if is_open(left):
        return np.stack([dense(x, e, right) for e in np.eye(x.r)], axis=len(x.stack_shape))
    if is_open(right):
        return np.stack([ref.dense(x, None, left, e) for e in np.eye(x.r)], axis=-1)
    return ref.dense(x, None, left, right)


def dense_norm(T, stack):
    return np.sqrt(np.sum(T ** 2, axis=tuple(range(len(stack), T.ndim))))


def nearly_cancelling(delta):
    """``delta * outer(u, v)`` with ``|u| = |v| = 1``, stored as the difference of two tensors of norm about 1: ``outer(u, (1 + delta) v) - outer(u, v)``."""
    u, v = np.array([0.6, 0.0, 0.8]), np.array([0.0, 0.8, -0.6])
    G = np.zeros((2, 2, 3, 2))
    G[0, 0] = np.stack([u, -u], axis=-1)
    G[1, :, :, 0] = np.stack([(1 + delta) * v, v])
    return np.stack([np.eye(3), np.eye(3)]), G


def scaled(x, factors):
    """The supercores of ``x`` with TT core ``i`` multiplied by ``factors[i]``, a number or one for each element of the stack."""
    G = np.stack([G_i * np.reshape(s, np.shape(s) + (1, 1, 1)) for G_i, s in zip(x.tt_supercore, factors)])
    return x.tucker_supercore, G.astype(x.tt_supercore.dtype)


class TestUt3ToDense(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def test_definition(self):
        """The contraction of the cores within the mode sizes, in their precision."""
        for name, options in INPUTS.items():
            with self.subTest(name):
                x = random_t3(self.rng, **options)
                X = ut3_to_dense(x.supercores, x.shape)
                assert_close(X, ref.dense(x, None))
                self.assertEqual(X.dtype, x.tt_supercore.dtype)

    def test_boundary_legs(self):
        """Each leg is closed with ones, with a vector for all elements or one for each, or is an axis over its r slots."""
        x = random_t3(self.rng, stack=(2,))
        a, a_C = self.rng.standard_normal(x.r), self.rng.standard_normal((2, x.r))
        for name, left, right in [('left vector', a, 'ones'), ('right vector', 'ones', a), ('a vector for each element', a_C, 2 * a_C),
                                  ('left open', 'open', a), ('right open', a_C, 'open'), ('both open', 'open', 'open')]:
            with self.subTest(name):
                assert_close(ut3_to_dense(x.supercores, x.shape, left, right), dense(x, left, right))

    def test_refuses_what_does_not_fit(self):
        """A closing vector of another width than the leg, and a mode size above the padded width."""
        x = random_t3(self.rng)
        with self.assertRaisesRegex(ValueError, 'left'):
            ut3_to_dense(x.supercores, x.shape, np.ones(x.r - 1))
        with self.assertRaisesRegex(ValueError, 'right'):
            ut3_to_dense(x.supercores, x.shape, 'ones', np.ones(x.r - 1))
        with self.assertRaisesRegex(ValueError, 'shape'):
            ut3_to_dense(x.supercores, (4, 5, x.N + 1))


class TestUt3Norm(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1)

    def test_definition(self):
        """The norm of the dense tensor for each element of the stack, by either algorithm, in the precision of the cores."""
        for name, options in INPUTS.items():
            x = random_t3(self.rng, **options)
            for orthogonalize in (True, False):
                with self.subTest(name, use_orthogonalization=orthogonalize):
                    value = ut3_norm(x.supercores, x.shape, use_orthogonalization=orthogonalize)
                    assert_close(value, dense_norm(ref.dense(x, None), x.stack_shape))
                    self.assertEqual(value.dtype, x.tt_supercore.dtype)

    def test_boundary_legs(self):
        """The norm of the tensor whose legs are closed or open as given; an open leg is one more axis."""
        x = random_t3(self.rng, stack=(2,))
        a, a_C = self.rng.standard_normal(x.r), self.rng.standard_normal((2, x.r))
        for name, left, right in [('left vector', a, 'ones'), ('right vector for each element', 'ones', a_C),
                                  ('left open', 'open', a), ('right open', a_C, 'open'), ('both open', 'open', 'open')]:
            expected = dense_norm(dense(x, left, right), (2,))
            for orthogonalize in (True, False):
                with self.subTest(name, use_orthogonalization=orthogonalize):
                    assert_close(ut3_norm(x.supercores, x.shape, left, right, use_orthogonalization=orthogonalize), expected)

    def test_zero_cores(self):
        """Masking leaves zero blocks: an element whose bond is all zeros has norm 0, and the element beside it keeps its own."""
        x = random_t3(self.rng, stack=(2,))
        x.tt_supercore[1, 0] = 0.0
        for orthogonalize in (True, False):
            with self.subTest(use_orthogonalization=orthogonalize):
                assert_close(ut3_norm(x.supercores, x.shape, use_orthogonalization=orthogonalize), dense_norm(ref.dense(x, None), (2,)))

    def test_accurate_under_cancellation(self):
        """By default the error is of the order eps |A| when x = A - B is small. The root of <x, x> has error sqrt(eps) |A|, here larger than x."""
        assert_close(ut3_norm(nearly_cancelling(1e-10), (3, 3)), 1e-10, rtol=1e-4)      # eps |A| / |x| is 1e-6

    def test_accurate_at_any_scale(self):
        """|s x| = |s| |x|, also where the square of the norm overflows or underflows."""
        for dtype, s in [(np.float64, np.array([1e200, 1e-200])), (np.float32, np.array([1e25, 1e-25]))]:
            with self.subTest(dtype.__name__):
                x = random_t3(self.rng, stack=(2,), dtype=dtype)
                assert_close(ut3_norm(scaled(x, (1.0, s, 1.0)), x.shape) / s, dense_norm(ref.dense(x, None), (2,)))

    def test_cores_of_extreme_scale(self):
        """A norm of ordinary size is right by either algorithm, whatever the sizes of the single cores."""
        x = random_t3(self.rng)
        for orthogonalize in (True, False):
            with self.subTest(use_orthogonalization=orthogonalize):
                value = ut3_norm(scaled(x, (1e200, 1e-200, 1.0)), x.shape, use_orthogonalization=orthogonalize)
                assert_close(value, dense_norm(ref.dense(x, None), ()))

    @unittest.expectedFailure   # returns 0: the product of the first two cores underflows in the orthogonalization. use_orthogonalization=False is right
    def test_partial_products_out_of_range(self):
        """|s x| = |s| |x| for a norm whose square can be represented, where the product of the first two cores cannot."""
        x = random_t3(self.rng)
        assert_close(ut3_norm(scaled(x, (1e-200, 1e-200, 1e300)), x.shape) / 1e-100, dense_norm(ref.dense(x, None), ()))


class TestUt3Inner(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(2)

    def test_definition(self):
        """sum(X * Y) for each element of the stack, by either algorithm; the widths of the Tucker edges and of the bonds of x and y differ."""
        for name, options in INPUTS.items():
            x = random_t3(self.rng, **options)
            y = random_t3(self.rng, shape=x.shape, stack=x.stack_shape, n=3, r=6, dtype=x.tt_supercore.dtype)
            X, Y = ref.dense(x, None), ref.dense(y, None)
            stack = x.stack_shape
            expected = np.sum(X * Y, axis=tuple(range(len(stack), X.ndim)))
            scale = np.max(dense_norm(X, stack) * dense_norm(Y, stack))        # an inner product can be small by cancellation
            for orthogonalize in (True, False):
                with self.subTest(name, use_orthogonalization=orthogonalize):
                    value = ut3_inner(x.supercores, y.supercores, x.shape, use_orthogonalization=orthogonalize)
                    assert_close(value, expected, scale=scale)
                    self.assertEqual(value.dtype, x.tt_supercore.dtype)

    def test_boundary_legs(self):
        """sum_abpq L_ap R_bq <X_ab, Y_pq>: a matrix as given, 'ones' the matrix of ones, 'open' the identity, which needs one width."""
        x = random_t3(self.rng, stack=(2,))
        for name, ry, left, right in [('left matrix', 6, 'matrix', 'ones'), ('right matrix', 6, 'ones', 'matrix'),
                                      ('a matrix for each element', 4, 'matrices', 'matrices'), ('left open', 5, 'open', 'ones'),
                                      ('right open', 5, 'ones', 'open'), ('both open', 5, 'open', 'open'), ('open and a matrix', 5, 'open', 'matrix')]:
            y = random_t3(self.rng, stack=(2,), n=3, r=ry)
            matrix = {'ones': np.ones((x.r, ry)), 'open': np.eye(x.r, ry),
                      'matrix': self.rng.standard_normal((x.r, ry)), 'matrices': self.rng.standard_normal((2, x.r, ry))}
            L, R = (np.broadcast_to(matrix[b], (2, x.r, ry)) for b in (left, right))
            expected = np.einsum('Caijkb,Cap,Cbq,Cpijkq->C', dense(x, 'open', 'open'), L, R, dense(y, 'open', 'open'))
            legs = [b if b in ('ones', 'open') else matrix[b] for b in (left, right)]
            for orthogonalize in (True, False):
                with self.subTest(name, use_orthogonalization=orthogonalize):
                    assert_close(ut3_inner(x.supercores, y.supercores, x.shape, *legs, use_orthogonalization=orthogonalize), expected)

    def test_accurate_under_cancellation(self):
        """By default <x, x> = |x|^2 also where x = A - B is so small that |x|^2 is below eps |A|^2, the error of a plain contraction."""
        x = nearly_cancelling(1e-10)
        assert_close(ut3_inner(x, x, (3, 3)), 1e-20, rtol=1e-4)       # eps |A| / |x| is 1e-6

    def test_cores_of_extreme_scale(self):
        """<s x, y / s> = <x, y>, by either algorithm."""
        x, y = random_t3(self.rng), random_t3(self.rng)
        expected = np.sum(ref.dense(x, None) * ref.dense(y, None))
        for orthogonalize in (True, False):
            with self.subTest(use_orthogonalization=orthogonalize):
                value = ut3_inner(scaled(x, (1e200, 1.0, 1.0)), scaled(y, (1.0, 1e-200, 1.0)), x.shape, use_orthogonalization=orthogonalize)
                assert_close(value, expected)

    @unittest.expectedFailure   # returns 0, for the reason given at the test of ut3_norm. use_orthogonalization=False is right
    def test_partial_products_out_of_range(self):
        """<s x, s x> = s^2 |x|^2 for an s^2 that can be represented, where the product of the first two cores cannot."""
        x = random_t3(self.rng)
        s_x = scaled(x, (1e-200, 1e-200, 1e300))
        assert_close(ut3_inner(s_x, s_x, x.shape) / 1e-200, np.sum(ref.dense(x, None) ** 2))

    def test_refuses_what_does_not_fit(self):
        """Open legs of two widths, and a matrix that has not the widths (rx, ry)."""
        x, y = random_t3(self.rng), random_t3(self.rng, r=6)
        for name, boundary in [('open', 'open'), ('matrix', np.ones((y.r, x.r)))]:
            with self.subTest(name):
                with self.assertRaisesRegex(ValueError, 'left'):
                    ut3_inner(x.supercores, y.supercores, x.shape, boundary)
                with self.assertRaisesRegex(ValueError, 'right'):
                    ut3_inner(x.supercores, y.supercores, x.shape, 'ones', boundary)


if __name__ == '__main__':
    unittest.main()
