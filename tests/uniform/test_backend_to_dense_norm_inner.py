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
    'no stack':                    dict(),
    'two stack axes':              dict(stack=(2, 3)),
    'one mode':                    dict(shape=(4,), stack=(2,)),
    'more slots than the modes':   dict(shape=(3, 2, 4), n=7),
    'a mode as wide as the store': dict(shape=(6, 5, 4), N=6),
    'single precision':            dict(stack=(2,), dtype=np.float32),
}


def random_t3(rng, **options):
    """A uniform T3 on which every rank slot is real. The entries past the mode sizes are as large as the others."""
    x, _ = ref.random_t3(rng, junk=1.0, **options)
    return x


def at(boundary, c):
    """What closes the leg of stack element ``c``: a word or one vector for all, or that element's own vector."""
    return boundary if isinstance(boundary, str) or boundary.ndim == 1 else boundary[c]


def dense_norm(T, stack):
    return np.sqrt(np.sum(T ** 2, axis=tuple(range(len(stack), T.ndim))))


def nearly_cancelling():
    """Supercores of a tensor of shape (1, 1) whose one entry is stored as a difference, (1 + 1e-10) * 1 - 1 * 1."""
    G = np.zeros((2, 2, 1, 2))
    G[0, 0, 0], G[1, :, 0, 0] = [1, -1], [1 + 1e-10, 1]
    return np.ones((2, 1, 1)), G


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
        x = random_t3(self.rng, stack=(2, 3))
        a, a_C, b_C = self.rng.standard_normal(x.r), self.rng.standard_normal((2, 3, x.r)), self.rng.standard_normal((2, 3, x.r))
        for name, left, right in [('left vector', a, 'ones'), ('right vector', 'ones', a), ('a vector for each element', a_C, b_C),
                                  ('left open', 'open', a), ('right open', a_C, 'open'), ('both open', 'open', 'open')]:
            with self.subTest(name):
                X = ut3_to_dense(x.supercores, x.shape, left, right)
                for c in np.ndindex(2, 3):
                    assert_close(X[c], ref.dense_element(x, None, c, at(left, c), at(right, c)))

    def test_refuses_a_vector_of_another_width(self):
        """A closing vector has an entry for each of the r slots."""
        x = random_t3(self.rng)
        with self.assertRaisesRegex(ValueError, 'left'):
            ut3_to_dense(x.supercores, x.shape, np.ones(x.r - 1))
        with self.assertRaisesRegex(ValueError, 'right'):
            ut3_to_dense(x.supercores, x.shape, 'ones', np.ones(x.r - 1))

    def test_refuses_a_mode_size_above_the_padded_width(self):
        """Mode i is the first shape[i] of the N entries stored, so shape[i] <= N."""
        x = random_t3(self.rng)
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
        x = random_t3(self.rng, stack=(2, 3))
        a, a_C, b_C = self.rng.standard_normal(x.r), self.rng.standard_normal((2, 3, x.r)), self.rng.standard_normal((2, 3, x.r))
        for name, left, right in [('left vector', a, 'ones'), ('right vector', 'ones', a), ('a vector for each element', a_C, b_C),
                                  ('left open', 'open', a), ('right open', a_C, 'open'), ('both open', 'open', 'open')]:
            expected = np.zeros((2, 3))
            for c in np.ndindex(2, 3):
                expected[c] = np.linalg.norm(ref.dense_element(x, None, c, at(left, c), at(right, c)))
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
        assert_close(ut3_norm(nearly_cancelling(), (1, 1)), 1e-10, rtol=1e-4)      # eps |A| / |x| is 1e-6

    def test_accurate_at_any_scale(self):
        """By default |s x| = |s| |x| also where the square of the norm overflows or underflows."""
        for dtype, s in [(np.float64, np.array([1e200, 1e-200])), (np.float32, np.array([1e25, 1e-25]))]:
            with self.subTest(dtype.__name__):
                x = random_t3(self.rng, stack=(2,), dtype=dtype)
                assert_close(ut3_norm(scaled(x, (1.0, s, 1.0)), x.shape) / s, dense_norm(ref.dense(x, None), (2,)))

    def test_cores_of_extreme_scale(self):
        """|x| does not change, by either algorithm, when one core is multiplied by 1e200 and the next by 1e-200."""
        x = random_t3(self.rng)
        for orthogonalize in (True, False):
            with self.subTest(use_orthogonalization=orthogonalize):
                value = ut3_norm(scaled(x, (1e200, 1e-200, 1.0)), x.shape, use_orthogonalization=orthogonalize)
                assert_close(value, dense_norm(ref.dense(x, None), ()))

    @unittest.expectedFailure   # returns 0: the product of the first two cores underflows in the orthogonalization. use_orthogonalization=False is right
    def test_partial_products_underflow(self):
        """|s x| = |s| |x| for a norm whose square can be represented, where the product of the first two cores underflows."""
        x = random_t3(self.rng)
        assert_close(ut3_norm(scaled(x, (1e-200, 1e-200, 1e300)), x.shape) / 1e-100, dense_norm(ref.dense(x, None), ()))

    @unittest.expectedFailure   # LinAlgError: the product of the first two cores overflows. nan with use_orthogonalization=False
    def test_partial_products_overflow(self):
        """|s x| = |s| |x| for a norm whose square can be represented, where the product of the first two cores overflows."""
        x = random_t3(self.rng)
        assert_close(ut3_norm(scaled(x, (1e200, 1e200, 1e-300)), x.shape) / 1e100, dense_norm(ref.dense(x, None), ()))


class TestUt3Inner(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(2)

    def test_definition(self):
        """sum(X * Y) for each element of the stack, by either algorithm; the widths of the Tucker edges and of the bonds of x and y differ."""
        for name, options in INPUTS.items():
            x = random_t3(self.rng, **options)
            y = random_t3(self.rng, shape=x.shape, stack=x.stack_shape, n=3, r=6, N=x.N, dtype=x.tt_supercore.dtype)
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
        matrix = lambda *shape: self.rng.standard_normal(shape)
        for name, shape, ry, left, right in [('left matrix', (4, 5, 6), 6, matrix(5, 6), 'ones'),
                                             ('right matrix', (4, 5, 6), 4, 'ones', matrix(5, 4)),
                                             ('a square matrix for each element', (4, 5, 6), 5, matrix(2, 3, 5, 5), matrix(2, 3, 5, 5)),
                                             ('two matrices, one mode', (4,), 6, matrix(5, 6), matrix(5, 6)),
                                             ('left open', (4, 5, 6), 5, 'open', 'ones'),
                                             ('right open', (4, 5, 6), 5, 'ones', 'open'),
                                             ('both open', (4, 5, 6), 5, 'open', 'open'),
                                             ('open and a matrix', (4, 5, 6), 5, 'open', matrix(5, 5))]:
            x = random_t3(self.rng, shape=shape, stack=(2, 3), r=5)
            y = random_t3(self.rng, shape=shape, stack=(2, 3), n=3, r=ry, N=x.N)
            words = {'ones': np.ones((5, ry)), 'open': np.eye(5, ry)}
            L, R = (np.broadcast_to(words[b] if isinstance(b, str) else b, (2, 3, 5, ry)) for b in (left, right))
            expected = np.zeros((2, 3))
            for c in np.ndindex(2, 3):
                X, Y = (ref.dense_element(z, None, c, 'open', 'open').reshape(z.r, -1, z.r) for z in (x, y))        # all modes as one axis, m
                expected[c] = np.einsum('amb,ap,bq,pmq->', X, L[c], R[c], Y)
            for orthogonalize in (True, False):
                with self.subTest(name, use_orthogonalization=orthogonalize):
                    assert_close(ut3_inner(x.supercores, y.supercores, x.shape, left, right, use_orthogonalization=orthogonalize), expected)

    def test_accurate_under_cancellation(self):
        """By default <x, x> = |x|^2 also where x = A - B is so small that |x|^2 is below eps |A|^2, the error of a plain contraction."""
        x = nearly_cancelling()
        assert_close(ut3_inner(x, x, (1, 1)), 1e-20, rtol=1e-4)       # eps |A| / |x| is 1e-6

    def test_cores_of_extreme_scale(self):
        """<x, y> does not change, by either algorithm, when one core of each is multiplied by 1e200 and the next by 1e-200."""
        x = random_t3(self.rng)
        y = random_t3(self.rng, N=x.N)
        expected = np.sum(ref.dense(x, None) * ref.dense(y, None))
        for orthogonalize in (True, False):
            with self.subTest(use_orthogonalization=orthogonalize):
                value = ut3_inner(scaled(x, (1e200, 1e-200, 1.0)), scaled(y, (1e200, 1e-200, 1.0)), x.shape, use_orthogonalization=orthogonalize)
                assert_close(value, expected)

    @unittest.expectedFailure   # returns 0, for the reason given at the test of ut3_norm. use_orthogonalization=False is right
    def test_partial_products_underflow(self):
        """<s x, s x> = s^2 |x|^2 for an s^2 that can be represented, where the product of the first two cores underflows."""
        x = random_t3(self.rng)
        s_x = scaled(x, (1e-200, 1e-200, 1e300))
        assert_close(ut3_inner(s_x, s_x, x.shape) / 1e-200, np.sum(ref.dense(x, None) ** 2))

    def test_refuses_a_boundary_that_does_not_fit_the_widths(self):
        """A matrix has the shape (rx, ry), and legs joined as 'open' have one width."""
        x = random_t3(self.rng)
        y = random_t3(self.rng, r=6, N=x.N)
        for name, boundary in [('open', 'open'), ('matrix', np.ones((y.r, x.r)))]:
            with self.subTest(name):
                with self.assertRaisesRegex(ValueError, 'left'):
                    ut3_inner(x.supercores, y.supercores, x.shape, boundary)
                with self.assertRaisesRegex(ValueError, 'right'):
                    ut3_inner(x.supercores, y.supercores, x.shape, 'ones', boundary)


if __name__ == '__main__':
    unittest.main()
