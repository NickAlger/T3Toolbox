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

And the functions these are made of: ``ut3_inner_product`` is the plain form of ``ut3_inner``, ``ut3_zipper_boundary`` the matrix ``L`` or ``R`` that a
boundary argument stands for, ``ut3_norm_orthogonalized`` the norm of a T3 that is left-orthogonal already, and ``ut3_even_out`` the same tensor with
cores of nearly one norm.
"""
import unittest

import numpy as np

import t3toolbox.uniform as ut3
from t3toolbox.backend.algebra.ut3_conversions import ut3_to_dense
from t3toolbox.backend.algebra.ut3_linalg import (ut3_even_out, ut3_inner, ut3_inner_product, ut3_norm, ut3_norm_orthogonalized,
                                                  ut3_zipper_boundary)
import _uniform_reference as ref
from _uniform_reference import assert_close

INPUTS = {
    'no stack':                    dict(),
    'two stack axes':              dict(stack=(2, 3)),
    'one mode':                    dict(shape=(4,), stack=(2,)),
    'more slots than the modes':   dict(shape=(3, 2, 4), n=7),
    'a mode as wide as the store': dict(shape=(6, 5, 4), N=6),
}


SIZES = np.array([1e-17, 1e-8, 1.0, 1e8, 1e17])      # of a vector, whose T3 has blocks of this size beside blocks of size 1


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
    return x.tucker_supercore, G


def inner_products(rng):
    """``(name, x, y, expected, scale)``: two T3s for each input, with ``sum(X * Y)`` for each element of the stack. The widths of the Tucker edges and
    of the bonds of x and y differ. ``scale`` is the size of ``|X| |Y|``, since an inner product can be small by cancellation."""
    for name, options in INPUTS.items():
        x = random_t3(rng, **options)
        y = random_t3(rng, shape=x.shape, stack=x.stack_shape, n=3, r=6, N=x.N)
        X, Y = ref.dense(x, None), ref.dense(y, None)
        stack = x.stack_shape
        yield name, x, y, np.sum(X * Y, axis=tuple(range(len(stack), X.ndim))), np.max(dense_norm(X, stack) * dense_norm(Y, stack))


def inner_products_with_boundaries(rng):
    """``(name, x, y, left, right, expected, scale)``: each form of the two boundary arguments, without a stack and in one, with
    ``sum_abpq L_ap R_bq <X_ab, Y_pq>`` for each element."""
    matrix = lambda *shape: rng.standard_normal(shape)
    for C in [(), (2, 3)]:
        for name, shape, ry, left, right in [('left matrix', (4, 5, 6), 6, matrix(5, 6), 'ones'),
                                             ('right matrix', (4, 5, 6), 4, 'ones', matrix(5, 4)),
                                             ('a square matrix for each element', (4, 5, 6), 5, matrix(*C, 5, 5), matrix(*C, 5, 5)),
                                             ('two matrices, one mode', (4,), 6, matrix(5, 6), matrix(5, 6)),
                                             ('left open', (4, 5, 6), 5, 'open', 'ones'),
                                             ('right open', (4, 5, 6), 5, 'ones', 'open'),
                                             ('both open', (4, 5, 6), 5, 'open', 'open'),
                                             ('open and a matrix', (4, 5, 6), 5, 'open', matrix(5, 5))]:
            x = random_t3(rng, shape=shape, stack=C, r=5)
            y = random_t3(rng, shape=shape, stack=C, n=3, r=ry, N=x.N)
            words = {'ones': np.ones((5, ry)), 'open': np.eye(5, ry)}
            L, R = (np.broadcast_to(words[b] if isinstance(b, str) else b, C + (5, ry)) for b in (left, right))
            expected, scale = np.zeros(C), 0.0
            for c in np.ndindex(*C):
                X, Y = (ref.dense_element(z, None, c, 'open', 'open').reshape(z.r, -1, z.r) for z in (x, y))        # all modes as one axis, m
                expected[c] = np.einsum('amb,ap,bq,pmq->', X, L[c], R[c], Y)
                scale = max(scale, np.linalg.norm(X) * np.linalg.norm(Y))
            yield '%s, C = %s' % (name, C), x, y, left, right, expected, scale


class TestUt3ToDense(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def test_definition(self):
        """The contraction of the cores within the mode sizes."""
        for name, options in INPUTS.items():
            with self.subTest(name):
                x = random_t3(self.rng, **options)
                X = ut3_to_dense(x.supercores, x.shape)
                assert_close(X, ref.dense(x, None))

    def test_boundary_legs(self):
        """Each leg is closed with ones, with a vector for all elements or one for each, or is an axis over its r slots."""
        for C in [(), (2, 3)]:
            x = random_t3(self.rng, stack=C)
            a, a_C, b_C = self.rng.standard_normal(x.r), self.rng.standard_normal(C + (x.r,)), self.rng.standard_normal(C + (x.r,))
            for name, left, right in [('left vector', a, 'ones'), ('right vector', 'ones', a), ('a vector for each element', a_C, b_C),
                                      ('left open', 'open', a), ('right open', a_C, 'open'), ('both open', 'open', 'open')]:
                with self.subTest(name, C=C):
                    X = ut3_to_dense(x.supercores, x.shape, left, right)
                    for c in np.ndindex(*C):
                        assert_close(X[c], ref.dense_element(x, None, c, at(left, c), at(right, c)))

    def test_refuses_a_vector_of_another_width(self):
        """A closing vector has an entry for each of the r slots."""
        x = random_t3(self.rng)
        with self.assertRaisesRegex(ValueError, 'ut3_to_dense: .*left'):
            ut3_to_dense(x.supercores, x.shape, np.ones(x.r - 1))
        with self.assertRaisesRegex(ValueError, 'ut3_to_dense: .*right'):
            ut3_to_dense(x.supercores, x.shape, 'ones', np.ones(x.r - 1))

    def test_refuses_a_mode_size_above_the_padded_width(self):
        """Mode i is the first shape[i] of the N entries stored, so shape[i] <= N."""
        x = random_t3(self.rng)
        with self.assertRaisesRegex(ValueError, 'ut3_to_dense: shape'):
            ut3_to_dense(x.supercores, (4, 5, x.N + 1))


class TestUt3Norm(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1)

    def test_definition(self):
        """The norm of the dense tensor for each element of the stack, by either algorithm."""
        for name, options in INPUTS.items():
            x = random_t3(self.rng, **options)
            for orthogonalize in (True, False):
                with self.subTest(name, use_orthogonalization=orthogonalize):
                    value = ut3_norm(x.supercores, x.shape, use_orthogonalization=orthogonalize)
                    assert_close(value, dense_norm(ref.dense(x, None), x.stack_shape))

    def test_boundary_legs(self):
        """The norm of the tensor whose legs are closed or open as given; an open leg is one more axis."""
        for C in [(), (2, 3)]:
            x = random_t3(self.rng, stack=C)
            a, a_C, b_C = self.rng.standard_normal(x.r), self.rng.standard_normal(C + (x.r,)), self.rng.standard_normal(C + (x.r,))
            for name, left, right in [('left vector', a, 'ones'), ('right vector', 'ones', a), ('a vector for each element', a_C, b_C),
                                      ('left open', 'open', a), ('right open', a_C, 'open'), ('both open', 'open', 'open')]:
                expected = np.zeros(C)
                for c in np.ndindex(*C):
                    expected[c] = np.linalg.norm(ref.dense_element(x, None, c, at(left, c), at(right, c)))
                for orthogonalize in (True, False):
                    with self.subTest(name, C=C, use_orthogonalization=orthogonalize):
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
        x, s = random_t3(self.rng, stack=(2,)), np.array([1e200, 1e-200])
        assert_close(ut3_norm(scaled(x, (1.0, s, 1.0)), x.shape) / s, dense_norm(ref.dense(x, None), (2,)))

    def test_refuses_a_vector_of_another_width(self):
        """A closing vector has an entry for each of the r slots."""
        x = random_t3(self.rng)
        for side in ('left', 'right'):
            with self.subTest(side), self.assertRaisesRegex(ValueError, 'ut3_norm: .*' + side):
                ut3_norm(x.supercores, x.shape, **{side + '_boundary': np.ones(x.r - 1)})

    def test_cores_of_extreme_scale(self):
        """|x| does not change, by either algorithm, when one core is multiplied by 1e200 and the next by 1e-200."""
        x = random_t3(self.rng)
        for orthogonalize in (True, False):
            with self.subTest(use_orthogonalization=orthogonalize):
                value = ut3_norm(scaled(x, (1e200, 1e-200, 1.0)), x.shape, use_orthogonalization=orthogonalize)
                assert_close(value, dense_norm(ref.dense(x, None), ()))

    def test_vector_of_any_size(self):
        """|c v| = |c| |v|, to all digits, for the T3 of a tangent vector and of a pushforward. Slots that are not real hold zeros."""
        for kind in ('tangent', 'pushforward'):
            x, _, v, v_masks = ref.chain_of_vectors(self.rng, SIZES, kind, junk=0.0)
            with self.subTest(kind):
                expected = dense_norm(ref.dense_tangent(v, v_masks), (2,))
                assert_close(ut3_norm(x.supercores, x.shape) / SIZES[:, None], np.broadcast_to(expected, (len(SIZES), 2)))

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


class TestUt3NormOrthogonalized(unittest.TestCase):
    def test_definition(self):
        """For a left-orthogonal T3: the norm of the tensor with both boundary legs open, for each element of the stack."""
        rng = np.random.default_rng(3)
        for name, options in [('no stack', dict()), ('two stack axes', dict(stack=(2, 3))), ('one mode', dict(shape=(4,), stack=(2,)))]:
            with self.subTest(name):
                x = random_t3(rng, **options)
                x = ref.orthogonal_t3(x, None, toward=x.d - 1)
                expected = np.zeros(x.stack_shape)
                for c in np.ndindex(*x.stack_shape):
                    expected[c] = np.linalg.norm(ref.dense_element(x, None, c, 'open', 'open'))
                assert_close(ut3_norm_orthogonalized(x.supercores), expected)


class TestUt3EvenOut(unittest.TestCase):
    def test_definition(self):
        """The same tensor, its legs open, and in each element of the stack the norms of the 2d cores within a factor 8 of one another: the exponents are
        rounded, which leaves a Tucker core within sqrt(2) of the geometric mean and a TT core within 2 sqrt(2). The cores given differ by 1e5 and more."""
        rng = np.random.default_rng(4)
        for name, options in [('no stack', dict()), ('two stack axes', dict(stack=(2, 3))), ('one mode', dict(shape=(4,), stack=(2,)))]:
            x = random_t3(rng, **options)
            large = 10.0 ** rng.uniform(3, 6, x.stack_shape + (1, 1))           # for the Tucker cores, another number for each element
            x = ut3.UT3Supercores(large * x.tucker_supercore, x.tt_supercore / large[..., None], x.shape)
            y = ut3.UT3Supercores(*ut3_even_out(x.supercores, x.shape), x.shape)
            for c in np.ndindex(*x.stack_shape):
                with self.subTest(name, element=c):
                    assert_close(ref.dense_element(y, None, c, 'open', 'open'), ref.dense_element(x, None, c, 'open', 'open'))
                    tucker_cores, tt_cores = ref.real_blocks(y, None, c)
                    norms = [np.linalg.norm(A) for A in tucker_cores + tt_cores]
                    self.assertLess(max(norms) / min(norms), 8.0)


class TestUt3ZipperBoundary(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(5)
        self.like = np.zeros(())                                                # a numpy array, so the matrix is one

    def test_definition(self):
        """The matrix between slot a of the leg of x and slot p of that of y, for each element of the stack: ones, the identity for an open leg, or the
        matrix given, one for all elements or one for each."""
        for C in [(), (2, 3)]:
            M, M_C = self.rng.standard_normal((4, 5)), self.rng.standard_normal(C + (4, 5))
            for name, boundary, ry, expected in [('ones', 'ones', 5, np.ones((4, 5))), ('open', 'open', 4, np.eye(4)), ('one matrix', M, 5, M),
                                                 ('one for each element', M_C, 5, M_C)]:
                for side in ('left', 'right'):
                    with self.subTest(name, C=C, side=side):
                        assert_close(ut3_zipper_boundary(boundary, C, 4, ry, side, self.like), np.broadcast_to(expected, C + (4, ry)))

    def test_refuses_what_does_not_fit(self):
        """An open leg needs one width, and a matrix has the widths of the two legs and no stack or that of the T3s. The error names the side."""
        for name, C, boundary in [('open', (2, 3), 'open'), ('turned', (2, 3), np.ones((5, 4))), ('part of the stack', (2, 3), np.ones((3, 4, 5))),
                                  ('turned, no stack', (), np.ones((5, 4))), ('a stack that is not there', (), np.ones((2, 4, 5)))]:
            for side in ('left', 'right'):
                with self.subTest(name, side=side), self.assertRaisesRegex(ValueError, 'ut3_zipper_boundary'):
                    ut3_zipper_boundary(boundary, C, 4, 5, side, self.like)


class TestUt3InnerProduct(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(6)

    def test_definition(self):
        """sum(X * Y) for each element of the stack."""
        for name, x, y, expected, scale in inner_products(self.rng):
            with self.subTest(name):
                assert_close(ut3_inner_product(x.supercores, y.supercores, x.shape), expected, scale=scale)

    def test_boundary_legs(self):
        """sum_abpq L_ap R_bq <X_ab, Y_pq>, with each form of L and R."""
        for name, x, y, left, right, expected, scale in inner_products_with_boundaries(self.rng):
            with self.subTest(name):
                assert_close(ut3_inner_product(x.supercores, y.supercores, x.shape, left, right), expected, scale=scale)


class TestUt3Inner(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(2)

    def test_definition(self):
        """sum(X * Y) for each element of the stack, by either algorithm; the widths of the Tucker edges and of the bonds of x and y differ."""
        for name, x, y, expected, scale in inner_products(self.rng):
            for orthogonalize in (True, False):
                with self.subTest(name, use_orthogonalization=orthogonalize):
                    value = ut3_inner(x.supercores, y.supercores, x.shape, use_orthogonalization=orthogonalize)
                    assert_close(value, expected, scale=scale)

    def test_boundary_legs(self):
        """sum_abpq L_ap R_bq <X_ab, Y_pq>: a matrix as given, 'ones' the matrix of ones, 'open' the identity, which needs one width."""
        for name, x, y, left, right, expected, scale in inner_products_with_boundaries(self.rng):
            for orthogonalize in (True, False):
                with self.subTest(name, use_orthogonalization=orthogonalize):
                    value = ut3_inner(x.supercores, y.supercores, x.shape, left, right, use_orthogonalization=orthogonalize)
                    assert_close(value, expected, scale=scale)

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

    def test_vector_of_any_size(self):
        """<c v, y> = c <v, y> and <c v, c v> = c^2 |v|^2, to all digits, for the T3 of a tangent vector and of a pushforward."""
        for kind in ('tangent', 'pushforward'):
            x, _, v, v_masks = ref.chain_of_vectors(self.rng, SIZES, kind, junk=0.0)
            y = random_t3(self.rng, shape=x.shape, stack=x.stack_shape, N=x.N)
            V, Y = np.broadcast_to(ref.dense_tangent(v, v_masks), x.stack_shape + x.shape), ref.dense(y, None)
            with self.subTest(kind):
                scale = np.max(dense_norm(V, x.stack_shape) * dense_norm(Y, x.stack_shape))
                assert_close(ut3_inner(x.supercores, y.supercores, x.shape) / SIZES[:, None], np.sum(V * Y, axis=(2, 3, 4)), scale=scale)
                assert_close(ut3_inner(x.supercores, x.supercores, x.shape) / SIZES[:, None] ** 2, np.sum(V ** 2, axis=(2, 3, 4)))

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
                with self.assertRaisesRegex(ValueError, 'ut3_inner: left'):
                    ut3_inner(x.supercores, y.supercores, x.shape, boundary)
                with self.assertRaisesRegex(ValueError, 'ut3_inner: right'):
                    ut3_inner(x.supercores, y.supercores, x.shape, 'ones', boundary)


class TestAModeSizeAboveTheStoredWidth(unittest.TestCase):
    def test_refused(self):
        """Mode i is the first shape[i] of the N entries stored, so shape[i] <= N. The error names the function."""
        x = random_t3(np.random.default_rng(0))
        cores, shape = x.supercores, (4, 5, x.N + 1)
        for name, call in [('ut3_even_out', lambda: ut3_even_out(cores, shape)), ('ut3_inner_product', lambda: ut3_inner_product(cores, cores, shape)),
                           ('ut3_norm', lambda: ut3_norm(cores, shape)), ('ut3_norm', lambda: ut3_norm(cores, shape, use_orthogonalization=False)),
                           ('ut3_inner', lambda: ut3_inner(cores, cores, shape)), ('ut3_inner', lambda: ut3_inner(cores, cores, shape, use_orthogonalization=False))]:
            with self.subTest(name), self.assertRaisesRegex(ValueError, name + ': shape'):
                call()


if __name__ == '__main__':
    unittest.main()
