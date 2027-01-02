# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""The dense tensor of a uniform T3, the norm of one, and the inner product of two.

With ``T_ab`` the tensor at slot ``a`` of the left boundary leg and slot ``b`` of the right one, zero where a slot is not real:

- ``to_dense`` is ``sum_ab u_a T_ab v_b``, or keeps ``a`` or ``b`` as an axis over the real slots;
- ``norm`` is the root of the sum of the squares of that array;
- ``inner`` is ``sum_abpq L_ap R_bq <X_ab, Y_pq>``.

The derivatives of the last two, where the cores of ``x`` move in a direction ``dx`` and the tensor by ``dX``, are ``<X, dX> / |X|`` and ``<dX, Y>``.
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
    'a mode as wide as the store':   dict(shape=(6, 5, 4), N=6),
    'a bond of rank 0 in element 0': dict(stack=(2,), tt_ranks=np.array([[2, 2], [0, 3], [3, 2], [3, 1]])),
}

LEGS = {                                    # each stack with the ranks of the two legs, one for each element
    ():     (2, 3),
    (2, 3): (np.array([[2, 3, 1], [4, 2, 3]]), np.array([[3, 1, 2], [2, 4, 1]])),
}


SIZES = np.array([1e-17, 1e-8, 1.0, 1e8, 1e17])      # of a vector, whose T3 has blocks of this size beside blocks of size 1


def at(boundary, c):
    """What closes the leg of stack element ``c``: a word or one vector for all, or that element's own vector."""
    return boundary if isinstance(boundary, str) or boundary.ndim == 1 else boundary[c]


def dense_norm(T, stack):
    return np.sqrt(np.sum(T ** 2, axis=tuple(range(len(stack), T.ndim))))


class TestToDense(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def test_definition(self):
        """to_dense(x) is the contraction of the real blocks."""
        for name, options in INPUTS.items():
            with self.subTest(name):
                x, masks = ref.random_t3(self.rng, **options)
                X = ut3.to_dense(x, masks)
                assert_close(X, ref.dense(x, masks))

    def test_boundary_legs(self):
        """Each leg is closed with ones, or with a vector, one for all elements or one for each."""
        for C, legs in LEGS.items():
            x, masks = ref.random_t3(self.rng, stack=C, legs=legs)
            a, a_C, b_C = self.rng.standard_normal(x.r), self.rng.standard_normal(C + (x.r,)), self.rng.standard_normal(C + (x.r,))
            for name, left, right in [('left vector', a, 'ones'), ('right vector', 'ones', a), ('a vector for each element', a_C, b_C)]:
                with self.subTest(name, C=C):
                    assert_close(ut3.to_dense(x, masks, left, right), ref.dense(x, masks, left, right))

    def test_open_legs(self):
        """An open leg is an axis over the leg's real slots, in the order of the slots: the left one before the modes, the right one after them."""
        x, masks = ref.random_t3(self.rng, legs=(np.array([0, 1, 0, 0, 1], dtype=bool), np.array([1, 0, 1, 1, 0], dtype=bool)))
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
        with self.assertRaisesRegex(ValueError, 'ut3.to_dense: .*left'):
            ut3.to_dense(x, masks, np.ones(2))
        with self.assertRaisesRegex(ValueError, 'ut3.to_dense: .*right'):
            ut3.to_dense(x, masks, 'ones', np.ones(3))


class TestNorm(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1)

    def test_definition(self):
        """norm(x) = |to_dense(x)| for each element of the stack, by either algorithm."""
        for name, options in INPUTS.items():
            x, masks = ref.random_t3(self.rng, **options)
            for orthogonalize in (True, False):
                with self.subTest(name, use_orthogonalization=orthogonalize):
                    value = ut3.norm(x, masks, use_orthogonalization=orthogonalize)
                    assert_close(value, dense_norm(ref.dense(x, masks), x.stack_shape))

    def test_boundary_legs(self):
        """The norm of the tensor whose legs are closed or open as given; an open leg is one more axis."""
        for C, legs in LEGS.items():
            x, masks = ref.random_t3(self.rng, stack=C, legs=legs)
            a, a_C, b_C = self.rng.standard_normal(x.r), self.rng.standard_normal(C + (x.r,)), self.rng.standard_normal(C + (x.r,))
            for name, left, right in [('left vector', a, 'ones'), ('right vector', 'ones', a), ('a vector for each element', a_C, b_C),
                                      ('left open', 'open', a), ('right open', a_C, 'open'), ('both open', 'open', 'open')]:
                expected = np.zeros(C)
                for c in np.ndindex(*C):
                    expected[c] = np.linalg.norm(ref.dense_element(x, masks, c, at(left, c), at(right, c)))
                for orthogonalize in (True, False):
                    with self.subTest(name, C=C, use_orthogonalization=orthogonalize):
                        assert_close(ut3.norm(x, masks, left, right, use_orthogonalization=orthogonalize), expected)

    def test_without_masks_every_slot_is_real(self):
        """masks=None: the norm of the whole supercores' tensor."""
        x, _ = ref.random_t3(self.rng, stack=(2,), junk=1.0)
        assert_close(ut3.norm(x, None), dense_norm(ref.dense(x, None), (2,)))

    def test_accurate_at_any_scale(self):
        """By default |s x| = |s| |x| also where the square of the norm overflows or underflows."""
        x, masks = ref.random_t3(self.rng, stack=(2,))
        s = np.array([1e200, 1e-200])
        G = x.tt_supercore.copy()
        G[1] *= s[:, None, None, None]
        assert_close(ut3.norm(ut3.UT3Supercores(x.tucker_supercore, G, x.shape), masks) / s, dense_norm(ref.dense(x, masks), (2,)))

    def test_vector_of_any_size(self):
        """|c v| = |c| |v|, to all digits, for the T3 of a tangent vector and of a pushforward. The elements of one stack have different sizes c."""
        for kind in ('tangent', 'pushforward'):
            x, masks, v, v_masks = ref.chain_of_vectors(self.rng, SIZES, kind)
            value, value_open = ut3.norm(x, masks), ut3.norm(x, masks, 'open', 'open')
            for k, c in np.ndindex(len(SIZES), 2):
                with self.subTest(kind, size=float(SIZES[k]), element=c):
                    assert_close(value[k, c] / SIZES[k], np.linalg.norm(ref.dense_tangent_element(v, v_masks, (c,))))
                    assert_close(value_open[k, c] / SIZES[k], np.linalg.norm(ref.dense_tangent_element(v, v_masks, (c,), 'open', 'open')))

    def test_refuses_a_vector_of_another_width(self):
        """A closing vector has an entry for each of the r slots, real or not."""
        x, masks = ref.random_t3(self.rng, legs=(2, 3))
        with self.assertRaisesRegex(ValueError, 'ut3.norm: .*left'):
            ut3.norm(x, masks, np.ones(2))
        with self.assertRaisesRegex(ValueError, 'ut3.norm: .*right'):
            ut3.norm(x, masks, 'ones', np.ones(3))


class TestInner(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(2)

    def test_definition(self):
        """inner(x, y) = sum(X * Y) for each element of the stack, by either algorithm; the ranks and all padded widths of x and y differ."""
        for name, options in INPUTS.items():
            x, x_masks = ref.random_t3(self.rng, **options)
            y, y_masks = ref.random_t3(self.rng, x.shape, x.stack_shape, n=3, r=6, N=9, legs=(3, 1))
            X, Y = ref.dense(x, x_masks), ref.dense(y, y_masks)
            stack = x.stack_shape
            expected = np.sum(X * Y, axis=tuple(range(len(stack), X.ndim)))
            scale = np.max(dense_norm(X, stack) * dense_norm(Y, stack))        # an inner product can be small by cancellation
            for orthogonalize in (True, False):
                with self.subTest(name, use_orthogonalization=orthogonalize):
                    value = ut3.inner(x, y, x_masks, y_masks, use_orthogonalization=orthogonalize)
                    assert_close(value, expected, scale=scale)

    def test_boundary_legs(self):
        """inner = sum_abpq L_ap R_bq <X_ab, Y_pq>: a matrix as given, 'ones' the matrix of ones, 'open' the identity, slot k with slot k."""
        for C, legs in LEGS.items():
            x, x_masks = ref.random_t3(self.rng, stack=C, legs=legs)
            y, y_masks = ref.random_t3(self.rng, stack=C, n=3, r=6, N=9, junk=1.0)
            y_masks = ref.with_legs_of(y_masks, x_masks)
            matrix = {'ones': np.ones((x.r, y.r)), 'open': np.eye(x.r, y.r)}
            M, M_C, P_C = (self.rng.standard_normal(stack + (x.r, y.r)) for stack in ((), C, C))
            for name, left, right in [('left matrix', M, 'ones'), ('right matrix', 'ones', M), ('a matrix for each element', M_C, P_C),
                                      ('left open', 'open', 'ones'), ('right open', 'ones', 'open'), ('both open', 'open', 'open'),
                                      ('open and a matrix', 'open', M)]:
                L, R = (np.broadcast_to(matrix[b] if isinstance(b, str) else b, C + (x.r, y.r)) for b in (left, right))
                expected, scale = np.zeros(C), 0.0                             # an inner product can be small by cancellation
                for c in np.ndindex(*C):
                    X, Y = ref.dense_element(x, x_masks, c, 'open', 'open'), ref.dense_element(y, y_masks, c, 'open', 'open')
                    (_, mx), (_, my) = ref.element_masks(x, x_masks, c), ref.element_masks(y, y_masks, c)
                    expected[c] = np.einsum('aijkb,ap,bq,pijkq->', X, L[c][np.ix_(mx[0], my[0])], R[c][np.ix_(mx[-1], my[-1])], Y)
                    scale = max(scale, np.linalg.norm(X) * np.linalg.norm(Y))
                for orthogonalize in (True, False):
                    with self.subTest(name, C=C, use_orthogonalization=orthogonalize):
                        assert_close(ut3.inner(x, y, x_masks, y_masks, left, right, use_orthogonalization=orthogonalize), expected, scale=scale)

    def test_symmetric(self):
        """inner(y, x) = inner(x, y) with the boundary matrices transposed, where one of the two has the wider arrays."""
        x, x_masks = ref.random_t3(self.rng)
        y, y_masks = ref.random_t3(self.rng, n=3, r=6, N=9, junk=1.0)
        y_masks = ref.with_legs_of(y_masks, x_masks)
        M = self.rng.standard_normal((x.r, y.r))
        assert_close(ut3.inner(y, x, y_masks, x_masks, 'open', M.T), ut3.inner(x, y, x_masks, y_masks, 'open', M))

    def test_without_masks_every_slot_is_real(self):
        """None for the masks of either operand, or of both: the whole supercores of that one."""
        x, x_masks = ref.random_t3(self.rng, junk=1.0)
        y, y_masks = ref.random_t3(self.rng, junk=1.0)
        for name, mx, my in [('x', None, y_masks), ('y', x_masks, None), ('both', None, None)]:
            with self.subTest(name):
                assert_close(ut3.inner(x, y, mx, my), np.sum(ref.dense(x, mx) * ref.dense(y, my)))

    def test_accurate_under_cancellation(self):
        """By default <x, x> = |x|^2 also where x = A - B is so small that |x|^2 is below eps |A|^2, the error of a plain contraction."""
        B, G = np.ones((2, 1, 1)), np.zeros((2, 2, 1, 2))              # a tensor of one entry, (1 + 1e-10) * 1 - 1 * 1
        G[0, 0, 0], G[1, :, 0, 0] = [1, -1], [1 + 1e-10, 1]
        x = ut3.UT3Supercores(B, G, (1, 1))
        assert_close(ut3.inner(x, x, None, None), 1e-20, rtol=1e-4)    # eps |A| / |x| is 1e-6

    def test_vector_of_any_size(self):
        """<c v, y> = c <v, y> and <c v, c v> = c^2 |v|^2, to all digits, for the T3 of a tangent vector and of a pushforward."""
        for kind in ('tangent', 'pushforward'):
            x, masks, v, v_masks = ref.chain_of_vectors(self.rng, SIZES, kind)
            y, y_masks = ref.random_t3(self.rng, x.shape, x.stack_shape)
            V, Y = ref.dense_tangent(v, v_masks), ref.dense(y, y_masks)
            with_y, with_itself = ut3.inner(x, y, masks, y_masks), ut3.inner(x, x, masks, masks)
            for k, c in np.ndindex(len(SIZES), 2):
                with self.subTest(kind, size=float(SIZES[k]), element=c):
                    assert_close(with_y[k, c] / SIZES[k], np.sum(V[c] * Y[k, c]), scale=np.linalg.norm(V[c]) * np.linalg.norm(Y[k, c]))
                    assert_close(with_itself[k, c] / SIZES[k] ** 2, np.sum(V[c] ** 2))

    def test_refuses_open_legs_with_different_real_slots(self):
        """An open leg joins slot k with slot k, so two legs do not fit if as many slots are real but others, or if a slot past the width of x is real:
        in any element of the stack, here the second."""
        x, x_masks = ref.random_t3(self.rng, stack=(2,))
        y, y_masks = ref.random_t3(self.rng, stack=(2,), r=x.r + 1)
        for side, end, boundaries in [('left', 0, ('open', 'ones')), ('right', -1, ('ones', 'open'))]:
            leg = x_masks.tt_edge_mask[end, 1]
            for name, y_leg in [('other slots', np.append(np.roll(leg, 1), False)), ('a slot past the width', np.append(leg, True))]:
                tt_edge_mask = ref.with_legs_of(y_masks, x_masks).tt_edge_mask.copy()
                tt_edge_mask[end, 1] = y_leg
                with self.subTest(name, side=side), self.assertRaisesRegex(ValueError, side):
                    ut3.inner(x, y, x_masks, ut3.UT3Masks(y_masks.tucker_edge_mask, tt_edge_mask), *boundaries)

    def test_refuses_another_shape_or_stack(self):
        """The two are tensors of one shape, in stacks of one shape."""
        x, x_masks = ref.random_t3(self.rng, stack=(2,))
        for name, options in [('shape', dict(shape=(4, 5, 7), stack=(2,))), ('stack', dict(stack=(3,)))]:
            y, y_masks = ref.random_t3(self.rng, **options)
            with self.subTest(name), self.assertRaisesRegex(ValueError, 'inner'):
                ut3.inner(x, y, x_masks, y_masks)

    def test_refuses_a_matrix_of_other_widths(self):
        """A boundary matrix has the shape (x.r, y.r)."""
        x, x_masks = ref.random_t3(self.rng)
        y, y_masks = ref.random_t3(self.rng, r=6)
        with self.assertRaisesRegex(ValueError, 'ut3.inner: .*left'):
            ut3.inner(x, y, x_masks, y_masks, np.ones((y.r, x.r)))
        with self.assertRaisesRegex(ValueError, 'ut3.inner: .*right'):
            ut3.inner(x, y, x_masks, y_masks, 'ones', np.ones((y.r, x.r)))


def moved(x, dx, masks, c=(), left='ones', right='ones'):
    """``dX``, the derivative of the tensor of ``x`` along ``dx``. The tensor is linear in each core, so it is a sum of ``2d`` tensors: in each, one core of
    ``x`` is replaced by that of ``dx``."""
    total = 0.0
    for k, i in np.ndindex(2, x.d):
        cores = [A.copy() for A in x.supercores]
        cores[k][i] = dx[k][i]
        total = total + ref.dense_element(ut3.UT3Supercores(*cores, x.shape), masks, c, left, right)
    return total


class TestGradient(unittest.TestCase):
    """``jax.grad`` of the norm and of the inner product. The library has a rule of its own for each, since an SVD cannot be differentiated where
    singular values are equal, as the zero ones of a padded core are. (``use_orthogonalization=False`` has no SVD and no rule.)"""

    INPUTS = ('two stack axes', 'one mode', 'Tucker ranks above the modes')

    def setUp(self):
        try:
            import jax
        except ImportError:
            self.skipTest('jax is not installed')
        self.jax = jax
        x64 = jax.config.jax_enable_x64
        jax.config.update('jax_enable_x64', True)
        self.addCleanup(jax.config.update, 'jax_enable_x64', x64)
        self.rng = np.random.default_rng(3)

    def along(self, function, x, dx):
        """``<gradient, dx>``, for a function of the two supercores of ``x``."""
        gradient = self.jax.grad(function)(tuple(self.jax.numpy.asarray(A) for A in x.supercores))
        return sum(np.sum(np.asarray(g) * d) for g, d in zip(gradient, dx))

    def direction(self, x):
        return tuple(self.rng.standard_normal(A.shape) for A in x.supercores)

    def test_norm(self):
        """``<X, dX> / |X|``, summed over the stack."""
        for name in self.INPUTS:
            x, masks = ref.random_t3(self.rng, **INPUTS[name])
            dx, a, b = self.direction(x), *self.rng.standard_normal((2, x.r))
            for legs, left, right in [('closed with ones', 'ones', 'ones'), ('vectors', a, b), ('both open', 'open', 'open'), ('left open', 'open', b)]:
                with self.subTest(name, legs=legs):
                    expected = 0.0
                    for c in np.ndindex(*x.stack_shape):
                        X = ref.dense_element(x, masks, c, left, right)
                        expected += np.sum(X * moved(x, dx, masks, c, left, right)) / np.linalg.norm(X)
                    norm = lambda cores: ut3.norm(ut3.UT3Supercores(*cores, x.shape), masks, left, right).sum()
                    assert_close(self.along(norm, x, dx), expected)

    def test_norm_at_any_scale(self):
        """By default also where the square of the norm overflows or underflows: a core times ``s``, and its direction too, gives ``s`` times the
        derivative."""
        x, masks = ref.random_t3(self.rng)
        dx = self.direction(x)
        X = ref.dense(x, masks)
        expected = np.sum(X * moved(x, dx, masks)) / np.linalg.norm(X)
        for s in (1e200, 1e-200):
            with self.subTest(s=s):
                G, dG = x.tt_supercore.copy(), dx[1].copy()
                G[1], dG[1] = s * G[1], s * dG[1]
                norm = lambda cores: ut3.norm(ut3.UT3Supercores(*cores, x.shape), masks)
                assert_close(self.along(norm, ut3.UT3Supercores(x.tucker_supercore, G, x.shape), (dx[0], dG)) / s, expected)

    def test_inner(self):
        """``<dX, Y>`` in the cores of ``x``, and ``<X, dY>`` in those of ``y``, summed over the stack."""
        for name in self.INPUTS:
            x, x_masks = ref.random_t3(self.rng, **INPUTS[name])
            y, y_masks = ref.random_t3(self.rng, x.shape, x.stack_shape, n=3, r=6, N=9)
            y_masks = ref.with_legs_of(y_masks, x_masks)
            dx, dy = self.direction(x), self.direction(y)
            for legs in [('ones', 'ones'), ('open', 'open')]:
                with self.subTest(name, legs=legs):
                    in_x = in_y = scale = 0.0                                            # an inner product can be small by cancellation
                    for c in np.ndindex(*x.stack_shape):
                        X, Y = ref.dense_element(x, x_masks, c, *legs), ref.dense_element(y, y_masks, c, *legs)
                        dX, dY = moved(x, dx, x_masks, c, *legs), moved(y, dy, y_masks, c, *legs)
                        in_x, in_y = in_x + np.sum(dX * Y), in_y + np.sum(X * dY)
                        scale += np.linalg.norm(dX) * np.linalg.norm(Y) + np.linalg.norm(X) * np.linalg.norm(dY)
                    assert_close(self.along(lambda cores: ut3.inner(ut3.UT3Supercores(*cores, x.shape), y, x_masks, y_masks, *legs).sum(), x, dx), in_x, scale=scale)
                    assert_close(self.along(lambda cores: ut3.inner(x, ut3.UT3Supercores(*cores, y.shape), x_masks, y_masks, *legs).sum(), y, dy), in_y, scale=scale)


if __name__ == '__main__':
    unittest.main()
