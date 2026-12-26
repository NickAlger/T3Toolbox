# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""The boundary arguments of a Tucker tensor train (``left_boundary=``, ``right_boundary=``; docs/boundary_legs.md).

Expected values come from ``np.einsum`` on the cores, written out here: the open dense tensor
``X[a, i0, ..., i(d-1), b]`` of the chain, then contracted with the closing vectors. Boundary ranks are above 1
and differ from each other; mode sizes and ranks all differ; ``d = 1, 2, 4``; one stacked case.
"""
import string
import unittest

import numpy as np

import t3toolbox as t3t
import t3toolbox.tucker_tensor_train as t3
import t3toolbox.backend.algebra.t3_linalg as t3_linalg
import t3toolbox.backend.algebra.t3_conversions as t3_conversions

# (shape, tucker_ranks, tt_ranks, stack_shape)
STRUCTURES = (
    ((5,), (3,), (2, 4), ()),
    ((5, 6), (3, 4), (2, 5, 3), ()),
    ((4, 5, 6, 7), (3, 2, 4, 5), (2, 3, 4, 5, 3), ()),
    ((5, 6), (3, 4), (2, 5, 3), (2,)),
)


def _cores(rng, shape, tucker_ranks, tt_ranks, stack_shape):
    tucker = tuple(rng.standard_normal(stack_shape + (n, N)) for n, N in zip(tucker_ranks, shape))
    tt = tuple(rng.standard_normal(stack_shape + (tt_ranks[i], tucker_ranks[i], tt_ranks[i + 1]))
               for i in range(len(shape)))
    return tucker, tt


def _open_dense(tucker, tt):
    """X[C, a, i0, ..., i(d-1), b] by one einsum: Tucker cores into the TT chain, bonds contracted."""
    d = len(tucker)
    letters = iter(string.ascii_letters[2:])        # 'a', 'b' are the boundary legs
    modes = [next(letters) for _ in range(d)]       # physical indices
    ranks = [next(letters) for _ in range(d)]       # Tucker indices
    bonds = ['a'] + [next(letters) for _ in range(d - 1)] + ['b']
    terms = ['...' + ranks[i] + modes[i] for i in range(d)]
    terms += ['...' + bonds[i] + ranks[i] + bonds[i + 1] for i in range(d)]
    return np.einsum(','.join(terms) + '->...a' + ''.join(modes) + 'b', *tucker, *tt)


def _close_dense(X, left, right, stack_ndim):
    """Close the open dense tensor X = C+(r0, modes..., rd): a vector ((r,) or C+(r,)) contracts its leg, None
    keeps it."""
    k = X.ndim - stack_ndim - 1                     # the axes after the left leg
    if right is not None:
        X = (X * right.reshape(right.shape[:-1] + (1,) * k + right.shape[-1:])).sum(axis=-1)
        k -= 1
    if left is not None:
        X = (X * left.reshape(left.shape + (1,) * k)).sum(axis=stack_ndim)
    return X


def _between(b):
    """The matrix between two legs that are both closed with the vector ``b``; a word as it is."""
    return b if isinstance(b, str) else b[..., :, None] * b[..., None, :]


def _kind(arg):
    """A subTest label for a boundary argument."""
    return arg if isinstance(arg, str) else 'vector'


class _Case(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def boundary_choices(self, r0, rd, stack_shape):
        """The three kinds of argument on each side: 'ones', a random vector (per stack element if stacked), 'open'."""
        a = self.rng.standard_normal(stack_shape + (r0,))
        b = self.rng.standard_normal(stack_shape + (rd,))
        for left in ('ones', a, 'open'):
            for right in ('ones', b, 'open'):
                yield left, right

    @staticmethod
    def as_vector(arg, r, stack_shape):
        """The vector an argument closes with, ``None`` for an open leg: the reference's own reading of the two words."""
        if isinstance(arg, str):
            return None if arg == 'open' else np.ones(stack_shape + (r,))
        return arg


class TestDense(_Case):
    def test_to_dense_closes_and_opens_each_leg(self):
        for shape, tk, tt, C in STRUCTURES:
            tucker, cores = _cores(self.rng, shape, tk, tt, C)
            x = t3.TuckerTensorTrain(tucker, cores)
            X = _open_dense(tucker, cores)
            for left, right in self.boundary_choices(tt[0], tt[-1], C):
                with self.subTest(shape=shape, C=C, left=_kind(left), right=_kind(right)):
                    expected = _close_dense(X, self.as_vector(left, tt[0], C), self.as_vector(right, tt[-1], C), len(C))
                    result = x.to_dense(left_boundary=left, right_boundary=right)
                    self.assertEqual(expected.shape, result.shape)
                    np.testing.assert_allclose(result, expected, rtol=1e-10, atol=1e-10)

    def test_one_vector_for_the_whole_stack(self):
        tucker, cores = _cores(self.rng, (5, 6), (3, 4), (2, 5, 3), (2,))
        x = t3.TuckerTensorTrain(tucker, cores)
        a, b = self.rng.standard_normal(2), self.rng.standard_normal(3)
        expected = np.einsum('a,caijb,b->cij', a, _open_dense(tucker, cores), b)
        np.testing.assert_allclose(x.to_dense(a, b), expected, rtol=1e-10)

    def test_an_open_leg_is_an_axis_in_its_place(self):
        tucker, cores = _cores(self.rng, (5, 6), (3, 4), (2, 5, 3), ())
        x = t3.TuckerTensorTrain(tucker, cores)
        a = self.rng.standard_normal(2)
        self.assertEqual((2, 5, 6, 3), x.to_dense('open', 'open').shape)
        self.assertEqual((5, 6, 3), x.to_dense(a, 'open').shape)
        self.assertEqual((2, 5, 6), x.to_dense('open', 'ones').shape)
        self.assertEqual((2, 5, 6, 3), t3_conversions.t3_to_dense(x.data, 'open', 'open').shape)


class TestSquash(_Case):
    def test_squash_contracts_the_vectors_into_the_end_cores(self):
        for shape, tk, tt, C in STRUCTURES:
            tucker, cores = _cores(self.rng, shape, tk, tt, C)
            x = t3.TuckerTensorTrain(tucker, cores)
            X = _open_dense(tucker, cores)
            for left, right in self.boundary_choices(tt[0], tt[-1], C):
                with self.subTest(shape=shape, C=C, left=_kind(left), right=_kind(right)):
                    y = x.squash_tails(left_boundary=left, right_boundary=right)
                    self.assertEqual(tt[0] if _kind(left) == 'open' else 1, y.tt_ranks[0])
                    self.assertEqual(tt[-1] if _kind(right) == 'open' else 1, y.tt_ranks[-1])
                    self.assertEqual(x.tucker_ranks, y.tucker_ranks)
                    self.assertEqual(x.tt_ranks[1:-1], y.tt_ranks[1:-1])
                    expected = _close_dense(X, self.as_vector(left, tt[0], C), self.as_vector(right, tt[-1], C), len(C))
                    result = y.to_dense(left_boundary='open' if _kind(left) == 'open' else 'ones',
                                        right_boundary='open' if _kind(right) == 'open' else 'ones')
                    np.testing.assert_allclose(result, expected, rtol=1e-10, atol=1e-10)


class TestInnerAndNorm(_Case):
    def test_inner_closes_each_operand_or_contracts_the_open_leg(self):
        for shape, tk, tt, C in STRUCTURES:
            tucker_x, cores_x = _cores(self.rng, shape, tk, tt, C)
            tk_y = tuple(n + 1 for n in tk)
            tt_y = (tt[0],) + tuple(r + 1 for r in tt[1:-1]) + (tt[-1],)    # same boundary legs, other bonds
            tucker_y, cores_y = _cores(self.rng, shape, tk_y, tt_y, C)
            x, y = t3.TuckerTensorTrain(tucker_x, cores_x), t3.TuckerTensorTrain(tucker_y, cores_y)
            X, Y = _open_dense(tucker_x, cores_x), _open_dense(tucker_y, cores_y)
            for left, right in self.boundary_choices(tt[0], tt[-1], C):
                bl, br = self.as_vector(left, tt[0], C), self.as_vector(right, tt[-1], C)
                Xc, Yc = _close_dense(X, bl, br, len(C)), _close_dense(Y, bl, br, len(C))
                expected = (Xc * Yc).reshape(C + (-1,)).sum(axis=-1)
                for orth in (True, False):
                    with self.subTest(shape=shape, C=C, left=_kind(left), right=_kind(right), orth=orth):
                        result = x.inner(y, use_orthogonalization=orth, left_boundary=_between(left), right_boundary=_between(right))
                        np.testing.assert_allclose(result, expected, rtol=1e-9)

    def test_a_matrix_stands_between_two_legs_of_any_sizes(self):
        """On both layers, a stack with one matrix for each element or one for all; and the derivatives in the cores."""
        for C in ((), (2,)):
            x, y = (t3.TuckerTensorTrain(*_cores(self.rng, (4, 5, 3), tk, tt, C))
                    for tk, tt in (((3, 2, 2), (2, 3, 2, 4)), ((2, 3, 2), (3, 2, 3, 1))))
            X, Y = _open_dense(*x.data), _open_dense(*y.data)
            for stack in {(), C}:
                L, R = self.rng.standard_normal(stack + (2, 3)), self.rng.standard_normal(stack + (4, 1))
                full = lambda M: np.broadcast_to(M, C + M.shape[-2:])
                expected = np.einsum('...aijkc,...ab,...cd,...bijkd->...', X, full(L), full(R), Y)
                left_only = np.einsum('...aijkc,...ab,...bijkd->...', X, full(L), Y)              # ones at the right
                ux, uy = (t3t.UniformTuckerTensorTrain.from_t3(z, **pads) for z, pads in ((x, dict(r=5)), (y, dict(N=6))))
                wide = lambda M: np.pad(M, [(0, 0)] * (M.ndim - 2) + [(0, u.r - k) for u, k in zip((ux, uy), M.shape[-2:])],
                                        constant_values=1e3)                                     # real slots first; what is off them is not read
                for a, b, M_L, M_R in ((x, y, L, R), (ux, uy, wide(L), wide(R))):
                    for orth in (True, False):
                        with self.subTest(C=C, stack=stack, layer=type(a).__name__, orth=orth):
                            np.testing.assert_allclose(a.inner(b, M_L, M_R, use_orthogonalization=orth), expected, rtol=1e-9)
                            np.testing.assert_allclose(a.inner(b, M_L, use_orthogonalization=orth), left_only, rtol=1e-9)
                grad = t3_linalg.t3_inner_product_corewise_transpose(x.data, y.data, L, R)
                pairing = sum(np.sum(g * c, axis=tuple(range(len(C), g.ndim))) for g, c in zip(grad[0] + grad[1], y.data[0] + y.data[1]))
                np.testing.assert_allclose(pairing, 6 * expected, rtol=1e-9)                 # Euler: degree 2 d = 6

    def test_ones_closes_each_operand_with_ones_of_its_own_size(self):
        tucker_x, cores_x = _cores(self.rng, (5, 6, 4), (3, 4, 2), (2, 5, 3, 4), ())
        tucker_y, cores_y = _cores(self.rng, (5, 6, 4), (2, 3, 3), (3, 2, 4, 1), ())
        x, y = t3.TuckerTensorTrain(tucker_x, cores_x), t3.TuckerTensorTrain(tucker_y, cores_y)
        X, Y = _open_dense(tucker_x, cores_x).sum(axis=(0, -1)), _open_dense(tucker_y, cores_y).sum(axis=(0, -1))
        np.testing.assert_allclose(x.inner(y), np.sum(X * Y), rtol=1e-10)

    def test_norm(self):
        for shape, tk, tt, C in STRUCTURES:
            tucker, cores = _cores(self.rng, shape, tk, tt, C)
            x = t3.TuckerTensorTrain(tucker, cores)
            X = _open_dense(tucker, cores)
            for left, right in self.boundary_choices(tt[0], tt[-1], C):
                Xc = _close_dense(X, self.as_vector(left, tt[0], C), self.as_vector(right, tt[-1], C), len(C))
                expected = np.sqrt((Xc ** 2).reshape(C + (-1,)).sum(axis=-1))
                for orth in (True, False):
                    with self.subTest(shape=shape, C=C, left=_kind(left), right=_kind(right), orth=orth):
                        result = x.norm(use_orthogonalization=orth, left_boundary=left, right_boundary=right)
                        np.testing.assert_allclose(result, expected, rtol=1e-9)

    def test_corewise_transpose_and_hessian_follow_the_inner_product(self):
        """Euler's identities: ``<z, Phi(theta)>`` is homogeneous of degree 2d in the cores of theta, so the
        gradient pairs with theta to 2d times it, and the Hessian maps theta to (2d - 1) times the gradient."""
        for shape, tk, tt, C in STRUCTURES[:3]:
            d = len(shape)
            theta = _cores(self.rng, shape, tk, tt, C)
            z = _cores(self.rng, shape, tuple(n + 1 for n in tk),
                       (tt[0],) + tuple(r + 1 for r in tt[1:-1]) + (tt[-1],), C)
            Z, T = _open_dense(*z), _open_dense(*theta)
            for left, right in self.boundary_choices(tt[0], tt[-1], C):
                with self.subTest(shape=shape, left=_kind(left), right=_kind(right)):
                    bl, br = self.as_vector(left, tt[0], C), self.as_vector(right, tt[-1], C)
                    value = np.sum(_close_dense(Z, bl, br, 0) * _close_dense(T, bl, br, 0))
                    grad = t3_linalg.t3_inner_product_corewise_transpose(z, theta, _between(left), _between(right))
                    pairing = sum(np.sum(g * c) for g, c in zip(grad[0] + grad[1], theta[0] + theta[1]))
                    np.testing.assert_allclose(pairing, 2 * d * value, rtol=1e-9)
                    hess = t3_linalg.t3_inner_product_corewise_hessian(z, theta, theta, _between(left), _between(right))
                    for h, g in zip(hess[0] + hess[1], grad[0] + grad[1]):
                        np.testing.assert_allclose(h, (2 * d - 1) * g, rtol=1e-9, atol=1e-9)


    def test_gradient_and_hessian_against_differences_of_the_dense_value(self):
        """``<grad, dtheta>`` and ``<e, H dtheta>`` against central differences of the dense value in random
        directions, with every kind of argument on each side."""
        def axpy(a, s, b):
            return tuple(tuple(u + s * v for u, v in zip(p, q)) for p, q in zip(a, b))

        def dot(a, b):
            return sum(np.sum(u * v) for u, v in zip(a[0] + a[1], b[0] + b[1]))

        for shape, tk, tt, C in STRUCTURES[:3]:
            theta = _cores(self.rng, shape, tk, tt, C)
            z = _cores(self.rng, shape, tuple(n + 1 for n in tk),
                       (tt[0],) + tuple(r + 1 for r in tt[1:-1]) + (tt[-1],), C)
            dth, e = _cores(self.rng, shape, tk, tt, C), _cores(self.rng, shape, tk, tt, C)
            Z = _open_dense(*z)
            for left, right in self.boundary_choices(tt[0], tt[-1], C):
                with self.subTest(shape=shape, left=_kind(left), right=_kind(right)):
                    bl, br = self.as_vector(left, tt[0], C), self.as_vector(right, tt[-1], C)
                    Zc = _close_dense(Z, bl, br, 0)
                    f = lambda th: np.sum(Zc * _close_dense(_open_dense(*th), bl, br, 0))
                    h = 1e-4
                    fd_grad = (f(axpy(theta, h, dth)) - f(axpy(theta, -h, dth))) / (2 * h)
                    grad = t3_linalg.t3_inner_product_corewise_transpose(z, theta, _between(left), _between(right))
                    np.testing.assert_allclose(dot(grad, dth), fd_grad, rtol=1e-6)
                    h = 3e-4
                    fd_hess = (f(axpy(axpy(theta, h, dth), h, e)) - f(axpy(axpy(theta, h, dth), -h, e))
                               - f(axpy(axpy(theta, -h, dth), h, e)) + f(axpy(axpy(theta, -h, dth), -h, e))) / (4 * h * h)
                    hess = t3_linalg.t3_inner_product_corewise_hessian(z, theta, dth, _between(left), _between(right))
                    np.testing.assert_allclose(dot(e, hess), fd_hess, rtol=1e-5)


class TestSum(_Case):
    def test_full_sum(self):
        for shape, tk, tt, C in STRUCTURES:
            tucker, cores = _cores(self.rng, shape, tk, tt, C)
            x = t3.TuckerTensorTrain(tucker, cores)
            X = _open_dense(tucker, cores)
            d = len(shape)
            for left, right in self.boundary_choices(tt[0], tt[-1], C):
                with self.subTest(shape=shape, C=C, left=_kind(left), right=_kind(right)):
                    summed = X.sum(axis=tuple(range(len(C) + 1, len(C) + 1 + d)))     # C + (r0, rd)
                    expected = _close_dense(summed, self.as_vector(left, tt[0], C),
                                            self.as_vector(right, tt[-1], C), len(C))
                    np.testing.assert_allclose(x.sum(left_boundary=left, right_boundary=right), expected,
                                               rtol=1e-9, atol=1e-9)

    def test_a_partial_sum_contracts_only_an_array(self):
        """A partial sum is a chain: an array is contracted into its end core; 'ones' and 'open' keep the leg."""
        tucker, cores = _cores(self.rng, (4, 5, 6, 7), (3, 2, 4, 5), (2, 3, 4, 5, 3), ())
        x = t3.TuckerTensorTrain(tucker, cores)
        X = _open_dense(tucker, cores)
        a = self.rng.standard_normal(2)
        s = x.sum(axis=(1, 3), left_boundary=a, right_boundary='open')
        self.assertEqual((1, 3), (s.tt_ranks[0], s.tt_ranks[-1]))
        np.testing.assert_allclose(s.to_dense(right_boundary='open'), np.einsum('a,aijklb->ikb', a, X), rtol=1e-10)
        for left in ('ones', 'open'):
            with self.subTest(left=_kind(left)):
                s = x.sum(axis=(1, 3), left_boundary=left)
                self.assertEqual((2, 3), (s.tt_ranks[0], s.tt_ranks[-1]))          # the legs are kept
                np.testing.assert_allclose(s.to_dense('open', 'open'), X.sum(axis=(2, 4)), rtol=1e-10)


class TestSumStack(_Case):
    def test_sums_share_the_legs_and_the_direct_sum_joins_them(self):
        """As matrices of tensors between their legs: a sum adds them, a direct sum is block diagonal."""
        for C in ((3,), (3, 2)):
            tucker, cores = _cores(self.rng, (4, 5, 6), (3, 2, 4), (2, 3, 4, 3), C)
            x = t3.TuckerTensorTrain(tucker, cores)
            X = x.to_dense('open', 'open')
            s = x.sum_stack(axis=0)
            self.assertEqual((2, 9, 12, 3), s.tt_ranks)
            np.testing.assert_allclose(s.to_dense('open', 'open'), X.sum(axis=0), rtol=1e-10, atol=1e-10)
        x, y = (t3.TuckerTensorTrain(*_cores(self.rng, (4, 5, 6), (3, 2, 4), r, (2,))) for r in ((2, 3, 4, 3), (2, 1, 2, 3)))
        X, Y = x.to_dense('open', 'open'), y.to_dense('open', 'open')
        for z, Z in ((x + y, X + Y), (x - y, X - Y)):
            self.assertEqual((2, 4, 6, 3), z.tt_ranks)
            np.testing.assert_allclose(z.to_dense('open', 'open'), Z, atol=1e-10)
        z = x.direct_sum(y)
        self.assertEqual((4, 4, 6, 6), z.tt_ranks)
        Z = z.to_dense('open', 'open').reshape((2, 2, 2, 4, 5, 6, 2, 3))      # C, then the legs (block, a) and (block, b)
        for i in range(2):
            for j in range(2):
                np.testing.assert_allclose(Z[:, i, :, ..., j, :], (X if i == 0 else Y) if i == j else 0 * X, atol=1e-10)

    def test_a_number_in_an_environment(self):
        x = t3.TuckerTensorTrain(*_cores(self.rng, (4, 5, 6), (3, 2, 4), (2, 3, 4, 3), (2,)))
        s = np.array([1.5, -2.0])
        for a, b in (('ones', 'ones'), (self.rng.standard_normal(2), self.rng.standard_normal((2, 3))), ('open', 'ones'), ('open', 'open')):
            z = t3.TuckerTensorTrain(*t3_linalg.t3_plus_scalar(x.data, s, a, b))
            D = x.to_dense(a, b)
            self.assertEqual((2, 4, 5, 3), z.tt_ranks)
            np.testing.assert_allclose(z.to_dense(a, b), D + s.reshape((2,) + (1,) * (D.ndim - 1)), atol=1e-10)


class TestTruncation(_Case):
    def test_t3svd_keeps_an_open_leg_and_reproduces_the_tensor(self):
        for shape, tk, tt, C in STRUCTURES:
            tucker, cores = _cores(self.rng, shape, tk, tt, C)
            x = t3.TuckerTensorTrain(tucker, cores)
            X = _open_dense(tucker, cores)
            for left, right in self.boundary_choices(tt[0], tt[-1], C):
                with self.subTest(shape=shape, C=C, left=_kind(left), right=_kind(right)):
                    y, _, ss_tt = x.squash_tails(left, right).t3svd()
                    self.assertEqual(tt[0] if _kind(left) == 'open' else 1, y.tt_ranks[0])
                    self.assertEqual(tt[-1] if _kind(right) == 'open' else 1, y.tt_ranks[-1])
                    expected = _close_dense(X, self.as_vector(left, tt[0], C), self.as_vector(right, tt[-1], C), len(C))
                    result = y.to_dense(left_boundary='open' if _kind(left) == 'open' else 'ones',
                                        right_boundary='open' if _kind(right) == 'open' else 'ones')
                    np.testing.assert_allclose(result, expected, rtol=1e-9, atol=1e-9)

    def test_the_end_spectrum_of_an_open_leg_is_its_spectrum(self):
        tucker, cores = _cores(self.rng, (4, 5, 6), (3, 2, 4), (3, 4, 5, 2), ())
        x = t3.TuckerTensorTrain(tucker, cores)
        X = _open_dense(tucker, cores)                       # (3, 4, 5, 6, 2)
        _, _, ss_tt = x.t3svd()
        np.testing.assert_allclose(ss_tt[0], np.linalg.svd(X.reshape(3, -1), compute_uv=False), rtol=1e-9)
        np.testing.assert_allclose(ss_tt[-1], np.linalg.svd(X.reshape(-1, 2), compute_uv=False), rtol=1e-9)

    def test_a_rank_cap_does_not_truncate_an_open_leg(self):
        tucker, cores = _cores(self.rng, (4, 5, 6), (3, 2, 4), (3, 4, 5, 2), ())
        x = t3.TuckerTensorTrain(tucker, cores)
        y, _, _ = x.t3svd(max_tt_ranks=1)
        self.assertEqual((3, 1, 1, 2), y.tt_ranks)

    def test_rank_adjustment_sweep_and_share_with_an_open_leg(self):
        tucker, cores = _cores(self.rng, (4, 5, 6), (3, 2, 4), (3, 4, 5, 2), ())
        x = t3.TuckerTensorTrain(tucker, cores)
        X = _open_dense(tucker, cores)
        y = x.rank_adjustment_sweep('right_to_left')
        np.testing.assert_allclose(y.to_dense('open', 'open'), X, rtol=1e-9, atol=1e-9)
        s = x.share((0, 1, 2))
        np.testing.assert_allclose(s.to_dense('open', 'open'), X, rtol=1e-9, atol=1e-9)

    def test_sharing_paths_with_a_vector_on_one_side_and_an_open_leg_on_the_other(self):
        """A real sharing group (modes 0, 1, 3 tied): the grouped t3svd, both grouped sweeps and share."""
        sharing = (0, 0, 1, 0)
        tucker, cores = _cores(self.rng, (5, 5, 4, 5), (3, 3, 2, 3), (3, 4, 5, 4, 2), ())
        tucker = (tucker[0], tucker[0], tucker[2], tucker[0])                 # tied factors
        x = t3.TuckerTensorTrain(tucker, cores)
        a = self.rng.standard_normal(3)
        expected = np.einsum('a,aijklb->ijklb', a, _open_dense(tucker, cores))   # left closed with a, right open

        x = x.squash_tails(a, 'open')

        def check(y):
            self.assertEqual((1, 2), (y.tt_ranks[0], y.tt_ranks[-1]))
            self.assertTrue(y.data[0][0] is y.data[0][1] and y.data[0][0] is y.data[0][3])
            np.testing.assert_allclose(y.to_dense(right_boundary='open'), expected, rtol=1e-9, atol=1e-9)

        y, _, ss_tt = x.t3svd(sharing=sharing)
        check(y)
        np.testing.assert_allclose(ss_tt[-1], np.linalg.svd(expected.reshape(-1, 2), compute_uv=False), rtol=1e-9)
        for direction in ('right_to_left', 'left_to_right'):
            with self.subTest(direction=direction):
                check(x.rank_adjustment_sweep(direction, sharing=sharing))
        check(x.share(sharing))

    def test_truncate_the_closed_tensor_by_closing_it_first(self):
        """The tensor with its legs, and the closed one, are different tensors to truncate: here the closed one is small."""
        tucker, cores = _cores(self.rng, (4, 5, 6), (2, 2, 2), (1, 2, 2, 1), ())
        x = 1e-3 * t3.TuckerTensorTrain(tucker, cores)
        big = t3.TuckerTensorTrain(*_cores(self.rng, (4, 5, 6), (2, 2, 2), (1, 2, 2, 1), ()))
        y = x.direct_sum(big).direct_sum(-big)                                     # closed with ones it is x
        X = x.to_dense()
        self.assertGreater(np.linalg.norm(y.t3svd(max_tucker_ranks=2, max_tt_ranks=2)[0].to_dense() - X), 0.9 * np.linalg.norm(X))
        np.testing.assert_allclose(y.squash_tails().t3svd(max_tucker_ranks=2, max_tt_ranks=2)[0].to_dense(), X, atol=1e-10)


class TestMinimalRanks(_Case):
    def test_the_legs_keep_their_sizes(self):
        get = t3.TuckerTensorTrain.get_minimal_ranks
        shape, tk = (4, 5, 6), (9, 9, 9)
        for tt, expected in (((1, 50, 50, 1), (1, 4, 6, 1)), ((7, 50, 50, 3), (7, 28, 18, 3)), ((7, 50, 50, 1), (7, 28, 6, 1))):
            self.assertEqual(((4, 5, 6), expected), get(shape, tk, tt))
        self.assertEqual(((0, 0, 0), (1, 0, 0, 1)), get(shape, (0, 0, 0), (1, 0, 0, 1)))

    def test_minimal_ranks_of_the_open_tensor_are_its_unfolding_ranks(self):
        """Generic cores: the minimal TT ranks with both legs open are the ranks of the open tensor's unfoldings."""
        shape, tk, tt = (3, 4, 2), (3, 3, 2), (2, 7, 7, 3)
        tucker, cores = _cores(self.rng, shape, tk, tt, ())
        X = _open_dense(tucker, cores)                       # (2, 3, 4, 2, 3)
        _, min_tt = t3.TuckerTensorTrain.get_minimal_ranks(shape, tk, tt)
        dims = X.shape
        unfolding_ranks = tuple(np.linalg.matrix_rank(X.reshape(int(np.prod(dims[:k + 1])), -1))
                                for k in range(len(shape) + 1))
        self.assertEqual(unfolding_ranks, min_tt)

    def test_oversampled_and_numerically_minimal_keep_an_open_leg(self):
        tucker, cores = _cores(self.rng, (4, 5, 6), (2, 2, 2), (3, 2, 2, 2), ())
        x = t3.TuckerTensorTrain(tucker, cores)
        _, tt = x.oversampled_ranks(1)
        self.assertEqual((3, 2), (tt[0], tt[-1]))
        self.assertTrue(x.has_numerically_minimal_ranks())


class TestSegments(_Case):
    def test_segment_then_concatenate_is_the_identity_on_the_cores(self):
        tucker, cores = _cores(self.rng, (4, 5, 6, 7), (3, 2, 4, 5), (2, 3, 4, 5, 3), (2,))
        x = t3.TuckerTensorTrain(tucker, cores)
        y = t3.TuckerTensorTrain.concatenate([x.segment(0, 1), x.segment(1, 3), x.segment(3, 4)])
        for u, v in zip(x.tucker_cores + x.tt_cores, y.tucker_cores + y.tt_cores):
            np.testing.assert_array_equal(u, v)


class TestRaises(_Case):
    def setUp(self):
        super().setUp()
        tucker, cores = _cores(self.rng, (4, 5, 6), (3, 2, 4), (3, 4, 5, 2), ())
        self.x = t3.TuckerTensorTrain(tucker, cores)

    def test_wrong_size_type_or_string(self):
        with self.assertRaises(ValueError):
            self.x.to_dense(left_boundary=np.ones(2))
        with self.assertRaises(ValueError):
            self.x.squash_tails(right_boundary=np.ones((5, 2)))         # a stack the T3 does not have
        with self.assertRaisesRegex(TypeError, r"left_boundary must be one of.*got 'zeros'"):
            self.x.norm(left_boundary='zeros')                          # a string other than 'ones'
        with self.assertRaises(TypeError):
            self.x.to_dense(left_boundary=[1.0, 1.0, 1.0])

    def test_open_leg_sizes_must_agree_in_an_inner_product(self):
        tucker, cores = _cores(self.rng, (4, 5, 6), (3, 2, 4), (2, 4, 5, 2), ())
        y = t3.TuckerTensorTrain(tucker, cores)
        with self.assertRaises(ValueError):
            self.x.inner(y, left_boundary='open')
        with self.assertRaises(ValueError):
            self.x.inner(y, left_boundary=np.ones((3, 3)))             # y's left leg has size 2
        with self.assertRaises(ValueError):
            self.x.inner(y, left_boundary=np.ones(3))                  # a vector is not a matrix between two legs
        with self.assertRaisesRegex(TypeError, 'other is dense'):
            self.x.inner(np.ones((4, 5, 6)), left_boundary=np.ones((3, 2)))

    def test_the_svd_step_at_an_end_core_has_no_neighbour(self):
        for x in (self.x, self.x.squash_tails()):
            with self.assertRaisesRegex(ValueError, 'last TT core'):
                x.left_svd_tt_core(-1)
            with self.assertRaisesRegex(ValueError, 'first TT core'):
                x.right_svd_tt_core(0)


if __name__ == '__main__':
    unittest.main()
