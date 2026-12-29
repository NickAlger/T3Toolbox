# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""The backend's checks of a uniform frame and of the centers of a point, on raw arrays.

- ``ufv_frame_orthogonality_residual`` is the largest entry of ``Q^T Q - I`` over the cores of a frame, each as a matrix ``Q`` whose columns are its edge towards
  the slot;
- ``ufv_centers_consistency_residual`` is the largest ``|T - x|`` over the centers, and ``|x|``. ``T`` is the tensor of one center in its slot, ``x`` that of the
  last TT center, and both have their boundary legs as axes;
- ``ufv_supercores_allclose`` is ``|a - b| <= atol + rtol max(|a|, |b|)`` for two tuples of arrays. It takes no masks, so every entry is real.

Each gives one answer for each element of the stack.
"""
import itertools
import unittest

import numpy as np

import t3toolbox.uniform as ut3
import _uniform_reference as ref
from _uniform_reference import assert_close
from t3toolbox.backend.algebra.ufv_operations import ufv_centers_consistency_residual, ufv_frame_orthogonality_residual, ufv_supercores_allclose

INPUTS = {
    'no stack':       dict(),
    'two stack axes': dict(stack=(2, 3)),
    'one mode':       dict(shape=(4,), stack=(2,)),
    'a leg of rank 0 in one element': dict(stack=(2,), legs=(np.array([0, 2]), 3)),
}

COLUMNS = {  # two columns, and the largest entry of |Q^T Q - I|
    'too short':      (np.array([[0.5, 0.0], [0.0, 0.5]]), 0.75),        # on the diagonal, and negative before the absolute value
    'not orthogonal': (np.array([[1.0, 0.6], [0.0, 0.8]]), 0.6),         # off the diagonal
}


def frame_of_columns(D, U, L, R):
    """The four arrays of a frame of one mode, every edge of size 2, from the columns ``Q`` of its four cores. A TT core has zeros below its ``Q``."""
    zero = np.zeros((2, 2))
    cores = D.T, np.stack([U, zero], axis=2), np.stack([L, zero], axis=0), np.stack([R.T, zero], axis=2)
    return tuple(A[None] for A in cores)


def largest_deviation(frame, masks, c):
    """The largest ``|Q^T Q - I|`` over the cores of the frame of stack element ``c``."""
    D, U, L, R = ref.frame_blocks(frame, masks, c)
    grams = ([np.einsum('jo,ko->jk', A, A) for A in D] + [np.einsum('ajb,akb->jk', A, A) for A in U]
             + [np.einsum('ajb,ajc->bc', A, A) for A in L] + [np.einsum('ajb,cjb->ac', A, A) for A in R])
    return max(np.abs(M - np.eye(len(M))).max(initial=0.0) for M in grams)


def tensors_of_centers(p, masks, c):
    """The tensors of the centers of stack element ``c``, each alone in its slot: ``d`` of the Tucker centers, and ``d`` of the TT centers. The last is the
    point."""
    D, U, L, R = ref.frame_blocks(p.frame, masks, c)
    Vc, Hc = ref.coordinate_blocks(p, masks, c)
    return ([ref.chain(D[:i] + [Vc[i]] + D[i + 1:], L[:i] + [U[i]] + R[i + 1:]) for i in range(p.d)],
            [ref.chain(D, L[:i] + [Hc[i]] + R[i + 1:]) for i in range(p.d)])


class TestUfvFrameOrthogonalityResidual(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def assert_definition(self, frame, masks):
        expected = np.array([largest_deviation(frame, masks, c) for c in np.ndindex(*frame.stack_shape)]).reshape(frame.stack_shape)
        assert_close(ufv_frame_orthogonality_residual(frame.supercores, frame.shape, masks.data), expected)

    def test_definition(self):
        """The largest entry of Q^T Q - I over all cores Q, for a frame with no special property."""
        for name, options in INPUTS.items():
            with self.subTest(name):
                self.assert_definition(*ref.random_frame(self.rng, **options))

    def test_each_core_counts(self):
        """In element (k, i) of the stack one core is far larger than the others, and has the largest entry: that of mode i in family k of D, U, L, R."""
        frame, masks = ref.random_frame(self.rng, stack=(4, 3))
        for k, i in np.ndindex(4, 3):
            frame.supercores[k][i, k, i] *= 100.0
        self.assert_definition(frame, masks)

    def test_short_or_slanted_columns(self):
        """Every entry of Q^T Q - I counts, whatever its place and its sign, in each of the four families."""
        masks = tuple(np.ones((edges, 2), dtype=bool) for edges in (1, 1, 2, 2))
        for k, (name, (Q, expected)) in itertools.product(range(4), COLUMNS.items()):
            with self.subTest(name, family='DULR'[k]):
                frame = frame_of_columns(*(Q if j == k else np.eye(2) for j in range(4)))
                assert_close(ufv_frame_orthogonality_residual(frame, (2,), masks), np.array(expected))

    def test_edges_of_width_zero(self):
        """Without a column nothing deviates."""
        frame, masks = ref.random_frame(self.rng, masks=ut3.UT3FrameMasks(*(np.zeros((edges, 0), dtype=bool) for edges in (3, 3, 4, 4))))
        assert_close(ufv_frame_orthogonality_residual(frame.supercores, frame.shape, masks.data), np.array(0.0), scale=1.0)

    def test_orthonormal(self):
        """Zero for an orthonormal frame."""
        frame, masks = ref.random_frame(self.rng, stack=(2,), orthonormal=True)
        assert_close(ufv_frame_orthogonality_residual(frame.supercores, frame.shape, masks.data), np.zeros(2), scale=1.0)


class TestUfvCentersConsistencyResidual(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1)

    def assert_definition(self, p, masks):
        """The largest |T - x| and |x|, with the Tucker centers and without them."""
        for name, Vc in [('Vc', p.tucker_centers), ('no Vc', None)]:
            expected = np.zeros((2,) + p.stack_shape)
            for c in np.ndindex(*p.stack_shape):
                of_Vc, of_Hc = tensors_of_centers(p, masks, c)
                x = of_Hc[-1]
                compared = of_Hc if Vc is None else of_Vc + of_Hc
                expected[(slice(None),) + c] = max(np.linalg.norm(T - x) for T in compared), np.linalg.norm(x)
            error, norm = ufv_centers_consistency_residual(p.frame.supercores, (Vc, p.tt_centers), p.shape, masks.data)
            with self.subTest(name):
                assert_close(error, expected[0], scale=expected.max())
                assert_close(norm, expected[1], scale=expected.max())

    def test_definition(self):
        """For centers that are any numbers, at a frame with no special property."""
        for name, options in INPUTS.items():
            with self.subTest(name):
                frame, masks = ref.random_frame(self.rng, **options)
                self.assert_definition(ref.random_tangent(self.rng, frame, masks, cls=ut3.UT3BasePointSupercores), masks)

    def test_consistent_centers(self):
        """Zero where every center gives one tensor: the cores of a T3 are such a frame and its centers, D = Vc = B and U = L = R = Hc = G. With one center times
        1.5, in element (k, i) that of mode i in family k of Vc, Hc, the residual is half the norm of T."""
        x, m = ref.random_t3(self.rng, stack=(2, 3))
        B, G = x.supercores
        masks = (m.tucker_edge_mask, m.tucker_edge_mask, m.tt_edge_mask, m.tt_edge_mask)
        size = np.array([np.linalg.norm(ref.dense_element(x, m, c, 'open', 'open')) for c in np.ndindex(2, 3)]).reshape(2, 3)
        error, norm = ufv_centers_consistency_residual((B, G, G, G), (B, G), x.shape, masks)
        assert_close(norm, size)
        assert_close(error / size, np.zeros((2, 3)), scale=1.0)
        centers = (B.copy(), G.copy())
        for k, i in np.ndindex(2, 3):
            centers[k][i, k, i] *= 1.5
        error, norm = ufv_centers_consistency_residual((B, G, G, G), centers, x.shape, masks)
        assert_close(error, 0.5 * size)
        assert_close(norm, size * np.array([[1.0, 1.0, 1.0], [1.0, 1.0, 1.5]]))              # the last TT center is the point

    def test_scaled_cores(self):
        """A factor moved from a Tucker core D_i to the TT cores above it changes no tensor, and consistent centers stay consistent to rounding."""
        x, m = ref.random_t3(self.rng)
        B, G = x.supercores
        masks = (m.tucker_edge_mask, m.tucker_edge_mask, m.tt_edge_mask, m.tt_edge_mask)
        for factor in (1e-8, 1e8):
            for i in range(3):
                s = np.where(np.arange(3) == i, factor, 1.0)
                D, H = B * s[:, None, None], G / s[:, None, None, None]
                error, norm = ufv_centers_consistency_residual((D, G, H, H), (B, H), x.shape, masks)
                with self.subTest(factor=factor, mode=i):
                    assert_close(error / norm, 0.0, scale=1.0)

    def test_many_modes(self):
        """No dense tensor is formed: it would have 100^12 entries here. One TT center times 1.01 is off by a hundredth of the norm."""
        B, G = self.rng.standard_normal((12, 3, 100)), self.rng.standard_normal((12, 4, 3, 4))
        masks = tuple(np.ones(shape, dtype=bool) for shape in ((12, 3), (12, 3), (13, 4), (13, 4)))
        Hc = G * np.where(np.arange(12) == 5, 1.01, 1.0)[:, None, None, None]
        for center, expected in [(G, 0.0), (Hc, 0.01)]:
            error, norm = ufv_centers_consistency_residual((B, G, G, G), (B, center), (100,) * 12, masks)
            with self.subTest(expected=expected):
                assert_close(error / norm, expected, scale=1.0)

    def test_numbers_that_cannot_be_had(self):
        """nan for both, and no error, in the element of the stack with a nan or an inf at a real slot. The other keeps its own."""
        frame, masks = ref.random_frame(self.rng, stack=(2,))
        p = ref.random_tangent(self.rng, frame, masks, cls=ut3.UT3BasePointSupercores)
        good = ufv_centers_consistency_residual(frame.supercores, p.centers, p.shape, masks.data)
        for factor in (np.nan, np.inf):
            arrays = [A.copy() for A in frame.supercores + p.centers]
            for A, real in zip(arrays, ref.frame_real_slots(p.shape, frame.N, masks) + ref.coordinate_real_slots(p.shape, frame.N, masks)):
                A[:, 0][real[:, 0]] *= factor
            with self.subTest(factor=str(factor)):
                bad = ufv_centers_consistency_residual(tuple(arrays[:4]), tuple(arrays[4:]), p.shape, masks.data)
                for number, before in zip(bad, good):
                    self.assertTrue(np.isnan(number[0]))
                    assert_close(number[1], before[1])

    @unittest.skip('never returns: the SVD of numpy does not end on a matrix with an inf, which the products of the cores give')
    def test_a_norm_that_is_too_large_a_number(self):
        """nan for both, and no error, where every core is finite and the norm of the tensors is not."""
        rng = np.random.default_rng(5)                                                             # many other draws do return, and give nan
        frame, masks = ref.random_frame(rng, junk=0.0)
        p = ref.random_tangent(rng, frame, masks, junk=0.0, cls=ut3.UT3BasePointSupercores)
        frame, centers = (tuple(1e200 * A for A in arrays) for arrays in (frame.supercores, p.centers))
        with np.errstate(all='ignore'):
            self.assertTrue(np.all(np.isnan(ufv_centers_consistency_residual(frame, centers, p.shape, masks.data))))

    def test_refuses_no_tt_centers(self):
        """The point is read through the last TT center, so the TT centers are not optional."""
        frame, masks = ref.random_frame(self.rng)
        p = ref.random_tangent(self.rng, frame, masks, cls=ut3.UT3BasePointSupercores)
        with self.assertRaisesRegex(ValueError, 'Hc'):
            ufv_centers_consistency_residual(frame.supercores, (p.tucker_centers, None), p.shape, masks.data)


class TestUfvSupercoresAllclose(unittest.TestCase):
    def test_definition(self):
        """|a - b| <= atol + rtol max(|a|, |b|), the norms over all the arrays together: the answer turns there, for each element of the stack."""
        rng = np.random.default_rng(2)
        for stack in [(), (2,), (2, 3), (3, 3)]:                                                        # (3, 3): as long as the mode axis
            a, b = ([rng.standard_normal((3,) + stack + core) for core in ((4, 6), (5, 4, 7), (7, 4, 7))] for _ in range(2))
            b = [3.0 * B for B in b]                                                                       # b is the larger one
            norm = lambda arrays: np.array([np.linalg.norm(np.concatenate([A[(slice(None),) + c].ravel() for A in arrays]))
                                            for c in np.ndindex(*stack)]).reshape(stack)
            distance, size = norm([A - B for A, B in zip(a, b)]), np.maximum(norm(a), norm(b))
            for c in np.ndindex(*stack):
                for near in (1 - 1e-6, 1 + 1e-6):
                    atol, rtol = near * distance[c], near * distance[c] / size[c]
                    for x, y in [(a, b), (b, a)]:
                        with self.subTest(stack=stack, c=c, near=near, larger='second' if y is b else 'first'):
                            x, y = tuple(x), tuple(y)
                            np.testing.assert_array_equal(ufv_supercores_allclose(x, y, len(stack), rtol), distance <= rtol * size)
                            np.testing.assert_array_equal(ufv_supercores_allclose(x, y, len(stack), 0.0, atol), distance <= atol)
                            np.testing.assert_array_equal(ufv_supercores_allclose(x, y, len(stack), rtol / 2, atol / 2), distance <= atol / 2 + rtol / 2 * size)

    def test_a_distance_of_zero(self):
        """a is close to itself at tolerances of zero."""
        a = (np.random.default_rng(3).standard_normal((3, 2, 4, 6)),)
        np.testing.assert_array_equal(ufv_supercores_allclose(a, a, 1, 0.0, 0.0), [True, True])

    def test_very_large_and_very_small(self):
        """a and 2 a differ by half of |2 a|, also where the squares of the numbers are 0 or inf."""
        a = np.random.default_rng(4).standard_normal((3, 4, 6))
        for size in (1e-200, 1e200):
            with self.subTest(size=size):
                self.assertFalse(ufv_supercores_allclose((size * a,), (2 * size * a,), 0, 0.49))
                self.assertTrue(ufv_supercores_allclose((size * a,), (2 * size * a,), 0, 0.51))

    def test_refuses_arrays_of_other_shapes(self):
        """What numpy would broadcast is an error, and so is a tuple with an array more."""
        a = (np.ones((3, 2, 4, 6)),)
        for name, b in [('a stack axis of size one', (np.ones((3, 1, 4, 6)),)), ('a width of one', (np.ones((3, 2, 1, 6)),)), ('two arrays', a + a)]:
            with self.subTest(name), self.assertRaises(ValueError):
                ufv_supercores_allclose(a, b, 1, 1e-9)


class TestMasksThatDoNotFit(unittest.TestCase):
    def test_refused(self):
        """Masks that differ from the frame in one width, in d or in the stack are an error in both residuals."""
        rng = np.random.default_rng(5)
        frame, masks = ref.random_frame(rng, stack=(2, 3))
        p = ref.random_tangent(rng, frame, masks, cls=ut3.UT3BasePointSupercores)
        m = masks.data
        cases = [('the width of ' + name, m[:k] + (m[k][..., 1:],) + m[k + 1:]) for k, name in enumerate(('down', 'up', 'left', 'right'))]
        cases += [('d', tuple(A[1:] for A in m)), ('a stack axis of size one', tuple(A[:, 1:] for A in m))]
        for name, wrong in cases:
            with self.subTest(name):
                with self.assertRaises(ValueError):
                    ufv_frame_orthogonality_residual(frame.supercores, p.shape, wrong)
                with self.assertRaises(ValueError):
                    ufv_centers_consistency_residual(frame.supercores, p.centers, p.shape, wrong)


if __name__ == '__main__':
    unittest.main()
