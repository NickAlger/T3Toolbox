# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""Checks of a uniform frame and of a point: measured, answered yes or no, and compared with another.

- ``frame_orthogonality_residual`` is the largest entry of ``Q^T Q - I`` over the cores of a frame, each as a matrix ``Q`` whose columns are its edge towards
  the slot. ``frame_is_orthogonal`` says whether it is at most ``atol``.
- ``base_point_consistency_residual`` is the largest ``|T - x|`` over the ``2d`` centers of a point. ``T`` is the tensor of one center in its slot, ``x`` that of
  the last TT center, and both have their boundary legs as axes. ``base_point_is_consistent`` says whether it is at most ``atol + rtol |x|``.
- ``frame_allclose`` and ``base_point_allclose`` compare what is stored at the real slots: ``|f - g| <= atol + rtol max(|f|, |g|)``.

Each gives one answer for each element of the stack.
"""
import itertools
import unittest

import numpy as np

import t3toolbox.safety as safety
import t3toolbox.uniform as ut3
import _uniform_reference as ref
from _uniform_reference import assert_close

POINT = ut3.UT3BasePointSupercores

INPUTS = {
    'no stack':       dict(),
    'two stack axes': dict(stack=(2, 3)),
    'one mode':       dict(shape=(4,), stack=(2,)),
    'a leg of rank 0 in one element': dict(stack=(2,), legs=(np.array([0, 2]), 3)),
    'down ranks above the modes':     dict(shape=(2, 3, 6), stack=(2, 3), nD=7),
}

BELOW_AND_ABOVE = (1 - 1e-6, 1 + 1e-6)

COLUMNS = {  # two columns, and the largest entry of |Q^T Q - I|
    'too short':      (np.array([[0.5, 0.0], [0.0, 0.5]]), 0.75),        # on the diagonal, and negative before the absolute value
    'not orthogonal': (np.array([[1.0, 0.6], [0.0, 0.8]]), 0.6),         # off the diagonal
}


def frame_of_columns(D, U, L, R):
    """The four arrays of a frame of one mode, every edge of size 2, from the columns ``Q`` of its four cores. A TT core has zeros below its ``Q``."""
    zero = np.zeros((2, 2))
    cores = D.T, np.stack([U, zero], axis=2), np.stack([L, zero], axis=0), np.stack([R.T, zero], axis=2)
    return tuple(A[None] for A in cores)


def every_slot(frame):
    """The masks of ``frame`` on which every slot is real."""
    d, C = frame.d, frame.stack_shape
    return ut3.UT3FrameMasks(*(np.ones((edges,) + C + (width,), dtype=bool)
                               for edges, width in ((d, frame.nD), (d, frame.nU), (d + 1, frame.rL), (d + 1, frame.rR))))


def with_ranks_for_isometries(rng, stack):
    """Masks for three modes whose ranks allow an orthonormal frame."""
    return ut3.UT3FrameMasks(ref.random_masks(rng, 3, stack, 4, (3, 2, 3)), ref.random_masks(rng, 3, stack, 4, (2, 3, 1)),
                             ref.random_masks(rng, 4, stack, 5, (2, 3, 4, 3)), ref.random_masks(rng, 4, stack, 6, (4, 3, 5, 3)))


def largest_deviation(frame, masks, c):
    """The largest ``|Q^T Q - I|`` over the cores of the frame of stack element ``c``."""
    D, U, L, R = ref.frame_blocks(frame, masks, c)
    grams = ([np.einsum('jo,ko->jk', A, A) for A in D] + [np.einsum('ajb,akb->jk', A, A) for A in U]
             + [np.einsum('ajb,ajc->bc', A, A) for A in L] + [np.einsum('ajb,cjb->ac', A, A) for A in R])
    return max(np.abs(M - np.eye(len(M))).max(initial=0.0) for M in grams)


def distance_and_norm(p, masks, c):
    """The largest ``|T - x|`` over the centers of the point of stack element ``c``, and ``|x|``."""
    D, U, L, R = ref.frame_blocks(p.frame, masks, c)
    Vc, Hc = ref.coordinate_blocks(p, masks, c)
    x = ref.chain(D, L[:-1] + Hc[-1:])
    tensors = ([ref.chain(D[:i] + [Vc[i]] + D[i + 1:], L[:i] + [U[i]] + R[i + 1:]) for i in range(p.d)]
               + [ref.chain(D, L[:i] + [Hc[i]] + R[i + 1:]) for i in range(p.d)])
    return max(np.linalg.norm(T - x) for T in tensors), np.linalg.norm(x)


def distance_and_size(blocks, f, g, masks):
    """``|f - g|`` and ``max(|f|, |g|)`` for each element of the stack, over the real entries of all the cores: ``blocks`` is ``ref.frame_blocks`` for two
    frames, and ``ref.coordinate_blocks`` for the centers of two points."""
    distance, size = np.zeros(masks.stack_shape), np.zeros(masks.stack_shape)
    for c in np.ndindex(*masks.stack_shape):
        a, b = (np.concatenate([A.ravel() for family in blocks(x, masks, c) for A in family]) for x in (f, g))
        distance[c], size[c] = np.linalg.norm(a - b), max(np.linalg.norm(a), np.linalg.norm(b))
    return distance, size


def over_stack(function, x, masks):
    """``function(x, masks, c)`` for each element ``c`` of the stack, as an array, or a tuple of arrays."""
    values = np.array([function(x, masks, c) for c in np.ndindex(*x.stack_shape)])
    return values.T.reshape(values.shape[1:] + x.stack_shape)


def consistent_point(rng, stack=()):
    """A point whose centers describe one tensor. From the cores ``B_i, G_i`` of a random T3 and diagonal matrices ``p_k, q_k`` at bond ``k`` and ``s_i`` at
    the Tucker edge of mode ``i``::

        L_i = G_i / p_i * p_{i+1}      R_i = G_i / q_i * q_{i+1}      Hc_i = G_i / p_i * q_{i+1}      U_i = Hc_i * s_i      Vc_i = B_i / s_i      D_i = B_i

    In each of the ``2d`` chains the matrices cancel at the edges inside, and ``1 / p_0`` and ``q_d`` stay on the legs."""
    x, m = ref.random_t3(rng, stack=stack)
    (B, G), (p, q) = x.supercores, rng.uniform(1.0, 2.0, (2, x.d + 1) + stack + (x.r,))
    s = rng.uniform(1.0, 2.0, (x.d,) + stack + (x.n,))
    between = lambda a, b: G / a[:-1][..., :, None, None] * b[1:][..., None, None, :]
    H = between(p, q)
    frame = ut3.UT3FrameSupercores(B, H * s[..., None, :, None], between(p, p), between(q, q), x.shape)
    return POINT(frame, (B / s[..., None], H)), ut3.UT3FrameMasks(m.tucker_edge_mask, m.tucker_edge_mask, m.tt_edge_mask, m.tt_edge_mask)


def with_center_times(p, factor, k, index):
    """``p`` with the center ``index = (mode,) + stack element`` multiplied by ``factor``: a Tucker center for ``k = 0``, a TT center for ``k = 1``."""
    centers = [A.copy() for A in p.centers]
    centers[k][index] *= factor
    return POINT(p.frame, tuple(centers))


class TestFrameOrthogonalityResidual(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def test_definition(self):
        """The largest entry of Q^T Q - I over all cores Q, for a frame with no special property."""
        for name, options in INPUTS.items():
            with self.subTest(name):
                frame, masks = ref.random_frame(self.rng, **options)
                assert_close(ut3.frame_orthogonality_residual(frame, masks), over_stack(largest_deviation, frame, masks))

    def test_each_core_counts(self):
        """In element (k, i) of the stack all cores are orthonormal but one: that of mode i in family k of D, U, L, R."""
        masks = with_ranks_for_isometries(self.rng, (4, 3))
        frame, _ = ref.random_frame(self.rng, stack=(4, 3), masks=masks, orthonormal=True)
        assert_close(ut3.frame_orthogonality_residual(frame, masks), np.zeros((4, 3)), scale=1.0)
        other, _ = ref.random_frame(self.rng, stack=(4, 3), N=frame.N, masks=masks)
        cores = [A.copy() for A in frame.supercores]
        for k, i in np.ndindex(4, 3):
            cores[k][i, k, i] = other.supercores[k][i, k, i]
        frame = ut3.UT3FrameSupercores(*cores, frame.shape)
        expected = over_stack(largest_deviation, frame, masks)
        self.assertGreater(expected.min(), 0.01)
        assert_close(ut3.frame_orthogonality_residual(frame, masks), expected)

    def test_short_or_slanted_columns(self):
        """Every entry of Q^T Q - I counts, whatever its place and its sign, in each of the four families."""
        for k, (name, (Q, expected)) in itertools.product(range(4), COLUMNS.items()):
            with self.subTest(name, family='DULR'[k]):
                frame = ut3.UT3FrameSupercores(*frame_of_columns(*(Q if j == k else np.eye(2) for j in range(4))), (2,))
                assert_close(ut3.frame_orthogonality_residual(frame, None), np.array(expected))

    def test_without_masks_every_slot_is_real(self):
        """None is the masks that are true everywhere. What is stored past the mode sizes is still no part of the frame."""
        frame, _ = ref.random_frame(self.rng, stack=(2,), junk=1.0)
        assert_close(ut3.frame_orthogonality_residual(frame, None), over_stack(largest_deviation, frame, every_slot(frame)))
        orthonormal, _ = ref.random_frame(self.rng, N=8, masks=every_slot(ref.random_frame(self.rng, nD=3, nU=2, rL=3, rR=3)[0]), orthonormal=True)
        assert_close(ut3.frame_orthogonality_residual(orthonormal, None), np.array(0.0), scale=1.0)


class TestFrameIsOrthogonal(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1)

    def test_definition(self):
        """The residual is at most atol: the answer turns there, for each element of the stack. With masks, and with None."""
        for shape, stack in [((4, 5, 6), ()), ((4, 5, 6), (2, 3)), ((1, 2, 6), (2, 3))]:                   # the last: down ranks above the modes
            frame, masks = ref.random_frame(self.rng, shape, stack, junk=1.0)
            for name, given, real in [('masks', masks, masks), ('None', None, every_slot(frame))]:
                residual = over_stack(largest_deviation, frame, real)
                for atol in np.outer(residual, BELOW_AND_ABOVE).ravel():
                    with self.subTest(name, shape=shape, stack=stack, atol=float(atol)):
                        np.testing.assert_array_equal(ut3.frame_is_orthogonal(frame, given, atol=atol), residual <= atol)

    def test_a_frame_of_rank_zero(self):
        """It has no column that could deviate, and is orthonormal at an atol of zero, at the smallest width and at a larger one."""
        for width in (1, 2):
            none = ut3.UT3FrameMasks(*(np.zeros((edges, width), dtype=bool) for edges in (3, 3, 4, 4)))
            frame, _ = ref.random_frame(self.rng, masks=none)
            with self.subTest(width=width):
                self.assertTrue(ut3.frame_is_orthogonal(frame, none, atol=0.0))

    def test_default_atol(self):
        """1e-9, or what ``safety.safe`` sets, and 1e-9 in unsafe mode. A core off by a factor 1 + e has the residual 2e. An atol of zero is not the default."""
        masks = with_ranks_for_isometries(self.rng, (3,))
        frame, _ = ref.random_frame(self.rng, stack=(3,), masks=masks, orthonormal=True)
        L = frame.left_tt_supercore * (1 + np.array([0.0, 1e-10, 1e-8]))[:, None, None, None]
        frame = ut3.UT3FrameSupercores(*frame.supercores[:2], L, frame.supercores[3], frame.shape)
        np.testing.assert_array_equal(ut3.frame_is_orthogonal(frame, masks), [True, True, False])
        with safety.unsafe():
            np.testing.assert_array_equal(ut3.frame_is_orthogonal(frame, masks), [True, True, False])
        with safety.safe(rtol_double=1e-7):
            np.testing.assert_array_equal(ut3.frame_is_orthogonal(frame, masks), [True, True, True])
            np.testing.assert_array_equal(ut3.frame_is_orthogonal(frame, masks, atol=0.0)[1:], [False, False])


class TestBasePointConsistencyResidual(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(2)

    def test_definition(self):
        """The largest |T - x| over the 2d centers, for centers that are any numbers at a frame with no special property."""
        for name, options in INPUTS.items():
            with self.subTest(name):
                frame, masks = ref.random_frame(self.rng, **options)
                p = ref.random_tangent(self.rng, frame, masks, cls=POINT)
                assert_close(ut3.base_point_consistency_residual(p, masks), over_stack(distance_and_norm, p, masks)[0])

    def test_each_center_counts(self):
        """In element (k, i) of the stack one center belongs to another point: that of mode i, a Tucker center for k = 0 and a TT center for k = 1."""
        p, masks = consistent_point(self.rng, (2, 3))
        error, norm = over_stack(distance_and_norm, p, masks)
        assert_close(error / norm, np.zeros((2, 3)), scale=1.0)
        assert_close(ut3.base_point_consistency_residual(p, masks) / norm, np.zeros((2, 3)), scale=1.0)
        for k, i in np.ndindex(2, 3):
            p = with_center_times(p, 1.5, k, (i, k, i))
        assert_close(ut3.base_point_consistency_residual(p, masks), 0.5 * norm)            # T = 1.5 x, or for the last TT center x is 1.5 T

    def test_without_masks_every_slot_is_real(self):
        """None is the masks that are true everywhere."""
        frame, masks = ref.random_frame(self.rng, stack=(2,), junk=1.0)
        p = ref.random_tangent(self.rng, frame, masks, junk=1.0, cls=POINT)
        assert_close(ut3.base_point_consistency_residual(p, None), over_stack(distance_and_norm, p, every_slot(frame))[0])


class TestBasePointIsConsistent(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(3)

    def test_definition(self):
        """|T - x| <= atol + rtol |x| for every center: the answer turns there, for each element of the stack. With masks, and with None."""
        for shape, stack in [((4, 5, 6), ()), ((4, 5, 6), (2, 3)), ((1, 2, 6), (2, 3))]:                   # the last: down ranks above the modes
            frame, masks = ref.random_frame(self.rng, shape, stack, junk=1.0)
            p = ref.random_tangent(self.rng, frame, masks, junk=1.0, cls=POINT)
            for name, given, real in [('masks', masks, masks), ('None', None, every_slot(frame))]:
                error, norm = over_stack(distance_and_norm, p, real)
                for c in np.ndindex(*stack):
                    for near in BELOW_AND_ABOVE:
                        atol, rtol = near * error[c], near * error[c] / norm[c]
                        with self.subTest(name, shape=shape, stack=stack, c=c, near=near):
                            np.testing.assert_array_equal(ut3.base_point_is_consistent(p, given, rtol=rtol), error <= rtol * norm)
                            np.testing.assert_array_equal(ut3.base_point_is_consistent(p, given, rtol=0.0, atol=atol), error <= atol)
                            np.testing.assert_array_equal(ut3.base_point_is_consistent(p, given, rtol / 2, atol / 2), error <= atol / 2 + rtol / 2 * norm)

    def test_default_rtol(self):
        """1e-9, or what ``safety.safe`` sets, and 1e-9 in unsafe mode, whatever the size of x: with one center off by a factor 1 + e, |T - x| = e |x|."""
        p, masks = consistent_point(self.rng, (3,))
        for size in (1e-200, 1.0, 1e200):                                                      # the square of |x| is 0, or inf
            q = POINT(p.frame, tuple(size * A for A in p.centers))
            q = with_center_times(with_center_times(q, 1 + 1e-10, 0, (1, 1)), 1 + 1e-8, 0, (1, 2))
            with self.subTest(size=size):
                np.testing.assert_array_equal(ut3.base_point_is_consistent(q, masks), [True, True, False])
                with safety.unsafe():
                    np.testing.assert_array_equal(ut3.base_point_is_consistent(q, masks), [True, True, False])
                with safety.safe(rtol_double=1e-7):
                    np.testing.assert_array_equal(ut3.base_point_is_consistent(q, masks), [True, True, True])
                    np.testing.assert_array_equal(ut3.base_point_is_consistent(q, masks, rtol=0.0)[1:], [False, False])

    def test_the_zero_point(self):
        """Every T and x are zero, in one element of a stack: with zero centers, and where a bond has rank 0. That is consistent at any rtol."""
        p, masks = consistent_point(self.rng, (2,))
        zero = POINT(p.frame, tuple(A * np.array([0.0, 1.0]).reshape((2,) + (1,) * (A.ndim - 2)) for A in p.centers))
        no_bond = [m.copy() for m in masks.data]
        no_bond[2][1, 0] = no_bond[3][1, 0] = False
        for name, q, q_masks in [('zero centers', zero, masks), ('a bond of rank 0', p, ut3.UT3FrameMasks(*no_bond))]:
            with self.subTest(name):
                np.testing.assert_array_equal(ut3.base_point_is_consistent(q, q_masks), [True, True])


class TestFrameAllclose(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(4)

    def test_definition(self):
        """|f - g| <= atol + rtol max(|f|, |g|), over the real slots of the four families together: the answer turns there, for each element of the stack."""
        for name, options in INPUTS.items():
            f, masks = ref.random_frame(self.rng, **options)
            g, _ = ref.random_frame(self.rng, f.shape, N=f.N, masks=masks)
            g = ut3.UT3FrameSupercores(*(3.0 * A for A in g.supercores), g.shape)                          # g is the larger one
            distance, size = distance_and_size(ref.frame_blocks, f, g, masks)
            for c in np.ndindex(*f.stack_shape):
                for near in BELOW_AND_ABOVE:
                    atol, rtol = near * distance[c], near * distance[c] / size[c]
                    for a, b in [(f, g), (g, f)]:
                        with self.subTest(name, c=c, near=near, larger='second' if b is g else 'first'):
                            np.testing.assert_array_equal(ut3.frame_allclose(a, b, masks, rtol=rtol), distance <= rtol * size)
                            np.testing.assert_array_equal(ut3.frame_allclose(a, b, masks, rtol=0.0, atol=atol), distance <= atol)
                            np.testing.assert_array_equal(ut3.frame_allclose(a, b, masks, rtol / 2, atol / 2), distance <= atol / 2 + rtol / 2 * size)

    def test_a_distance_of_zero(self):
        """A frame is close to itself at tolerances of zero."""
        f, masks = ref.random_frame(self.rng)
        self.assertTrue(ut3.frame_allclose(f, f, masks, rtol=0.0, atol=0.0))

    def test_default_rtol(self):
        """1e-9, or what ``safety.safe`` sets, and 1e-9 in unsafe mode: f and (1 + e) f differ by e |f|, whatever is in the padding."""
        f, masks = ref.random_frame(self.rng, stack=(3,))
        off = 1 + np.array([0.0, 1e-10, 1e-8])
        g = ut3.UT3FrameSupercores(*(np.where(real, A * off.reshape((3,) + (1,) * (A.ndim - 2)), -A)
                                     for A, real in zip(f.supercores, ref.frame_real_slots(f.shape, f.N, masks))), f.shape)
        np.testing.assert_array_equal(ut3.frame_allclose(f, g, masks), [True, True, False])
        with safety.unsafe():
            np.testing.assert_array_equal(ut3.frame_allclose(f, g, masks), [True, True, False])
        with safety.safe(rtol_double=1e-7):
            np.testing.assert_array_equal(ut3.frame_allclose(f, g, masks), [True, True, True])
            np.testing.assert_array_equal(ut3.frame_allclose(f, g, masks, rtol=0.0)[1:], [False, False])

    def test_without_masks_every_slot_is_real(self):
        """With None a difference in the slots that the masks leave out counts, and one past the mode sizes still does not."""
        f, masks = ref.random_frame(self.rng, junk=1.0)
        stored = ref.frame_real_slots(f.shape, f.N, every_slot(f))                                       # what is within the mode sizes
        self.assertTrue(ut3.frame_allclose(f, ut3.UT3FrameSupercores(*(np.where(m, A, 9.0) for A, m in zip(f.supercores, stored)), f.shape), None))
        for k, real in enumerate(ref.frame_real_slots(f.shape, f.N, masks)):
            cores = [A.copy() for A in f.supercores]
            cores[k][stored[k] & ~real] += 1.0
            g = ut3.UT3FrameSupercores(*cores, f.shape)
            with self.subTest(family='DULR'[k]):
                self.assertTrue(ut3.frame_allclose(f, g, masks))
                self.assertFalse(ut3.frame_allclose(f, g, None))


class TestBasePointAllclose(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(5)

    def test_definition(self):
        """The frames are close, and so are the centers, each compared with its own size. For a point with the same centers at another frame the answer turns
        where the frames say, and for one with other centers at the same frame where the centers say."""
        for name, options in INPUTS.items():
            f, masks = ref.random_frame(self.rng, **options)
            g, _ = ref.random_frame(self.rng, f.shape, N=f.N, masks=masks)
            p, q = (ref.random_tangent(self.rng, f, masks, cls=POINT) for _ in range(2))
            for what, other, blocks in [('frames', POINT(g, p.centers), lambda x, m, c: ref.frame_blocks(x.frame, m, c)), ('centers', q, ref.coordinate_blocks)]:
                distance, size = distance_and_size(blocks, p, other, masks)
                for c in np.ndindex(*p.stack_shape):
                    for near in BELOW_AND_ABOVE:
                        atol, rtol = near * distance[c], near * distance[c] / size[c]
                        for a, b in [(p, other), (other, p)]:
                            with self.subTest(name, differ=what, c=c, near=near, order='p, q' if a is p else 'q, p'):
                                np.testing.assert_array_equal(ut3.base_point_allclose(a, b, masks, rtol=rtol), distance <= rtol * size)
                                np.testing.assert_array_equal(ut3.base_point_allclose(a, b, masks, rtol=0.0, atol=atol), distance <= atol)
                                np.testing.assert_array_equal(ut3.base_point_allclose(a, b, masks, rtol / 2, atol / 2), distance <= atol / 2 + rtol / 2 * size)

    def test_a_distance_of_zero(self):
        """A point is close to itself at tolerances of zero."""
        frame, masks = ref.random_frame(self.rng)
        p = ref.random_tangent(self.rng, frame, masks, cls=POINT)
        self.assertTrue(ut3.base_point_allclose(p, p, masks, rtol=0.0, atol=0.0))

    def test_default_rtol(self):
        """1e-9, or what ``safety.safe`` sets, and 1e-9 in unsafe mode, for the centers whatever their size: x and (1 + e) x at one frame."""
        frame, masks = ref.random_frame(self.rng, stack=(3,))
        off = 1 + np.array([0.0, 1e-10, 1e-8])
        for size in (1e-200, 1.0, 1e200):
            p = ref.random_tangent(self.rng, frame, masks, cls=POINT)
            p = POINT(frame, tuple(size * A for A in p.centers))
            q = POINT(frame, tuple(A * off.reshape((3,) + (1,) * (A.ndim - 2)) for A in p.centers))
            with self.subTest(size=size):
                np.testing.assert_array_equal(ut3.base_point_allclose(p, q, masks), [True, True, False])
                with safety.unsafe():
                    np.testing.assert_array_equal(ut3.base_point_allclose(p, q, masks), [True, True, False])
                with safety.safe(rtol_double=1e-7):
                    np.testing.assert_array_equal(ut3.base_point_allclose(p, q, masks), [True, True, True])
                    np.testing.assert_array_equal(ut3.base_point_allclose(p, q, masks, rtol=0.0)[1:], [False, False])

    def test_without_masks_every_slot_is_real(self):
        """With None a difference in the slots that the masks leave out counts, in the frame or in a center, and one past the mode sizes still does not."""
        frame, masks = ref.random_frame(self.rng, junk=1.0)
        p = ref.random_tangent(self.rng, frame, masks, junk=1.0, cls=POINT)
        every = every_slot(frame)
        inside = ref.frame_real_slots(p.shape, frame.N, masks) + ref.coordinate_real_slots(p.shape, frame.N, masks)
        stored = ref.frame_real_slots(p.shape, frame.N, every) + ref.coordinate_real_slots(p.shape, frame.N, every)
        past = [np.where(m, A, 9.0) for A, m in zip(frame.supercores + p.centers, stored)]
        self.assertTrue(ut3.base_point_allclose(p, POINT(ut3.UT3FrameSupercores(*past[:4], p.shape), tuple(past[4:])), None))
        for k, name in enumerate(('D', 'U', 'L', 'R', 'Vc', 'Hc')):
            arrays = [A.copy() for A in frame.supercores + p.centers]
            arrays[k][stored[k] & ~inside[k]] += 1.0
            q = POINT(ut3.UT3FrameSupercores(*arrays[:4], p.shape), tuple(arrays[4:]))
            with self.subTest(name):
                self.assertTrue(ut3.base_point_allclose(p, q, masks))
                self.assertFalse(ut3.base_point_allclose(p, q, None))


class TestNan(unittest.TestCase):
    def test_no_check_passes(self):
        """A nan at a real slot is in no good frame or point, and close to nothing: False in its element of the stack, and the other answers stay."""
        rng = np.random.default_rng(7)
        p, masks = consistent_point(rng, (2,))
        for k, name in enumerate(('D', 'U', 'L', 'R', 'Vc', 'Hc')):
            arrays = [A.copy() for A in p.frame.supercores + p.centers]
            real = (ref.frame_real_slots(p.shape, p.frame.N, masks) + ref.coordinate_real_slots(p.shape, p.frame.N, masks))[k]
            arrays[k][1, 0][real[1, 0]] = np.nan                                                  # mode 1, whose four cores all stand in some network
            q = POINT(ut3.UT3FrameSupercores(*arrays[:4], p.shape), tuple(arrays[4:]))
            with self.subTest(name):
                np.testing.assert_array_equal(ut3.base_point_is_consistent(q, masks), [False, True])
                np.testing.assert_array_equal(ut3.base_point_allclose(q, q, masks), [False, True])
                if k < 4:
                    np.testing.assert_array_equal(ut3.frame_allclose(q.frame, q.frame, masks), [False, True])
                    np.testing.assert_array_equal(ut3.frame_is_orthogonal(q.frame, masks, atol=1e9), [False, True])


class TestWhatTheFunctionsRefuse(unittest.TestCase):
    """One table for the six functions: each takes one or two frames, or one or two points, and the masks."""
    OF_A_FRAME = (ut3.frame_orthogonality_residual, ut3.frame_is_orthogonal)
    OF_A_POINT = (ut3.base_point_consistency_residual, ut3.base_point_is_consistent)

    def setUp(self):
        self.rng = np.random.default_rng(6)
        self.p, self.masks = self.point()

    def point(self, **options):
        frame, masks = ref.random_frame(self.rng, **{'stack': (2, 3), 'N': 7, **options})
        return ref.random_tangent(self.rng, frame, masks, cls=POINT), masks

    def calls(self, p, q):
        """Each function, and what it takes before the masks."""
        return ([(function, (p.frame,)) for function in self.OF_A_FRAME] + [(function, (p,)) for function in self.OF_A_POINT]
                + [(ut3.frame_allclose, (p.frame, q.frame)), (ut3.base_point_allclose, (p, q))])

    def assert_refused(self, error, function, *arguments):
        """An error that names the function, also in unsafe mode."""
        name = r'\b%s\b' % function.__name__                                 # and not the backend's ufv_ function of that name
        with self.assertRaisesRegex(error, name):
            function(*arguments)
        with safety.unsafe(), self.assertRaisesRegex(error, name):
            function(*arguments)

    def test_masks_that_do_not_fit(self):
        """Masks that differ from the frame in one width, in d or in the stack, bare arrays, and none: that every slot is real is said with ``None``."""
        arrays = self.masks.data
        cases = [('the width of ' + name, (ut3.UT3FrameMasks(*arrays[:k], arrays[k][..., 1:], *arrays[k + 1:]),), ValueError)
                 for k, name in enumerate(('down', 'up', 'left', 'right'))]
        cases += [('d',                        (ut3.UT3FrameMasks(*(m[1:] for m in arrays)),), ValueError),
                  ('a stack axis of size one', (ut3.UT3FrameMasks(*(m[:, 1:] for m in arrays)),), ValueError),
                  ('bare masks',               (arrays,), TypeError),
                  ('masks left out',           (), TypeError)]
        for function, given in self.calls(self.p, self.p):
            for name, masks, error in cases:
                with self.subTest(name, function=function.__name__):
                    self.assert_refused(error, function, *given, *masks)

    def test_two_that_do_not_fit(self):
        """Two frames of other mode sizes, of another stack or stored at another width are an error, and not the answer False, whichever comes first. Without
        masks nothing else is there to refuse them."""
        for name, option in [('shape', (4, 5, 7)), ('stack', (1, 3)), ('N', 8), ('nD', 5), ('nU', 4), ('rL', 6), ('rR', 7)]:
            q, _ = self.point(**{name: option})
            for function, (a, b) in self.calls(self.p, q)[-2:]:
                with self.subTest(name, function=function.__name__):
                    for masks in (self.masks, None):
                        self.assert_refused(ValueError, function, a, b, masks)
                        self.assert_refused(ValueError, function, b, a, masks)

    def test_the_wrong_kind(self):
        """A point for a frame, a frame or a vector for a point, and bare arrays."""
        v = ref.random_tangent(self.rng, self.p.frame, self.masks)
        for function, given in self.calls(self.p, self.p):
            others = (self.p, self.p.frame.supercores) if type(given[0]) is not POINT else (self.p.frame, v, self.p.centers)
            for x in others:
                for k in range(len(given)):
                    with self.subTest(function=function.__name__, kind=type(x).__name__, argument=k):
                        self.assert_refused(TypeError, function, *given[:k], x, *given[k + 1:], self.masks)


if __name__ == '__main__':
    unittest.main()
