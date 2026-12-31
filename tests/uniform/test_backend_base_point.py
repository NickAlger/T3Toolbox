# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""The point of a uniform T3 on raw arrays: an orthonormal frame at it with its ``2d`` centers, and back to cores.

A frame is ``(D, U, L, R)`` and the centers are ``(Vc, Hc)``. Each center, alone in its slot, gives the tensor of the point::

    L[0] ... L[j-1]  Hc[j]  R[j+1] ... R[d-1]   over the D's
    L[0] ... L[j-1]  U[j]   R[j+1] ... R[d-1]   over the D's, with Vc[j] in place of D[j]

``L[d-1]`` and ``R[0]`` are in none of these. They are the last step of each sweep: the whole left chain is an orthonormal basis for the tensor as seen from
its right leg, and the whole right chain for the tensor as seen from its left leg.
"""
import unittest

import numpy as np

import t3toolbox.uniform as ut3
from _uniform_reference import (assert_close, chain, coordinate_blocks, dense_element, frame_blocks, matricization, orthogonal_t3, random_frame, random_t3,
                                random_tangent, real_blocks, real_slots, unfolding)
from t3toolbox.backend.algebra.ufv_conversions import ut3_orthogonal_representations
from t3toolbox.backend.algebra.ufv_masking import ufv_point_cores_masks
from t3toolbox.backend.algebra.ufv_operations import ufv_point_cores

SHAPE = (4, 5, 6)

# The ranks of three elements of a stack, one in each column. In the first n_0 is above its mode size, in the second both inner bonds are more than their
# left sides allow and bond 2 is more than its right side allows as well, in the third every n_i is more than its bonds allow.
TUCKER_RANKS = np.array([[5, 2, 3], [3, 2, 3], [4, 2, 3]])
TT_RANKS = np.array([[2, 1, 1], [6, 5, 2], [5, 5, 1], [3, 1, 2]])


def generic_t3s(rng):
    """``(name, x, masks)``: T3s with random cores."""
    for name, shape, options in [
            ('a stack of different ranks', SHAPE, dict(stack=(2, 3), n=6, r=7, tucker_ranks=np.stack([TUCKER_RANKS] * 2, 1), tt_ranks=np.stack([TT_RANKS] * 2, 1))),
            ('no stack', SHAPE, dict()),
            ('one mode', (3,), dict(n=6, tucker_ranks=2, legs=(4, 3))),
            ('a right leg of rank 4 beside a rest of rank 1', SHAPE, dict(tucker_ranks=np.array([2, 2, 1]), tt_ranks=np.array([2, 2, 1, 4]))),
            ('more Tucker slots than mode or bonds', (3, 2, 9), dict(n=7, r=2, N=9, tucker_ranks=np.array([5, 3, 6]), tt_ranks=np.array([1, 2, 2, 1]))),
            ('more Tucker slots than the mode axis', (3, 2, 4), dict(n=7, N=4, tucker_ranks=np.array([5, 3, 6]))),
            ('a bond of rank zero', SHAPE, dict(tt_ranks=np.array([2, 3, 0, 3]))),
            ('a Tucker edge of rank zero', SHAPE, dict(tucker_ranks=np.array([2, 0, 3])))]:
        yield (name, *random_t3(rng, shape, **options))


def as_point(result, shape):
    frame, frame_masks, centers = result
    return ut3.UT3BasePointSupercores(ut3.UT3FrameSupercores(*frame, shape), centers), ut3.UT3FrameMasks(*frame_masks)


def assert_orthonormal(core, axis):
    M = np.moveaxis(core, axis, 0).reshape(core.shape[axis], int(np.prod(np.delete(core.shape, axis))))
    assert_close(M @ M.T, np.eye(len(M)), scale=1.0)


def assert_point_of(p, masks, x, x_masks):
    """The frame is orthonormal, its boundary legs have the real slots of ``x``, each of the ``2d`` centers gives the tensor of ``x``, legs open, and the two
    whole chains span it."""
    np.testing.assert_array_equal(masks.frame_left_mask[0], x_masks.tt_edge_mask[0])
    np.testing.assert_array_equal(masks.frame_right_mask[-1], x_masks.tt_edge_mask[-1])
    for c in np.ndindex(*x.stack_shape):
        D, U, L, R = frame_blocks(p.frame, masks, c)
        V, H = coordinate_blocks(p, masks, c)
        T = dense_element(x, x_masks, c, 'open', 'open')
        size = np.abs(T).max(initial=0.0) or 1.0                                # its own size, unless it is zero
        for j in range(x.d):
            for core, axis in ((D[j], 0), (U[j], 1), (L[j], 2), (R[j], 0)):
                assert_orthonormal(core, axis)
            assert_close(chain(D, L[:j] + [H[j]] + R[j + 1:]), T, scale=size)
            assert_close(chain(D[:j] + [V[j]] + D[j + 1:], L[:j] + [U[j]] + R[j + 1:]), T, scale=size)
        if T.any():
            Q, P = chain(D, L).reshape(-1, L[-1].shape[2]), chain(D, R).reshape(R[0].shape[0], -1)
            assert_close(Q @ (Q.T @ unfolding(T, x.d)), unfolding(T, x.d))
            assert_close((unfolding(T, 0) @ P.T) @ P, unfolding(T, 0))


class TestUt3OrthogonalRepresentations(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def test_definition(self):
        """An orthonormal frame, and ``2d`` centers that each give the tensor."""
        for name, x, masks in generic_t3s(self.rng):
            with self.subTest(name):
                p, frame_masks = as_point(ut3_orthogonal_representations(x.supercores, x.shape, masks.data), x.shape)
                assert_point_of(p, frame_masks, x, masks)

    def test_ranks(self):
        """With T the tensor and random cores: ``down[i]`` is the rank of the Tucker core i, ``up[i]`` that of T at mode i, ``left[k]`` that of the
        cores of x left of bond k, and ``right[k]`` that of T at bond k; at bond d both are of T, and the legs of the frame are those of x. The real
        slots come first, but on the legs."""
        rank = lambda M: np.linalg.matrix_rank(M) if M.size else 0
        for name, x, masks in generic_t3s(self.rng):
            _, frame_masks, _ = ut3_orthogonal_representations(x.supercores, x.shape, masks.data)
            down, up, left, right = frame_masks
            for c in np.ndindex(*x.stack_shape):
                with self.subTest(name, element=c):
                    B, G = real_blocks(x, masks, c)
                    T, d = chain(B, G), x.d
                    left_parts = [chain(B[:k], G[:k]) for k in range(1, d)]
                    expected = ([rank(B_i) for B_i in B],
                                [rank(matricization(T, i)) for i in range(d)],
                                [rank(P.reshape(int(np.prod(P.shape[:-1])), P.shape[-1])) for P in left_parts] + [rank(unfolding(T, d))],
                                [rank(unfolding(T, k)) for k in range(d)])
                    for mask, ranks in zip((down, up, left[1:], right[:-1]), expected):
                        for i, k in enumerate(ranks):
                            self.assertEqual(np.flatnonzero(mask[(i,) + c]).tolist(), list(range(k)))

    def test_widths(self):
        """The frame is stored at the widths of the point: ``nD = nU = n`` and ``rL = rR = r``, also where a mode or a pair of bonds has fewer
        slots than ``n``."""
        for name, x, masks in generic_t3s(self.rng):
            with self.subTest(name):
                p, _ = as_point(ut3_orthogonal_representations(x.supercores, x.shape, masks.data), x.shape)
                self.assertEqual((p.frame.N, p.frame.nD, p.frame.nU, p.frame.rL, p.frame.rR), (x.N, x.n, x.n, x.r, x.r))

    def test_cores_without_the_rank_of_their_size(self):
        """At a point of lower rank than its cores the frame is as good and has the same ranks: they are read from the masks, not from the numbers."""
        _, x, masks = next(generic_t3s(self.rng))
        _, generic_masks, _ = ut3_orthogonal_representations(x.supercores, SHAPE, masks.data)
        for name, number in [('cores of rank one', 1.0), ('zero', 0.0)]:
            with self.subTest(name):
                y = ut3.UT3Supercores(*(np.where(real, number, A) for real, A in zip(real_slots(SHAPE, x.N, masks), x.supercores)), SHAPE)
                result = ut3_orthogonal_representations(y.supercores, SHAPE, masks.data)
                assert_point_of(*as_point(result, SHAPE), y, masks)
                for mask, expected in zip(result[1], generic_masks):
                    np.testing.assert_array_equal(mask, expected)

    def test_norms_whose_square_is_not_a_number_of_double_precision(self):
        """A stack of a tiny, an ordinary and a huge tensor, whichever end core holds the size, at legs of rank one and wider."""
        for i, legs in [(0, (2, 3)), (2, (2, 3)), (0, (1, 1)), (2, (1, 1))]:
            x, masks = random_t3(self.rng, stack=(3,), legs=legs)
            G = x.tt_supercore.copy()
            G[i] *= np.array([1e-160, 1.0, 1e160])[:, None, None, None]
            x = ut3.UT3Supercores(x.tucker_supercore, G, SHAPE)
            with self.subTest(core=i, legs=legs):
                assert_point_of(*as_point(ut3_orthogonal_representations(x.supercores, SHAPE, masks.data), SHAPE), x, masks)

    def test_already_left_orthogonal(self):
        """On left-orthogonal cores, with gaps in their masks, the first sweep can be skipped."""
        for name, options in [('a stack', dict(stack=(2,), tucker_ranks=np.array([[3, 2], [2, 3], [1, 2]]), tt_ranks=np.array([[2, 1], [4, 2], [3, 4], [3, 2]]))),
                              ('one mode', dict(shape=(4,), tucker_ranks=3)),
                              ('n above N', dict(shape=(3, 2), n=6, N=3, tucker_ranks=np.array([3, 2])))]:
            with self.subTest(name):
                x, masks = random_t3(self.rng, **options)
                x = orthogonal_t3(x, masks, x.d - 1)
                p, frame_masks = as_point(ut3_orthogonal_representations(x.supercores, x.shape, masks.data, already_left_orthogonal=True), x.shape)
                assert_point_of(p, frame_masks, x, masks)

    def test_refuses_what_does_not_fit(self):
        """Another mode count, stack or width in one of the arguments."""
        x, masks = random_t3(self.rng, stack=(2,))
        (B, G), (mn, mr) = x.supercores, masks.data
        for name, args in [('d of shape', ((B, G), SHAPE[1:], (mn, mr))), ('d rows of bond masks', ((B, G), SHAPE, (mn, mr[1:]))),
                           ('stack of the Tucker masks', ((B, G), SHAPE, (mn[:, :1], mr))), ('stack of the bond masks', ((B, G), SHAPE, (mn, mr[:, :1]))),
                           ('n', ((B, G), SHAPE, (mn[..., 1:], mr))), ('r', ((B, G), SHAPE, (mn, mr[..., 1:]))), ('n of B', ((B[..., 1:, :], G), SHAPE, (mn, mr)))]:
            with self.subTest(name), self.assertRaisesRegex(ValueError, 'ut3_orthogonal_representations'):
                ut3_orthogonal_representations(*args)


POINTS = {
    'rL < rR':                 dict(rL=5, rR=6),
    'rL > rR':                 dict(rL=6, rR=4),
    'rL = rR, two stack axes': dict(stack=(2, 3), rL=4, rR=4),
    'one mode':                dict(shape=(4,), stack=(2,)),
}


class TestUfvPointCores(unittest.TestCase):
    def test_definition(self):
        """The tensor of ``L[0], ..., L[d-2], Hc[d-1]`` over the D's, every slot real, for any frame and any centers. Its open legs have the one width
        ``max(rL, rR)`` of the result, and are zero past their own."""
        rng = np.random.default_rng(1)
        for name, options in POINTS.items():
            with self.subTest(name):
                frame, masks = random_frame(rng, N=6, junk=1.0, **options)
                p = random_tangent(rng, frame, masks, junk=1.0, cls=ut3.UT3BasePointSupercores)
                B, G = ufv_point_cores(frame.supercores, p.centers)
                (D, _, L, _), Hc, r = frame.supercores, p.centers[1], max(frame.rL, frame.rR)
                self.assertEqual(G.shape, (frame.d,) + frame.stack_shape + (r, frame.nD, r))
                for c in np.ndindex(*frame.stack_shape):
                    of = lambda A: list(A[(slice(None),) + c])
                    T = chain(of(D), of(L)[:-1] + of(Hc)[-1:])
                    pad = [(0, r - frame.rL)] + [(0, 0)] * frame.d + [(0, r - frame.rR)]
                    assert_close(chain(of(B), of(G)), np.pad(T, pad))

    def test_refuses_what_does_not_fit(self):
        """Centers of another width or stack than the frame's."""
        frame, masks = random_frame(np.random.default_rng(1), stack=(2,))
        Vc, Hc = random_tangent(np.random.default_rng(1), frame, masks, cls=ut3.UT3BasePointSupercores).centers
        for name, centers in [('rL', (Vc, Hc[..., 1:, :, :])), ('nD', (Vc, Hc[..., 1:, :])), ('rR', (Vc, Hc[..., 1:])), ('nU', (Vc[..., 1:, :], Hc)),
                              ('stack', (Vc[:, :1], Hc[:, :1])), ('d', (Vc[1:], Hc[1:]))]:
            with self.subTest(name), self.assertRaisesRegex(ValueError, 'ufv_point_cores'):
                ufv_point_cores(frame.supercores, centers)


class TestUfvPointCoresMasks(unittest.TestCase):
    def test_definition(self):
        """The Tucker masks are the down masks; bond i has the left mask i, for i < d, and bond d the right mask d. No slot past their widths is real."""
        rng = np.random.default_rng(2)
        for name, options in POINTS.items():
            with self.subTest(name):
                frame, masks = random_frame(rng, **options)
                down, _, left, right = masks.data
                mn, mr = ufv_point_cores_masks(masks.data)
                np.testing.assert_array_equal(mn, down)
                self.assertEqual(mr.shape, (frame.d + 1,) + frame.stack_shape + (max(frame.rL, frame.rR),))
                for index in np.ndindex(*mr.shape[:-1]):
                    expected = left[index] if index[0] < frame.d else right[index]
                    self.assertEqual(np.flatnonzero(mr[index]).tolist(), np.flatnonzero(expected).tolist())

    def test_refuses_masks_that_are_not_a_frames(self):
        """d rows of a bond mask, or two stacks."""
        down, up, left, right = random_frame(np.random.default_rng(2), stack=(2,))[1].data
        for name, masks in [('d rows of left', (down, up, left[1:], right)), ('d rows of right', (down, up, left, right[1:])), ('two stacks', (down, up, left[:, :1], right))]:
            with self.subTest(name), self.assertRaisesRegex(ValueError, 'ufv_point_cores_masks'):
                ufv_point_cores_masks(masks)


if __name__ == '__main__':
    unittest.main()
