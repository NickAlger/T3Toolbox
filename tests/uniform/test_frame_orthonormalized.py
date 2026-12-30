# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""An orthonormal frame of the same space: ``frame_orthonormalized``, and what stands at a frame, taken along: ``tangent_orthonormalized``,
``base_point_orthonormalized``.

The space of a frame is that of the tensors of its tangent vectors, boundary legs open."""
import unittest

import numpy as np

import t3toolbox.uniform as ut3
from _uniform_reference import (assert_close, chain, dense_tangent_element, frame_blocks, random_frame, random_masks, random_tangent)

SMALL = (3, 4, 2)
AT_REST = (2, 3, 2), (2, 1, 2), (2, 2, 3, 1), (1, 2, 2, 3)          # ranks D, U, L, R that an orthonormal frame can have, the legs 2 and 3
TOO_MANY = (4, 2, 3), (2, 5, 3), (1, 4, 3, 2), (3, 2, 5, 1)         # ranks that no orthonormal frame has
STACKED = [np.stack([a, b], axis=1) for a, b in zip(AT_REST, TOO_MANY)]


# --------------------------------------------------------------------------------------------------
# Inputs, and what is expected
# --------------------------------------------------------------------------------------------------
def frame_of(rng, ranks, shape=SMALL, orthonormal=False):
    """A random frame of these ranks, ``(edges,) + C`` for each store, with gaps, four widths and junk."""
    ranks = [np.asarray(k) for k in ranks]
    masks = ut3.UT3FrameMasks(*(random_masks(rng, len(k), k.shape[1:], width, k) for k, width in zip(ranks, (5, 6, 5, 7))))
    return random_frame(rng, shape, masks=masks, orthonormal=orthonormal)


def dependent(frame):
    """The frame with vectors that depend on the others: ``D_0`` and ``L_1`` are zero, and every slot of ``U_1`` has one matrix."""
    D, U, L, R = (S.copy() for S in frame.supercores)
    D[0], L[1], U[1] = 0.0, 0.0, U[1][..., :1, :]
    return ut3.UT3FrameSupercores(D, U, L, R, frame.shape)


def assert_orthonormal(blocks):
    for D, U, L, R in zip(*blocks):
        for core, vectors in ((D, 0), (U, 1), (L, 2), (R, 0)):
            M = np.moveaxis(core, vectors, 0).reshape(core.shape[vectors], int(np.prod(core.shape)) // max(core.shape[vectors], 1))
            assert_close(M @ M.T, np.eye(len(M)), scale=1.0)


def space(rng, frame, masks, c=()):
    """An orthonormal basis of the space of frame ``c`` of the stack, as columns: from the tensors of more random tangent vectors than it has dimensions."""
    legs = masks.left_ranks[(0,) + c] * masks.right_ranks[(-1,) + c]
    v = random_tangent(rng, frame, masks, (int(np.prod(frame.shape)) * legs + 1,))
    tensors = np.stack([dense_tangent_element(v, masks, (k,) + c, 'open', 'open').ravel() for k in range(v.stack_shape[0])], axis=1)
    Q, s, _ = np.linalg.svd(tensors, full_matrices=False)
    return Q[:, s > 1e-10 * s[0]]


def bases(blocks):
    """The vectors of each store as tensors, one for each column: the rows of ``D_i``; the left chain up to bond ``k`` and the right chain from it; and those of ``U_i``
    between the two."""
    D, U, L, R = blocks
    left = [np.eye(L[0].shape[0])] + [chain(D[:k], L[:k]).reshape(-1, L[k - 1].shape[2]) for k in range(1, len(D) + 1)]
    right = [chain(D[k:], R[k:]).reshape(R[k].shape[0], -1).T for k in range(len(D))] + [np.eye(R[-1].shape[2])]
    up = [np.einsum('xa,aub,yb->xyu', left[i], U[i], right[i + 1]).reshape(-1, U[i].shape[1]) for i in range(len(D))]
    return [D_i.T for D_i in D] + left + right + up


class TestFrameOrthonormalized(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def test_orthonormal(self):
        """Every core of the result is orthonormal: from normal cores of any ranks, cores that depend on each other, legs wider than one, a stack."""
        for name, (frame, masks) in [('ranks that fit', frame_of(self.rng, AT_REST)), ('too many vectors', frame_of(self.rng, TOO_MANY)),
                                     ('a stack of the two', frame_of(self.rng, STACKED)), ('one mode', frame_of(self.rng, ((3,), (2,), (2, 4), (1, 3)), (4,))),
                                     ('rank zero', frame_of(self.rng, ((2, 0, 2), (1, 2, 0), (2, 0, 3, 1), (1, 2, 0, 3)))),
                                     ('two stack axes, random ranks', random_frame(self.rng, stack=(2, 3)))]:
            for cores in (frame, dependent(frame)) if frame.d == 3 else (frame,):
                with self.subTest(name, dependent=cores is not frame):
                    new, new_masks = ut3.frame_orthonormalized(cores, masks)
                    for c in np.ndindex(*frame.stack_shape):
                        assert_orthonormal(frame_blocks(new, new_masks, c))

    def test_space(self):
        """The space is that of the frame given."""
        for name, ranks in [('ranks that fit', AT_REST), ('too many vectors', TOO_MANY), ('a stack of the two', STACKED)]:
            frame, masks = frame_of(self.rng, ranks)
            new, new_masks = ut3.frame_orthonormalized(frame, masks)
            for c in np.ndindex(*frame.stack_shape):
                with self.subTest(name, c=c):
                    S, T = space(self.rng, frame, masks, c), space(self.rng, new, new_masks, c)
                    self.assertLess(S.shape[1], S.shape[0])                             # not all tensors
                    self.assertEqual(S.shape, T.shape)
                    assert_close(T @ (T.T @ S), S, scale=1.0)

    def test_space_of_dependent_vectors(self):
        """Where vectors depend on others, the space is larger, and contains the one of the frame given."""
        frame, masks = frame_of(self.rng, AT_REST)
        frame = dependent(frame)
        S, T = space(self.rng, frame, masks), space(self.rng, *ut3.frame_orthonormalized(frame, masks))
        self.assertLess(S.shape[1], T.shape[1])
        assert_close(T @ (T.T @ S), S, scale=1.0)

    def test_masks(self):
        """The ranks are the largest within those given for which there are orthonormal cores, in the order D, L and R, U. The first real slots stay, and the widths."""
        frame, masks = frame_of(self.rng, TOO_MANY)
        new, new_masks = ut3.frame_orthonormalized(frame, masks)
        self.assertEqual([S.shape for S in new.supercores], [S.shape for S in frame.supercores])
        expected = (3, 2, 2), (2, 5, 3), (1, 3, 3, 2), (3, 2, 2, 1)                     # by hand: D <= N, L <= L D, R <= D R, U <= L R
        for mask, given, ranks in zip(new_masks.data, masks.data, expected):
            for row, row_given, rank in zip(mask, given, ranks):
                np.testing.assert_array_equal(np.flatnonzero(row), np.flatnonzero(row_given)[:rank])

    def test_an_orthonormal_frame_stays(self):
        """Its cores and masks come back."""
        for stack in ((), (2,)):
            frame, masks = random_frame(self.rng, stack=stack, orthonormal=True)
            new, new_masks = ut3.frame_orthonormalized(frame, masks)
            for mask, given in zip(new_masks.data, masks.data):
                np.testing.assert_array_equal(mask, given)
            for c in np.ndindex(*stack):
                for cores, given in zip(frame_blocks(new, masks, c), frame_blocks(frame, masks, c)):
                    for core, core_given in zip(cores, given):
                        assert_close(core, core_given, scale=1.0)

    def test_order(self):
        """The first ``k`` vectors of each store span what its first ``k`` spanned, for every ``k``."""
        frame, masks = frame_of(self.rng, AT_REST)
        new, new_masks = ut3.frame_orthonormalized(frame, masks)
        for F, G in zip(bases(frame_blocks(frame, masks)), bases(frame_blocks(new, new_masks))):
            self.assertEqual(F.shape, G.shape)
            for k in range(1, F.shape[1] + 1):
                assert_close(G[:, :k] @ (G[:, :k].T @ F[:, :k]), F[:, :k])

    def test_without_masks(self):
        """``None``: every slot is real."""
        full = ut3.UT3FrameMasks(*(np.ones((edges, width), dtype=bool) for edges, width in ((2, 3), (2, 2), (3, 2), (3, 4))))
        frame, _ = random_frame(self.rng, (5, 5), N=5, masks=full)
        new, new_masks = ut3.frame_orthonormalized(frame, None)
        assert_orthonormal(frame_blocks(new, new_masks))
        S, T = space(self.rng, frame, full), space(self.rng, new, new_masks)
        self.assertEqual(S.shape, T.shape)
        assert_close(T @ (T.T @ S), S, scale=1.0)


class TestTangentOrthonormalized(unittest.TestCase):
    def test_tensor(self):
        """The same tensors, at an orthonormal frame: of a stack ``K`` of vectors at each frame of a stack ``C``, and also where vectors of the frame depend on others."""
        rng = np.random.default_rng(1)
        for stack, K in (((), ()), ((), (3, 2)), ((2, 3), ()), ((2,), (3,)), ((2, 3), (2,))):
            frame, masks = random_frame(rng, stack=stack)
            for cores in (frame, dependent(frame)):
                v = random_tangent(rng, cores, masks, K)
                w, new_masks = ut3.tangent_orthonormalized(v, masks)
                self.assertEqual(w.stack_shape, K + stack)
                for s in np.ndindex(*v.stack_shape):
                    assert_orthonormal(frame_blocks(w.frame, new_masks, s[len(K):]))
                    assert_close(dense_tangent_element(w, new_masks, s, 'open', 'open'), dense_tangent_element(v, masks, s, 'open', 'open'))


class TestBasePointOrthonormalized(unittest.TestCase):
    def test_tensor_of_each_center(self):
        """Each center alone in its slot has the tensor that it had, at an orthonormal frame."""
        rng = np.random.default_rng(2)
        for stack in ((), (2, 3)):
            frame, masks = random_frame(rng, stack=stack)
            p = random_tangent(rng, frame, masks, cls=ut3.UT3BasePointSupercores)
            q, new_masks = ut3.base_point_orthonormalized(p, masks)
            self.assertIsInstance(q, ut3.UT3BasePointSupercores)
            self.assertEqual(q.stack_shape, stack)
            for c in np.ndindex(*stack):
                assert_orthonormal(frame_blocks(q.frame, new_masks, c))
                for family in (0, 1):
                    for i in range(p.d):
                        alone = [ut3.UT3TangentSupercores(x.frame, tuple(A * (np.arange(p.d) == (i if k == family else -1)).reshape((-1,) + (1,) * (A.ndim - 1))
                                                                         for k, A in enumerate(x.centers))) for x in (q, p)]
                        assert_close(*(dense_tangent_element(v, m, c, 'open', 'open') for v, m in zip(alone, (new_masks, masks))))


if __name__ == '__main__':
    unittest.main()
