# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""The point of a uniform T3: ``x`` with an orthonormal frame at it, and back to a T3.

A frame is ``(D, U, L, R)`` and the centers of the point are ``(Vc, Hc)``. Each of the ``2d`` centers, alone in its slot, gives the tensor of ``x``::

    L[0] ... L[j-1]  Hc[j]  R[j+1] ... R[d-1]   over the D's
    L[0] ... L[j-1]  U[j]   R[j+1] ... R[d-1]   over the D's, with Vc[j] in place of D[j]

``L[d-1]`` and ``R[0]`` are in none of these. They are the last step of each sweep: the whole left chain is an orthonormal basis for the tensor as seen from
its right leg, and the whole right chain for the tensor as seen from its left leg.

The frame at ``x`` is not unique, so it is tested by this and by being orthonormal.
"""
import unittest

import numpy as np

import t3toolbox.safety as safety
import t3toolbox.uniform as ut3
from _uniform_reference import (assert_close, chain, coordinate_blocks, dense_element, frame_blocks, matricization, orthogonal_t3,
                                random_frame, random_t3, random_tangent, real_slots, tied, unfolding)

SHAPE = (4, 5, 6)


def stacked_t3(rng):
    """Two elements of different ranks, neither of them minimal. In the first a Tucker rank is above its mode size. In the second bond 1 is above what its
    left side allows, and bond 2 above what its right side does."""
    return random_t3(rng, SHAPE, (2,), n=6, r=6, tucker_ranks=np.array([[5, 2], [3, 4], [4, 3]]), tt_ranks=np.array([[2, 1], [4, 5], [5, 4], [3, 1]]))


def with_ones(x, masks):
    """``x`` with the number one at every real slot: every core has rank one, whatever its size."""
    return ut3.UT3Supercores(*(np.where(real, 1.0, A) for real, A in zip(real_slots(x.shape, x.N, masks), x.supercores)), x.shape)


def t3s(rng):
    """``(name, x, masks)``: ordinary T3s, one without masks, and three whose cores have not the rank of their size."""
    x, masks = stacked_t3(rng)
    yield 'a stack of different ranks', x, masks
    yield 'cores of rank one', with_ones(x, masks), masks
    yield 'zero', ut3.UT3Supercores(*(np.where(real, 0.0, A) for real, A in zip(real_slots(SHAPE, x.N, masks), x.supercores)), SHAPE), masks
    yield 'zero in one element', ut3.UT3Supercores(x.tucker_supercore, x.tt_supercore * np.array([0.0, 1.0])[:, None, None, None], SHAPE), masks
    yield ('two stack axes', *random_t3(rng, stack=(2, 3)))
    yield ('one mode', *random_t3(rng, (4,)))
    yield 'every slot real', random_t3(rng, (5, 5, 5), N=5, junk=1.0)[0], None


def assert_orthonormal(core, axis):
    M = np.moveaxis(core, axis, 0).reshape(core.shape[axis], -1)
    assert_close(M @ M.T, np.eye(len(M)), scale=1.0)


def assert_point(p, masks, c, T):
    """In stack element ``c`` the frame is orthonormal, and each of the ``2d`` centers gives the tensor ``T``, whose legs are open. The two
    whole chains span it."""
    D, U, L, R = frame_blocks(p.frame, masks, c)
    V, H = coordinate_blocks(p, masks, c)
    size = np.abs(T).max() or 1.0                                               # its own size, unless it is zero
    for j in range(p.d):
        for core, axis in ((D[j], 0), (U[j], 1), (L[j], 2), (R[j], 0)):
            assert_orthonormal(core, axis)
        assert_close(chain(D, L[:j] + [H[j]] + R[j + 1:]), T, scale=size)
        assert_close(chain(D[:j] + [V[j]] + D[j + 1:], L[:j] + [U[j]] + R[j + 1:]), T, scale=size)
    Q, P = chain(D, L).reshape(-1, L[-1].shape[2]), chain(D, R).reshape(R[0].shape[0], -1)
    assert_close(Q @ (Q.T @ unfolding(T, p.d)), unfolding(T, p.d), scale=size)
    assert_close((unfolding(T, 0) @ P.T) @ P, unfolding(T, 0), scale=size)


def assert_legs_of(masks, x, x_masks):
    """The boundary legs of the frame have the real slots of ``x``."""
    legs = np.ones((2,) + x.stack_shape + (x.r,), dtype=bool) if x_masks is None else x_masks.tt_edge_mask[[0, -1]]
    np.testing.assert_array_equal(masks.frame_left_mask[0], legs[0])
    np.testing.assert_array_equal(masks.frame_right_mask[-1], legs[1])


class TestOrthogonalRepresentations(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def test_definition(self):
        """An orthonormal frame with the legs of ``x``, and ``2d`` centers that each give its tensor."""
        for name, x, masks in t3s(self.rng):
            with self.subTest(name):
                p, frame_masks = ut3.orthogonal_representations(x, masks)
                assert_legs_of(frame_masks, x, masks)
                for c in np.ndindex(*x.stack_shape):
                    assert_point(p, frame_masks, c, dense_element(x, masks, c, 'open', 'open'))

    def test_ranks(self):
        """The ranks of the two elements by hand: ``n_0`` falls to the mode size 4. In the second, bond 1 falls from 5 to 1 * 2 on both sides, and bond 2
        from 4 to 3 * 1 on its right side only. The real slots come first, but on the legs."""
        x, masks = stacked_t3(self.rng)
        _, frame_masks = ut3.orthogonal_representations(x, masks)
        down, up, left, right = frame_masks.data
        for mask, ranks in [(down, [[4, 2], [3, 4], [4, 3]]), (up, [[4, 2], [3, 4], [4, 3]]),
                            (left[1:], [[4, 2], [5, 4], [3, 1]]), (right[:-1], [[2, 1], [4, 2], [5, 3]])]:
            for index in np.ndindex(*mask.shape[:-1]):
                self.assertEqual(np.flatnonzero(mask[index]).tolist(), list(range(ranks[index[0]][index[1]])))

    def test_already_left_orthogonal(self):
        """On a left-orthogonal ``x``, with gaps in its masks, the first sweep can be skipped."""
        for stack, n, r in [((), [3, 2, 1], [2, 4, 3, 3]), ((2,), [[3, 2], [2, 3], [1, 2]], [[2, 1], [4, 2], [3, 4], [3, 2]])]:
            with self.subTest(stack=stack):
                x, masks = random_t3(self.rng, stack=stack, tucker_ranks=np.array(n), tt_ranks=np.array(r))
                x = orthogonal_t3(x, masks, 2)
                p, frame_masks = ut3.orthogonal_representations(x, masks, already_left_orthogonal=True)
                assert_legs_of(frame_masks, x, masks)
                for c in np.ndindex(*stack):
                    assert_point(p, frame_masks, c, dense_element(x, masks, c, 'open', 'open'))

    def test_already_left_orthogonal_is_checked(self):
        """In safe mode, for each core that must be orthonormal, in each element of the stack. The last TT core is free."""
        x, masks = random_t3(self.rng, stack=(2,), tucker_ranks=2, tt_ranks=np.array([2, 3, 4, 3]))
        x = orthogonal_t3(x, masks, 2)

        def scaled(k, i, c):                                                    # Tucker (k = 0) or TT core (k = 1) of mode i, in element c
            cores = [A.copy() for A in x.supercores]
            cores[k][i, c] *= 1.1
            return ut3.UT3Supercores(*cores, SHAPE)

        for k, i in [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1)]:
            for c in range(2):
                with self.subTest(core=('Tucker', 'TT')[k], mode=i, element=c):
                    with self.assertRaisesRegex(ValueError, 'orthogonal_representations'):
                        ut3.orthogonal_representations(scaled(k, i, c), masks, already_left_orthogonal=True)
                    with safety.unsafe():
                        ut3.orthogonal_representations(scaled(k, i, c), masks, already_left_orthogonal=True)
        ut3.orthogonal_representations(scaled(1, 2, 0), masks, already_left_orthogonal=True)

    def test_refuses_masks_that_do_not_fit(self):
        """Masks of another width, stack or number of modes: also in unsafe mode."""
        x, _ = random_t3(self.rng, stack=(2,))
        for name, options in [('n', dict(n=5)), ('r', dict(r=6)), ('stack', dict(stack=(3,))), ('d', dict(shape=(4, 5)))]:
            _, masks = random_t3(self.rng, **{'stack': (2,), **options})
            with self.subTest(name), safety.unsafe(), self.assertRaisesRegex(ValueError, 'orthogonal_representations'):
                ut3.orthogonal_representations(x, masks)


class TestT3svdOrthogonalRepresentations(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1)

    def assert_exact(self, x, masks, result, labels=(0, 1, 2)):
        """The point is ``x``, and with ``A`` the matrix of its tensor at an edge and ``s`` the singular values returned there: ``s`` are the largest of ``A``, and
        ``Q^T A A^T Q = diag(s^2)`` in the basis ``Q`` that ``D_i`` gives at mode i, and the left cores up to bond k at that bond. Modes of one label have one
        edge, whose ``A`` is their matricizations side by side."""
        p, frame_masks, ss_tucker, ss_tt = result
        d = x.d
        assert_legs_of(frame_masks, x, masks)
        for c in np.ndindex(*x.stack_shape):
            T = dense_element(x, masks, c, 'open', 'open')
            assert_point(p, frame_masks, c, T)
            D, _, L, _ = frame_blocks(p.frame, frame_masks, c)
            for i in range(d):
                A = np.concatenate([matricization(T, j) for j in range(d) if labels[j] == labels[i]], axis=1)
                s = ss_tucker[(i,) + c][:len(D[i])]                             # the real slots come first
                assert_close(s, np.linalg.svd(A, compute_uv=False)[:len(s)])
                assert_close(D[i] @ A @ A.T @ D[i].T, np.diag(s ** 2))
            for k in range(d + 1):
                A = unfolding(T, k)
                s = ss_tt[(k,) + c][(frame_masks.frame_left_mask if k < d else frame_masks.frame_right_mask)[(k,) + c]]
                assert_close(s, np.linalg.svd(A, compute_uv=False)[:len(s)])
                if 0 < k < d:
                    Q = chain(D[:k], L[:k]).reshape(len(A), -1)
                    assert_close(Q.T @ A @ A.T @ Q, np.diag(s ** 2))

    def test_without_caps(self):
        """The point is ``x`` in its singular bases."""
        x, masks = stacked_t3(self.rng)
        for name, (x, masks) in [('a stack of different ranks', (x, masks)), ('cores of rank one', (with_ones(x, masks), masks)),
                                 ('one mode', random_t3(self.rng, (5,), tucker_ranks=3)),
                                 ('every slot real', (random_t3(self.rng, N=6, junk=1.0)[0], None))]:
            with self.subTest(name):
                self.assert_exact(x, masks, ut3.t3svd_orthogonal_representations(x, masks))

    def test_one_edge_capped(self):
        """With a cap on one edge the point is the truncated SVD of the tensor there, which is unique. The frame has the capped rank, and the singular values
        at that edge are those kept. The cap is one for all elements, or one for each; and there may be no stack, here element 1 alone."""
        x, masks = stacked_t3(self.rng)
        x_1, masks_1 = ut3.UT3Supercores(*(A[:, 1] for A in x.supercores), x.shape), ut3.UT3Masks(*(m[:, 1] for m in masks.data))
        for name, options, at, i, ranks in [
                ('mode 1',                       dict(max_tucker_ranks=[None, 2, None]),                          matricization, 1, (2, 2)),
                ('mode 1, a cap for each',       dict(max_tucker_ranks=np.array([[9, 9], [1, 3], [9, 9]])),       matricization, 1, (1, 3)),
                ('bond 2',                       dict(max_tt_ranks=[None, None, 2, None]),                        unfolding,     2, (2, 2)),
                ('bond 2, a cap for each',       dict(max_tt_ranks=np.array([[9, 9], [9, 9], [3, 2], [9, 9]])),   unfolding,     2, (3, 2)),
                ('mode 1, no stack',             dict(max_tucker_ranks=[None, 2, None]),                          matricization, 1, 2),
                ('bond 2, no stack',             dict(max_tt_ranks=[None, None, 2, None]),                        unfolding,     2, 2)]:
            y, y_masks = (x, masks) if np.ndim(ranks) else (x_1, masks_1)
            p, frame_masks, ss_tucker, ss_tt = ut3.t3svd_orthogonal_representations(y, y_masks, **options)
            mask, ss = (frame_masks.down_mask, ss_tucker) if at is matricization else (frame_masks.frame_left_mask, ss_tt)
            for c, k in np.ndenumerate(ranks):
                with self.subTest(name, element=c):
                    T = dense_element(y, y_masks, c, 'open', 'open')
                    W, s, _ = np.linalg.svd(at(T, i), full_matrices=False)
                    self.assertGreater(s[k], 1e-3 * s[0])                       # the cap does cut
                    P = W[:, :k] @ W[:, :k].T
                    expected = np.moveaxis(np.tensordot(P, T, axes=(1, i + 1)), 0, i + 1) if at is matricization else (P @ at(T, i)).reshape(T.shape)
                    assert_point(p, frame_masks, c, expected)
                    self.assertEqual(mask[(i,) + c].sum(), k)
                    assert_close(ss[(i,) + c][:k], s[:k])

    def test_sharing(self):
        """Modes of one label keep one down core, in the singular basis of their matricizations side by side."""
        for stack, n, r in [((), [2, 3, 2], [2, 3, 3, 2]), ((2,), [[2, 3], [3, 2], [2, 3]], [[2, 1], [3, 3], [3, 3], [2, 3]])]:
            full, masks = tied(*random_t3(self.rng, (4, 5, 4), stack, tucker_ranks=np.array(n), tt_ranks=np.array(r), junk=1.0), 'aba')
            for name, x in [('full rank', full), ('cores of rank one', with_ones(full, masks))]:
                with self.subTest(name, stack=stack):
                    result = ut3.t3svd_orthogonal_representations(x, masks, sharing='aba')
                    self.assert_exact(x, masks, result, labels='aba')
                    for c in np.ndindex(*stack):
                        D = frame_blocks(result[0].frame, result[1], c)[0]
                        assert_close(D[2], D[0])

    def test_assume_orthogonal(self):
        """On a right-orthogonal ``x`` the first sweep of the T3-SVD can be skipped: the result is as exact."""
        for stack in ((), (2,)):
            with self.subTest(stack=stack):
                x, masks = random_t3(self.rng, stack=stack, tucker_ranks=2, tt_ranks=np.array([2, 4, 3, 2]))
                x = orthogonal_t3(x, masks, 0)
                self.assert_exact(x, masks, ut3.t3svd_orthogonal_representations(x, masks, assume_orthogonal=True))

    def test_assume_orthogonal_is_checked(self):
        """In safe mode, an ``x`` that is not right-orthogonal is refused."""
        x, masks = random_t3(self.rng, stack=(2,))
        with self.assertRaisesRegex(ValueError, 't3svd'):
            ut3.t3svd_orthogonal_representations(x, masks, assume_orthogonal=True)


class TestBasePoint(unittest.TestCase):
    def test_definition(self):
        """``MANIFOLD.base_point``: an orthonormal frame with the legs of ``x``, and ``2d`` centers that each give its tensor; also of an ``x`` that is
        left-orthogonal already."""
        for stack in ((), (2, 3)):
            any_x, masks = random_t3(np.random.default_rng(2), stack=stack, tucker_ranks=2, tt_ranks=np.array([2, 3, 4, 3]))
            for name, x in [('any cores', any_x), ('left-orthogonal', orthogonal_t3(any_x, masks, 2))]:
                p, frame_masks = ut3.MANIFOLD.base_point(x, masks)
                assert_legs_of(frame_masks, x, masks)
                for c in np.ndindex(*stack):
                    with self.subTest(name, stack=stack, element=c):
                        assert_point(p, frame_masks, c, dense_element(x, masks, c, 'open', 'open'))


class TestBasePointToUt3(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(3)

    def test_definition(self):
        """The tensor of ``L[0], ..., L[d-2], Hc[d-1]`` over the D's, for any frame and any centers, and the masks of those cores."""
        for name, options in [('rL < rR', dict(stack=(2, 3))), ('rL > rR', dict(rL=6, rR=4)), ('rL = rR', dict(rL=5, rR=5)), ('one mode', dict(shape=(4,), stack=(2,)))]:
            with self.subTest(name):
                frame, masks = random_frame(self.rng, **options)
                p = random_tangent(self.rng, frame, masks, cls=ut3.UT3BasePointSupercores)
                y, y_masks = ut3.base_point_to_ut3(p, masks)
                self.assertEqual((y.shape, y.r), (frame.shape, max(frame.rL, frame.rR)))
                np.testing.assert_array_equal(y_masks.tucker_edge_mask, masks.down_mask)
                for index in np.ndindex(*y_masks.tt_edge_mask.shape[:-1]):
                    expected = (masks.frame_left_mask if index[0] < frame.d else masks.frame_right_mask)[index]
                    self.assertEqual(np.flatnonzero(y_masks.tt_edge_mask[index]).tolist(), np.flatnonzero(expected).tolist())
                for c in np.ndindex(*frame.stack_shape):
                    D, _, L, _ = frame_blocks(frame, masks, c)
                    _, H = coordinate_blocks(p, masks, c)
                    assert_close(dense_element(y, y_masks, c, 'open', 'open'), chain(D, L[:-1] + H[-1:]))

    def test_without_masks(self):
        """``None``: every slot of the frame is real, though one chain is wider than the other."""
        for rL, rR in [(3, 5), (5, 3)]:
            with self.subTest(rL=rL, rR=rR):
                frame, masks = random_frame(self.rng, (5, 5), rL=rL, rR=rR, N=5, junk=1.0)
                p = random_tangent(self.rng, frame, masks, junk=1.0, cls=ut3.UT3BasePointSupercores)
                y, y_masks = ut3.base_point_to_ut3(p, None)
                (D, _, L, _), Hc = frame.supercores, p.tt_centers
                assert_close(dense_element(y, y_masks, (), 'open', 'open'), chain(list(D), [L[0], Hc[1]]))

    def test_refuses_masks_that_do_not_fit(self):
        """Masks of another width, stack or number of modes: also in unsafe mode."""
        frame, masks = random_frame(self.rng, stack=(2,))
        p = random_tangent(self.rng, frame, masks, cls=ut3.UT3BasePointSupercores)
        for name, options in [('nD', dict(nD=5)), ('nU', dict(nU=4)), ('rL', dict(rL=4)), ('rR', dict(rR=5)), ('stack', dict(stack=(3,))), ('d', dict(shape=(4, 5)))]:
            _, other = random_frame(self.rng, **{'stack': (2,), **options})
            with self.subTest(name), safety.unsafe(), self.assertRaisesRegex(ValueError, 'base_point_to_ut3'):
                ut3.base_point_to_ut3(p, other)


if __name__ == '__main__':
    unittest.main()
