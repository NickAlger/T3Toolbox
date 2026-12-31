# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""``utv_retract``, on raw supercores and masks: the tensor ``x + v`` truncated to the ranks of the point ``x``, where ``v`` is a tangent vector there.

Tensors have their boundary legs open here, ``(leg, N_0, ..., N_{d-1}, leg)``. A truncation is not unique, so it is tested by what each good one has: ranks
within those of the point, an error within the bound of Oseledets (docs/contributor/t3svd_verification.md, section 1), and ``x + v`` itself where that has
the ranks of the point. With ``shared_data``, the companion of a point whose down cores are equal within groups of modes, the Tucker cores of the result
are equal within the groups too.
"""
import unittest

import numpy as np

import _uniform_reference as ref
import t3toolbox.uniform as ut3
from _uniform_reference import assert_close
from t3toolbox.backend.algebra.sharing import ufv_shared_frame_data
from t3toolbox.backend.algebra.utv_operations import utv_retract

SHAPE = (4, 5, 6)
TIED_SHAPE, SHARING, GROUPS = (5, 6, 5, 5), ('a', 'b', 'a', 'a'), ((0, 2, 3), (1,))


def random_point(rng, stack=(), shape=SHAPE, extra=(0, 1, 2), **kwargs):
    """A point ``(p, masks)`` whose frame is not orthonormal. From the cores ``B_i, G_i`` of a random T3, and diagonal matrices ``p_k, q_k`` at bond ``k`` and
    ``s_i`` at the Tucker edge of mode ``i``::

        L_i = G_i / p_i * p_{i+1}      R_i = G_i / q_i * q_{i+1}      Hc_i = G_i / p_i * q_{i+1}      U_i = Hc_i * s_i      Vc_i = B_i / s_i      D_i = B_i

    so that the matrices cancel in each chain. Then the slots of the left bonds, the up edges and the right bonds are put in another order, each with some
    ``extra`` slots before them that are not real, so that the widths differ."""
    x, m = ref.random_t3(rng, shape, stack, **kwargs)
    (B, G), (mn, mr) = x.supercores, m.data
    p, q = rng.uniform(1.0, 2.0, (2, x.d + 1) + stack + (x.r,))
    s = rng.uniform(1.0, 2.0, (x.d,) + stack + (x.n,))
    between = lambda a, b: G / a[:-1][..., :, None, None] * b[1:][..., None, None, :]
    L, R, H = between(p, p), between(q, q), between(p, q)
    U, V = H * s[..., None, :, None], B / s[..., None]
    left, up, right = (np.append(np.zeros(k, dtype=int), rng.permutation(width)) for k, width in zip(extra, (x.r, x.n, x.r)))
    mL, mU, mR = mr[..., left], mn[..., up], mr[..., right]
    for mask, k in zip((mL, mU, mR), extra):
        mask[..., :k] = False
    frame = ut3.UT3FrameSupercores(B, U[..., left, :, :][..., up, :][..., right], L[..., left, :, :][..., left], R[..., right, :, :][..., right], shape)
    return ut3.UT3BasePointSupercores(frame, (V[..., up, :], H[..., left, :, :][..., right])), ut3.UT3FrameMasks(mn, mU, mL, mR)


def zero_point(frame):
    """The zero tensor, which is a point at any frame: the ranks of its four families of edges need have nothing to do with each other."""
    C = frame.stack_shape
    return ut3.UT3BasePointSupercores(frame, (np.zeros((frame.d,) + C + (frame.nU, frame.N)), np.zeros((frame.d,) + C + (frame.rL, frame.nD, frame.rR))))


def dense_point(p, masks, c=()):
    """The tensor of the point: the chain with the first center in its place."""
    D, _, _, R = ref.frame_blocks(p.frame, masks, c)
    _, H = ref.coordinate_blocks(p, masks, c)
    return ref.chain(D, [H[0]] + R[1:])


def dense_sum(p, v, masks, s=()):
    """``x + v`` at place ``s`` of the stack ``K + C``."""
    return dense_point(p, masks, s[len(s) - len(p.frame.stack_shape):]) + ref.dense_tangent_element(v, masks, s, 'open', 'open')


def as_t3(result, shape):
    """The raw arrays that ``utv_retract`` returns, held as a T3 and its masks."""
    cores, masks = result
    return ut3.UT3Supercores(*cores, shape), ut3.UT3Masks(*masks)


def retracted(p, v, masks, shared_data=None):
    return as_t3(utv_retract(p.frame.supercores, p.centers, v.coordinates, p.shape, masks.data, shared_data), p.shape)


def tied_point(rng, stack):
    """A point ``(p, masks)`` with an orthonormal frame, whose down cores are equal at the modes of the group."""
    return ut3.orthogonal_representations(*ref.tied(*ref.random_t3(rng, TIED_SHAPE, stack, tucker_ranks=3, tt_ranks=[2, 4, 4, 4, 3], junk=1.0), SHARING))


def tied_vector(rng, p, masks, K):
    """A random tied vector: ``V_i = S_i^T E`` with one ``E`` for the modes of the group, where ``S_i^T = U_i^T Hc_i``, and any ``H``.
    Moving the shared factor by ``E`` puts ``E`` in place of ``D_i`` under the center ``Hc_i = U_i S_i^T``, which is ``S_i^T E`` under ``U_i``."""
    V, H = ref.random_tangent(rng, p.frame, masks, K).coordinates
    U = p.frame.supercores[1] * ref.frame_real_slots(p.shape, p.frame.N, masks)[1]
    Hc = p.centers[1] * ref.coordinate_real_slots(p.shape, p.frame.N, masks)[1]
    E = rng.standard_normal(K + p.frame.stack_shape + (p.frame.nD, p.frame.N))
    for i in GROUPS[0]:
        V[i] = np.einsum('...aub,...anb->...un', U[i], Hc[i]) @ E
    return ut3.UT3TangentSupercores(p.frame, (V, H))


def assert_truncation(y, y_masks, p, v, masks, groups=()):
    """``y`` has at most the ranks of the point, and ``|y - (x + v)|`` is at most the root of the sum of the squared tails that these ranks force.

    With ``groups`` it is at most the sum of the tails. A group has one tail, that of the unfoldings of its modes side by side: projecting all of them makes
    an error whose square is at most the sum of those of each. Truncating at one edge or group does not raise the tail at another, so the errors, of
    whatever order of the truncations, add up to at most this. The root of the sum of the squares is not a bound here: the errors need not be orthogonal."""
    assert y.stack_shape == v.stack_shape, (y.stack_shape, v.stack_shape)
    for s in np.ndindex(*v.stack_shape):
        c = s[len(s) - len(p.frame.stack_shape):]
        caps = [*masks.down_mask.sum(axis=-1)[(slice(None),) + c], *masks.frame_left_mask.sum(axis=-1)[(slice(1, -1),) + c]]
        ranks = [*y_masks.tucker_edge_mask.sum(axis=-1)[(slice(None),) + s], *y_masks.tt_edge_mask.sum(axis=-1)[(slice(1, -1),) + s]]
        assert np.all(np.less_equal(ranks, caps)), (ranks, caps)
        T = dense_sum(p, v, masks, s)
        s_tucker, s_tt = ref.edge_singular_values(T, groups)
        tails = [np.linalg.norm(sigma[cap:]) for sigma, cap in zip(s_tucker + s_tt[1:-1], caps)]
        tails = [tail for i, tail in enumerate(tails) if not any(i in group[1:] for group in groups)]
        bound = np.sum(tails) if groups else np.linalg.norm(tails)
        error = np.linalg.norm(ref.dense_element(y, y_masks, s, 'open', 'open') - T)
        assert error <= bound + 1e-9 * np.linalg.norm(T), (error, bound)


class TestUtvRetract(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def test_truncation(self):
        """A truncation of ``x + v`` to the ranks of the point, which are those of down and of left, over a stack ``K + C``. The ranks are not minimal, and
        the frame need not be orthonormal."""
        frame, frame_masks = ref.random_frame(self.rng, stack=(2, 3))
        self.assertTrue(np.any(frame_masks.frame_right_mask[1:-1].sum(axis=-1) > frame_masks.frame_left_mask[1:-1].sum(axis=-1)))
        self.assertTrue(np.any(frame_masks.up_mask.sum(axis=-1) > frame_masks.down_mask.sum(axis=-1)))
        for name, (p, masks), K in [('no stack', random_point(self.rng), ()), ('K and C', random_point(self.rng, (2,)), (3,)),
                                    ('two axes of C', random_point(self.rng, (2, 3)), ()), ('two axes of K', random_point(self.rng), (2, 3)),
                                    ('an orthonormal frame', ut3.orthogonal_representations(*ref.random_t3(self.rng, stack=(2,))), (3,)),
                                    ('zero, where the ranks right and up exceed left and down', (zero_point(frame), frame_masks), (2,)),
                                    ('bonds wider than the Tucker edges', random_point(self.rng, n=2, tucker_ranks=2, tt_ranks=[2, 4, 4, 3]), ()),
                                    ('one mode', random_point(self.rng, shape=(5,), tucker_ranks=2), ()),
                                    ('Tucker ranks above the modes', random_point(self.rng, (2,), (2, 5, 6), tucker_ranks=(3, 2, 3)), (3,))]:
            with self.subTest(name):
                v = ref.random_tangent(self.rng, p.frame, masks, K)
                assert_truncation(*retracted(p, v, masks), p, v, masks)

    def test_exact_where_the_ranks_suffice(self):
        """A vector with one coordinate changes one core of the chain, so ``x + v`` has the ranks of the point and is the result. The point and the vector are
        tiny, of size one and huge, and the vector is smaller and larger than the point."""
        size_of_x, size_of_v = np.array([1e-17, 1.0, 1e17]), np.array([1e-8, 1.0, 1e8])         # of the elements of C, and of K compared with x
        p, masks = random_point(self.rng, (3,))
        Vc, Hc = p.centers
        p = ut3.UT3BasePointSupercores(p.frame, (Vc * size_of_x[:, None, None], Hc * size_of_x[:, None, None, None]))
        sizes = size_of_v[:, None] * size_of_x                                  # K + C
        w = ref.random_tangent(self.rng, p.frame, masks, (3,))
        real = ref.coordinate_real_slots(SHAPE, p.frame.N, masks, (3,))
        for k, i in np.ndindex(2, 3):                                           # the Tucker (k = 0) or the TT coordinate of mode i
            coordinates = [np.where(r, 0.0, A) for r, A in zip(real, w.coordinates)]            # the padding keeps its junk, whatever the sizes
            coordinates[k][i] += np.where(real[k][i], w.coordinates[k][i] * sizes.reshape((3, 3) + (1,) * (k + 2)), 0.0)
            v = ut3.UT3TangentSupercores(p.frame, tuple(coordinates))
            y, y_masks = retracted(p, v, masks)
            for s in np.ndindex(3, 3):
                with self.subTest(kind=k, mode=i, element=s):
                    assert_close(ref.dense_element(y, y_masks, s, 'open', 'open'), dense_sum(p, v, masks, s))

    def test_masks(self):
        """The boundary legs have the real slots of the point's, on the left those of the left chain and on the right those of the right one. Elsewhere the real
        slots come first. The widths are ``nD`` and the larger of ``rL`` and ``rR``."""
        for name, extra, legs in [('the right chain is wider', (0, 1, 2), (2, 5)), ('the left chain is wider', (2, 1, 0), (5, 3))]:
            with self.subTest(name):
                p, masks = random_point(self.rng, (2,), extra=extra, legs=legs)
                y, y_masks = retracted(p, ref.random_tangent(self.rng, p.frame, masks, (3,)), masks)
                self.assertEqual((y.shape, y.n, y.r, y_masks.tucker_edge_mask.shape, y_masks.tt_edge_mask.shape), (SHAPE, 4, 7, (3, 3, 2, 4), (4, 3, 2, 7)))
                for end, leg in [(0, masks.frame_left_mask[0]), (-1, masks.frame_right_mask[-1])]:
                    expected = np.zeros((3, 2, 7), dtype=bool)
                    expected[..., :leg.shape[-1]] = leg
                    np.testing.assert_array_equal(y_masks.tt_edge_mask[end], expected)
                for mask in (y_masks.tucker_edge_mask, y_masks.tt_edge_mask[1:-1]):
                    np.testing.assert_array_equal(mask, np.arange(mask.shape[-1]) < mask.sum(axis=-1, keepdims=True))

    def test_left_orthogonal(self):
        """The cores of the result are left-orthogonal on its real slots, also where its ranks are lower than the point's, and at a zero tensor."""
        p, masks = random_point(self.rng, (2,), tucker_ranks=3, tt_ranks=[1, 4, 4, 2])
        y, y_masks = retracted(p, ref.random_tangent(self.rng, p.frame, masks, (3,)), masks)
        self.assertTrue(np.all(y_masks.tt_edge_mask[1].sum(axis=-1) == 3))      # 1 * 3 on the left of bond 1, where the point has rank 4
        ref.assert_orthogonal(y, y_masks, 2)
        x, x_masks = ref.random_t3(self.rng, tucker_ranks=[2, 3, 2], tt_ranks=[2, 3, 3, 2])
        p, masks = ut3.orthogonal_representations(ut3.UT3Supercores(*(np.zeros_like(A) for A in x.supercores), SHAPE), x_masks)
        zero = 0.0 * ref.random_tangent(self.rng, p.frame, masks)
        ref.assert_orthogonal(*retracted(p, zero, masks), 2)

    def test_zero_vector(self):
        """The zero vector gives ``x``."""
        p, masks = random_point(self.rng)
        zero = 0.0 * ref.random_tangent(self.rng, p.frame, masks)
        assert_close(ref.dense_element(*retracted(p, zero, masks), (), 'open', 'open'), dense_point(p, masks))

    def test_minus_x(self):
        """``v = -x`` gives zero. As a vector, ``x`` has any one of its centers as its only coordinate."""
        p, masks = random_point(self.rng)
        X, (V, H) = dense_point(p, masks), (np.zeros_like(A) for A in p.centers)
        H[1] = -p.centers[1][1]
        y, y_masks = retracted(p, ut3.UT3TangentSupercores(p.frame, (V, H)), masks)
        assert_close(ref.dense_element(y, y_masks, (), 'open', 'open'), np.zeros(X.shape), scale=np.abs(X).max())

    def test_rank_zero(self):
        """Where the point has rank zero at a Tucker edge or a bond, the result is zero, though ``v`` is not."""
        frame, masks = ref.random_frame(self.rng, legs=(2, 3))
        for name, k, edge in [('down', 0, 1), ('left', 2, 1)]:
            with self.subTest(name):
                cleared = [m.copy() for m in masks.data]
                cleared[k][edge] = False
                p, p_masks = zero_point(frame), ut3.UT3FrameMasks(*cleared)
                v = ref.random_tangent(self.rng, frame, p_masks)
                self.assertGreater(np.linalg.norm(dense_sum(p, v, p_masks)), 1.0)
                y, y_masks = retracted(p, v, p_masks)
                assert_close(ref.dense_element(y, y_masks, (), 'open', 'open'), np.zeros((2,) + SHAPE + (3,)), scale=1.0)
                self.assertEqual(y_masks.data[k // 2][edge].sum(), 0)

    def test_tied(self):
        """With the companion of a tied point and a tied vector: a truncation of ``x + v`` whose Tucker cores and masks are equal within the group."""
        for K, C in [((), ()), ((3,), (2,))]:
            with self.subTest(K=K, C=C):
                p, masks = tied_point(self.rng, C)
                v = tied_vector(self.rng, p, masks, K)
                companion = ufv_shared_frame_data(p.frame.supercores, p.centers, TIED_SHAPE, masks.data, GROUPS)
                y, y_masks = retracted(p, v, masks, companion)
                assert_truncation(y, y_masks, p, v, masks, GROUPS)
                for s in np.ndindex(*K, *C):
                    tucker_cores, _ = ref.real_blocks(y, y_masks, s)
                    for i in GROUPS[0]:
                        np.testing.assert_array_equal(y_masks.tucker_edge_mask[(i,) + s], y_masks.tucker_edge_mask[(0,) + s])
                        assert_close(tucker_cores[i], tucker_cores[0])

    def test_tied_exact_where_the_ranks_suffice(self):
        """The same with a vector that has one TT coordinate, for a tiny and a huge point: the result is ``x + v``."""
        p, masks = tied_point(self.rng, ())
        for size in (1e-17, 1.0, 1e17):
            q = ut3.UT3BasePointSupercores(p.frame, tuple(size * A for A in p.centers))
            companion = ufv_shared_frame_data(q.frame.supercores, q.centers, TIED_SHAPE, masks.data, GROUPS)
            for i in range(4):
                with self.subTest(size=size, mode=i):
                    V, H = (np.zeros_like(A) for A in p.centers)
                    H[i] = size * self.rng.standard_normal(H[i].shape)
                    v = ut3.UT3TangentSupercores(q.frame, (V, H))
                    assert_close(ref.dense_element(*retracted(q, v, masks, companion), (), 'open', 'open'), dense_sum(q, v, masks))

    def test_refuses_what_does_not_fit(self):
        """Coordinates, centers or masks of another stack or width."""
        p, masks = random_point(self.rng, (2,))
        (V, H), (Vc, Hc) = ref.random_tangent(self.rng, p.frame, masks, (3,)).coordinates, p.centers
        mD, mU, mL, mR = masks.data
        for name, centers, coordinates, frame_masks in [
                ('width of V', (Vc, Hc), (V[..., :3, :], H), masks.data), ('width of H', (Vc, Hc), (V, H[..., :5]), masks.data),
                ('stack of v', (Vc, Hc), (V[:, :, :1], H[:, :, :1]), masks.data), ('stacks of V and H', (Vc, Hc), (V[:, :2], H), masks.data),
                ('width of a center', (Vc, Hc[..., :5]), (V, H), masks.data), ('stack of the centers', (Vc[:, :1], Hc[:, :1]), (V, H), masks.data),
                ('width of down', (Vc, Hc), (V, H), (mD[..., :3], mU, mL, mR)), ('width of up', (Vc, Hc), (V, H), (mD, mU[..., :3], mL, mR)),
                ('width of left', (Vc, Hc), (V, H), (mD, mU, mL[..., :3], mR)), ('width of right', (Vc, Hc), (V, H), (mD, mU, mL, mR[..., :5])),
                ('stack of the masks', (Vc, Hc), (V, H), tuple(m[:, :1] for m in masks.data))]:
            with self.subTest(name), self.assertRaisesRegex(ValueError, 'utv_retract'):
                utv_retract(p.frame.supercores, centers, coordinates, SHAPE, frame_masks)

    def test_refuses_other_slots_within_a_group(self):
        """Modes that share a down core have the same real slots there: another mask at one of them is refused."""
        p, masks = tied_point(self.rng, ())
        companion = ufv_shared_frame_data(p.frame.supercores, p.centers, TIED_SHAPE, masks.data, GROUPS)
        down = masks.down_mask.copy()
        down[2] = np.roll(down[2], 1)                                           # as many real slots
        with self.assertRaisesRegex(ValueError, 'utv_retract: .*group'):
            utv_retract(p.frame.supercores, p.centers, p.centers, TIED_SHAPE, (down, *masks.data[1:]), companion)


if __name__ == '__main__':
    unittest.main()
