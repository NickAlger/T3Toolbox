# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""``ut3.MANIFOLD.retract``: the tensor ``x + v`` truncated to the ranks of the point ``x``, where ``v`` is a tangent vector there.

Tensors have their boundary legs open here, ``(leg, N_0, ..., N_{d-1}, leg)``. A truncation is not unique, so it is tested by what each good one has:

- ranks within those of the point, and an error within the bound of Oseledets (docs/contributor/t3svd_verification.md, section 1);
- ``x + v`` itself, where that has the ranks of the point;
- the order of a retraction (docs/retraction_order.md).
"""
import unittest

import numpy as np

import _uniform_reference as ref
import t3toolbox.safety as safety
import t3toolbox.uniform as ut3
from _uniform_reference import assert_close

SHAPE = (4, 5, 6)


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


def assert_truncation(y, y_masks, p, v, masks):
    """``y`` has at most the ranks of the point, and ``|y - (x + v)|`` is at most the root of the sum of the squared tails that these ranks force."""
    assert y.stack_shape == v.stack_shape, (y.stack_shape, v.stack_shape)
    for s in np.ndindex(*v.stack_shape):
        c = s[len(s) - len(p.frame.stack_shape):]
        caps = [*masks.down_mask.sum(axis=-1)[(slice(None),) + c], *masks.frame_left_mask.sum(axis=-1)[(slice(1, -1),) + c]]
        ranks = [*y_masks.tucker_edge_mask.sum(axis=-1)[(slice(None),) + s], *y_masks.tt_edge_mask.sum(axis=-1)[(slice(1, -1),) + s]]
        assert np.all(np.less_equal(ranks, caps)), (ranks, caps)
        T = dense_sum(p, v, masks, s)
        s_tucker, s_tt = ref.edge_singular_values(T)
        bound = np.linalg.norm([np.linalg.norm(sigma[cap:]) for sigma, cap in zip(s_tucker + s_tt[1:-1], caps)])
        error = np.linalg.norm(ref.dense_element(y, y_masks, s, 'open', 'open') - T)
        assert error <= bound + 1e-9 * np.linalg.norm(T), (error, bound)


class TestRetract(unittest.TestCase):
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
                                    ('an orthonormal frame', ut3.MANIFOLD.base_point(*ref.random_t3(self.rng, stack=(2,))), (3,)),
                                    ('zero, where the ranks right and up exceed left and down', (zero_point(frame), frame_masks), (2,)),
                                    ('bonds wider than the Tucker edges', random_point(self.rng, n=2, tucker_ranks=2, tt_ranks=[2, 4, 4, 3]), ()),
                                    ('one mode', random_point(self.rng, shape=(5,), tucker_ranks=2), ()),
                                    ('Tucker ranks above the modes', random_point(self.rng, (2,), (2, 5, 6), tucker_ranks=(3, 2, 3)), (3,))]:
            with self.subTest(name):
                v = ref.random_tangent(self.rng, p.frame, masks, K)
                assert_truncation(*ut3.MANIFOLD.retract(p, v, masks), p, v, masks)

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
            y, y_masks = ut3.MANIFOLD.retract(p, v, masks)
            for s in np.ndindex(3, 3):
                with self.subTest(kind=k, mode=i, element=s):
                    assert_close(ref.dense_element(y, y_masks, s, 'open', 'open'), dense_sum(p, v, masks, s))

    def test_second_order(self):
        """``retract(x, t v) - (x + t v)`` is ``O(t^2)``, and its inner products with tangent vectors are ``O(t^3)``: for ten times smaller ``t`` they are a
        hundred and a thousand times smaller. With minimal ranks, and with redundant ones."""
        for name, tt_ranks in [('minimal', [2, 4, 4, 2]), ('redundant', [1, 4, 4, 2])]:         # 4 > 1 * 3 at bond 1
            with self.subTest(name):
                p, masks = random_point(self.rng, tucker_ranks=3, tt_ranks=tt_ranks)
                v, others = ref.random_tangent(self.rng, p.frame, masks), ref.random_tangent(self.rng, p.frame, masks, (20,))
                U = np.stack([ref.dense_tangent_element(others, masks, (k,), 'open', 'open') for k in range(20)])
                X = dense_point(p, masks)
                V = ref.dense_tangent_element(v, masks, (), 'open', 'open')
                errors, tangential = [], []
                for t in np.array([1e-3, 1e-4]) * np.linalg.norm(X) / np.linalg.norm(V):
                    E = ref.dense_element(*ut3.MANIFOLD.retract(p, t * v, masks), (), 'open', 'open') - (X + t * V)
                    errors.append(np.linalg.norm(E))
                    tangential.append(np.linalg.norm(np.tensordot(U, E, E.ndim)))
                self.assertGreater(errors[0], 50 * errors[1])
                self.assertGreater(tangential[0], 500 * tangential[1])

    def test_masks(self):
        """The boundary legs have the real slots of the point's, on the left those of the left chain and on the right those of the right one. Elsewhere the real
        slots come first. The widths are ``nD`` and the larger of ``rL`` and ``rR``."""
        for name, extra, legs in [('the right chain is wider', (0, 1, 2), (2, 5)), ('the left chain is wider', (2, 1, 0), (5, 3))]:
            with self.subTest(name):
                p, masks = random_point(self.rng, (2,), extra=extra, legs=legs)
                y, y_masks = ut3.MANIFOLD.retract(p, ref.random_tangent(self.rng, p.frame, masks, (3,)), masks)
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
        y, y_masks = ut3.MANIFOLD.retract(p, ref.random_tangent(self.rng, p.frame, masks, (3,)), masks)
        self.assertTrue(np.all(y_masks.tt_edge_mask[1].sum(axis=-1) == 3))      # 1 * 3 on the left of bond 1, where the point has rank 4
        ref.assert_orthogonal(y, y_masks, 2)
        x, x_masks = ref.random_t3(self.rng, tucker_ranks=[2, 3, 2], tt_ranks=[2, 3, 3, 2])
        p, masks = ut3.MANIFOLD.base_point(ut3.UT3Supercores(*(np.zeros_like(A) for A in x.supercores), SHAPE), x_masks)
        zero = 0.0 * ref.random_tangent(self.rng, p.frame, masks)
        ref.assert_orthogonal(*ut3.MANIFOLD.retract(p, zero, masks), 2)

    def test_every_slot_real(self):
        """``None`` for the masks says that every slot is real. The four widths differ."""
        every = ut3.UT3FrameMasks(*(np.ones(shape, dtype=bool) for shape in ((3, 4), (3, 3), (4, 5), (4, 6))))
        frame, _ = ref.random_frame(self.rng, masks=every)
        p, v = zero_point(frame), ref.random_tangent(self.rng, frame, every)
        y, y_masks = ut3.MANIFOLD.retract(p, v, None)
        assert_truncation(y, y_masks, p, v, every)
        self.assertEqual((y_masks.tt_edge_mask[0].sum(), y_masks.tt_edge_mask[-1].sum()), (5, 6))

    def test_masks_are_required(self):
        """Without masks the call is refused: ``None`` has to be said."""
        p, masks = random_point(self.rng)
        with self.assertRaisesRegex(TypeError, 'masks'):
            ut3.MANIFOLD.retract(p, ref.random_tangent(self.rng, p.frame, masks))

    def test_equal_frames(self):
        """The frame of ``v`` may be another object, equal at the real slots, with other junk in its padding."""
        p, masks = random_point(self.rng, (2,))
        real = ref.frame_real_slots(SHAPE, p.frame.N, masks)
        frame = ut3.UT3FrameSupercores(*(np.where(r, S, 7.0) for r, S in zip(real, p.frame.supercores)), SHAPE)
        v = ref.random_tangent(self.rng, frame, masks)
        assert_truncation(*ut3.MANIFOLD.retract(p, v, masks), p, v, masks)

    def test_zero_vector(self):
        """The zero vector gives ``x``."""
        p, masks = random_point(self.rng)
        zero = 0.0 * ref.random_tangent(self.rng, p.frame, masks)
        assert_close(ref.dense_element(*ut3.MANIFOLD.retract(p, zero, masks), (), 'open', 'open'), dense_point(p, masks))

    def test_minus_x(self):
        """``v = -x`` gives zero. As a vector, ``x`` has any one of its centers as its only coordinate."""
        p, masks = random_point(self.rng)
        X, (V, H) = dense_point(p, masks), (np.zeros_like(A) for A in p.centers)
        H[1] = -p.centers[1][1]
        y, y_masks = ut3.MANIFOLD.retract(p, ut3.UT3TangentSupercores(p.frame, (V, H)), masks)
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
                y, y_masks = ut3.MANIFOLD.retract(p, v, p_masks)
                assert_close(ref.dense_element(y, y_masks, (), 'open', 'open'), np.zeros((2,) + SHAPE + (3,)), scale=1.0)
                self.assertEqual(y_masks.data[k // 2][edge].sum(), 0)

    def test_refuses_a_vector_at_another_frame(self):
        """In safe mode, if one core of one stack element differs. In unsafe mode the function computes."""
        p, masks = random_point(self.rng, (2,))
        v = ref.random_tangent(self.rng, p.frame, masks)
        for k, core in enumerate(('down', 'up', 'left', 'right')):
            with self.subTest(core):
                cores = [S.copy() for S in p.frame.supercores]
                cores[k][1, 1] *= 1.1
                elsewhere = ut3.UT3TangentSupercores(ut3.UT3FrameSupercores(*cores, SHAPE), v.coordinates)
                with self.assertRaisesRegex(ValueError, 'retract'):
                    ut3.MANIFOLD.retract(p, elsewhere, masks)
                with safety.unsafe():
                    ut3.MANIFOLD.retract(p, elsewhere, masks)

    def test_refuses_what_does_not_fit(self):
        """A vector or masks of another stack or width, other mode sizes, and a covector: also in unsafe mode."""
        p, masks = random_point(self.rng, (2,), N=7)
        v = ref.random_tangent(self.rng, p.frame, masks)
        three, three_masks = random_point(self.rng, (3,), N=7)
        wide, wide_masks = random_point(self.rng, (2,), extra=(1, 1, 2), N=7)
        longer, longer_masks = random_point(self.rng, (2,), (4, 5, 7), N=7)
        vector_at = lambda q, q_masks: ref.random_tangent(self.rng, q.frame, q_masks)
        for name, error, args in [('stack of v', ValueError, (p, vector_at(three, three_masks), masks)),
                                  ('width of v', ValueError, (p, vector_at(wide, wide_masks), masks)),
                                  ('mode sizes of v', ValueError, (p, vector_at(longer, longer_masks), masks)),
                                  ('stack of the masks', ValueError, (p, v, three_masks)), ('width of the masks', ValueError, (p, v, wide_masks)),
                                  ('a covector', TypeError, (p, ut3.UT3CotangentSupercores(p.frame, v.coordinates), masks))]:
            with self.subTest(name):
                with self.assertRaisesRegex(error, 'retract'):
                    ut3.MANIFOLD.retract(*args)
                with safety.unsafe(), self.assertRaisesRegex(error, 'retract'):
                    ut3.MANIFOLD.retract(*args)


if __name__ == '__main__':
    unittest.main()
