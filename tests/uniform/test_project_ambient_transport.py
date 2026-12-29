# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""``ut3.MANIFOLD.project_ambient`` and ``ut3.MANIFOLD.transport``.

Both are the orthogonal projection ``P`` onto the tangent space at an orthonormal frame, in the space of tensors with their boundary legs as axes,
``(leg, N_0, ..., N_{d-1}, leg)``. ``W = P Z`` is defined by two things: ``W`` is a tangent vector at the frame, which its type says, and
``<Z - W, V> = 0`` for every tangent vector ``V`` there. One random ``V`` is enough: if ``Z - W`` has a part in the tangent space, a normal draw is
orthogonal to it with probability zero.
"""
import unittest

import numpy as np

import _uniform_reference as ref
import t3toolbox.safety as safety
import t3toolbox.uniform as ut3
from _uniform_reference import assert_close

SHAPE = (4, 5, 6)


def two_legs(rng, stack=()):
    """The real slots of a left and of a right boundary leg, 2 of 3 and 3 of 4: ``stack + (3,)`` and ``stack + (4,)``."""
    return ref.random_masks(rng, 1, stack, 3, 2)[0], ref.random_masks(rng, 1, stack, 4, 3)[0]


def with_leg(mask, end, leg):
    """The masks of the bonds with the slots of ``leg`` at bond ``end``. ``mask`` may be wider than ``leg`` and may have more stack axes."""
    mask = mask.copy()
    mask[end] = False
    mask[end][..., :leg.shape[-1]] = leg
    return mask


def t3_with_legs(rng, legs, stack=(), shape=SHAPE, **kwargs):
    z, z_masks = ref.random_t3(rng, shape, stack, **{'n': 4, 'r': 6, 'junk': 1.0, **kwargs})
    return z, ut3.UT3Masks(z_masks.tucker_edge_mask, with_leg(with_leg(z_masks.tt_edge_mask, 0, legs[0]), -1, legs[1]))


def frame_with_legs(rng, legs, stack=(), shape=SHAPE, orthonormal=True, **kwargs):
    while True:                                                         # until the ranks allow an orthonormal frame
        frame, masks = ref.random_frame(rng, shape, stack, **{'nD': 5, 'nU': 3, 'rL': 4, 'rR': 5, **kwargs})
        masks = ut3.UT3FrameMasks(masks.down_mask, masks.up_mask, with_leg(masks.frame_left_mask, 0, legs[0]), with_leg(masks.frame_right_mask, -1, legs[1]))
        try:
            return (ref.orthonormal_frame(frame, masks) if orthonormal else frame), masks
        except ValueError:
            pass


def closed(z, z_masks, s, A, B):
    """The tensor of ``z`` whose legs are closed by each row of ``A`` and of ``B``, as its first and last axes. The identity leaves slot ``k`` as slot ``k``."""
    return np.stack([np.stack([ref.dense_element(z, z_masks, s, a, b) for b in B], axis=-1) for a in A])


def assert_is_projection(w, masks, tensor, stack, rng):
    """``<Z - W, V> = 0`` at each place ``s`` of the stack ``K + C``, where ``Z = tensor(s)`` and ``V`` is a random tangent vector."""
    assert w.stack_shape == stack, (w.stack_shape, stack)
    v = ref.random_tangent(rng, w.frame, masks, K=stack[:len(stack) - len(w.frame.stack_shape)])
    for s in np.ndindex(*stack):
        Z = tensor(s)
        W, V = (ref.dense_tangent_element(u, masks, s, 'open', 'open') for u in (w, v))
        assert W.shape == Z.shape, (W.shape, Z.shape)
        assert_close(np.sum((Z - W) * V), 0.0, scale=np.linalg.norm(Z) * np.linalg.norm(V))


def assert_gauged(w, masks):
    """``V_i D_i^T = 0`` for every mode, and ``L_i^T H_i = 0`` for every mode but the last."""
    for s in np.ndindex(*w.stack_shape):
        D, _, L, _ = ref.frame_blocks(w.frame, masks, s[len(s) - len(w.frame.stack_shape):])
        V, H = ref.coordinate_blocks(w, masks, s)
        size = max(np.abs(A).max() for A in V + H)
        for i in range(w.d):
            assert_close(V[i] @ D[i].T, np.zeros((len(V[i]), len(D[i]))), scale=size)
        for i in range(w.d - 1):
            LH = np.einsum('anb,anc->bc', L[i], H[i])
            assert_close(LH, np.zeros(LH.shape), scale=size)


class TestProjectAmbient(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def test_definition(self):
        """``<Z - P Z, V> = 0`` for ``V`` in the tangent space, over a stack ``K + C``; the paddings of ``z`` are narrower and wider than the frame's."""
        for C, K, r, N in [((), (), 7, 9), ((2,), (3,), 6, 6), ((2, 3), (), 4, 7)]:
            with self.subTest(C=C, K=K, r=r, N=N):
                legs = two_legs(self.rng, C)
                frame, masks = frame_with_legs(self.rng, legs, C)                        # rR = 5, N = 7
                z, z_masks = t3_with_legs(self.rng, legs, K + C, r=r, N=N)
                w = ut3.MANIFOLD.project_ambient(frame, z, masks, z_masks)
                self.assertIs(w.frame, frame)
                assert_is_projection(w, masks, lambda s: ref.dense_element(z, z_masks, s, 'open', 'open'), K + C, self.rng)

    def test_gauged(self):
        """The coordinates of ``P Z`` are gauged."""
        legs = two_legs(self.rng, (2,))
        frame, masks = frame_with_legs(self.rng, legs, (2,))
        z, z_masks = t3_with_legs(self.rng, legs, (3, 2))
        assert_gauged(ut3.MANIFOLD.project_ambient(frame, z, masks, z_masks), masks)

    def test_boundary_matrices(self):
        """Row ``k`` of a boundary matrix closes the leg of ``z`` for slot ``k`` of the frame's: ``P`` of the tensor so closed. Each side alone, one
        matrix for all and one for each stack element."""
        legs = two_legs(self.rng, (2,))
        frame, masks = frame_with_legs(self.rng, legs, (2,), rL=4, rR=4)                 # equal widths, so that the two matrices could be confused
        fitting = t3_with_legs(self.rng, legs, (3, 2), r=7)
        other = ref.random_t3(self.rng, SHAPE, (3, 2), r=7, legs=(4, 1))                 # its legs do not fit the frame's
        one, each = self.rng.standard_normal((2, 4, 7)), self.rng.standard_normal((2, 3, 2, 4, 7))
        for name, (z, z_masks), left, right in [('both, one for all', other, one[0], one[1]), ('both, one for each', other, each[0], each[1]),
                                                ('left', fitting, one[0], 'open'), ('right', fitting, 'open', each[1])]:
            with self.subTest(name):
                w = ut3.MANIFOLD.project_ambient(frame, z, masks, z_masks, left_boundary=left, right_boundary=right)
                A, B = (np.broadcast_to(np.eye(4, 7) if isinstance(M, str) else M, (3, 2, 4, 7)) for M in (left, right))
                tensor = lambda s: closed(z, z_masks, s, A[s][masks.frame_left_mask[0][s[1:]]], B[s][masks.frame_right_mask[-1][s[1:]]])
                assert_is_projection(w, masks, tensor, (3, 2), self.rng)

    def test_one_tensor_for_many_frames(self):
        """Where the stack of ``z`` has an axis of size 1, each frame along that axis projects the same tensor, closed by its own boundary matrix."""
        legs = two_legs(self.rng, (3,))
        frame, masks = frame_with_legs(self.rng, legs, (2, 3))
        z, z_masks = t3_with_legs(self.rng, legs, (2, 1, 3))
        B = self.rng.standard_normal((2, 2, 3, 5, 6))
        w = ut3.MANIFOLD.project_ambient(frame, z, masks, z_masks, right_boundary=B)
        tensor = lambda s: closed(z, z_masks, (s[0], 0, s[2]), np.eye(4, 6)[masks.frame_left_mask[0][s[1:]]], B[s][masks.frame_right_mask[-1][s[1:]]])
        assert_is_projection(w, masks, tensor, (2, 2, 3), self.rng)

    def test_every_slot_real(self):
        """``None`` for either masks says that every slot is real."""
        frame = ref.random_frame(self.rng, SHAPE, nD=3, nU=3, rL=2, rR=3)[0]
        all_real = ut3.UT3FrameMasks(*(np.ones((d, width), dtype=bool) for d, width in ((3, 3), (3, 3), (4, 2), (4, 3))))
        frame = ref.orthonormal_frame(frame, all_real)
        z, z_masks = t3_with_legs(self.rng, (np.ones(2, dtype=bool), np.ones(3, dtype=bool)))
        w = ut3.MANIFOLD.project_ambient(frame, z, None, z_masks)
        assert_is_projection(w, all_real, lambda s: ref.dense_element(z, z_masks, s, 'open', 'open'), (), self.rng)

        legs = np.ones(4, dtype=bool), np.ones(4, dtype=bool)
        frame, masks = frame_with_legs(self.rng, legs)
        z = ref.random_t3(self.rng, SHAPE, r=4, junk=1.0)[0]
        w = ut3.MANIFOLD.project_ambient(frame, z, masks, None)
        assert_is_projection(w, masks, lambda s: ref.dense_element(z, None, s, 'open', 'open'), (), self.rng)

    def test_one_mode(self):
        """A chain of one mode, where both legs belong to one core: open, and closed by matrices."""
        legs = two_legs(self.rng)
        frame, masks = frame_with_legs(self.rng, legs, shape=(9,))
        z, z_masks = t3_with_legs(self.rng, legs, shape=(9,))
        A, B = self.rng.standard_normal((4, 6)), self.rng.standard_normal((5, 6))
        w = ut3.MANIFOLD.project_ambient(frame, z, masks, z_masks)
        assert_is_projection(w, masks, lambda s: ref.dense_element(z, z_masks, s, 'open', 'open'), (), self.rng)
        w = ut3.MANIFOLD.project_ambient(frame, z, masks, z_masks, left_boundary=A, right_boundary=B)
        assert_is_projection(w, masks, lambda s: closed(z, z_masks, s, A[masks.frame_left_mask[0]], B[masks.frame_right_mask[-1]]), (), self.rng)

    def test_frame_with_an_edge_of_rank_zero(self):
        """The definition at a frame whose up core has no real slot at one mode."""
        legs = two_legs(self.rng)
        frame, masks = frame_with_legs(self.rng, legs)
        up_mask = masks.up_mask.copy()
        up_mask[1] = False                                              # what is left of an orthonormal frame is orthonormal
        masks = ut3.UT3FrameMasks(masks.down_mask, up_mask, masks.frame_left_mask, masks.frame_right_mask)
        z, z_masks = t3_with_legs(self.rng, legs)
        w = ut3.MANIFOLD.project_ambient(frame, z, masks, z_masks)
        assert_is_projection(w, masks, lambda s: ref.dense_element(z, z_masks, s, 'open', 'open'), (), self.rng)

    def test_tensor_of_rank_zero(self):
        """A tensor of rank zero projects to zero."""
        legs = two_legs(self.rng)
        frame, masks = frame_with_legs(self.rng, legs)
        z, z_masks = t3_with_legs(self.rng, legs, tt_ranks=[2, 0, 3, 3])
        W = ref.dense_tangent_element(ut3.MANIFOLD.project_ambient(frame, z, masks, z_masks), masks, (), 'open', 'open')
        assert_close(W, np.zeros((2,) + SHAPE + (3,)), scale=1.0)

    def test_single_precision(self):
        """The definition in single precision, and the result is in single precision."""
        legs = two_legs(self.rng)
        frame, masks = frame_with_legs(self.rng, legs, dtype=np.float32)
        z, z_masks = t3_with_legs(self.rng, legs, dtype=np.float32)
        w = ut3.MANIFOLD.project_ambient(frame, z, masks, z_masks)
        self.assertEqual([A.dtype for A in w.coordinates], [np.float32, np.float32])
        assert_is_projection(w, masks, lambda s: ref.dense_element(z, z_masks, s, 'open', 'open'), (), self.rng)

    def test_refuses_a_frame_that_is_not_orthonormal(self):
        """In safe mode, if one core of one stack element is not orthonormal."""
        legs = two_legs(self.rng, (2,))
        frame, masks = frame_with_legs(self.rng, legs, (2,))
        z, z_masks = t3_with_legs(self.rng, legs, (2,))
        for k, core in enumerate(('down', 'up', 'left', 'right')):
            with self.subTest(core):
                cores = [S.copy() for S in frame.supercores]
                cores[k][1, 1] *= 1.1
                spoiled = ut3.UT3FrameSupercores(*cores, SHAPE)
                with self.assertRaisesRegex(ValueError, 'project_ambient.*frame'):
                    ut3.MANIFOLD.project_ambient(spoiled, z, masks, z_masks)
                with safety.unsafe():
                    ut3.MANIFOLD.project_ambient(spoiled, z, masks, z_masks)

    def test_refuses_what_does_not_fit(self):
        """Other mode sizes or stacks, an open leg with other real slots in one stack element, a boundary matrix of another width, a vector in place
        of one: also in unsafe mode."""
        legs = two_legs(self.rng, (2,))
        frame, masks = frame_with_legs(self.rng, legs, (2,))
        z, z_masks = t3_with_legs(self.rng, legs, (2,), r=7)
        moved = []
        for end in (0, -1):                                             # as many real slots, at other places
            mr = z_masks.tt_edge_mask.copy()
            mr[end, 1] = np.roll(mr[end, 1], 1)
            moved.append(ut3.UT3Masks(z_masks.tucker_edge_mask, mr))
        mr = z_masks.tt_edge_mask.copy()
        mr[0, 1, 6] = True                                              # one more, at a slot that the frame does not store
        beyond = ut3.UT3Masks(z_masks.tucker_edge_mask, mr)
        three, three_masks = ref.random_t3(self.rng, SHAPE, (3,), r=7)
        longer, longer_masks = t3_with_legs(self.rng, legs, (2,), (4, 5, 7), r=7)
        project = ut3.MANIFOLD.project_ambient
        for name, call in [('mode sizes', lambda: project(frame, longer, masks, longer_masks)),
                           ('left leg', lambda: project(frame, z, masks, moved[0])),
                           ('right leg', lambda: project(frame, z, masks, moved[1])),
                           ('left leg, beyond the width', lambda: project(frame, z, masks, beyond)),
                           ('left leg, beside a matrix', lambda: project(frame, z, masks, moved[0], right_boundary=np.ones((5, 7)))),
                           ('stack of z', lambda: project(frame, three, masks, three_masks)),
                           ('stack of a matrix', lambda: project(frame, z, masks, z_masks, left_boundary=np.ones((3, 4, 7)))),
                           ('left_boundary', lambda: project(frame, z, masks, z_masks, left_boundary=np.ones((5, 7)))),
                           ('a vector', lambda: project(frame, z, masks, z_masks, left_boundary=np.ones(7))),
                           ('right_boundary', lambda: project(frame, z, masks, z_masks, right_boundary=np.ones((5, 6))))]:
            with self.subTest(name):
                with self.assertRaisesRegex(ValueError, 'project_ambient'):
                    call()
                with safety.unsafe(), self.assertRaisesRegex(ValueError, 'project_ambient'):
                    call()


class TestTransport(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1)

    def test_definition(self):
        """``<Z - W, U> = 0`` for ``U`` in the new tangent space, where ``Z`` is the tensor of ``v``. The old frame is not orthonormal and ``v`` not gauged,
        all widths differ, and the stack ``K_G + C_G`` of ``v`` may split at the new frame into another ``K + C``."""
        for K_G, C_G, C in [((), (), ()), ((2, 3), (), ()), ((3,), (2,), (2,)), ((), (2, 3), (3,))]:
            with self.subTest(K_G=K_G, C_G=C_G, C=C):
                legs = two_legs(self.rng, C)
                old, old_masks = frame_with_legs(self.rng, legs, C_G, orthonormal=False, junk=1.0, nD=4, nU=4, rL=6, rR=4, N=8)
                v = ref.random_tangent(self.rng, old, old_masks, K_G)
                frame, masks = frame_with_legs(self.rng, legs, C)
                w = ut3.MANIFOLD.transport(v, frame, old_masks, masks)
                self.assertIs(w.frame, frame)
                assert_is_projection(w, masks, lambda s: ref.dense_tangent_element(v, old_masks, s, 'open', 'open'), K_G + C_G, self.rng)

    @unittest.expectedFailure     # ValueError: the comparison of the legs wants the old frame's stack to end with the new one's, which is not stated
    def test_new_frame_with_more_stack_axes(self):
        """The definition, where one old frame with a stack ``K_G`` of vectors meets a stack ``C = K_G + C_G`` of new frames."""
        legs = two_legs(self.rng, (3,))
        old, old_masks = frame_with_legs(self.rng, legs, (3,))
        v = ref.random_tangent(self.rng, old, old_masks, (2,))
        frame, masks = frame_with_legs(self.rng, legs, (2, 3))
        w = ut3.MANIFOLD.transport(v, frame, old_masks, masks)
        assert_is_projection(w, masks, lambda s: ref.dense_tangent_element(v, old_masks, s, 'open', 'open'), (2, 3), self.rng)

    def test_gauged(self):
        """The coordinates at the new frame are gauged."""
        legs = two_legs(self.rng, (2,))
        old, old_masks = frame_with_legs(self.rng, legs, (2,))
        frame, masks = frame_with_legs(self.rng, legs, (2,))
        assert_gauged(ut3.MANIFOLD.transport(ref.random_tangent(self.rng, old, old_masks, (3,)), frame, old_masks, masks), masks)

    def test_every_slot_real(self):
        """``None`` for either masks says that every slot is real."""
        every = np.ones(4, dtype=bool)
        all_real = ut3.UT3FrameMasks(*(np.ones((d, 4), dtype=bool) for d in (3, 3, 4, 4)))
        full = ref.orthonormal_frame(ref.random_frame(self.rng, SHAPE, nD=4, nU=4, rL=4, rR=4)[0], all_real)
        part, part_masks = frame_with_legs(self.rng, (every, every))
        for name, old, old_masks, new, new_masks in [('v_masks', full, None, part, part_masks), ('masks', part, part_masks, full, None)]:
            with self.subTest(name):
                v = ref.random_tangent(self.rng, old, old_masks or all_real, junk=1.0)
                w = ut3.MANIFOLD.transport(v, new, old_masks, new_masks)
                assert_is_projection(w, new_masks or all_real, lambda s: ref.dense_tangent_element(v, old_masks or all_real, s, 'open', 'open'), (), self.rng)

    def test_one_mode(self):
        """A chain of one mode, where both legs belong to one core."""
        legs = two_legs(self.rng)
        old, old_masks = frame_with_legs(self.rng, legs, shape=(9,))
        frame, masks = frame_with_legs(self.rng, legs, shape=(9,))
        v = ref.random_tangent(self.rng, old, old_masks)
        w = ut3.MANIFOLD.transport(v, frame, old_masks, masks)
        assert_is_projection(w, masks, lambda s: ref.dense_tangent_element(v, old_masks, s, 'open', 'open'), (), self.rng)

    def test_zero_vector(self):
        """In a stack, the zero vector goes to the zero vector, and the one beside it to its projection."""
        legs = two_legs(self.rng)
        old, old_masks = frame_with_legs(self.rng, legs)
        frame, masks = frame_with_legs(self.rng, legs)
        v = ref.random_tangent(self.rng, old, old_masks, (2,), junk=1.0)
        v = ut3.UT3TangentSupercores(old, tuple(np.stack([0.0 * A[:, 0], A[:, 1]], axis=1) for A in v.coordinates))
        w = ut3.MANIFOLD.transport(v, frame, old_masks, masks)
        assert_close(ref.dense_tangent_element(w, masks, (0,), 'open', 'open'), np.zeros((2,) + SHAPE + (3,)), scale=1.0)
        V, W, U = (ref.dense_tangent_element(t, m, s, 'open', 'open')
                   for t, m, s in ((v, old_masks, (1,)), (w, masks, (1,)), (ref.random_tangent(self.rng, frame, masks), masks, ())))
        assert_close(np.sum((V - W) * U), 0.0, scale=np.linalg.norm(V) * np.linalg.norm(U))

    def test_single_precision(self):
        """The definition in single precision, and the result is in single precision."""
        legs = two_legs(self.rng)
        old, old_masks = frame_with_legs(self.rng, legs, dtype=np.float32)
        frame, masks = frame_with_legs(self.rng, legs, dtype=np.float32)
        v = ref.random_tangent(self.rng, old, old_masks)
        w = ut3.MANIFOLD.transport(v, frame, old_masks, masks)
        self.assertEqual([A.dtype for A in w.coordinates], [np.float32, np.float32])
        assert_is_projection(w, masks, lambda s: ref.dense_tangent_element(v, old_masks, s, 'open', 'open'), (), self.rng)

    def test_refuses_a_new_frame_that_is_not_orthonormal(self):
        """In safe mode, if one core of one stack element is not orthonormal."""
        legs = two_legs(self.rng, (2,))
        old, old_masks = frame_with_legs(self.rng, legs, (2,))
        frame, masks = frame_with_legs(self.rng, legs, (2,))
        v = ref.random_tangent(self.rng, old, old_masks)
        for k, core in enumerate(('down', 'up', 'left', 'right')):
            with self.subTest(core):
                cores = [S.copy() for S in frame.supercores]
                cores[k][1, 1] *= 1.1
                spoiled = ut3.UT3FrameSupercores(*cores, SHAPE)
                with self.assertRaisesRegex(ValueError, 'transport.*frame'):
                    ut3.MANIFOLD.transport(v, spoiled, old_masks, masks)
                with safety.unsafe():
                    ut3.MANIFOLD.transport(v, spoiled, old_masks, masks)

    def test_refuses_what_does_not_fit(self):
        """Other mode sizes or stacks, legs with other real slots in one stack element: also in unsafe mode."""
        legs = two_legs(self.rng, (2,))
        frame, masks = frame_with_legs(self.rng, legs, (2,))
        moved_left, moved_right = legs[0].copy(), legs[1].copy()        # as many real slots, at other places
        moved_left[1], moved_right[1] = np.roll(legs[0][1], 1), np.roll(legs[1][1], 1)
        three = two_legs(self.rng, (3,))
        for name, old_legs, stack, shape in [('mode sizes', legs, (2,), (4, 5, 7)), ('stacks', three, (3,), SHAPE),
                                             ('left leg', (moved_left, legs[1]), (2,), SHAPE), ('right leg', (legs[0], moved_right), (2,), SHAPE)]:
            with self.subTest(name):
                old, old_masks = frame_with_legs(self.rng, old_legs, stack, shape=shape, N=8)
                v = ref.random_tangent(self.rng, old, old_masks)
                with self.assertRaisesRegex(ValueError, 'transport'):
                    ut3.MANIFOLD.transport(v, frame, old_masks, masks)
                with safety.unsafe(), self.assertRaisesRegex(ValueError, 'transport'):
                    ut3.MANIFOLD.transport(v, frame, old_masks, masks)

    def test_refuses_a_covector(self):
        """A covector has no tensor to project."""
        legs = two_legs(self.rng)
        frame, masks = frame_with_legs(self.rng, legs)
        v = ref.random_tangent(self.rng, frame, masks)
        with self.assertRaisesRegex(TypeError, 'transport'):
            ut3.MANIFOLD.transport(ut3.UT3CotangentSupercores(frame, v.coordinates), frame, masks, masks)


if __name__ == '__main__':
    unittest.main()
