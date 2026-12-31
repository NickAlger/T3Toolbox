# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""``utv_project_ut3_onto_tangent_space`` and ``utv_transport``, on raw supercores and masks.

Both are the orthogonal projection ``P`` onto the tangent space at an orthonormal frame, in the space of tensors with their boundary legs as axes.
``W = P Z`` is defined by two things: ``W`` is a tangent vector at the frame, and ``<Z - W, V> = 0`` for every tangent vector ``V`` there. One random
``V`` is enough: if ``Z - W`` has a part in the space, a normal draw is orthogonal to it with probability zero.

With ``shared_data``, the companion of a point, the space is that of the **tied** vectors: those whose Tucker coordinates in a group of modes come from
one motion ``E`` of the group's factor, ``V_i = S_i^T E``, where the center of the point at mode ``i`` is ``Hc_i = U_i S_i^T``.
"""
import unittest

import numpy as np

import _uniform_reference as ref
import t3toolbox.uniform as ut3
from _uniform_reference import assert_close
from t3toolbox.backend.algebra.sharing import ufv_shared_frame_data
from t3toolbox.backend.algebra.utv_operations import utv_project_ut3_onto_tangent_space, utv_transport

SHAPE = (4, 5, 6)
TIED_SHAPE, GROUPS = (5, 5, 6, 5), ((0, 1, 3), (2,))                    # modes 0, 1 and 3 have one factor
TIED_STACKS = [((), ()), ((), (3,)), ((2,), ()), ((2,), (3,))]          # C and K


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


def frame_with_legs(rng, legs, stack=(), shape=SHAPE, orthonormal=True, first=None, **kwargs):
    """``first``: for each mode the one whose down core it takes, so that these are equal."""
    while True:                                                         # until the ranks allow an orthonormal frame
        frame, masks = ref.random_frame(rng, shape, stack, **{'nD': 5, 'nU': 3, 'rL': 4, 'rR': 5, **kwargs})
        if first is not None:
            frame = ut3.UT3FrameSupercores(frame.supercores[0][first], *frame.supercores[1:], shape)
            masks = ut3.UT3FrameMasks(masks.down_mask[first], *masks.data[1:])
        masks = ut3.UT3FrameMasks(masks.down_mask, masks.up_mask, with_leg(masks.frame_left_mask, 0, legs[0]), with_leg(masks.frame_right_mask, -1, legs[1]))
        try:
            return (ref.orthonormal_frame(frame, masks) if orthonormal else frame), masks
        except ValueError:
            pass


def closed(z, z_masks, s, A, B):
    """The tensor of ``z`` whose legs are closed by each row of ``A`` and of ``B``, as its first and last axes. The identity leaves slot ``k`` as slot ``k``."""
    return np.stack([np.stack([ref.dense_element(z, z_masks, s, a, b) for b in B], axis=-1) for a in A])


def assert_is_projection(coordinates, frame, masks, tensor, stack, v):
    """``<Z - W, V> = 0`` at each place ``s`` of the stack ``K + C``: ``Z = tensor(s)``, ``W`` has the ``coordinates``, and ``v`` is a random vector of the
    space projected onto."""
    w = ut3.UT3TangentSupercores(frame, coordinates)
    assert w.stack_shape == v.stack_shape == stack, (w.stack_shape, v.stack_shape, stack)
    for s in np.ndindex(*stack):
        Z = tensor(s)
        W, V = (ref.dense_tangent_element(u, masks, s, 'open', 'open') for u in (w, v))
        assert W.shape == Z.shape, (W.shape, Z.shape)
        assert_close(np.sum((Z - W) * V), 0.0, scale=np.linalg.norm(Z) * np.linalg.norm(V))


def assert_gauged(coordinates, frame, masks):
    """``V_i D_i^T = 0`` for every mode, and ``L_i^T H_i = 0`` for every mode but the last."""
    w = ut3.UT3TangentSupercores(frame, coordinates)
    for s in np.ndindex(*w.stack_shape):
        D, _, L, _ = ref.frame_blocks(frame, masks, s[len(s) - len(frame.stack_shape):])
        V, H = ref.coordinate_blocks(w, masks, s)
        size = max(np.abs(A).max() for A in V + H)
        for i in range(w.d):
            assert_close(V[i] @ D[i].T, np.zeros((len(V[i]), len(D[i]))), scale=size)
        for i in range(w.d - 1):
            LH = np.einsum('anb,anc->bc', L[i], H[i])
            assert_close(LH, np.zeros(LH.shape), scale=size)


def tied_point(rng, legs, stack):
    """A point whose down cores are equal at the modes of the group: a frame, centers ``Hc_i = U_i S_i^T``, and the matrices ``S^T``, ``(d,) + C + (nU, nD)``. A
    down core has at most 2 real slots and an up core at least 1, so ``S^T`` has more rows in the group than columns, and not every vector is tied."""
    frame, masks = frame_with_legs(rng, legs, stack, TIED_SHAPE, first=[0, 0, 2, 0], nD=3)
    St = rng.standard_normal((4,) + stack + (frame.nU, frame.nD)) * masks.up_mask[..., :, None] * masks.down_mask[..., None, :]
    U = frame.supercores[1] * ref.frame_real_slots(TIED_SHAPE, frame.N, masks)[1]
    Vc = rng.standard_normal((4,) + stack + (frame.nU, frame.N))
    return frame, masks, (Vc, np.einsum('...aib,...ij->...ajb', U, St)), St


def random_tied_tangent(rng, frame, masks, St, K):
    """``V_i = S_i^T E`` with one ``E`` for the modes of the group, and any ``H``."""
    V, H = ref.random_tangent(rng, frame, masks, K).coordinates
    E = rng.standard_normal(K + frame.stack_shape + (frame.nD, frame.N))
    V = np.stack([V[i] if i == 2 else St[i] @ E for i in range(4)])
    return ut3.UT3TangentSupercores(frame, (V, H))


def assert_tied(coordinates, frame, masks, St):
    """The ``V_i`` of the group are ``S_i^T E`` for one ``E``: the least squares fit of ``E`` to them leaves nothing."""
    w = ut3.UT3TangentSupercores(frame, coordinates)
    for s in np.ndindex(*w.stack_shape):
        c = s[len(s) - len(frame.stack_shape):]
        V = np.concatenate([ref.coordinate_blocks(w, masks, s)[0][i] for i in GROUPS[0]])
        A = np.concatenate([St[(i,) + c][np.ix_(masks.up_mask[(i,) + c], masks.down_mask[(i,) + c])] for i in GROUPS[0]])
        assert_close(A @ np.linalg.lstsq(A, V, rcond=1e-10)[0], V)


class TestUtvProjectUt3OntoTangentSpace(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def test_definition(self):
        """``<Z - P Z, V> = 0`` for ``V`` in the tangent space, and ``P Z`` is gauged, over a stack ``K + C``; the paddings of ``z`` are narrower and wider
        than the frame's."""
        for C, K, options in [((), (), dict(r=7, N=9)), ((), (3, 2), dict(r=6, N=7)), ((2,), (3,), dict(r=6, N=6)), ((2, 3), (), dict(r=4, N=7)),
                              ((2,), (3,), dict(n=8, tucker_ranks=(5, 3, 7)))]:         # Tucker ranks of z above modes 0 and 2
            with self.subTest(C=C, K=K, **options):
                legs = two_legs(self.rng, C)
                frame, masks = frame_with_legs(self.rng, legs, C)                        # rR = 5, N = 7
                z, z_masks = t3_with_legs(self.rng, legs, K + C, **options)
                w = utv_project_ut3_onto_tangent_space(frame.supercores, z.supercores, SHAPE, masks.data, z_masks.data)
                assert_is_projection(w, frame, masks, lambda s: ref.dense_element(z, z_masks, s, 'open', 'open'), K + C,
                                     ref.random_tangent(self.rng, frame, masks, K))
                assert_gauged(w, frame, masks)

    def test_boundary_matrices(self):
        """Row ``k`` of a boundary matrix closes the leg of ``z`` for slot ``k`` of the frame's: ``P`` of the tensor so closed. One matrix for all or one for
        each stack element, and a chain of one mode, where both legs belong to one core."""
        for shape, stack in [(SHAPE, ()), (SHAPE, (3, 2)), ((9,), ())]:
            with self.subTest(shape=shape, stack=stack):
                legs = two_legs(self.rng, (2,))
                frame, masks = frame_with_legs(self.rng, legs, (2,), shape, rL=4, rR=4)  # equal widths, so that the two matrices could be confused
                z, z_masks = ref.random_t3(self.rng, shape, (3, 2), r=7, legs=(4, 1))    # its legs do not fit the frame's
                A, B = self.rng.standard_normal((2,) + stack + (4, 7))
                w = utv_project_ut3_onto_tangent_space(frame.supercores, z.supercores, shape, masks.data, z_masks.data, left_boundary=A, right_boundary=B)
                A, B = (np.broadcast_to(M, (3, 2, 4, 7)) for M in (A, B))
                tensor = lambda s: closed(z, z_masks, s, A[s][masks.frame_left_mask[0][s[1:]]], B[s][masks.frame_right_mask[-1][s[1:]]])
                assert_is_projection(w, frame, masks, tensor, (3, 2), ref.random_tangent(self.rng, frame, masks, (3,)))

    def test_one_tensor_for_many_frames(self):
        """Where the stack of ``z`` has an axis of size 1, each frame along that axis projects the same tensor."""
        legs = two_legs(self.rng)
        frame, masks = frame_with_legs(self.rng, legs, (2,))
        z, z_masks = t3_with_legs(self.rng, legs, (3, 1))
        w = utv_project_ut3_onto_tangent_space(frame.supercores, z.supercores, SHAPE, masks.data, z_masks.data)
        assert_is_projection(w, frame, masks, lambda s: ref.dense_element(z, z_masks, (s[0], 0), 'open', 'open'), (3, 2),
                             ref.random_tangent(self.rng, frame, masks, (3,)))

    def test_tied(self):
        """With ``shared_data``, the projection onto the tied vectors: ``P Z`` is tied and gauged, and ``<Z - P Z, V> = 0`` for ``V`` tied."""
        for C, K in TIED_STACKS:
            with self.subTest(C=C, K=K):
                legs = two_legs(self.rng, C)
                frame, masks, centers, St = tied_point(self.rng, legs, C)
                companion = ufv_shared_frame_data(frame.supercores, centers, TIED_SHAPE, masks.data, GROUPS)
                z, z_masks = t3_with_legs(self.rng, legs, K + C, TIED_SHAPE)
                w = utv_project_ut3_onto_tangent_space(frame.supercores, z.supercores, TIED_SHAPE, masks.data, z_masks.data, shared_data=companion)
                assert_is_projection(w, frame, masks, lambda s: ref.dense_element(z, z_masks, s, 'open', 'open'), K + C,
                                     random_tied_tangent(self.rng, frame, masks, St, K))
                assert_tied(w, frame, masks, St)
                assert_gauged(w, frame, masks)

    def test_refuses_what_does_not_fit(self):
        """An open leg with other real slots, also beside a matrix at the other end; a boundary matrix of another width. The error names this function, or the caller ``who``."""
        legs = two_legs(self.rng)
        frame, masks = frame_with_legs(self.rng, legs)
        z, z_masks = t3_with_legs(self.rng, legs, r=7)
        for name, end, options in [('left leg', 0, {}), ('right leg', -1, {}),
                                   ('left leg, beside a matrix', 0, {'right_boundary': np.ones((5, 7))}),
                                   ('left_boundary', None, {'left_boundary': np.ones((5, 7))}), ('right_boundary', None, {'right_boundary': np.ones((5, 6))})]:
            mr = z_masks.tt_edge_mask.copy()
            if end is not None:
                mr[end] = np.roll(mr[end], 1)                           # as many real slots, at other places
            for who in (None, 'the_caller'):
                with self.subTest(name, who=str(who)), self.assertRaisesRegex(ValueError, who or 'utv_project_ut3_onto_tangent_space'):
                    utv_project_ut3_onto_tangent_space(frame.supercores, z.supercores, SHAPE, masks.data, (z_masks.tucker_edge_mask, mr), who=who, **options)


class TestUtvTransport(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1)

    def test_definition(self):
        """``<Z - W, U> = 0`` for ``U`` in the new tangent space, where ``Z`` is the tensor of ``v``. The old frame is not orthonormal and ``v`` not gauged,
        all widths differ, and the stack ``K_G + C_G`` of ``v`` may split at the new frame into another ``K + C``. The result is gauged."""
        for K_G, C_G, C, nD in [((), (), (), 4), ((2, 3), (), (), 4), ((), (2,), (2,), 4), ((3,), (2,), (2,), 4),              # as many frames as there were
                                ((), (2, 3), (), 4), ((3,), (2,), (), 4), ((), (2, 3), (3,), 4), ((4,), (2, 3), (3,), 4),      # many old frames to each new one
                                ((), (2, 3), (3,), 9)]:                                 # old down ranks above the modes
            with self.subTest(K_G=K_G, C_G=C_G, C=C, nD=nD):
                legs = two_legs(self.rng, C)
                old, old_masks = frame_with_legs(self.rng, legs, C_G, orthonormal=False, junk=1.0, nD=nD, nU=4, rL=6, rR=4, N=8)
                v = ref.random_tangent(self.rng, old, old_masks, K_G)
                frame, masks = frame_with_legs(self.rng, legs, C)
                w = utv_transport(v.coordinates, old.supercores, frame.supercores, SHAPE, old_masks.data, masks.data)
                stack = K_G + C_G
                assert_is_projection(w, frame, masks, lambda s: ref.dense_tangent_element(v, old_masks, s, 'open', 'open'), stack,
                                     ref.random_tangent(self.rng, frame, masks, stack[:len(stack) - len(C)]))
                assert_gauged(w, frame, masks)

    def test_refuses_a_new_frame_with_more_stack_axes(self):
        """Two vectors at one old frame cannot each go to a new frame of their own."""
        legs = two_legs(self.rng)
        old, old_masks = frame_with_legs(self.rng, legs)
        v = ref.random_tangent(self.rng, old, old_masks, (2,))
        frame, masks = frame_with_legs(self.rng, legs, (2,))
        with self.assertRaisesRegex(ValueError, 'utv_transport'):
            utv_transport(v.coordinates, old.supercores, frame.supercores, SHAPE, old_masks.data, masks.data)

    def test_tied(self):
        """With ``shared_data``, the companion of the new point, the projection onto the tied vectors there: the result is tied and gauged, and
        ``<Z - W, U> = 0`` for ``U`` tied. ``v`` is not tied."""
        for C, K in TIED_STACKS:
            with self.subTest(C=C, K=K):
                legs = two_legs(self.rng, C)
                old, old_masks = frame_with_legs(self.rng, legs, C, TIED_SHAPE)
                v = ref.random_tangent(self.rng, old, old_masks, K)
                frame, masks, centers, St = tied_point(self.rng, legs, C)
                companion = ufv_shared_frame_data(frame.supercores, centers, TIED_SHAPE, masks.data, GROUPS)
                w = utv_transport(v.coordinates, old.supercores, frame.supercores, TIED_SHAPE, old_masks.data, masks.data, shared_data=companion)
                assert_is_projection(w, frame, masks, lambda s: ref.dense_tangent_element(v, old_masks, s, 'open', 'open'), K + C,
                                     random_tied_tangent(self.rng, frame, masks, St, K))
                assert_tied(w, frame, masks, St)
                assert_gauged(w, frame, masks)

    def test_refuses_legs_that_do_not_fit(self):
        """Legs with other real slots. The error names this function, or the caller ``who``."""
        legs = two_legs(self.rng)
        old, old_masks = frame_with_legs(self.rng, legs)
        frame, masks = frame_with_legs(self.rng, legs)
        v = ref.random_tangent(self.rng, old, old_masks)
        for name, which, end in [('left leg', 2, 0), ('right leg', 3, -1)]:
            moved = [m.copy() for m in old_masks.data]
            moved[which][end] = np.roll(moved[which][end], 1)           # as many real slots, at other places
            for who in (None, 'the_caller'):
                with self.subTest(name, who=str(who)), self.assertRaisesRegex(ValueError, who or 'utv_transport'):
                    utv_transport(v.coordinates, old.supercores, frame.supercores, SHAPE, tuple(moved), masks.data, who=who)


if __name__ == '__main__':
    unittest.main()
