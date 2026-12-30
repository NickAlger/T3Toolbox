# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""``utv_orthogonal_gauge_projection``, on raw supercores and masks: coordinates projected orthogonally onto the gauged ones.

Coordinates ``(V, H)`` at a frame ``(D, U, L, R)`` are gauged when ``D_i V_i^T = 0`` for every mode ``i``, and ``L_i^T H_i = 0`` for every mode but the
last. At an orthonormal frame the projection is therefore, core by core,

    V_i - V_i D_i^T D_i            for every mode i
    H_i - L_i L_i^T H_i            for every mode i but the last
    H_i                            for the last

With ``shared_data``, the companion of a point, it is the orthogonal projection onto those of the gauged coordinates that are **tied**: in a group of modes
they come from one motion ``E`` of the group's factor, ``V_i = S_i^T E``, where the center of the point at mode ``i`` is ``Hc_i = U_i S_i^T``.
"""
import unittest

import numpy as np

import t3toolbox.uniform as ut3
import _uniform_reference as ref
from _uniform_reference import assert_close
from t3toolbox.backend.algebra.sharing import ufv_shared_frame_data
from t3toolbox.backend.algebra.utv_operations import utv_orthogonal_gauge_projection

VECTOR = ut3.UT3TangentSupercores
SHAPE, GROUPS = (5, 5, 6, 5), ((0, 1, 3), (2,))                    # modes 0, 1 and 3 have one factor


def projected_blocks(v, masks, s):
    """The formulas above, for the vector at place ``s`` of the stack: the ``V_i`` and then the ``H_i``."""
    D, _, L, _ = ref.frame_blocks(v.frame, masks, s[len(v.tangent_stack_shape):])
    V, H = ref.coordinate_blocks(v, masks, s)
    H_projected = [H_i - np.tensordot(L_i, np.tensordot(L_i, H_i, axes=((0, 1), (0, 1))), axes=1) for L_i, H_i in zip(L[:-1], H[:-1])]
    return [V_i - V_i @ D_i.T @ D_i for V_i, D_i in zip(V, D)] + H_projected + [H[-1]]


def tied_point(rng, C):
    """A point (``C = ()``) or a stack of two (``C = (2,)``), whose down cores are equal at the modes of the group: an orthonormal frame, its masks, centers
    ``Hc_i = U_i S_i^T``, and the matrices ``S^T``, ``(d,) + C + (nU, nD)``. In the group ``S^T`` has more rows than columns, so not every vector is tied."""
    first = [0, 0, 2, 0]                                                                        # the mode whose down core each mode takes
    D_ranks, U_ranks = np.array([[2, 3]] * 4), np.array([[2, 3], [1, 2], [3, 1], [2, 2]])       # a column for each point
    down, up, left, right = (ref.random_masks(rng, edges, C, width, ranks) for edges, width, ranks in [
        (4, 4, D_ranks if C else D_ranks[:, 0]), (4, 4, U_ranks if C else U_ranks[:, 0]), (5, 4, (2, 2, 3, 2, 3)), (5, 5, (4, 3, 2, 3, 3))])
    masks = ut3.UT3FrameMasks(down[first], up, left, right)
    frame, _ = ref.random_frame(rng, SHAPE, masks=masks)
    frame = ref.orthonormal_frame(ut3.UT3FrameSupercores(frame.supercores[0][first], *frame.supercores[1:], SHAPE), masks)
    St = rng.standard_normal((4,) + C + (frame.nU, frame.nD)) * up[..., :, None] * masks.down_mask[..., None, :]
    U = np.where(ref.frame_real_slots(SHAPE, frame.N, masks)[1], frame.supercores[1], 0.0)
    Vc = rng.standard_normal((4,) + C + (frame.nU, frame.N))
    return frame, masks, (Vc, np.einsum('i...ajb,i...jk->i...akb', U, St)), St


class TestUtvOrthogonalGaugeProjection(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def test_definition(self):
        """The formulas above, for each element of the stack. The coordinates are read-only: a function that writes into them raises."""
        for name, options, K in [('no stack',                            dict(legs=(2, 3)), ()),
                                 ('two axes of vectors at one frame',    dict(legs=(2, 3)), (4, 2)),
                                 ('a vector at each frame of two axes',  dict(legs=(3, 2), stack=(2, 3)), ()),
                                 ('vectors at each frame',               dict(legs=(2, 3), stack=(2, 3)), (4,)),
                                 ('as many vectors as frames, one mode', dict(legs=(2, 3), stack=(2,), shape=(4,), N=6), (2,))]:
            with self.subTest(name):
                frame, masks = ref.random_frame(self.rng, orthonormal=True, **options)
                v = ref.random_tangent(self.rng, frame, masks, K)
                for A in v.coordinates:
                    A.flags.writeable = False
                w = VECTOR(frame, utv_orthogonal_gauge_projection(frame.supercores, v.coordinates, frame.shape, masks.data))
                self.assertEqual(w.stack_shape, v.stack_shape)
                for s in np.ndindex(*v.stack_shape):
                    V, H = ref.coordinate_blocks(w, masks, s)
                    for actual, expected in zip(V + H, projected_blocks(v, masks, s)):
                        assert_close(actual, expected, scale=1.0)

    def test_tied(self):
        """With ``shared_data``: the result ``w`` is tied and gauged, and ``v - w`` is orthogonal to a random ``u`` that is tied and gauged."""
        for C, K in [((), ()), ((), (3,)), ((2,), ()), ((2,), (3,))]:
            frame, masks, centers, St = tied_point(self.rng, C)
            companion = ufv_shared_frame_data(frame.supercores, centers, SHAPE, masks.data, GROUPS)
            v, u = (ref.random_tangent(self.rng, frame, masks, K) for _ in range(2))
            w = VECTOR(frame, utv_orthogonal_gauge_projection(frame.supercores, v.coordinates, SHAPE, masks.data, shared_data=companion))
            for s in np.ndindex(*K + C):
                c = s[len(K):]
                D = ref.frame_blocks(frame, masks, c)[0]
                S = {i: St[(i,) + c][np.ix_(masks.up_mask[(i,) + c], masks.down_mask[(i,) + c])] for i in GROUPS[0]}       # S_i^T

                blocks = projected_blocks(w, masks, s)
                V, H = ref.coordinate_blocks(w, masks, s)
                for actual, expected in zip(V + H, blocks):                                        # gauged: the projection leaves it as it is
                    assert_close(actual, expected, scale=1.0)

                A, V_group = np.concatenate([S[i] for i in GROUPS[0]]), np.concatenate([V[i] for i in GROUPS[0]])
                assert_close(A @ np.linalg.lstsq(A, V_group, rcond=None)[0], V_group)              # tied: one E gives the V_i of the group

                E = self.rng.standard_normal((len(D[0]), SHAPE[0]))
                E = E - E @ D[0].T @ D[0]
                tied = projected_blocks(u, masks, s)
                for i in GROUPS[0]:
                    tied[i] = S[i] @ E
                V_v, H_v = ref.coordinate_blocks(v, masks, s)
                assert_close(sum(np.sum((a - b) * t) for a, b, t in zip(V_v + H_v, V + H, tied)), 0.0, scale=1.0)

    def test_refuses_masks_that_do_not_fit(self):
        """Masks that differ from the frame in one width, in d or in the stack are an error. It names the function, or the caller given as ``who``."""
        frame, masks = ref.random_frame(self.rng, stack=(2, 3), orthonormal=True)
        v = ref.random_tangent(self.rng, frame, masks, (4,))
        m = masks.data
        cases = [('the width of ' + name, m[:k] + (m[k][..., 1:],) + m[k + 1:]) for k, name in enumerate(('down', 'up', 'left', 'right'))]
        cases += [('d', tuple(A[1:] for A in m)), ('a stack axis of size one', tuple(A[:, 1:] for A in m))]
        for name, wrong in cases:
            for who in (None, 'the_caller'):
                with self.subTest(name, who=str(who)), self.assertRaisesRegex(ValueError, who or 'utv_orthogonal_gauge_projection'):
                    utv_orthogonal_gauge_projection(frame.supercores, v.coordinates, frame.shape, wrong, who=who)


if __name__ == '__main__':
    unittest.main()
