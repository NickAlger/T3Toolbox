# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""The backend's tensor of a tangent vector at a uniform frame: dense, as a chain with two blocks on every edge, and what closes that chain.

``utv_to_dense``, ``utv_to_ut3`` and ``utv_to_ut3_boundaries`` take no masks, so every rank slot is real, and only what lies past a mode size is padding.

The chain is the coefficient of ε in ``(a + ε a')(X + ε dX)(b + ε b')``. Its left leg takes the message ``(a, a')`` and its right leg ``(b', b)``. ``dX`` is
the tensor of the vector, the sum of ``2 d`` chains; ``X`` before the varied core is the chain of the ``L``, and after it that of the ``R``::

    (a, a') chain (b', b)  =  a dX b  +  a' (R ... R) b  +  a (L ... L) b'        with the D under every L and R

With ``shared_data``, the companion of a point whose down cores are equal within groups of modes, the vector is tied: its Tucker coordinates in a group come
from one motion ``E`` of the group's factor, ``V_i = S_i^T E``, where the center at mode ``i`` is ``U_i S_i^T``. The chain is then tied as well.
"""
import unittest

import numpy as np

import t3toolbox.uniform as ut3
import _uniform_reference as ref
from _uniform_reference import assert_close
from t3toolbox.backend.algebra.sharing import ufv_shared_frame_data
from t3toolbox.backend.algebra.ut3_operations import ut3_concatenate, ut3_segment
from t3toolbox.backend.algebra.utv_operations import utv_to_dense, utv_to_ut3, utv_to_ut3_boundaries, utv_to_ut3_masks

INPUTS = {                                                                      # the stack K of the vectors, and the frame with its stack C
    'no stack':                    ((), dict()),
    'vectors at one frame':        ((3,), dict()),
    'one vector at each frame':    ((), dict(stack=(2, 3))),
    'two axes of each':            ((3, 2), dict(stack=(2, 4))),
    'one mode':                    ((3,), dict(shape=(4,), stack=(2,))),
    'a wide mode axis':            ((), dict(shape=(4, 5), N=10)),
    'down ranks above the modes':  ((3,), dict(shape=(2, 3, 6), stack=(2,))),
}
TIED_SHAPE, GROUPS = (4, 5, 4, 5, 4, 3), ((0, 2, 4), (1, 3), (5,))              # modes 0, 2 and 4 have one factor, and modes 1 and 3 another
FIRST = [0, 1, 0, 1, 0, 5]                                                      # for each mode, the first of its group


def every_slot(d, C, nD, nU, rL, rR):
    return ut3.UT3FrameMasks(*(np.ones((edges,) + C + (width,), dtype=bool) for edges, width in [(d, nD), (d, nU), (d + 1, rL), (d + 1, rR)]))


def random_vector(rng, K=(), shape=(4, 5, 6), stack=(), N=None):
    """A tangent vector on which every rank slot is real, and its masks, which say so. The entries past the mode sizes are junk."""
    frame, masks = ref.random_frame(rng, shape, N=N, masks=every_slot(len(shape), stack, nD=4, nU=3, rL=5, rR=6))
    return ref.random_tangent(rng, frame, masks, K), masks


def random_tied_vector(rng, K, C, nU, masks=None):
    """``(v, masks, companion)``: a tied vector at an orthonormal frame, whose down cores are equal within each group. The ``S_i^T`` are random and of shape
    ``(nU, 3)``; the point has the centers ``Hc_i = U_i S_i^T``, and the vector ``V_i = S_i^T E`` with one random ``E`` for each group. ``masks=None``: every
    slot is real. Other masks need equal down masks within a group, and ranks that allow an orthonormal frame."""
    d = len(TIED_SHAPE)
    masks = every_slot(d, C, 3, nU, 4, 4) if masks is None else masks
    frame, _ = ref.random_frame(rng, TIED_SHAPE, masks=masks, junk=0.0)
    frame = ref.orthonormal_frame(ut3.UT3FrameSupercores(frame.supercores[0][FIRST], *frame.supercores[1:], TIED_SHAPE), masks)
    St = rng.standard_normal((d,) + C + (nU, 3)) * masks.up_mask[..., :, None] * masks.down_mask[..., None, :]
    centers = rng.standard_normal((d,) + C + (nU, frame.N)), np.einsum('...aib,...ij->...ajb', frame.supercores[1], St)
    companion = ufv_shared_frame_data(frame.supercores, centers, TIED_SHAPE, masks.data, GROUPS)
    V, H = ref.random_tangent(rng, frame, masks, K, junk=0.0).coordinates
    E = [rng.standard_normal(K + C + (3, N_i)) for N_i in (4, 5)]                    # of modes 0, 2, 4, and of modes 1, 3
    V = V.copy()
    for i in range(5):
        V[i][..., :TIED_SHAPE[i]] = St[i] @ E[i % 2]
    return ut3.UT3TangentSupercores(frame, (V, H)), masks, companion


class TestUtvToDense(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def test_definition(self):
        """The sum of the 2d chains, with the legs closed by ones."""
        for name, (K, options) in INPUTS.items():
            with self.subTest(name):
                v, masks = random_vector(self.rng, K, **options)
                assert_close(utv_to_dense(v.frame.supercores, v.coordinates, v.shape), ref.dense_tangent(v, masks))

    def test_boundary_legs(self):
        """Each leg is closed with ones, or with a vector, one for all or one for each frame, or is an axis over its slots."""
        a, a_C, b, b_C = (self.rng.standard_normal(size) for size in ((5,), (2, 3, 5), (6,), (2, 3, 6)))
        at = lambda boundary, c: boundary if isinstance(boundary, str) or boundary.ndim == 1 else boundary[c]
        for shape in [(4, 5, 6), (5,)]:                                         # with one mode both legs belong to one core
            v, masks = random_vector(self.rng, (4,), shape, stack=(2, 3))
            for name, left, right in [('left vector', a, 'ones'), ('right vector', 'ones', b), ('a vector for each frame', a_C, b_C),
                                      ('left open', 'open', b), ('right open', a_C, 'open'), ('both open', 'open', 'open')]:
                with self.subTest(name, shape=shape):
                    T = utv_to_dense(v.frame.supercores, v.coordinates, v.shape, left, right)
                    for s in np.ndindex(4, 2, 3):
                        assert_close(T[s], ref.dense_tangent_element(v, masks, s, at(left, s[1:]), at(right, s[1:])))

    def test_refuses_what_does_not_fit(self):
        """A closing vector of another width or for each vector, coordinates of another layout, and a mode size above the stored width."""
        v, _ = random_vector(self.rng, (3,), stack=(2,), N=6)
        frame, (V, H) = v.frame.supercores, v.coordinates
        for side, r in [('left', 5), ('right', 6)]:
            for name, vector in [('width of the chain', np.ones(11)), ('one for each vector', np.ones((3, r)))]:
                with self.subTest(name, side=side), self.assertRaisesRegex(ValueError, 'utv_to_dense: .*' + side):
                    utv_to_dense(frame, (V, H), v.shape, **{side + '_boundary': vector})
        for name, coordinates, shape in [('width of V', (V[..., :2, :], H), v.shape), ('widths of H', (V, H[..., :5]), v.shape),
                                         ('the stacks turned', (V.swapaxes(1, 2), H.swapaxes(1, 2)), v.shape), ('mode size', (V, H), (4, 5, 7))]:
            with self.subTest(name), self.assertRaisesRegex(ValueError, 'utv_to_dense: shape' if name == 'mode size' else 'utv_to_dense'):
                utv_to_dense(frame, coordinates, shape)


class TestUtvToUt3(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1)

    def assert_has_the_tensor_of(self, cores, v, masks):
        """With a and b random at each place of the stack: the chain closed by (a, 0) and (0, b) is the tensor of v closed by a and b. Every slot is real."""
        a, b = self.rng.standard_normal(v.stack_shape + (v.frame.rL,)), self.rng.standard_normal(v.stack_shape + (v.frame.rR,))
        T = ref.dense(ut3.UT3Supercores(*cores, v.shape), None, np.concatenate([a, 0 * b], axis=-1), np.concatenate([0 * a, b], axis=-1))
        expected = np.zeros(v.stack_shape + v.shape)
        for s in np.ndindex(*v.stack_shape):
            expected[s] = ref.dense_tangent_element(v, masks, s, a[s], b[s])
        assert_close(T, expected)

    def test_definition(self):
        """Closed by (a, 0) and (0, b), the tensor of the vector closed by a and b."""
        for name, (K, options) in INPUTS.items():
            with self.subTest(name):
                v, masks = random_vector(self.rng, K, **options)
                self.assert_has_the_tensor_of(utv_to_ut3(v.frame.supercores, v.coordinates), v, masks)

    def test_messages_of_order_epsilon(self):
        """Closed by (a, a') and (b', b), the coefficient of ε above, a dX b + a' X b + a X b'."""
        v, masks = random_vector(self.rng)
        D, _, L, R = ref.frame_blocks(v.frame, masks)
        (a, b_dot), (a_dot, b) = self.rng.standard_normal((2, 5)), self.rng.standard_normal((2, 6))
        chain = ut3.UT3Supercores(*utv_to_ut3(v.frame.supercores, v.coordinates), v.shape)
        X_R, X_L = np.einsum('a,axyzb,b->xyz', a_dot, ref.chain(D, R), b), np.einsum('a,axyzb,b->xyz', a, ref.chain(D, L), b_dot)
        assert_close(ref.dense(chain, None, np.concatenate([a, a_dot]), np.concatenate([b_dot, b])), ref.dense_tangent(v, masks, a, b) + X_R + X_L)

    def test_vectors_of_any_size(self):
        """The tensor of each pair of blocks of the two legs, whatever the size of the vector: a dX b, a' (R ... R) b, a (L ... L) b', and 0."""
        for shape in [(4, 5, 6), (4, 5), (5,)]:
            v, masks = random_vector(self.rng, shape=shape)
            D, _, L, R = ref.frame_blocks(v.frame, masks)
            (a, b_dot), (a_dot, b) = self.rng.standard_normal((2, 5)), self.rng.standard_normal((2, 6))
            order_1, order_eps = [np.append(a, 0 * b), np.append(0 * a, b)], [np.append(0 * a, a_dot), np.append(b_dot, 0 * b)]
            X_R, X_L = np.einsum('a,a...b,b->...', a_dot, ref.chain(D, R), b), np.einsum('a,a...b,b->...', a, ref.chain(D, L), b_dot)
            for size in (2.0 ** -40, 1.0, 2.0 ** 40):
                with self.subTest(shape=shape, size=size):
                    chain = ut3.UT3Supercores(*utv_to_ut3(v.frame.supercores, tuple(size * A for A in v.coordinates)), v.shape)
                    assert_close(ref.dense(chain, None, order_1[0], order_1[1]), size * ref.dense_tangent(v, masks, a, b))
                    assert_close(ref.dense(chain, None, order_eps[0], order_1[1]), X_R)
                    assert_close(ref.dense(chain, None, order_1[0], order_eps[1]), X_L)
                    assert_close(ref.dense(chain, None, order_eps[0], order_eps[1]), 0 * X_R, scale=np.abs(X_R).max())

    def test_a_piece_of_the_chain_is_the_chain_of_the_piece(self):
        """Cut at a bond: the piece of the chain joined to the chain of the other piece of the vector has the tensor of the vector, in both orders."""
        v, masks = random_vector(self.rng, (3,), stack=(2,))                    # rL = 5 and rR = 6 at every bond
        v = 1e6 * v
        chain_of = lambda u: utv_to_ut3(u.frame.supercores, u.coordinates)
        for cut in (1, 2):
            for name, pieces in [('first', (ut3_segment(chain_of(v), 0, cut), chain_of(v.segment(cut, 3)))),
                                 ('second', (chain_of(v.segment(0, cut)), ut3_segment(chain_of(v), cut, 3)))]:
                with self.subTest(cut=cut, cut_from_the_chain=name):
                    self.assert_has_the_tensor_of(ut3_concatenate(pieces), v, masks)

    def test_tied(self):
        """With the companion, the same tensor, and Tucker cores that are equal within each group. An up edge is narrower and wider than a down one, which
        has width 3, and only the slots that both kinds of second block have are compared: where up is wider, the rest is padding."""
        for K, C, nU in [((), (), 2), ((3,), (2,), 2), ((), (2,), 5)]:
            with self.subTest(K=K, C=C, nU=nU):
                v, masks, companion = random_tied_vector(self.rng, K, C, nU)
                cores = utv_to_ut3(v.frame.supercores, v.coordinates, companion)
                self.assert_has_the_tensor_of(cores, v, masks)
                for i, first in [(2, 0), (4, 0), (3, 1)]:
                    assert_close(cores[0][i][..., :3 + 3, :TIED_SHAPE[i]], cores[0][first][..., :3 + 3, :TIED_SHAPE[i]])

    def test_a_companion_that_ties_nothing(self):
        """Where every group has one mode the companion changes nothing: the tensor of v, on edges as wide as the masks are without groups."""
        frame, masks = ref.random_frame(self.rng, masks=every_slot(3, (), nD=4, nU=3, rL=5, rR=6), junk=0.0, orthonormal=True)
        v = ref.random_tangent(self.rng, frame, masks, junk=0.0)
        cores = utv_to_ut3(frame.supercores, v.coordinates, ufv_shared_frame_data(frame.supercores, v.coordinates, v.shape, masks.data, ((0,), (1,), (2,))))
        self.assertEqual((cores[0].shape[-2], cores[1].shape[-3:]), (7, (11, 7, 11)))
        self.assert_has_the_tensor_of(cores, v, masks)

    def test_a_zero_vector(self):
        """A zero vector has the tensor 0, beside one that is not zero."""
        v, masks = random_vector(self.rng, (2,))
        for A in v.coordinates:
            A[:, 0] = 0.0
        self.assert_has_the_tensor_of(utv_to_ut3(v.frame.supercores, v.coordinates), v, masks)

    def test_refuses_what_does_not_fit(self):
        """The coordinates have the layout of the frame, and their stack ends with the frame's."""
        v, _ = random_vector(self.rng, (3,), stack=(2,))
        V, H = v.coordinates
        for name, coordinates in [('width of V', (V[..., :2, :], H)), ('left width of H', (V, H[..., :4, :, :])), ('right width of H', (V, H[..., :5])),
                                  ('number of modes', (V[:2], H[:2])), ('the stacks turned', (V.swapaxes(1, 2), H.swapaxes(1, 2)))]:
            with self.subTest(name), self.assertRaisesRegex(ValueError, 'utv_to_ut3'):
                utv_to_ut3(v.frame.supercores, coordinates)


class TestUtvToUt3Masks(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(2)

    def random_masks(self, d, C, nD=4, nU=3):
        return tuple(ref.random_masks(self.rng, edges, C, width) for edges, width in [(d, nD), (d, nU), (d + 1, 5), (d + 1, 6)])

    def assert_bonds(self, bonds, left, right):
        """The real slots of left and right side by side at an inner bond, and at each end those of the frame's leg in its own block."""
        np.testing.assert_array_equal(bonds[1:-1], np.concatenate([left, right], axis=-1)[1:-1])
        np.testing.assert_array_equal(bonds[0][..., :5], left[0])
        np.testing.assert_array_equal(bonds[-1][..., 5:], right[-1])

    def test_definition(self):
        """A Tucker edge has the real slots of down and up side by side, a bond those of left and right. They are the same for each of the K vectors, and
        without K there is one."""
        for d, K, C in [(3, (), ()), (3, (3,), ()), (3, (3, 2), (2, 4)), (1, (3,), (2,))]:
            with self.subTest(d=d, K=K, C=C):
                down, up, left, right = masks = self.random_masks(d, C)
                tucker, bonds = utv_to_ut3_masks(masks, K) if K else utv_to_ut3_masks(masks)
                self.assertEqual((tucker.shape, bonds.shape), ((d,) + K + C + (7,), (d + 1,) + K + C + (11,)))
                for k in np.ndindex(*K):
                    np.testing.assert_array_equal(tucker[(slice(None),) + k], np.concatenate([down, up], axis=-1))
                    self.assert_bonds(bonds[(slice(None),) + k], left, right)

    def test_tied_modes(self):
        """Where modes are tied the second block of a Tucker edge has the slots of down again, since the motion of the group's factor stands there. Both
        kinds of second block have the wider of the two widths. The bonds are the same as without groups."""
        for nD, nU in [(4, 3), (3, 5)]:
            for K in [(), (3,)]:
                with self.subTest(nD=nD, nU=nU, K=K):
                    down, up, left, right = self.random_masks(6, (2,), nD, nU)
                    down = down[FIRST]
                    tucker, bonds = utv_to_ut3_masks((down, up, left, right), K, GROUPS)
                    self.assertEqual(tucker.shape, (6,) + K + (2, nD + max(nD, nU)))
                    for k in np.ndindex(*K):
                        for i, second in enumerate([down[0], down[1], down[2], down[3], down[4], up[5]]):
                            of_edge = np.zeros((2, nD + max(nD, nU)), dtype=bool)
                            of_edge[:, :nD], of_edge[:, nD:nD + second.shape[-1]] = down[i], second
                            np.testing.assert_array_equal(tucker[(i,) + k], of_edge)
                        self.assert_bonds(bonds[(slice(None),) + k], left, right)

    def test_groups_of_one_mode(self):
        """Groups that tie nothing change nothing."""
        masks = self.random_masks(3, (2,))
        for with_groups, without in zip(utv_to_ut3_masks(masks, groups=((0,), (1,), (2,))), utv_to_ut3_masks(masks)):
            np.testing.assert_array_equal(with_groups, without)

    def test_the_legs_have_both_blocks(self):
        """A boundary leg is a bond like any other: it has the real slots of left and of right, so that a message with two parts fits it."""
        _, _, left, right = masks = self.random_masks(3, (2,))
        _, bonds = utv_to_ut3_masks(masks)
        for leg in (0, -1):
            np.testing.assert_array_equal(bonds[leg], np.concatenate([left[leg], right[leg]], axis=-1))

    def test_they_are_the_masks_of_the_chain(self):
        """The chain of utv_to_ut3 read through them and closed by (a, 0) and (0, b) is the tensor of the real slots, closed by a and b: at a frame with
        junk in its padding, and at a tied one, whose padding is zero."""
        frame, masks = ref.random_frame(self.rng, stack=(2,))
        inputs = [('a frame', ref.random_tangent(self.rng, frame, masks, (3,)), masks, None)]
        for nU in (2, 5):                                                       # ranks of 2 on every bond allow an orthonormal frame
            down = ref.random_masks(self.rng, 6, (2,), 3, 2)[FIRST]
            masks = ut3.UT3FrameMasks(down, ref.random_masks(self.rng, 6, (2,), nU, np.array([[1, 2], [2, 1], [2, 2], [1, 1], [1, 2], [2, 1]])),
                                      ref.random_masks(self.rng, 7, (2,), 4, 2), ref.random_masks(self.rng, 7, (2,), 4, 2))
            inputs.append(('tied, nU = %d' % nU, *random_tied_vector(self.rng, (3,), (2,), nU, masks)))
        for name, v, masks, companion in inputs:
            with self.subTest(name):
                a, b = self.rng.standard_normal((3, 2, v.frame.rL)), self.rng.standard_normal((3, 2, v.frame.rR))
                cores = utv_to_ut3(v.frame.supercores, v.coordinates, companion)
                chain_masks = utv_to_ut3_masks(masks.data, (3,), None if companion is None else GROUPS)
                T = ref.dense(ut3.UT3Supercores(*cores, v.shape), ut3.UT3Masks(*chain_masks), np.concatenate([a, 0 * b], axis=-1),
                              np.concatenate([0 * a, b], axis=-1))
                for s in np.ndindex(3, 2):
                    assert_close(T[s], ref.dense_tangent_element(v, masks, s, a[s], b[s]))

    def test_rank_zero(self):
        """An edge with no real slot has none in the result."""
        for mask in utv_to_ut3_masks(tuple(np.zeros((edges, width), dtype=bool) for edges, width in [(3, 4), (3, 3), (4, 5), (4, 6)])):
            self.assertFalse(mask.any())

    def test_leaves_the_masks_it_is_given(self):
        """The caller's arrays are as they were."""
        masks = tuple(np.ones((edges, width), dtype=bool) for edges, width in [(3, 4), (3, 3), (4, 5), (4, 6)])
        utv_to_ut3_masks(masks)
        self.assertTrue(all(mask.all() for mask in masks))

    def test_refuses_what_does_not_fit(self):
        """The four masks have one stack and fit in number, they are boolean, and tied modes have the same real slots on their down edges."""
        down, up, left, right = self.random_masks(3, (2,))
        for name, masks in [('number of bonds', (down, up, left[:3], right)), ('stack', (down, up[:, 0], left, right)),
                            ('numbers', (down.astype(float), up, left, right))]:
            with self.subTest(name), self.assertRaisesRegex(ValueError, 'utv_to_ut3_masks'):
                utv_to_ut3_masks(masks)
        for i in range(3):                                                      # as many real slots at each of the three modes, at other places at one
            down = np.array([[1, 1, 0]] * 3, dtype=bool)
            down[i] = [0, 1, 1]
            masks = (down,) + tuple(np.ones((edges, 4), dtype=bool) for edges in (3, 4, 4))
            with self.subTest('tied modes', other=i), self.assertRaisesRegex(ValueError, 'utv_to_ut3_masks: .*group'):
                utv_to_ut3_masks(masks, groups=((0, 1, 2),))


class TestUtvToUt3Boundaries(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(3)

    def closings(self, r, C):
        """Each form of a closing vector, and what it stands for at frame ``c``: a vector, or for an open leg the identity, a row for each slot."""
        one, each = self.rng.standard_normal(r), self.rng.standard_normal(C + (r,))
        return {'ones': ('ones', lambda c: np.ones(r)), 'one vector': (one, lambda c: one), 'one for each frame': (each, lambda c: each[c]),
                'open': ('open', lambda c: np.eye(r))}

    def test_definition(self):
        """(a, 0) and (0, b), for each vector at each frame; for an open leg (I, 0) and (0, I). Each side has its own form."""
        for name, (K, options) in INPUTS.items():
            C = options.get('stack', ())
            v, _ = random_vector(self.rng, K, **options)
            for left_name, (left, a) in self.closings(5, C).items():
                for right_name, (right, b) in self.closings(6, C).items():
                    with self.subTest(name, left=left_name, right=right_name):
                        got_left, got_right = utv_to_ut3_boundaries(v.frame.supercores, v.coordinates, left, right)
                        self.assertEqual((got_left.shape[:len(K + C)], got_right.shape[:len(K + C)]), (K + C, K + C))
                        for k in np.ndindex(*K):
                            for c in np.ndindex(*C):
                                assert_close(got_left[k + c], np.concatenate([a(c), np.zeros(a(c).shape[:-1] + (6,))], axis=-1))
                                assert_close(got_right[k + c], np.concatenate([np.zeros(b(c).shape[:-1] + (5,)), b(c)], axis=-1))

    def test_default(self):
        """Closed with ones."""
        v, _ = random_vector(self.rng)
        left, right = utv_to_ut3_boundaries(v.frame.supercores, v.coordinates)
        assert_close(left, np.repeat([1.0, 0.0], [5, 6]))
        assert_close(right, np.repeat([0.0, 1.0], [5, 6]))

    def test_refuses_what_does_not_fit(self):
        """A closing vector has the width of the frame's leg, not of the chain's, and is one for all or one for each frame: not one for each vector. The
        stack of the coordinates ends with the frame's."""
        v, _ = random_vector(self.rng, (3,), stack=(2,))
        frame, (V, H) = v.frame.supercores, v.coordinates
        for side, r in [('left', 5), ('right', 6)]:
            for name, vector, error in [('width of the chain', np.ones(11), ValueError), ('one for each vector', np.ones((3, r)), ValueError),
                                        ('one for each vector at each frame', np.ones((3, 2, r)), ValueError), ('another word', 'closed', TypeError)]:
                with self.subTest(name, side=side), self.assertRaisesRegex(error, r'\butv_to_ut3_boundaries: .*' + side):
                    utv_to_ut3_boundaries(frame, (V, H), **{side + '_boundary': vector})
        with self.subTest('the stacks turned'), self.assertRaisesRegex(ValueError, 'utv_to_ut3_boundaries'):
            utv_to_ut3_boundaries(frame, (V.swapaxes(1, 2), H.swapaxes(1, 2)))


if __name__ == '__main__':
    unittest.main()
