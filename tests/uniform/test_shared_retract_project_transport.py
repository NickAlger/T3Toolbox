# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""``retract``, ``project_ambient`` and ``transport`` of ``ut3.shared(ut3.MANIFOLD, sharing)``: the manifold of the T3s whose Tucker factors are equal
within groups ``g`` of modes.

Its tangent space ``T`` at a point with frame ``(D, U, L, R)`` and centers ``(Vc, Hc)`` is spanned by the derivatives of the tensor along the changes of the
cores that keep the factors tied::

    sum over i in g  of   L - ... - L -  U[i]  - R - ... - R          for each change D_g of a factor, where S[i] is U[i] and Hc[i],
                          D         D  S[i] D_g  D         D          contracted over their two bonds: (up edge) x (down edge)

    L - ... - L -  E  - R - ... - R                                   for each TT coordinate E of each mode i
    D         D    D    D         D

At a mode that is alone in its group the Tucker coordinate is free. ``project_ambient`` and ``transport`` are the orthogonal projection onto ``T``, of a T3
and of a tangent vector at another frame. ``retract`` is a truncation of ``x + v`` to the ranks of ``x`` that keeps the factors tied.

Tensors have their boundary legs open, ``(leg, N_0, ..., N_{d-1}, leg)``.
"""
import dataclasses
import unittest

import numpy as np

import _uniform_reference as ref
import t3toolbox.safety as safety
import t3toolbox.uniform as ut3
from _uniform_reference import assert_close

POINT, FRAME, VECTOR = ut3.UT3BasePointSupercores, ut3.UT3FrameSupercores, ut3.UT3TangentSupercores
SHAPE, SHARING = (5, 4, 5), (0, 1, 0)
SHAPE_5, SHARING_5 = (3, 2, 3, 2, 3), ('a', 'b', 'a', 'b', 'a')


def geometry(sharing=SHARING):
    return ut3.shared(ut3.MANIFOLD, sharing)


def groups_of(sharing):
    return [[i for i, other in enumerate(sharing) if other == label] for label in dict.fromkeys(sharing)]


def random_point(rng, stack=(), shape=SHAPE, sharing=SHARING, size=1.0, extra=(1, 0, 1, 3), **options):
    """The point of a random T3 with tied factors, times ``size``. The slots of its down, up, left and right edges are then put in another order, each with
    ``extra`` slots before them that are not real, so that there are gaps, junk in the padding, and by default four widths."""
    x, x_masks = ref.tied(*ref.random_t3(rng, shape, stack, **{'junk': 1.0, **options}), sharing)
    G = x.tt_supercore * np.reshape(size, np.shape(size) + (1, 1, 1))
    p, masks = geometry(sharing).base_point(ut3.UT3Supercores(x.tucker_supercore, G, shape), x_masks)

    slots = [np.append(np.zeros(k, dtype=int), rng.permutation(mask.shape[-1])) for k, mask in zip(extra, masks.data)]
    masks = ut3.UT3FrameMasks(*(mask[..., order] & (np.arange(len(order)) >= k) for k, mask, order in zip(extra, masks.data, slots)))
    (down, up, left, right), modes = slots, np.arange(p.frame.N)
    pick = lambda A, *axes: A[(..., *np.ix_(*axes))]
    (D, U, L, R), (V, H) = p.frame.supercores, p.centers
    frame = pick(D, down, modes), pick(U, left, up, right), pick(L, left, down, left), pick(R, right, down, right)
    centers = pick(V, up, modes), pick(H, left, down, right)

    with_junk = lambda arrays, real: [np.where(where, A, 1e3 * rng.standard_normal(A.shape)) for A, where in zip(arrays, real)]
    frame = FRAME(*with_junk(frame, ref.frame_real_slots(shape, p.frame.N, masks)), shape)
    return POINT(frame, tuple(with_junk(centers, ref.coordinate_real_slots(shape, p.frame.N, masks)))), masks


def point_without_padding(rng):
    """A point whose ranks are its widths, and its masks, which are true everywhere."""
    x, _ = ref.random_t3(rng, (5, 5, 5), n=2, r=3, N=5, tucker_ranks=2, tt_ranks=3)
    p, masks = geometry().base_point(ut3.UT3Supercores(x.tucker_supercore[[0, 1, 0]], x.tt_supercore, x.shape), None)
    assert all(m.all() for m in masks.data)
    return p, masks


def S_of(p, masks, c):
    """The matrices ``S[i]``, (up edge) x (down edge)."""
    U, Hc = ref.frame_blocks(p.frame, masks, c)[1], ref.coordinate_blocks(p, masks, c)[1]
    return [np.einsum('aub,anb->un', U_i, H_i) for U_i, H_i in zip(U, Hc)]


def random_tied(rng, p, masks, K=(), sharing=SHARING):
    """A tied vector at ``p``, or a stack ``K`` of them, by the definition. It is not gauged: with a random ``X`` at each mode, ``X D[i]`` is added to
    ``V[i]``, and ``U[i] X`` subtracted from ``H[i]``, which leaves the tensor as it was."""
    v = ref.random_tangent(rng, p.frame, masks, K)
    mD, mU, mL, mR = masks.data
    for s in np.ndindex(*v.stack_shape):
        c = s[len(K):]
        D, U, _, _ = ref.frame_blocks(p.frame, masks, c)
        S = S_of(p, masks, c)
        for group in [g for g in groups_of(sharing) if len(g) > 1]:
            D_g = rng.standard_normal(D[group[0]].shape)
            for i in group:
                X = rng.standard_normal(S[i].shape)
                v.tucker_coordinates[(i,) + s][mU[(i,) + c], :p.shape[i]] = S[i] @ D_g + X @ D[i]
                v.tt_coordinates[(i,) + s][np.ix_(mL[(i,) + c], mD[(i,) + c], mR[(i + 1,) + c])] -= np.einsum('aub,un->anb', U[i], X)
    return v


def tangent_space(p, masks, c=(), sharing=SHARING):
    """Orthonormal columns that span ``T`` at stack element ``c``, by its definition: one derivative for each number in ``D_g``, ``V[i]`` and ``E``."""
    D, U, L, R = ref.frame_blocks(p.frame, masks, c)
    V, H = ref.coordinate_blocks(p, masks, c)
    S = S_of(p, masks, c)
    units = lambda shape: np.eye(int(np.prod(shape))).reshape((int(np.prod(shape)),) + shape)
    vary_V = lambda i, dV: ref.chain(D[:i] + [dV] + D[i + 1:], L[:i] + [U[i]] + R[i + 1:])
    derivatives = [0.0 * dense_point(p, masks, c)]                      # there may be no other, where ranks are zero
    derivatives += [ref.chain(D, L[:i] + [E] + R[i + 1:]) for i in range(p.d) for E in units(H[i].shape)]
    for group in groups_of(sharing):
        i = group[0]
        if len(group) == 1:
            derivatives += [vary_V(i, dV) for dV in units(V[i].shape)]
        else:
            derivatives += [sum(vary_V(j, S[j] @ D_g) for j in group) for D_g in units(D[i].shape)]
    Q, sizes, _ = np.linalg.svd(np.stack([dX.ravel() for dX in derivatives], axis=1), full_matrices=False)
    return Q[:, sizes > 1e-10 * sizes[0]]


def tangent_spaces(p, masks, sharing=SHARING):
    """:py:func:`tangent_space` at each stack element ``c`` of the point."""
    return {c: tangent_space(p, masks, c, sharing) for c in np.ndindex(*p.frame.stack_shape)}


def dense_point(p, masks, c=()):
    D, _, _, R = ref.frame_blocks(p.frame, masks, c)
    return ref.chain(D, [ref.coordinate_blocks(p, masks, c)[1][0]] + R[1:])


def dense_vector(v, masks, s=()):
    return ref.dense_tangent_element(v, masks, s, 'open', 'open')


def projected(Q, Z):
    return (Q @ (Q.T @ Z.ravel())).reshape(Z.shape)


def legs_of(masks):
    """The real slots of the two boundary legs of a frame: an open leg with these fits."""
    return masks.frame_left_mask[0], masks.frame_right_mask[-1]


# --------------------------------------------------------------------------------------------------
# The retraction
# --------------------------------------------------------------------------------------------------
def assert_tied_truncation(y, y_masks, p, masks, X_plus_V, stack, sharing=SHARING):
    """At each place ``s`` of the stack ``K + C``, ``y`` has tied factors, at most the ranks of the point, and an error of at most ``g + b``.

    ``b`` is the root of the sum of the squared tails that the ranks force at the bonds. ``g`` is the same for the groups, where the singular values of a group
    are those of the matricizations of its modes side by side. That ``g + b`` is a bound: ``test_t3svd.py``, ``test_sharing_truncation_bounds``, has the
    argument for one group. It holds for several, lone modes among them, since the error of projecting all modes has a square of at most the sum over the modes."""
    assert y.stack_shape == stack, (y.stack_shape, stack)
    groups = groups_of(sharing)
    for s in np.ndindex(*stack):
        c = s[len(s) - len(p.frame.stack_shape):]
        B, G = ref.real_blocks(y, y_masks, s)
        for group in groups:
            for i in group:
                np.testing.assert_array_equal(y_masks.tucker_edge_mask[(i,) + s], y_masks.tucker_edge_mask[(group[0],) + s])
                assert_close(B[i], B[group[0]], scale=1.0)
        down, left = (m[(slice(None),) + c].sum(axis=-1) for m in (masks.down_mask, masks.frame_left_mask))
        assert np.all([len(B_i) for B_i in B] <= down), ([len(B_i) for B_i in B], down)
        assert np.all([len(G_i) for G_i in G[1:]] <= left[1:-1]), ([len(G_i) for G_i in G[1:]], left[1:-1])
        T = X_plus_V(s)
        at_modes, at_bonds = ref.edge_singular_values(T, groups)
        g = np.linalg.norm(np.concatenate([at_modes[group[0]][down[group[0]]:] for group in groups]))
        b = np.linalg.norm(np.concatenate([at_bonds[k][left[k]:] for k in range(1, p.d)] + [[0.0]]))
        error = np.linalg.norm(ref.chain(B, G) - T)
        assert error <= g + b + 1e-9 * np.linalg.norm(T), (error, g, b)


def x_plus(p, v, masks):
    """The tensor ``x + v`` at each place ``s`` of the stack ``K + C``."""
    return lambda s: dense_point(p, masks, s[len(s) - len(p.frame.stack_shape):]) + dense_vector(v, masks, s)


class TestRetract(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def test_truncation(self):
        """A truncation of ``x + v`` to the ranks of ``x`` with tied factors. The vector is tied and not gauged. The companion of the point given, and not."""
        for name, K, sharing, options in [('no stack',                 (),     SHARING,   dict()),
                                          ('K and C',                  (3,),   SHARING,   dict(stack=(2,))),
                                          ('two axes of C',            (),     SHARING,   dict(stack=(2, 3))),
                                          ('two axes of K',            (2, 3), SHARING,   dict()),
                                          ('two groups, one of three', (2,),   SHARING_5, dict(shape=SHAPE_5, sharing=SHARING_5, tucker_ranks=[2, 1, 2, 1, 2])),
                                          ('nothing shared',           (2,),   (0, 1, 2), dict(sharing=(0, 1, 2))),
                                          ('the zero tensor',          (2,),   SHARING,   dict(size=0.0)),
                                          ('a group of rank zero',     (3,),   SHARING,   dict(stack=(2,), tucker_ranks=np.array([[2, 0], [3, 2], [2, 0]]))),
                                          ('Tucker ranks that fill the modes', (2,), SHARING,
                                           dict(shape=(3, 2, 3), n=4, tucker_ranks=[3, 2, 3], tt_ranks=[2, 3, 3, 3]))]:
            p, masks = random_point(self.rng, **options)
            v = random_tied(self.rng, p, masks, K, sharing)
            for companion in (None, geometry(sharing).shared_frame_data(p, masks)):
                with self.subTest(name, companion=companion is not None):
                    y, y_masks = geometry(sharing).retract(p, v, masks, shared_data=companion)
                    assert_tied_truncation(y, y_masks, p, masks, x_plus(p, v, masks), v.stack_shape, sharing)

    def test_exact_where_the_ranks_suffice(self):
        """A vector with one TT coordinate, or with the Tucker coordinate of the mode that is alone, changes one core of the chain. So ``x + v`` has the ranks
        of ``x`` and tied factors, and is the result. The point and the vector are tiny, of size one and huge."""
        size_of_x, size_of_v = np.array([1e-17, 1.0, 1e17]), np.array([1e-8, 1.0, 1e8])         # of the elements of C, and of K compared with x
        p, masks = random_point(self.rng, (3,), size=size_of_x)
        w = ref.random_tangent(self.rng, p.frame, masks, (3,))
        real = ref.coordinate_real_slots(SHAPE, p.frame.N, masks, (3,))
        sizes = size_of_v[:, None] * size_of_x                                                  # K + C
        for k, i in [(0, 1), (1, 0), (1, 1), (1, 2)]:                                           # the Tucker (k = 0) or the TT coordinate of mode i
            coordinates = [np.where(r, 0.0, A) for r, A in zip(real, w.coordinates)]            # the padding keeps its junk
            coordinates[k][i] += np.where(real[k][i], w.coordinates[k][i] * sizes.reshape((3, 3) + (1,) * (k + 2)), 0.0)
            v = VECTOR(p.frame, tuple(coordinates))
            y, y_masks = geometry().retract(p, v, masks)
            for s in np.ndindex(3, 3):
                with self.subTest(kind=k, mode=i, element=s):
                    assert_close(ref.dense_element(y, y_masks, s, 'open', 'open'), x_plus(p, v, masks)(s))

    def test_second_order(self):
        """``retract(x, t v) - (x + t v)`` is ``O(t^2)``, and its part in ``T`` is ``O(t^3)``: for ten times smaller ``t`` they are a hundred and a thousand
        times smaller.

        docs/retraction_order.md proves it without sharing, and so for the bonds here. For a group, let ``A_i`` be the matricization of ``x + t v`` at mode
        ``i``, and ``P`` the projection onto the leading left singular vectors of the ``A_i`` side by side. Tied T3s come within ``O(t^2)``, so
        ``(1 - P) A_i`` is ``O(t^2)``. The factor ``D`` of ``x`` lies in the range of ``P`` up to ``O(t)``, so only the part ``D_g^T Y_i`` of a vector of ``T``
        counts, where ``x_i = D^T Y_i`` and ``D_g`` is one for the group. Its product with what is dropped is that of ``D_g^T`` with
        ``(1 - P) sum_i A_i Y_i^T``, which is ``(1 - P) (sum_i A_i A_i^T) P D^T + O(t^3)``, and ``P`` commutes with the sum. It is supposed that the singular
        values of the ``x_i`` side by side are not zero up to the rank kept. Projecting the modes one after another changes this by terms with ``1 - P`` at two
        modes, of size ``O(t^2)``, where a vector of ``T`` is ``O(t)``."""
        for name, shape, sharing, tucker_ranks, tt_ranks in [('minimal ranks',   SHAPE,   SHARING,   3,               [2, 4, 4, 2]),
                                                             ('redundant ranks', SHAPE,   SHARING,   3,               [2, 4, 4, 1]),    # 4 > 3 * 1
                                                             ('two groups',      SHAPE_5, SHARING_5, [2, 1, 2, 1, 2], [2, 3, 3, 3, 3, 2])]:
            with self.subTest(name):
                p, masks = random_point(self.rng, shape=shape, sharing=sharing, tucker_ranks=tucker_ranks, tt_ranks=tt_ranks)
                v, Q = random_tied(self.rng, p, masks, (), sharing), tangent_space(p, masks, (), sharing)
                X, V = dense_point(p, masks), dense_vector(v, masks)
                self.assertEqual(np.any(masks.frame_left_mask[1:-1].sum(axis=-1) > ref.edge_ranks(X)[1][1:-1]), name == 'redundant ranks')
                errors, tangential = [], []
                for t in np.array([1e-3, 1e-4]) * np.linalg.norm(X) / np.linalg.norm(V):
                    E = ref.dense_element(*geometry(sharing).retract(p, t * v, masks), (), 'open', 'open') - (X + t * V)
                    errors.append(np.linalg.norm(E))
                    tangential.append(np.linalg.norm(Q.T @ E.ravel()))
                self.assertGreater(errors[0], 50 * errors[1])
                self.assertGreater(tangential[0], 500 * tangential[1])

    def test_masks(self):
        """The boundary legs have the real slots of the point's; elsewhere the real slots come first. The widths are ``nD`` and the larger of ``rL`` and
        ``rR``."""
        p, masks = random_point(self.rng, (2,))
        y, y_masks = geometry().retract(p, random_tied(self.rng, p, masks, (3,)), masks)
        self.assertGreater(p.frame.rR, p.frame.rL)
        self.assertEqual((y.shape, y.n, y.r), (SHAPE, p.frame.nD, p.frame.rR))
        for end, leg in zip((0, -1), legs_of(masks)):
            np.testing.assert_array_equal(y_masks.tt_edge_mask[end][..., :leg.shape[-1]], np.broadcast_to(leg, (3,) + leg.shape))
            self.assertFalse(y_masks.tt_edge_mask[end][..., leg.shape[-1]:].any())
        for mask in (y_masks.tucker_edge_mask, y_masks.tt_edge_mask[1:-1]):
            np.testing.assert_array_equal(mask, np.arange(mask.shape[-1]) < mask.sum(axis=-1, keepdims=True))

    def test_left_orthogonal(self):
        """The cores of the result are left-orthogonal on its real slots."""
        p, masks = random_point(self.rng, (2,))
        ref.assert_orthogonal(*geometry().retract(p, random_tied(self.rng, p, masks, (3,)), masks), 2)

    def test_every_slot_real(self):
        """``None`` for the masks says that every slot is real."""
        p, masks = point_without_padding(self.rng)
        v = random_tied(self.rng, p, masks, (2,))
        assert_tied_truncation(*geometry().retract(p, v, None), p, masks, x_plus(p, v, masks), (2,))

    def test_a_vector_that_is_not_tied(self):
        """Refused in safe mode, if one element of its stack is not tied."""
        p, masks = random_point(self.rng, (2,), tucker_ranks=2)
        v, other = random_tied(self.rng, p, masks, (3,)), ref.random_tangent(self.rng, p.frame, masks, (3,))
        v.tucker_coordinates[:, 2, 1] = other.tucker_coordinates[:, 2, 1]
        with self.assertRaisesRegex(ValueError, 'retract.*tied'):
            geometry().retract(p, v, masks)

    def test_unsafe_mode_projects_a_vector_that_is_not_tied(self):
        """In unsafe mode the result is that of the projection of ``v`` onto ``T``. The vector is short, so that the bound is of size ``|v|^2`` and another
        tied vector in place of the projection exceeds it."""
        p, masks = random_point(self.rng, (2,), tucker_ranks=2)
        v = 1e-4 * ref.random_tangent(self.rng, p.frame, masks, (3,))
        with safety.unsafe():
            y, y_masks = geometry().retract(p, v, masks)
        spaces = tangent_spaces(p, masks)
        P_v = lambda s: projected(spaces[s[1:]], dense_vector(v, masks, s))
        self.assertGreater(np.linalg.norm(dense_vector(v, masks, (2, 1)) - P_v((2, 1))), 0.1 * np.linalg.norm(P_v((2, 1))))
        assert_tied_truncation(y, y_masks, p, masks, lambda s: dense_point(p, masks, s[1:]) + P_v(s), (3, 2))


# --------------------------------------------------------------------------------------------------
# The two projections
# --------------------------------------------------------------------------------------------------
def assert_is_projection(w, p, masks, spaces, tensor, stack):
    """``w`` is a gauged vector at the frame of ``p``, whose tensor at each place ``s`` of the stack ``K + C`` is the projection of ``tensor(s)`` onto ``T``,
    which is one of ``spaces``.
    (Gauged coordinates are determined by their tensor, so they are then tied.)"""
    assert type(w) is VECTOR and w.stack_shape == stack, (type(w), w.stack_shape, stack)
    for A, B, real in zip(w.frame.supercores, p.frame.supercores, ref.frame_real_slots(p.shape, p.frame.N, masks)):
        assert_close(A[real], B[real])
    C = p.frame.stack_shape
    for c, Q in spaces.items():
        D, _, L, _ = ref.frame_blocks(p.frame, masks, c)
        for k in np.ndindex(*stack[:len(stack) - len(C)]):
            Z = tensor(k + c)
            assert_close(dense_vector(w, masks, k + c), projected(Q, Z), scale=np.abs(Z).max())
            V, H = ref.coordinate_blocks(w, masks, k + c)
            for product in [V_i @ D_i.T for V_i, D_i in zip(V, D)] + [np.einsum('anb,anc->bc', L_i, H_i) for L_i, H_i in zip(L[:-1], H[:-1])]:
                assert_close(product, np.zeros(product.shape), scale=np.linalg.norm(Z))


POINTS = [  # name, sharing, options of random_point
    ('no stack',                 SHARING,   dict()),
    ('a stack',                  SHARING,   dict(stack=(2, 3))),
    ('two groups, one of three', SHARING_5, dict(shape=SHAPE_5, sharing=SHARING_5, tucker_ranks=[2, 1, 2, 1, 2], r=4)),
    ('nothing shared',           (0, 1, 2), dict(sharing=(0, 1, 2))),
    ('the zero tensor',          SHARING,   dict(size=0.0)),        # S = 0: the Tucker coordinates of a group are zero
    ('a group of rank zero',     SHARING,   dict(stack=(2,), tucker_ranks=np.array([[2, 0], [3, 2], [2, 0]]))),        # in one element
    # n = N in every mode: the gauged Tucker coordinates of every vector are zero up to rounding, and every vector is tied
    ('Tucker ranks that fill the modes', SHARING, dict(shape=(3, 2, 3), n=4, tucker_ranks=[3, 2, 3], tt_ranks=[2, 3, 3, 3])),
]


class TestProjectAmbient(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1)

    def test_definition(self):
        """The projection of a T3 with unrelated factors, or a stack ``K`` of them for each point. The companion of the point given, and not."""
        for (name, sharing, options), K in [*zip(POINTS, [(), (4,), (2, 3), (), (2,), (3,)]), (POINTS[5], ())]:
            p, masks = random_point(self.rng, **options)
            z, z_masks = ref.random_t3(self.rng, p.shape, K + p.frame.stack_shape, r=9, legs=legs_of(masks), junk=1.0)
            spaces = tangent_spaces(p, masks, sharing)
            for companion in (None, geometry(sharing).shared_frame_data(p, masks)):
                with self.subTest(name, K=K, companion=companion is not None):
                    w = geometry(sharing).project_ambient(p, z, masks, z_masks, shared_data=companion)
                    assert_is_projection(w, p, masks, spaces, lambda s: ref.dense_element(z, z_masks, s, 'open', 'open'), z.stack_shape)

    def test_boundary_matrices(self):
        """Row ``k`` of a boundary matrix closes the leg of ``z`` for slot ``k`` of the point's: one matrix for all, or one for each element of the stack. The
        two have one width, so that they could be confused. One ``z`` for an axis of the points."""
        p, masks = random_point(self.rng, (2,), extra=(1, 0, 2, 2))
        self.assertEqual(p.frame.rL, p.frame.rR)
        one, each = self.rng.standard_normal((2, p.frame.rL, 7)), self.rng.standard_normal((3, 2, p.frame.rL, 7))
        (left, right), spaces = legs_of(masks), tangent_spaces(p, masks)
        for name, stack, A, B in [('one matrix at each leg', (3, 2), one[0], one[1]), ('many on the right', (3, 2), one[0], each),
                                 ('many on the left, one z for the points', (3, 1), each, one[1])]:
            z, z_masks = ref.random_t3(self.rng, SHAPE, stack, r=7, legs=(4, 1))

            def tensor(s):
                at = s if stack == (3, 2) else (s[0], 0)
                rows_A, rows_B = (np.broadcast_to(M, each.shape)[s][leg[s[1]]] for M, leg in ((A, left), (B, right)))
                return np.stack([np.stack([ref.dense_element(z, z_masks, at, a, b) for b in rows_B], axis=-1) for a in rows_A])

            with self.subTest(name):
                w = geometry().project_ambient(p, z, masks, z_masks, left_boundary=A, right_boundary=B)
                assert_is_projection(w, p, masks, spaces, tensor, (3, 2))

    def test_every_slot_real(self):
        """``None`` for either masks says that every slot is real."""
        p, masks = point_without_padding(self.rng)
        spaces = tangent_spaces(p, masks)
        z, z_masks = ref.random_t3(self.rng, p.shape, r=6, legs=legs_of(masks), junk=1.0)
        w = geometry().project_ambient(p, z, None, z_masks)
        assert_is_projection(w, p, masks, spaces, lambda s: ref.dense_element(z, z_masks, s, 'open', 'open'), ())
        z, _ = ref.random_t3(self.rng, p.shape, r=3, junk=1.0)
        w = geometry().project_ambient(p, z, masks, None)
        assert_is_projection(w, p, masks, spaces, lambda s: ref.dense_element(z, None, s, 'open', 'open'), ())


class TestTransport(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(2)

    def vector_elsewhere(self, masks, shape=SHAPE, K=(), C=(), **widths):
        """A vector at a frame that is not orthonormal, with the legs of ``masks``. It is neither gauged nor tied, and its down cores are unrelated."""
        frame, v_masks = ref.random_frame(self.rng, shape, C, legs=legs_of(masks), junk=1.0, **{'nU': 4, 'rL': 8, 'rR': 9, 'N': 8, **widths})
        return ref.random_tangent(self.rng, frame, v_masks, K), v_masks

    def test_definition(self):
        """The projection of the tensor of ``v``. The companion of the new point given, and not. The stack of ``v`` may split at the new point into another
        ``K + C``."""
        for (name, sharing, options), K, C in [(POINTS[0], (), ()), (POINTS[1], (4,), (2, 3)), (POINTS[1], (), (4, 2, 3)), (POINTS[2], (2, 3), ()),
                                               (POINTS[3], (), ()), (POINTS[4], (2,), ()), (POINTS[5], (3,), (2,)), (POINTS[5], (), (2,)),
                                               (POINTS[0], (), (3,)), (POINTS[0], (2,), (3,)), (POINTS[5], (4,), (3, 2))]:         # C has more axes than the point
            p, masks = random_point(self.rng, **options)
            v, v_masks = self.vector_elsewhere(masks, p.shape, K, C)
            spaces = tangent_spaces(p, masks, sharing)
            for companion in (None, geometry(sharing).shared_frame_data(p, masks)):
                with self.subTest(name, K=K, C=C, companion=companion is not None):
                    w = geometry(sharing).transport(v, p, v_masks, masks, shared_data=companion)
                    assert_is_projection(w, p, masks, spaces, lambda s: dense_vector(v, v_masks, s), K + C)

    def test_from_a_frame_of_the_same_widths(self):
        """The definition where ``v`` is at the frame of ``p`` itself, so that ``w`` is its tied part, and at a frame with other real slots."""
        p, masks = random_point(self.rng, (2,))
        f = p.frame
        for name, (v, v_masks) in [('the frame of p', (ref.random_tangent(self.rng, f, masks, (3,)), masks)),
                                   ('another', self.vector_elsewhere(masks, SHAPE, (3,), (2,), nD=f.nD, nU=f.nU, rL=f.rL, rR=f.rR, N=f.N))]:
            with self.subTest(name):
                self.assertEqual([m.shape for m in v_masks.data], [m.shape for m in masks.data])
                w = geometry().transport(v, p, v_masks, masks)
                assert_is_projection(w, p, masks, tangent_spaces(p, masks), lambda s: dense_vector(v, v_masks, s), (3, 2))

    def test_every_slot_real(self):
        """``None`` for either masks says that every slot is real."""
        p, masks = point_without_padding(self.rng)
        spaces = tangent_spaces(p, masks)
        v, v_masks = self.vector_elsewhere(masks, p.shape)
        assert_is_projection(geometry().transport(v, p, v_masks, None), p, masks, spaces, lambda s: dense_vector(v, v_masks, s), ())
        every = ut3.UT3FrameMasks(*(np.ones(shape, dtype=bool) for shape in ((3, 4), (3, 2), (4, 3), (4, 3))))
        frame, _ = ref.random_frame(self.rng, p.shape, masks=every)
        v = ref.random_tangent(self.rng, frame, every)
        assert_is_projection(geometry().transport(v, p, None, masks), p, masks, spaces, lambda s: dense_vector(v, every, s), ())


# --------------------------------------------------------------------------------------------------
# What the three refuse
# --------------------------------------------------------------------------------------------------
class TestWhatTheyRefuse(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(3)
        self.p, self.masks = random_point(self.rng, (2,), tucker_ranks=2)

    def calls(self, p, masks, sharing=SHARING, **options):
        """``name, call`` for the three at ``p``, where nothing is wrong with the other operand: a vector without Tucker coordinates, which is tied at any
        point, a T3, and that vector at the frame it was made at."""
        real_V, _ = ref.coordinate_real_slots(SHAPE, self.p.frame.N, self.masks)
        V, H = ref.random_tangent(self.rng, self.p.frame, self.masks).coordinates
        V = np.where(real_V, 0.0, V)
        z, z_masks = ref.random_t3(self.rng, SHAPE, (2,), r=9, legs=legs_of(self.masks), junk=1.0)
        g = geometry(sharing)
        yield 'retract', lambda: g.retract(p, VECTOR(p.frame, (V, H)), masks, **options)
        yield 'project_ambient', lambda: g.project_ambient(p, z, masks, z_masks, **options)
        yield 'transport', lambda: g.transport(VECTOR(self.p.frame, (V, H)), p, self.masks, masks, **options)

    def assert_refused(self, calls, names=None, in_unsafe_mode=False):
        """Each call raises a ``ValueError`` that names the function, or ``names``. In unsafe mode it does too, or it computes."""
        for name, call in calls:
            with self.subTest(name):
                with self.assertRaisesRegex(ValueError, names or name):
                    call()
                with safety.unsafe():
                    if in_unsafe_mode:
                        self.assertRaisesRegex(ValueError, names or name, call)
                    else:
                        call()

    def with_core(self, k, modes, factor):
        """The point with core family ``k`` (D, U, L, R) of its frame times ``factor`` at ``modes``, in one element of the stack."""
        cores = [A.copy() for A in self.p.frame.supercores]
        cores[k][modes, 1] *= factor
        return POINT(FRAME(*cores, SHAPE), self.p.centers)

    def test_a_frame_that_is_not_orthonormal(self):
        """The down cores of the group both, so that they stay tied."""
        for k, modes in [(0, [0, 2]), (0, [1]), (1, [1]), (2, [1]), (3, [1])]:
            with self.subTest(family='DULR'[k], modes=str(modes)):
                self.assert_refused(self.calls(self.with_core(k, modes, 1.1), self.masks))

    def test_down_cores_that_are_not_tied(self):
        """One has the other sign: still orthonormal."""
        self.assert_refused(self.calls(self.with_core(0, [2], -1.0), self.masks))

    def test_the_companion_of_another_point(self):
        """At the same frame, with another center in one element of the stack."""
        H = self.p.centers[1].copy()
        H[2, 1] *= 2.0
        other = geometry().shared_frame_data(POINT(self.p.frame, (self.p.centers[0], H)), self.masks)
        self.assert_refused(self.calls(self.p, self.masks, shared_data=other), names='shared_data')

    def test_the_companion_of_another_geometry(self):
        """Made for other groups, or by the ragged layer: in every mode."""
        for case, other in [('groups', geometry((0, 1, 2)).shared_frame_data(self.p, self.masks)),
                            ('layer', dataclasses.replace(geometry().shared_frame_data(self.p, self.masks), layout='ragged'))]:
            with self.subTest(case=case):
                self.assert_refused(self.calls(self.p, self.masks, shared_data=other), names='shared_data', in_unsafe_mode=True)

    def test_groups_that_cannot_share(self):
        """Down cores of a group with other real slots in one element of the stack, modes of different sizes, a label too few: in every mode."""
        down = self.masks.down_mask.copy()
        down[2, 1] = np.roll(down[2, 1], 1)
        same = ut3.UT3FrameMasks(self.masks.down_mask[[0, 0, 0]], *self.masks.data[1:])
        for case, masks, sharing in [('slots', ut3.UT3FrameMasks(down, *self.masks.data[1:]), SHARING), ('sizes', same, (0, 0, 1)), ('labels', self.masks, (0, 1))]:
            for name, call in self.calls(self.p, masks, sharing):
                with self.subTest(name, case=case):
                    self.assertRaises(ValueError, call)
                    with safety.unsafe():
                        self.assertRaises(ValueError, call)

    def test_masks_left_out(self):
        """That every slot is real is said with ``None``."""
        v = random_tied(self.rng, self.p, self.masks)
        z, z_masks = ref.random_t3(self.rng, SHAPE, (2,), r=9, legs=legs_of(self.masks))
        for name, call in [('retract', lambda: geometry().retract(self.p, v)), ('project_ambient', lambda: geometry().project_ambient(self.p, z, z_masks=z_masks)),
                           ('transport', lambda: geometry().transport(v, self.p, self.masks))]:
            with self.subTest(name), self.assertRaisesRegex(TypeError, 'masks'):
                call()

    def test_a_vector_at_another_frame(self):
        """``retract`` in safe mode: an up core of the frame of ``v`` has the other sign."""
        v = VECTOR(self.with_core(1, [0], -1.0).frame, random_tied(self.rng, self.p, self.masks).coordinates)
        self.assert_refused([('retract', lambda: geometry().retract(self.p, v, self.masks))])

    def test_covectors(self):
        """``retract`` and ``transport`` of a covector, which has no tensor."""
        g = ref.random_tangent(self.rng, self.p.frame, self.masks, cls=ut3.UT3CotangentSupercores)
        for name, call in [('retract', lambda: geometry().retract(self.p, g, self.masks)),
                           ('transport', lambda: geometry().transport(g, self.p, self.masks, self.masks))]:
            with self.subTest(name), self.assertRaisesRegex(TypeError, name):
                call()

    def test_legs_that_do_not_fit(self):
        """An open leg of the operand with other real slots than the point's, in one element of the stack: in every mode."""
        for end in (0, 1):
            legs = [leg.copy() for leg in legs_of(self.masks)]
            legs[end][1] = np.roll(legs[end][1], 1)
            z, z_masks = ref.random_t3(self.rng, SHAPE, (2,), r=9, legs=legs)
            frame, v_masks = ref.random_frame(self.rng, SHAPE, (2,), rL=8, rR=9, legs=legs)
            v = ref.random_tangent(self.rng, frame, v_masks)
            with self.subTest(end=end):
                self.assert_refused([('project_ambient', lambda: geometry().project_ambient(self.p, z, self.masks, z_masks)),
                                     ('transport', lambda: geometry().transport(v, self.p, v_masks, self.masks))], in_unsafe_mode=True)


if __name__ == '__main__':
    unittest.main()
