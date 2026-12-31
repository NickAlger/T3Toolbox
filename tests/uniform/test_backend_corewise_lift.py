# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""A tangent vector as a change of the cores of its point: the lift ``utv_corewise_lift``, its transpose, the matrices it multiplies by, and the frame
``(B, G, G, G)`` at which a change of the cores is a tangent vector.

A point has an orthonormal frame ``(D, U, L, R)`` and centers ``(Vc, Hc)``. Its tensor is the chain of the cores ``D[0], ..., D[d-1]`` and
``L[0], ..., L[d-2], Hc[d-1]``. The centers are products::

    Hc[i] = U[i] S[i]     S[i] = U[i] and Hc[i], contracted over their two bonds:            (up edge) x (down edge)
    Hc[i] = L[i] T[i]     T[i] = L[i] and Hc[i], contracted over left bond and Tucker edge:  (left bond i+1) x (right bond i+1),   i < d-1

The lift takes the coordinates ``(V, H)`` of a tangent vector to a change ``(dB, dG)`` of those cores whose derivative is the same tensor::

    dB[i] = S[i]^+ V[i]        dG[i] = H[i] T[i]^+   for i < d-1        dG[d-1] = H[d-1]

With a damping ``eps`` the pseudo-inverse ``M^+`` becomes ``(M^T M + eps^2)^-1 M^T``. At a point whose down cores are equal within groups of modes, a group has
one ``dB = M_g^+ V_g``, where ``M_g`` is the ``S[i]`` of the group on top of each other, and ``V_g`` the ``V[i]``.

Tensors have their boundary legs open, ``(leg, N_0, ..., N_{d-1}, leg)``.
"""
import dataclasses
import unittest

import numpy as np

import _uniform_reference as ref
import t3toolbox.uniform as ut3
from _uniform_reference import assert_close
from t3toolbox.backend.algebra.fv_operations import LiftFactors
from t3toolbox.backend.algebra.sharing import SharedFrameData
from t3toolbox.backend.algebra.ufv_conversions import ut3_corewise_frame, ut3_corewise_frame_masks
from t3toolbox.backend.algebra.ufv_operations import ufv_lift_factors, ufv_tied_lift_factors
from t3toolbox.backend.algebra.utv_operations import utv_corewise_lift, utv_corewise_lift_transpose

# Two stack elements, one in each column. In the first, up edge 0 has a lower rank (2) than down edge 0 (3), and right bond 2 (2) than left bond 2 (4).
SLACK = dict(stack=(2,), tucker_ranks=np.array([[3, 4], [2, 3], [1, 2]]), tt_ranks=np.array([[1, 2], [2, 3], [4, 4], [2, 3]]))
POINTS = {                                                              # name: K, the point
    'no stack':                        ((), dict()),
    'two axes of K, no C':             ((2, 3), dict()),
    'K and C, ranks not minimal':      ((3,), SLACK),
    'the left chain is wider':         ((2, 3), dict(extra=(0, 1, 3, 1), stack=(2,))),
    'rL = rR, two axes of C':          ((), dict(extra=(1, 0, 3, 3), stack=(2, 3))),
    'one mode':                        ((3,), dict(shape=(5,), extra=(0, 1, 3, 1), stack=(2,), tucker_ranks=3)),
    'a bond of rank 0 in one element': ((), dict(stack=(2,), tt_ranks=np.array([[2, 2], [3, 3], [0, 3], [3, 3]]))),
    'from Tucker ranks above the modes': ((3,), dict(shape=(2, 5, 6), tucker_ranks=(3, 2, 3))),
}
# Modes 0 and 2 have one factor. In the first stack element up edge 0 has rank 2, and the group has 3 levels.
PAIR = dict(shape=(5, 4, 5), stack=(2,), tucker_ranks=np.array([[3, 3], [2, 3], [3, 3]]), tt_ranks=np.array([[1, 2], [2, 3], [3, 3], [2, 3]]))
ONE_PAIR = dict(shape=(5, 4, 5), tucker_ranks=(3, 2, 3), tt_ranks=(1, 2, 3, 2))                       # the first of the two
SHARED = {                                                              # name: K, the groups, the point
    'no stack':                        ((), ((0, 2), (1,)), ONE_PAIR),
    'two axes of K, no C':             ((2, 3), ((0, 2), (1,)), ONE_PAIR),
    'no K':                            ((), ((0, 2), (1,)), PAIR),
    'a mode alone, K and C':           ((3,), ((0, 2), (1,)), PAIR),
    'two groups, two axes of C':       ((2,), ((0, 2, 4), (1, 3)), dict(shape=(3, 2, 3, 2, 3), stack=(2, 3), n=3, r=4)),
    'from Tucker ranks above the modes': ((3,), ((0, 2), (1,)), dict(shape=(2, 5, 2), tucker_ranks=(3, 2, 3), tt_ranks=(2, 3, 3, 2))),
}


# --------------------------------------------------------------------------------------------------
# Points, and the matrices S and T
# --------------------------------------------------------------------------------------------------
def random_point(rng, shape=(4, 5, 6), stack=(), groups=(), extra=(1, 0, 1, 3), scale=1.0, **options):
    """The point ``(p, masks)`` of a random T3 times ``scale``, whose Tucker factors are equal within ``groups``. The slots of its down, up, left and right
    edges are then put in another order, each with ``extra`` slots before them that are not real: there are gaps, junk, and different widths."""
    label = {i: g for g, group in enumerate(groups) for i in group}
    x, x_masks = ref.tied(*ref.random_t3(rng, shape, stack, junk=1.0, **options), [label.get(i, -1 - i) for i in range(len(shape))])
    p, masks = ut3.orthogonal_representations(ut3.UT3Supercores(x.tucker_supercore, scale * x.tt_supercore, shape), x_masks)
    slots = [np.append(np.zeros(k, dtype=int), rng.permutation(mask.shape[-1])) for k, mask in zip(extra, masks.data)]
    masks = ut3.UT3FrameMasks(*(mask[..., order] & (np.arange(len(order)) >= k) for k, mask, order in zip(extra, masks.data, slots)))
    (down, up, left, right), modes = slots, np.arange(p.frame.N)
    pick = lambda A, *axes: A[(..., *np.ix_(*axes))]
    (D, U, L, R), (V, H) = p.frame.supercores, p.centers
    arrays = (pick(D, down, modes), pick(U, left, up, right), pick(L, left, down, left), pick(R, right, down, right),
              pick(V, up, modes), pick(H, left, down, right))
    real = ref.frame_real_slots(shape, len(modes), masks) + ref.coordinate_real_slots(shape, len(modes), masks)
    arrays = [np.where(where, A, 1e3 * rng.standard_normal(A.shape)) for A, where in zip(arrays, real)]
    return ut3.UT3BasePointSupercores(ut3.UT3FrameSupercores(*arrays[:4], shape), tuple(arrays[4:])), masks


def low_rank_point(rng, size):
    """A point whose three modes share a factor, and whose cores are products of random positive vectors, times ``size``. The edges have room for ranks above
    one, and hold rounding there."""
    x, masks = ref.random_t3(rng, (5, 5, 5), (2,), n=3, r=4, tucker_ranks=2, tt_ranks=[2, 3, 3, 2], junk=1.0)
    b, m, left, right = (rng.uniform(1.0, 2.0, (3, 2, k)) for k in (x.n, x.N, x.r, x.r))
    B, G = size * np.einsum('icn,icN->icnN', b, m), np.einsum('ica,icn,icb->icanb', left, b, right)
    return ut3.orthogonal_representations(*ref.tied(ut3.UT3Supercores(B, G, x.shape), masks, (0, 0, 0)))


def point_with_small_singular_values(rng, edges):
    """A point whose three modes share a factor, with two slots at each edge. At the ``edges``, 'Tucker' or 'bonds', the second slot has size 1e-4 next to the
    first, and so has the second singular value: of the ``S[i]`` alone and on top of each other, or of the ``T[i]``."""
    x, masks = ref.tied(*ref.random_t3(rng, (5, 5, 5), (2,), n=2, r=2, tucker_ranks=2, tt_ranks=2), (0, 0, 0))
    size = np.array([1.0, 1e-4])
    G = x.tt_supercore * (size[:, None] if edges == 'Tucker' else size)
    return ut3.orthogonal_representations(ut3.UT3Supercores(x.tucker_supercore, G, x.shape), masks)


def cores_of(p, masks):
    """The cores ``D`` and ``L[0], ..., L[d-2], Hc[d-1]`` as a T3 with its masks. Its bonds have one width, the larger of ``rL`` and ``rR``."""
    (D, _, L, _), Hc, C = p.frame.supercores, p.centers[1], p.frame.stack_shape
    rL, rR = p.frame.rL, p.frame.rR
    G = np.zeros((p.d,) + C + (max(rL, rR), p.frame.nD, max(rL, rR)))
    G[:-1, ..., :rL, :, :rL], G[-1, ..., :rL, :, :rR] = L[:-1], Hc[-1]
    mr = np.zeros((p.d + 1,) + C + (max(rL, rR),), dtype=bool)
    mr[:-1, ..., :rL], mr[-1, ..., :rR] = masks.frame_left_mask[:-1], masks.frame_right_mask[-1]
    return ut3.UT3Supercores(D, G, p.shape), ut3.UT3Masks(masks.down_mask, mr)


def dense_point(p, masks, c=()):
    return ref.dense_element(*cores_of(p, masks), c, 'open', 'open')


def S_and_T(p, masks, c=()):
    """The matrices ``S[0], ..., S[d-1]`` and ``T[0], ..., T[d-2]`` of stack element ``c``."""
    _, U, L, _ = ref.frame_blocks(p.frame, masks, c)
    _, Hc = ref.coordinate_blocks(p, masks, c)
    return [np.einsum('aub,anb->un', u, h) for u, h in zip(U, Hc)], [np.einsum('anb,anc->bc', l, h) for l, h in zip(L[:-1], Hc)]


def reciprocal(s, eps, rcond=1e-10):
    """``s / (s^2 + eps^2)``, and 0 where ``s`` is at most ``rcond`` times the largest."""
    keep = s > rcond * s.max(initial=0.0)
    return np.where(keep, s / np.where(keep, s ** 2 + eps ** 2, 1.0), 0.0)


def damped_inverse(M, eps, rcond=1e-10):
    """``(M^T M + eps^2)^-1 M^T`` on the singular vectors that ``rcond`` keeps, and 0 on the others. With ``eps = 0`` the pseudo-inverse."""
    P, s, Qt = np.linalg.svd(M, full_matrices=False)
    return Qt.T @ (reciprocal(s, eps, rcond)[:, None] * P.T)


# --------------------------------------------------------------------------------------------------
# What the lift is given, by the definition, with junk wherever a slot is not real
# --------------------------------------------------------------------------------------------------
def companion(rng, p, masks, groups):
    """The SVD ``M_g = P diag(s) Q^T`` of each group of two modes or more: its first ``min(M_g.shape)`` levels are real."""
    C, nU, nD = p.frame.stack_shape, p.frame.nU, p.frame.nD
    groups_of_many = [group for group in groups if len(group) > 1]
    svds = []
    for group in groups_of_many:
        rows = len(group) * nU
        q = min(rows, nD)
        P, s, Qt = (1e3 * rng.standard_normal(C + core) for core in [(rows, q), (q,), (q, nD)])
        for c in np.ndindex(*C):
            P_c, s_c, Qt_c = np.linalg.svd(np.concatenate([S_and_T(p, masks, c)[0][i] for i in group]), full_matrices=False)
            k = np.arange(len(s_c))
            P[c][np.ix_(np.concatenate([masks.up_mask[(i,) + c] for i in group]), k)] = P_c
            s[c][k] = s_c
            Qt[c][np.ix_(k, masks.down_mask[(group[0],) + c])] = Qt_c
        svds.append((P, s, Qt))
    splits = tuple(tuple(j * nU for j in range(len(group) + 1)) for group in groups_of_many)
    centers = tuple(tuple(p.centers[1][i] for i in group) for group in groups_of_many)
    return SharedFrameData(groups, splits, centers, *(tuple(arrays) for arrays in zip(*svds)), layout='uniform')


def lift_factors(rng, p, masks, eps=0.0, groups=()):
    """What the lift multiplies by. With ``groups``, a filter ``s / (s^2 + eps^2)`` for each group, which is 0 at a level that is not real."""
    C, d, junk = p.frame.stack_shape, p.d, lambda *shape: 1e3 * rng.standard_normal(shape)
    P, Q = junk(d, *C, p.frame.nD, p.frame.nU), junk(d, *C, p.frame.rR, max(p.frame.rL, p.frame.rR))
    mD, mU, mL, mR = masks.data
    tied_modes = [i for group in groups for i in group if len(group) > 1]
    shared_data = companion(rng, p, masks, groups) if tied_modes else None
    filters = tuple(np.zeros_like(s) for s in shared_data.svd_s) if tied_modes else ()
    for c in np.ndindex(*C):
        S, T = S_and_T(p, masks, c)
        for i in range(d):
            if i not in tied_modes:                                     # a tied mode has no use for its own
                P[(i,) + c][np.ix_(mD[(i,) + c], mU[(i,) + c])] = damped_inverse(S[i], eps)
            left, right = (mL if i < d - 1 else mR)[(i + 1,) + c], mR[(i + 1,) + c]
            Q[(i,) + c][np.ix_(right, left)] = damped_inverse(T[i], eps) if i < d - 1 else np.eye(right.sum())
        for f, group in zip(filters, [g for g in groups if len(g) > 1]):
            s = np.linalg.svd(np.concatenate([S[i] for i in group]), compute_uv=False)
            f[c][:len(s)] = reciprocal(s, eps)
    bond_svals = junk(d - 1, *C, min(p.frame.rL, p.frame.rR))           # of these the lift reads the width alone, and of the Tucker ones nothing
    return LiftFactors(P, Q, None, bond_svals, np.full(C, eps), shared_data, filters)


# --------------------------------------------------------------------------------------------------
# Changes of the cores
# --------------------------------------------------------------------------------------------------
def change_blocks(change, p, masks, s):
    """The arrays ``(dB, dG)`` at place ``s`` of their stack ``K + C``, without their padding."""
    _, m = cores_of(p, masks)
    c = s[len(s) - len(p.frame.stack_shape):]
    mn, mr = (mask[(slice(None),) + c] for mask in m.data)
    dB, dG = change
    return [dB[(i,) + s][mn[i], :N] for i, N in enumerate(p.shape)], [dG[(i,) + s][np.ix_(mr[i], mn[i], mr[i + 1])] for i in range(p.d)]


def derivative(B, G, dB, dG):
    """The derivative of the chain of ``B`` and ``G`` along ``(dB, dG)``: the sum of the chains with one core replaced."""
    return sum(ref.chain(B[:j] + [dB[j]] + B[j + 1:], G) + ref.chain(B, G[:j] + [dG[j]] + G[j + 1:]) for j in range(len(B)))


def assert_lifts(change, v, p, masks):
    """The derivative of the point's tensor along the change of its cores is the tensor of ``v``, at each place of the stack ``K + C``."""
    assert [A.shape[1:-k] for A, k in zip(change, (2, 3))] == [v.stack_shape] * 2
    for s in np.ndindex(*v.stack_shape):
        cores = ref.real_blocks(*cores_of(p, masks), s[len(s) - len(p.frame.stack_shape):])
        T = ref.dense_tangent_element(v, masks, s, 'open', 'open')
        assert_close(derivative(*cores, *change_blocks(change, p, masks, s)), T, scale=np.abs(T).max() or 1.0)


def misfits(p, masks, factors, coordinates):
    """``name, (coordinates, factors, shape, masks)``: arguments of the lift or of its transpose with one of them, or one part of it, of another size."""
    (A, B), shape, data = coordinates, p.shape, masks.data
    P, Q = factors.tucker_pinvs, factors.bond_pinvs
    for name, given in [('N below a mode size', (A[..., :max(shape) - 1], B)), ('the Tucker width', (A[..., 1:, :], B)), ('the left width', (A, B[..., 1:, :, :])),
                        ('the width between', (A, B[..., 1:, :])), ('the stack C', (A[..., :1, :, :], B[..., :1, :, :, :])), ('d', (A[1:], B[1:]))]:
        yield name, (given, factors, shape, data)
    for name, given in [('the stack of P', (P[:, :1], Q)), ('the rows of P', (P[..., 1:, :], Q)), ('the columns of P', (P[..., 1:], Q)),
                        ('the stack of Q', (P, Q[:, :1])), ('the rows of Q', (P, Q[..., 1:, :])), ('d of Q', (P, Q[1:]))]:
        yield name, (coordinates, dataclasses.replace(factors, tucker_pinvs=given[0], bond_pinvs=given[1]), shape, data)
    yield 'd of shape', (coordinates, factors, shape[1:], data)
    for k, name in enumerate(('down', 'up', 'left', 'right')):
        yield name + ' mask', (coordinates, factors, shape, data[:k] + (data[k][..., 1:],) + data[k + 1:])


def random_change(rng, p, masks, K):
    """A covector ``(dB, dG)`` in the layout of the cores, with junk in its padding."""
    return ref.random_corewise_vector(rng, *cores_of(p, masks), K, ut3.UT3CorewiseCotangentSupercores).coordinates


# --------------------------------------------------------------------------------------------------
# The tests
# --------------------------------------------------------------------------------------------------
class LiftCase(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)


class TestUtvCorewiseLift(LiftCase):
    def test_definition(self):
        """The derivative along ``(dB, dG)`` is the tensor of ``(V, H)``, for coordinates that are not gauged. It is because ``S[i] S[i]^+`` and
        ``T[i]^+ T[i]`` are identities: the up and the right ranks of these frames are the ranks of ``S[i]`` and ``T[i]``."""
        down, up, left, right = (mask.sum(axis=-1) for mask in random_point(self.rng, **SLACK)[1].data)
        self.assertTrue(np.any(up < down) and np.any(right[1:-1] < left[1:-1]))
        for name, (K, options) in POINTS.items():
            with self.subTest(name):
                p, masks = random_point(self.rng, **options)
                v = ref.random_tangent(self.rng, p.frame, masks, K)
                assert_lifts(utv_corewise_lift(v.coordinates, lift_factors(self.rng, p, masks), p.shape, masks.data), v, p, masks)

    def test_tied(self):
        """At a point with shared factors, a vector that comes from one change ``E`` of the factor, ``V[i] = S[i] E`` in the group, lifts to one ``dB``
        for the group with the same derivative, since ``M_g M_g^+ M_g E = M_g E``."""
        for name, (K, groups, options) in SHARED.items():
            with self.subTest(name):
                p, masks = random_point(self.rng, groups=groups, **options)
                v = ref.random_tangent(self.rng, p.frame, masks, K)
                for s in np.ndindex(*v.stack_shape):
                    c = s[len(K):]
                    S, _ = S_and_T(p, masks, c)
                    for group in [g for g in groups if len(g) > 1]:
                        E = self.rng.standard_normal((S[group[0]].shape[1], p.shape[group[0]]))
                        for i in group:
                            v.tucker_coordinates[(i,) + s][masks.up_mask[(i,) + c], :p.shape[i]] = S[i] @ E
                change = utv_corewise_lift(v.coordinates, lift_factors(self.rng, p, masks, 0.0, groups), p.shape, masks.data)
                assert_lifts(change, v, p, masks)
                for s in np.ndindex(*v.stack_shape):
                    dB, _ = change_blocks(change, p, masks, s)
                    for group in groups:
                        for i in group:
                            assert_close(dB[i], dB[group[0]])

    def test_tied_least_squares(self):
        """For any ``V`` and a damping, the ``dB`` of a group solves ``(M_g^T M_g + eps^2) dB = M_g^T V_g``."""
        eps = 0.7
        for name, (K, groups, options) in SHARED.items():
            with self.subTest(name):
                p, masks = random_point(self.rng, groups=groups, **options)
                v = ref.random_tangent(self.rng, p.frame, masks, K)
                change = utv_corewise_lift(v.coordinates, lift_factors(self.rng, p, masks, eps, groups), p.shape, masks.data)
                for s in np.ndindex(*v.stack_shape):
                    dB, _ = change_blocks(change, p, masks, s)
                    S, _ = S_and_T(p, masks, s[len(K):])
                    V, _ = ref.coordinate_blocks(v, masks, s)
                    for group in [g for g in groups if len(g) > 1]:
                        M, V_g = (np.concatenate([A[i] for i in group]) for A in (S, V))
                        for i in group:
                            assert_close(M.T @ (M @ dB[i]) + eps ** 2 * dB[i], M.T @ V_g)

    def test_refuses_what_does_not_fit(self):
        p, masks = random_point(self.rng, stack=(2,), extra=(0, 1, 3, 1))
        v = ref.random_tangent(self.rng, p.frame, masks, (3,))
        for name, args in misfits(p, masks, lift_factors(self.rng, p, masks), v.coordinates):
            with self.subTest(name), self.assertRaisesRegex(ValueError, 'utv_corewise_lift'):
                utv_corewise_lift(*args)

    def test_refuses_another_companion(self):
        assert_refuses_another_companion(self, utv_corewise_lift, lambda p, masks: ref.random_tangent(self.rng, p.frame, masks).coordinates)


class TestUtvCorewiseLiftTranspose(LiftCase):
    def assert_adjoint(self, p, masks, K, factors):
        """``<lift(v), y> = <v, transpose(y)>``, the sums over the real entries, at each place of the stack ``K + C``."""
        v, y = ref.random_tangent(self.rng, p.frame, masks, K), random_change(self.rng, p, masks, K)
        lifted = utv_corewise_lift(v.coordinates, factors, p.shape, masks.data)
        w = ut3.UT3CotangentSupercores(p.frame, utv_corewise_lift_transpose(y, factors, p.shape, masks.data))
        self.assertEqual(w.stack_shape, v.stack_shape)
        dot = lambda a, b: sum(np.sum(a_i * b_i) for a_part, b_part in zip(a, b) for a_i, b_i in zip(a_part, b_part))
        size = lambda a: np.sqrt(dot(a, a))
        for s in np.ndindex(*v.stack_shape):
            (Lv, y_s), (v_s, w_s) = (change_blocks(a, p, masks, s) for a in (lifted, y)), (ref.coordinate_blocks(a, masks, s) for a in (v, w))
            assert_close(dot(Lv, y_s), dot(v_s, w_s), scale=size(Lv) * size(y_s) or 1.0)

    def test_adjoint(self):
        """It is the adjoint of the lift, with and without damping."""
        for name, (K, options) in POINTS.items():
            for eps in (0.0, 0.7):
                with self.subTest(name, eps=eps):
                    p, masks = random_point(self.rng, **options)
                    self.assert_adjoint(p, masks, K, lift_factors(self.rng, p, masks, eps))

    def test_adjoint_of_the_tied_lift(self):
        for name, (K, groups, options) in SHARED.items():
            with self.subTest(name):
                p, masks = random_point(self.rng, groups=groups, **options)
                self.assert_adjoint(p, masks, K, lift_factors(self.rng, p, masks, 0.7, groups))

    def test_refuses_what_does_not_fit(self):
        for wider, extra in [('left', (0, 1, 3, 1)), ('right', (0, 1, 1, 3))]:
            p, masks = random_point(self.rng, stack=(2,), extra=extra)
            self.assertNotEqual(p.frame.rL, p.frame.rR)
            for name, args in misfits(p, masks, lift_factors(self.rng, p, masks), random_change(self.rng, p, masks, (3,))):
                with self.subTest(name, wider=wider), self.assertRaisesRegex(ValueError, 'utv_corewise_lift_transpose'):
                    utv_corewise_lift_transpose(*args)

    def test_refuses_another_companion(self):
        assert_refuses_another_companion(self, utv_corewise_lift_transpose, lambda p, masks: random_change(self.rng, p, masks, ()))


def assert_refuses_another_companion(test, function, random_input):
    """The companion of a frame with another width of the up edges, and a group without its filter."""
    _, groups, options = SHARED['a mode alone, K and C']
    p, masks = random_point(test.rng, groups=groups, **options)
    factors = lift_factors(test.rng, p, masks, 0.0, groups)
    wider = dataclasses.replace(factors.shared_data, row_splits=tuple(tuple(k + j for j, k in enumerate(splits)) for splits in factors.shared_data.row_splits))
    for name, given in [('another width', dataclasses.replace(factors, shared_data=wider)), ('no filter', dataclasses.replace(factors, tied_filters=()))]:
        with test.subTest(name), test.assertRaises(ValueError):
            function(random_input(p, masks), given, p.shape, masks.data)


class TestUfvLiftFactors(LiftCase):
    def assert_factors(self, factors, p, masks, damping, rcond=1e-10):
        """The matrices are the damped inverses of ``S[i]`` and ``T[i]``, and the identity on the right leg. ``eps`` is ``damping`` times the norm of the
        tensor of the point."""
        C, mD, mU, mL, mR = p.frame.stack_shape, *masks.data
        self.assertEqual(factors.tucker_pinvs.shape, (p.d,) + C + (p.frame.nD, p.frame.nU))
        self.assertEqual(factors.bond_pinvs.shape, (p.d,) + C + (p.frame.rR, max(p.frame.rL, p.frame.rR)))
        self.assertEqual(np.shape(factors.eps), C)
        for c in np.ndindex(*C):
            eps = np.broadcast_to(damping, C)[c] * np.linalg.norm(dense_point(p, masks, c))
            assert_close(factors.eps[c], eps, scale=eps or 1.0)
            S, T = S_and_T(p, masks, c)
            for i in range(p.d):
                expected = damped_inverse(S[i], eps, rcond)
                assert_close(factors.tucker_pinvs[(i,) + c][np.ix_(mD[(i,) + c], mU[(i,) + c])], expected, scale=np.abs(expected).max(initial=0.0) or 1.0)
                last, right = i == p.d - 1, mR[(i + 1,) + c]
                expected = np.eye(right.sum()) if last else damped_inverse(T[i], eps, rcond)
                actual = factors.bond_pinvs[(i,) + c][np.ix_(right, right if last else mL[(i + 1,) + c])]
                assert_close(actual, expected, scale=np.abs(expected).max(initial=0.0) or 1.0)

    def test_definition(self):
        """With no damping, one for all, and one for each stack element, which is relative to the norm of the tensor."""
        for name, (_, options) in POINTS.items():
            p, masks = random_point(self.rng, scale=3.0, **options)
            for kind, damping in [('none', 0.0), ('one', 0.1), ('one for each', self.rng.uniform(0.05, 0.5, p.frame.stack_shape))]:
                with self.subTest(name, damping=kind):
                    self.assert_factors(ufv_lift_factors(p.frame.supercores, p.centers, p.shape, masks.data, damping), p, masks, damping)

    def test_singular_values(self):
        """They are the singular values of the tensor at its modes and at its inner bonds, as many as the real ranks of the edge allow, and those that
        ``rcond`` counts as zero in the inverses are among them."""
        for name, (_, options) in POINTS.items():
            with self.subTest(name):
                p, masks = random_point(self.rng, **options)
                factors = ufv_lift_factors(p.frame.supercores, p.centers, p.shape, masks.data, 0.1, rcond=0.9)
                self.assertEqual((len(factors.tucker_svals), len(factors.bond_svals)), (p.d, p.d - 1))
                for c in np.ndindex(*p.frame.stack_shape):
                    at_modes, at_bonds = ref.edge_singular_values(dense_point(p, masks, c))
                    S, T = S_and_T(p, masks, c)
                    for actual, sigma, M in [*zip(factors.tucker_svals, at_modes, S), *zip(factors.bond_svals, at_bonds[1:], T)]:
                        assert_close(actual[c][:min(M.shape)], sigma[:min(M.shape)], scale=sigma[0] or 1.0)

    def test_rcond(self):
        """Singular values up to ``rcond`` times the largest of their matrix count as zero."""
        p, masks = random_point(self.rng, stack=(2,), n=4, tucker_ranks=3, tt_ranks=[2, 4, 4, 3])
        ratios = [s[1:] / s[0] for c in range(2) for M in sum(S_and_T(p, masks, (c,)), []) for s in [np.linalg.svd(M, compute_uv=False)]]
        self.assertTrue(0 < np.sum(np.concatenate(ratios) < 0.3) < np.concatenate(ratios).size)          # it drops some and keeps some
        for damping in (0.0, 0.1):
            with self.subTest(damping=damping):
                factors = ufv_lift_factors(p.frame.supercores, p.centers, p.shape, masks.data, damping, rcond=0.3)
                self.assert_factors(factors, p, masks, damping, rcond=0.3)

    def test_a_point_of_lower_rank_than_its_cores(self):
        """By default singular values at the level of rounding count as zero, so without damping it is the pseudo-inverse; at the zero tensor it is zero."""
        for name, size in [('a tensor of rank one', 1.0), ('zero', 0.0)]:
            with self.subTest(name):
                p, masks = low_rank_point(self.rng, size)
                self.assert_factors(ufv_lift_factors(p.frame.supercores, p.centers, p.shape, masks.data, 0.0), p, masks, 0.0)

    def test_small_singular_values_are_kept(self):
        """By default those of size 1e-4 next to the largest, far above rounding, are inverted."""
        for k, edges in enumerate(('Tucker', 'bonds')):
            with self.subTest(edges):
                p, masks = point_with_small_singular_values(self.rng, edges)
                values = [np.linalg.svd(M, compute_uv=False) for c in range(2) for M in S_and_T(p, masks, (c,))[k]]
                self.assertTrue(1e-9 < min(s[1] / s[0] for s in values) < 1e-3)
                self.assert_factors(ufv_lift_factors(p.frame.supercores, p.centers, p.shape, masks.data, 0.0), p, masks, 0.0)

    def test_refuses_what_does_not_fit(self):
        p, masks = random_point(self.rng, stack=(2,))
        assert_refuses_misfits(self, 'ufv_lift_factors', p, masks, lambda *args: ufv_lift_factors(*args, 0.1))

    def test_refuses_a_negative_damping(self):
        """As a number and as an array, and of one stack element alone."""
        for C, damping in [((), -0.1), ((), np.array(-0.1)), ((2,), -0.1), ((2,), np.array([0.1, -0.1]))]:
            p, masks = random_point(self.rng, stack=C)
            with self.subTest(C=C, damping=str(damping)), self.assertRaisesRegex(ValueError, 'ufv_lift_factors: curvature_damping'):
                ufv_lift_factors(p.frame.supercores, p.centers, p.shape, masks.data, damping)

    def test_refuses_a_damping_of_another_shape(self):
        """It is one number, or one for each stack element; what numpy would broadcast is refused."""
        for C, shape in [((), (1,)), ((2,), (1,)), ((2,), (3,))]:
            p, masks = random_point(self.rng, stack=C)
            with self.subTest(C=C, shape=shape), self.assertRaisesRegex(ValueError, 'ufv_lift_factors: curvature_damping'):
                ufv_lift_factors(p.frame.supercores, p.centers, p.shape, masks.data, np.full(shape, 0.1))


def assert_refuses_misfits(test, name_of_function, p, masks, call):
    (D, U, L, R), (Vc, Hc), shape, data = p.frame.supercores, p.centers, p.shape, masks.data
    frame, centers = (D, U, L, R), (Vc, Hc)
    for name, args in [('N of D', ((D[..., 1:], U, L, R), centers, shape, data)), ('nU of U', ((D, U[..., 1:, :], L, R), centers, shape, data)),
                       ('nD of L', ((D, U, L[..., 1:, :], R), centers, shape, data)), ('rR of R', ((D, U, L, R[..., 1:]), centers, shape, data)),
                       ('the stack of the centers', (frame, (Vc[:, :1], Hc[:, :1]), shape, data)), ('nD of Hc', (frame, (Vc, Hc[..., 1:, :]), shape, data)),
                       ('d of shape', (frame, centers, shape[1:], data)),
                       *((leg + ' mask', (frame, centers, shape, data[:k] + (data[k][..., 1:],) + data[k + 1:]))
                         for k, leg in enumerate(('down', 'up', 'left', 'right')))]:
        with test.subTest(name), test.assertRaisesRegex(ValueError, name_of_function):
            call(*args)


class TestUfvTiedLiftFactors(LiftCase):
    def assert_filters(self, factors, p, masks, groups, damping, rcond=1e-10):
        """The filter of a group is ``s / (s^2 + eps^2)`` at the singular values ``s`` of the tensor's matricizations at the modes of the group, side by
        side, as many as ``M_g`` has. The levels past them must be zero: the lift adds up all levels, and what the companion holds there is junk."""
        groups = [group for group in groups if len(group) > 1]
        self.assertEqual(len(factors.tied_filters), len(groups))
        for c in np.ndindex(*p.frame.stack_shape):
            X = dense_point(p, masks, c)
            eps = np.broadcast_to(damping, p.frame.stack_shape)[c] * np.linalg.norm(X)
            at_modes, _ = ref.edge_singular_values(X, groups)
            for f, group in zip(factors.tied_filters, groups):
                k = min(masks.up_mask[(list(group),) + c].sum(), masks.down_mask[(group[0],) + c].sum())
                expected = np.zeros(f.shape[-1])
                expected[:k] = reciprocal(at_modes[group[0]][:k], eps, rcond)
                assert_close(f[c], expected, scale=np.abs(expected).max() or 1.0)

    def test_filters(self):
        """At each stack element and each group, with no damping, one for all, and one for each element."""
        down, up, _, _ = (mask.sum(axis=-1) for mask in random_point(self.rng, groups=((0, 2), (1,)), **PAIR)[1].data)
        self.assertTrue(np.any(up[0] < np.minimum(up[0] + up[2], down[0])))     # the first mode alone has fewer levels than its group
        for name, (_, groups, options) in SHARED.items():
            p, masks = random_point(self.rng, groups=groups, scale=3.0, **options)
            shared_data = companion(self.rng, p, masks, groups)
            for kind, damping in [('none', 0.0), ('one', 0.1), ('one for each', self.rng.uniform(0.05, 0.5, p.frame.stack_shape))]:
                with self.subTest(name, damping=kind):
                    factors = ufv_tied_lift_factors(p.frame.supercores, p.centers, p.shape, masks.data, damping, shared_data)
                    self.assert_filters(factors, p, masks, groups, damping)

    def test_rcond(self):
        """Singular values up to ``rcond`` times the largest of their group count as zero."""
        _, groups, options = SHARED['a mode alone, K and C']
        p, masks = random_point(self.rng, groups=groups, **{**options, 'tucker_ranks': 3})
        shared_data = companion(self.rng, p, masks, groups)
        rcond = np.mean([s[1] / s[0] for s in shared_data.svd_s[0]])            # between the ratios of the two stack elements
        factors = ufv_tied_lift_factors(p.frame.supercores, p.centers, p.shape, masks.data, 0.1, shared_data, rcond=rcond)
        self.assert_filters(factors, p, masks, groups, 0.1, rcond)

    def test_a_point_of_lower_rank_than_its_cores(self):
        """By default singular values at the level of rounding count as zero."""
        groups = ((0, 1, 2),)
        for name, size in [('a tensor of rank one', 1.0), ('zero', 0.0)]:
            with self.subTest(name):
                p, masks = low_rank_point(self.rng, size)
                shared_data = companion(self.rng, p, masks, groups)
                if size:                                                # there is rounding to drop, and it is not zero
                    self.assertTrue(np.all(shared_data.svd_s[0][:, 1] > 1e-25 * shared_data.svd_s[0][:, 0]))
                factors = ufv_tied_lift_factors(p.frame.supercores, p.centers, p.shape, masks.data, 0.0, shared_data)
                self.assert_filters(factors, p, masks, groups, 0.0)

    def test_small_singular_values_are_kept(self):
        """By default those of size 1e-4 next to the largest, far above rounding, are inverted."""
        groups = ((0, 1, 2),)
        p, masks = point_with_small_singular_values(self.rng, 'Tucker')
        shared_data = companion(self.rng, p, masks, groups)
        self.assertTrue(np.all(shared_data.svd_s[0][:, 1] < 1e-2 * shared_data.svd_s[0][:, 0]))
        factors = ufv_tied_lift_factors(p.frame.supercores, p.centers, p.shape, masks.data, 0.0, shared_data)
        self.assert_filters(factors, p, masks, groups, 0.0)

    def test_lift(self):
        """What it gives makes the lift that the definition makes: at the group, at a mode alone, and at the TT cores."""
        K, groups, options = SHARED['a mode alone, K and C']
        p, masks = random_point(self.rng, groups=groups, **options)
        v = ref.random_tangent(self.rng, p.frame, masks, K)
        damping = np.array([0.1, 0.3])
        factors = ufv_tied_lift_factors(p.frame.supercores, p.centers, p.shape, masks.data, damping, companion(self.rng, p, masks, groups))
        change = utv_corewise_lift(v.coordinates, factors, p.shape, masks.data)
        for s in np.ndindex(*v.stack_shape):
            c = s[len(K):]
            eps = damping[c] * np.linalg.norm(dense_point(p, masks, c))
            S, T = S_and_T(p, masks, c)
            V, H = ref.coordinate_blocks(v, masks, s)
            dB, dG = change_blocks(change, p, masks, s)
            of_group = damped_inverse(np.concatenate([S[0], S[2]]), eps) @ np.concatenate([V[0], V[2]])
            for actual, expected in zip(dB + dG, [of_group, damped_inverse(S[1], eps) @ V[1], of_group,
                                                  *(H[i] @ damped_inverse(T[i], eps) for i in (0, 1)), H[2]]):
                assert_close(actual, expected)

    def test_refuses_what_does_not_fit(self):
        _, groups, options = SHARED['a mode alone, K and C']
        p, masks = random_point(self.rng, groups=groups, **options)
        shared_data = companion(self.rng, p, masks, groups)
        assert_refuses_misfits(self, 'ufv_tied_lift_factors', p, masks, lambda *args: ufv_tied_lift_factors(*args, 0.1, shared_data))

    def test_refuses_a_negative_damping(self):
        _, groups, options = SHARED['a mode alone, K and C']
        p, masks = random_point(self.rng, groups=groups, **options)
        shared_data = companion(self.rng, p, masks, groups)
        with self.assertRaisesRegex(ValueError, 'ufv_tied_lift_factors: curvature_damping'):
            ufv_tied_lift_factors(p.frame.supercores, p.centers, p.shape, masks.data, -0.1, shared_data)


class TestUt3CorewiseFrame(LiftCase):
    def test_definition(self):
        """At the frame ``(B, G, G, G)`` with its masks, the tangent vector with the coordinates ``(dB, dG)`` has the tensor of the derivative along the change
        ``(dB, dG)`` of the cores. The last left core and the first right core, which are in no tangent vector, are ``G`` too."""
        for shape, C, K in [((4, 5, 6), (), ()), ((4, 5, 6), (2, 3), (3,)), ((4,), (2,), ()), ((1, 2, 6), (2, 3), ())]:
            # the last: Tucker ranks above the modes
            with self.subTest(shape=shape, C=C, K=K):
                x, masks = ref.random_t3(self.rng, shape, C)
                frame = ut3.UT3FrameSupercores(*ut3_corewise_frame(x.supercores), shape)
                frame_masks = ut3.UT3FrameMasks(*ut3_corewise_frame_masks(masks.data))
                change = ref.random_corewise_vector(self.rng, x, masks, K)
                v = ut3.UT3TangentSupercores(frame, change.coordinates)
                for s in np.ndindex(*(K + C)):
                    c = s[len(K):]
                    (mn, mr), (B, G) = ref.element_masks(x, masks, c), ref.real_blocks(x, masks, c)
                    dB = [change.coordinates[0][(i,) + s][mn[i], :N] for i, N in enumerate(shape)]
                    dG = [change.coordinates[1][(i,) + s][np.ix_(mr[i], mn[i], mr[i + 1])] for i in range(x.d)]
                    assert_close(ref.dense_tangent_element(v, frame_masks, s, 'open', 'open'), derivative(B, G, dB, dG))
                    _, _, L, R = ref.frame_blocks(frame, frame_masks, c)
                    assert_close(L[-1], G[-1])
                    assert_close(R[0], G[0])

    def test_refuses_what_does_not_fit(self):
        x, _ = ref.random_t3(self.rng, stack=(2,))
        B, G = x.supercores
        for name, cores in [('d', (B[1:], G)), ('n', (B[..., 1:, :], G)), ('the stack', (B[:, :1], G)), ('one bond', (B, G[..., 1:]))]:
            with self.subTest(name), self.assertRaisesRegex(ValueError, 'ut3_corewise_frame'):
                ut3_corewise_frame(cores)


class TestUt3CorewiseFrameMasks(LiftCase):
    def test_definition(self):
        """The slots of the down and the up edges are those of the Tucker edges, and those of both chains, at all ``d + 1`` bonds, are those of the bonds."""
        for stack in [(), (2, 3)]:
            _, masks = ref.random_t3(self.rng, stack=stack)
            mn, mr = masks.data
            result = ut3_corewise_frame_masks(masks.data)
            self.assertEqual(len(result), 4)
            for mask, expected in zip(result, (mn, mn, mr, mr)):
                np.testing.assert_array_equal(mask, expected)

    def test_refuses_what_does_not_fit(self):
        """As many bonds as modes, and two stacks."""
        _, masks = ref.random_t3(self.rng, stack=(2,))
        mn, mr = masks.data
        for name, given in [('d', (mn, mr[1:])), ('the stack', (mn, mr[:, :1]))]:
            with self.subTest(name), self.assertRaisesRegex(ValueError, 'ut3_corewise_frame_masks'):
                ut3_corewise_frame_masks(given)


if __name__ == '__main__':
    unittest.main()
