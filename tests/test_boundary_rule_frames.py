"""The rule "each boundary leg open or of size 1" on the metric and the gauge, the squash of a frame, a base point and a
tangent, and cut and join, against dense ground truth (``docs/boundary_legs.md``).

The ground truth is written here with ``np.einsum`` on ragged, unstacked data and shares nothing with the library: the
tensor of a frame's network with its boundary legs as axes (:func:`_open_dense`), the frame map ``Phi`` from flat
coordinates to those tensors, the gauge conditions as a matrix ``A``, and from them the gauged representative (the
solution of ``Phi c' = Phi c, A c' = 0``), the orthogonal projection onto the gauged coordinates (``I - A^+ A``) and
the orthogonal projector onto the tangent space (the range of ``Phi``). Both layers; frames of open tensors with legs
above 1 and different at the two ends, a far size that shrinks, a leg open on one side only; stacks ``C`` and ``K``;
points of norm far from 1; on the uniform layer padded widths above the ranks, junk in the padding and boundary masks
whose real slots are not a prefix.
"""
import unittest

import numpy as np

import t3toolbox.tucker_tensor_train as t3
import t3toolbox.uniform_tucker_tensor_train as ut3
import t3toolbox.frame_variations_format as bvf
import t3toolbox.uniform_frame_variations_format as ubv
import t3toolbox.manifold as t3m
import t3toolbox.safety as safety
import t3toolbox.backend.algebra.ufv_masking as ufv_masking

OPEN = dict(left_boundary=None, right_boundary=None)
SCALE = 23.0                                                # the points' norms are far from 1
#     name                  shape        Tucker ranks  TT ranks      left open  right open
CASES = {'both open':     ((4, 5, 6),   (2, 3, 2),    (2, 3, 2, 3),  True,      True),
         'a far size shrinks': ((5, 6, 7), (3, 4, 1), (2, 3, 2, 5),  True,      True),    # rL[3] = 2 * 1 < rR[3] = 5
         'left open only': ((4, 5, 6),  (2, 3, 2),    (3, 3, 2, 2),  True,      False),
         'right open only': ((4, 5, 6), (2, 3, 2),    (2, 3, 2, 4),  False,     True),
         'a leg of size 2': ((4, 5, 6), (2, 3, 2),    (2, 3, 2, 1),  True,      False),   # the default fails on 2 alone
         'the mirror shrink': ((4, 5, 6), (1, 3, 2),  (5, 2, 3, 2),  True,      True)}    # rR[0] = 1 * 2 < rL[0] = 5


# ------------------------------------------------------------------------------------------------ ground truth by hand
def _open_dense(tucker, tt):
    """The tensor of the network ``G0 -- ... -- G(d-1)``, ``B_i`` below ``G_i``, its boundary legs as the first and
    the last axis."""
    out = np.eye(tt[0].shape[0])
    for B, G in zip(tucker, tt):
        out = np.einsum('...a,anb,nN->...Nb', out, G, B)
    return out


def _close(T, a, b):
    """``T`` (legs first and last) with each leg closed by its vector; ``None`` keeps a leg."""
    T = T if a is None else np.tensordot(a, T, axes=([0], [0]))
    return T if b is None else np.tensordot(T, b, axes=([-1], [0]))


def _shapes(frame):
    D, U, L, R = frame
    return ([(u.shape[1], dd.shape[1]) for u, dd in zip(U, D)],
            [(l.shape[0], dd.shape[0], r.shape[2]) for l, dd, r in zip(L, D, R)])


def _unflatten(frame, c):
    """Flat coordinates to ``(V, H)``."""
    out, k = [], 0
    for shapes in _shapes(frame):
        fam = []
        for s in shapes:
            n = int(np.prod(s))
            fam.append(c[k:k + n].reshape(s))
            k += n
        out.append(tuple(fam))
    return tuple(out)


def _flatten(coordinates):
    return np.concatenate([np.ravel(a) for fam in coordinates for a in fam])


def _phi(frame, c, a=None, b=None):
    """The tensor of flat coordinates ``c``: the sum of the ``2d`` slot terms, its legs open unless closed by ``a``,
    ``b``."""
    D, U, L, R = frame
    V, H = _unflatten(frame, c)
    d = len(D)
    T = sum(_open_dense(D[:i] + (V[i],) + D[i + 1:], L[:i] + (U[i],) + R[i + 1:]) for i in range(d))
    T = T + sum(_open_dense(D, L[:i] + (H[i],) + R[i + 1:]) for i in range(d))
    return _close(T, a, b)


def _n_coordinates(frame):
    return sum(int(np.prod(s)) for fam in _shapes(frame) for s in fam)


def _phi_matrix(frame, a=None, b=None):
    n = _n_coordinates(frame)
    return np.stack([_phi(frame, np.eye(n)[k], a, b).ravel() for k in range(n)], axis=1)


def _gauge_matrix(frame):
    """The gauge conditions on flat coordinates: ``D_i V_i^T = 0`` and ``L_i^T H_i = 0`` (``i < d - 1``)."""
    D, U, L, R = frame

    def conditions(c):
        V, H = _unflatten(frame, c)
        rows = [np.einsum('ao,bo->ab', D[i], V[i]).ravel() for i in range(len(D))]
        rows += [np.einsum('anj,ank->jk', L[i], H[i]).ravel() for i in range(len(D) - 1)]
        return np.concatenate(rows)

    n = _n_coordinates(frame)
    return np.stack([conditions(np.eye(n)[k]) for k in range(n)], axis=1)


def _gauged(frame, c):
    """The gauged representative of ``c``: ``Phi c' = Phi c`` and ``A c' = 0``."""
    P, A = _phi_matrix(frame), _gauge_matrix(frame)
    lhs = np.concatenate([P, A], axis=0)
    rhs = np.concatenate([P @ c, np.zeros(A.shape[0])])
    return np.linalg.lstsq(lhs, rhs, rcond=None)[0]


def _riesz(frame, c):
    """The orthogonal projection onto the gauged coordinates, ``I - A^+ A``."""
    A = _gauge_matrix(frame)
    return c - np.linalg.pinv(A) @ (A @ c)


def _projector(columns):
    """The orthogonal projector onto the span of the columns."""
    u, s, _ = np.linalg.svd(columns, full_matrices=False)
    Q = u[:, s > 1e-10 * s[0]]
    return Q @ Q.T


# ------------------------------------------------------------------------------------------------ inputs in two layers
def _point(shape, tucker, tt, stack=()):
    return SCALE * t3.TuckerTensorTrain.randn(shape, tucker, tt, stack_shape=stack)


def _boundaries(left_open, right_open):
    return dict(left_boundary=None if left_open else 'ones', right_boundary=None if right_open else 'ones')


def _gappy_uniform(x, rng):
    """``x`` packed wider than its ranks, its boundary legs' real slots moved off the prefix, junk in the padding."""
    u = ut3.UniformTuckerTensorTrain.from_t3(x, N=max(x.shape) + 1, n=max(x.tucker_ranks) + 1, r=max(x.tt_ranks) + 2)
    tk, tt = np.array(u.tucker_supercore), np.array(u.tt_supercore)
    tkm, ttm = np.array(u.masks.tucker_edge_mask), np.array(u.masks.tt_edge_mask)
    r = tt.shape[-1]
    for end, axis in ((0, -3), (-1, -1)):
        k = int(ttm[end].sum())
        slots = np.sort(rng.choice(np.arange(1, r), size=k, replace=False))     # never a prefix: slot 0 is skipped
        site = tt[end]
        moved = np.zeros_like(site)
        index = [slice(None)] * site.ndim
        source = list(index); source[axis] = slice(0, k)
        target = list(index); target[axis] = slots
        moved[tuple(target)] = site[tuple(source)]
        tt[end] = moved
        ttm[end] = False
        ttm[end][slots] = True
    return ut3.UniformTuckerTensorTrain(tk, tt, u.shape, ut3.UT3Masks(tkm, ttm))


def _junk_frame(frame, rng):
    """The uniform frame with random values in its padding (the real entries unchanged)."""
    ones = tuple(np.ones_like(np.asarray(sc)) for sc in frame.supercores)
    real = ufv_masking.ufv_apply_frame_masks(ones + (frame.shape, frame.masks.data))
    junk = tuple(np.where(m > 0, sc, rng.standard_normal(sc.shape)) for sc, m in zip(frame.supercores, real))
    return ubv.UT3Frame(*junk, frame.shape, frame.masks)


class _Layer:
    """One layer of the checks. ``frames()`` yields, per case, the frame in the layer, its ragged image (for the ground
    truth, unstacked) and the boundary arguments that open its open legs."""
    uniform = False

    def setUp(self):
        np.random.seed(0)
        self.rng = np.random.default_rng(0)

    def base_point(self, x, boundaries):
        if not self.uniform:
            return t3m.MANIFOLD.base_point(x, **boundaries)
        u = _gappy_uniform(x, self.rng)
        p = t3m.MANIFOLD.base_point(u, **boundaries)
        return ubv.UT3BasePoint(_junk_frame(p.frame, self.rng), p.centers)

    def ragged(self, obj):
        """The ragged image of a frame, base point, tangent or cotangent (the real entries)."""
        if isinstance(obj, ubv.UT3Frame):
            return obj.to_t3frame()
        if isinstance(obj, ubv.UT3BasePoint):
            return obj.to_t3basepoint()
        if isinstance(obj, ubv.UT3Tangent):
            return obj.to_t3tangent()
        if isinstance(obj, ubv.UT3Cotangent):
            return obj.to_t3cotangent()
        return obj

    def frames(self):
        for name, (shape, tucker, tt, left_open, right_open) in CASES.items():
            boundaries = _boundaries(left_open, right_open)
            x = _point(shape, tucker, tt)
            p = self.base_point(x, boundaries)
            yield name, x, p, self.ragged(p.frame).data, boundaries

    def coordinates(self, frame, K=()):
        """Random coordinates at ``frame``, stack ``K + C`` (uniform: junk in the padding too)."""
        stack = tuple(K) + tuple(frame.stack_shape)
        if self.uniform:
            return tuple(self.rng.standard_normal((frame.d,) + stack + s[1:]) for s in frame.coordinate_shapes)
        return tuple(tuple(self.rng.standard_normal(stack + s) for s in fam) for fam in frame.coordinate_shapes)

    def tangent(self, frame, K=()):
        return (ubv.UT3Tangent if self.uniform else bvf.T3Tangent)(frame, self.coordinates(frame, K))

    def cotangent(self, frame, K=()):
        return (ubv.UT3Cotangent if self.uniform else bvf.T3Cotangent)(frame, self.coordinates(frame, K))

    def flat(self, v):
        return _flatten(self.ragged(v).coordinates)

    def T3(self, x, frame=None):
        """``x`` in the layer; on the uniform layer at ``frame``'s padded mode size (a projection needs it)."""
        if not self.uniform:
            return x
        return ut3.UniformTuckerTensorTrain.from_t3(x, N=None if frame is None else frame.N)


# ------------------------------------------------------------------------------------------------ the rule
class _Rule(_Layer):

    def test_the_members_with_the_legs_open_against_dense(self):
        geom = t3m.MANIFOLD
        for name, x, p, F, b in self.frames():
            with self.subTest(case=name):
                frame = p.frame
                u, v, g = self.tangent(frame), self.tangent(frame), self.cotangent(frame)
                cu, cv, cg = self.flat(u), self.flat(v), self.flat(g)
                Pu, Pv = _phi(F, cu), _phi(F, cv)
                scale = np.linalg.norm(Pu) * np.linalg.norm(Pv)
                self.assertAlmostEqual(float(geom.inner(u, v, **b)), float(np.vdot(Pu, Pv)), delta=1e-10 * scale)
                self.assertAlmostEqual(float(geom.norm(u, **b)), float(np.linalg.norm(Pu)),
                                       delta=1e-10 * np.linalg.norm(Pu))
                np.testing.assert_allclose(self.flat(u.gauged(**b)), _gauged(F, cu), atol=1e-9 * np.linalg.norm(cu))
                np.testing.assert_allclose(self.flat(geom.riesz(g, **b)), _riesz(F, cg), atol=1e-9 * np.linalg.norm(cg))
                self.assertAlmostEqual(float(g.pair(u, **b)), float(cg @ _gauged(F, cu)),
                                       delta=1e-9 * np.linalg.norm(cg) * np.linalg.norm(cu))
                # allclose: a gauge direction changes the coordinates, not the vector
                n = np.linalg.svd(_phi_matrix(F))[2][-1]                            # a null vector of Phi
                self.assertLess(np.linalg.norm(_phi(F, n)), 1e-10)
                moved = bvf.T3Tangent(self.ragged(u).frame, _unflatten(F, cu + 0.3 * np.linalg.norm(cu) * n))
                if not self.uniform:
                    self.assertTrue(bool(u.allclose(moved, **b)))
                    self.assertFalse(bool(u.allclose(u + 1e-3 * u.gauged(**b), **b)))
                else:
                    self.assertTrue(bool(u.allclose(u.gauged(**b), **b)))
                    self.assertFalse(bool(u.allclose(1.01 * u, **b)))
                self.assertTrue(bool(g.allclose(g, **b)))
                # the projection of a T3 and of its dense tensor (the legs as the first and last axes)
                shape, tucker, tt = x.shape, x.tucker_ranks, x.tt_ranks
                y = _point(shape, tucker, tuple(tt))
                Y = _close(_open_dense(*y.data), None if b['left_boundary'] is None else np.ones(tt[0]),
                           None if b['right_boundary'] is None else np.ones(tt[-1]))      # a closed leg: with ones
                if b['left_boundary'] == 'ones':
                    Y = Y[None]
                if b['right_boundary'] == 'ones':
                    Y = Y[..., None]
                Pr = _projector(_phi_matrix(F))
                expected = (Pr @ Y.ravel()).reshape(Y.shape)
                py = geom.project_ambient(frame, self.T3(y, frame), **b)
                np.testing.assert_allclose(_phi(F, self.flat(py)), expected, atol=1e-9 * np.max(np.abs(Y)))
                self.assertLess(np.linalg.norm(_gauge_matrix(F) @ self.flat(py)), 1e-9 * np.linalg.norm(Y))
                if not self.uniform:
                    Z = np.squeeze(Y, axis=tuple(k for k, side in ((0, 'left_boundary'), (Y.ndim - 1, 'right_boundary'))
                                                 if b[side] == 'ones'))
                    pz = geom.project_ambient(frame, Z, **b)
                    np.testing.assert_allclose(_phi(F, self.flat(pz)), expected, atol=1e-9 * np.max(np.abs(Y)))
                # transport: v's tensor projected onto another frame's tangent space, legs of the same sizes
                q = self.base_point(_point(shape, tucker, tuple(tt)), b)
                G = self.ragged(q.frame).data
                moved = geom.transport(v, q.frame, **b)
                Pq = _projector(_phi_matrix(G))
                np.testing.assert_allclose(_phi(G, self.flat(moved)), (Pq @ Pv.ravel()).reshape(Pv.shape),
                                           atol=1e-9 * np.max(np.abs(Pv)))
                # randn is gauged; normalized has norm 1
                r = geom.randn(frame, (2,), **b)
                self.assertTrue(np.all(r.is_gauged(**b)))
                self.assertAlmostEqual(float(geom.norm(u.normalized(**b), **b)), 1.0, places=10)

    def test_project_tied_with_the_legs_open_against_dense(self):
        """The tied tangent space: ``V_i = S_i^T Ddot_g``, ``S_i^T = <U_i, Hc_i>``, one ``Ddot_g`` per group, ``H``
        free; ``project_tied`` is the orthogonal projection onto it."""
        geom = t3m.shared(t3m.MANIFOLD, (0, 0, 1))
        x = _point((5, 5, 6), (2, 2, 2), (2, 3, 2, 3))
        p = geom.base_point(self.T3(x), **OPEN)
        if self.uniform:
            p = ubv.UT3BasePoint(_junk_frame(p.frame, self.rng), p.centers)
        q = self.ragged(p)
        F, (Vc, Hc) = q.frame.data, q.centers
        D, U, L, R = F
        S = [np.einsum('anb,amb->nm', U[i], Hc[i]) for i in range(3)]            # S_i^T: (nU, nD)
        n_H = sum(int(np.prod(s)) for s in _shapes(F)[1])
        n_V = sum(int(np.prod(s)) for s in _shapes(F)[0])
        columns = []
        for group in ((0, 1), (2,)):
            nD, N = D[group[0]].shape
            for k in range(nD * N):
                Ddot = np.eye(nD * N)[k].reshape(nD, N)
                V = [np.zeros(s) for s in _shapes(F)[0]]
                for i in group:
                    V[i] = S[i] @ Ddot
                columns.append(_phi(F, np.concatenate([np.ravel(a) for a in V] + [np.zeros(n_H)])).ravel())
        for k in range(n_H):
            columns.append(_phi(F, np.concatenate([np.zeros(n_V), np.eye(n_H)[k]])).ravel())
        P_tied = _projector(np.stack(columns, axis=1))
        v = self.tangent(p.frame)
        T = _phi(F, self.flat(v))
        w = geom.project_tied(p, v, **OPEN)
        np.testing.assert_allclose(_phi(F, self.flat(w)), (P_tied @ T.ravel()).reshape(T.shape),
                                   atol=1e-9 * np.max(np.abs(T)))
        r = geom.randn(p, **OPEN)
        R_ = _phi(F, self.flat(r))
        np.testing.assert_allclose((P_tied @ R_.ravel()).reshape(R_.shape), R_, atol=1e-9 * np.max(np.abs(R_)))
        with self.assertRaisesRegex(ValueError, 'boundary=None'):
            geom.project_tied(p, v)

    def members(self, p, b):
        """Every member under the rule, as a call with the boundary arguments ``b``, at ``p``'s frame."""
        geom, frame = t3m.MANIFOLD, p.frame
        u, g = self.tangent(frame), self.cotangent(frame)
        y = self.T3(_point(p.shape, tuple(np.asarray(frame.down_ranks).reshape(-1)[:p.d]),
                           tuple(int(r) for r in np.asarray(bvf._tensor_tt_ranks(frame)).reshape(p.d + 1, -1)[:, 0])),
                    frame)
        calls = {
            'inner': lambda: geom.inner(u, u, **b), 'norm': lambda: geom.norm(u, **b),
            'riesz': lambda: geom.riesz(g, **b), 'pair': lambda: g.pair(u, **b),
            'gauged': lambda: u.gauged(**b), 'gauge_residual': lambda: u.gauge_residual(**b),
            'is_gauged': lambda: u.is_gauged(**b), 'normalized': lambda: u.normalized(**b),
            'allclose': lambda: u.allclose(u, **b), 'cotangent allclose': lambda: g.allclose(g, **b),
            'project_ambient': lambda: geom.project_ambient(frame, y, **b),
            'transport': lambda: geom.transport(u, frame, **b),
            'randn': lambda: geom.randn(frame, **b),
            'get_minimal_ranks': lambda: frame.get_minimal_ranks(**b),
            'get_tangent_space_dimension': lambda: frame.get_tangent_space_dimension(**b),
            'has_structurally_minimal_ranks': lambda: frame.has_structurally_minimal_ranks(**b),
            'has_numerically_minimal_ranks': lambda: frame.has_numerically_minimal_ranks(**b),
        }
        shared = t3m.shared(t3m.MANIFOLD, (0, 1, 2))
        calls.update({
            'shared riesz': lambda: shared.riesz(p, g, **b), 'shared project_ambient':
                lambda: shared.project_ambient(p, y, **b), 'shared transport': lambda: shared.transport(u, p, **b),
            'shared randn': lambda: shared.randn(p, **b), 'shared project_tied': lambda: shared.project_tied(p, u, **b),
            'shared inner': lambda: shared.inner(u, u, **b)})
        return calls

    def test_the_default_on_a_wide_leg_raises_and_names_none(self):
        for name, x, p, F, b in self.frames():
            for member, call in self.members(p, {}).items():
                for mode in (safety.safe, safety.unsafe):
                    with self.subTest(case=name, member=member, mode=mode.__name__), mode(), \
                            self.assertRaisesRegex(ValueError, r"boundary='ones'.*boundary=None"):
                        call()
            geom = t3m.MANIFOLD                    # white noise read as a tangent does not depend on the legs
            self.assertEqual(type(geom.randn(p.frame, entrywise=True)).__name__, type(self.tangent(p.frame)).__name__)
            for member, call in (('minimal_ranks', lambda: p.frame.minimal_ranks),
                                 ('has_minimal_ranks', lambda: p.frame.has_minimal_ranks),
                                 ('tangent_space_dimension', lambda: p.frame.tangent_space_dimension)):
                with self.subTest(case=name, member=member), self.assertRaisesRegex(ValueError, 'boundary=None'):
                    call()

    def test_a_closing_array_raises(self):
        for name, x, p, F, b in self.frames():
            array = dict(b, left_boundary=np.ones(np.asarray(p.frame.left_ranks).reshape(p.d + 1, -1)[0, 0]))
            for member, call in self.members(p, array).items():
                with self.subTest(case=name, member=member), self.assertRaisesRegex(ValueError, 'closing vector'):
                    call()

    def test_at_boundary_size_one_the_default_and_none_agree(self):
        p = self.base_point(_point((4, 5, 6), (2, 3, 2), (1, 3, 2, 1)), {})
        self.assertEqual(int(np.max(p.frame.left_ranks[0])), 1)
        calls_default = self.members_with_seed(p, {})
        calls_open = self.members_with_seed(p, OPEN)
        for member in calls_default:
            if 'randn' in member:
                continue
            with self.subTest(member=member):
                a, c = calls_default[member](), calls_open[member]()
                if hasattr(a, 'coordinates'):
                    a, c = self.flat(a), self.flat(c)
                np.testing.assert_allclose(np.asarray(a, dtype=float) if not isinstance(a, tuple) else
                                           np.concatenate([np.ravel(np.asarray(z, dtype=float)) for z in a]),
                                           np.asarray(c, dtype=float) if not isinstance(c, tuple) else
                                           np.concatenate([np.ravel(np.asarray(z, dtype=float)) for z in c]),
                                           atol=1e-12)

    def members_with_seed(self, p, b):
        self.rng = np.random.default_rng(2)
        np.random.seed(2)
        return self.members(p, b)

    def test_two_operands_need_legs_of_the_same_size(self):
        p = self.base_point(_point((4, 5, 6), (2, 3, 2), (2, 3, 2, 3)), OPEN)
        q = self.base_point(_point((4, 5, 6), (2, 3, 2), (3, 3, 2, 3)), OPEN)      # a left leg of another size
        v = self.tangent(q.frame)
        with self.assertRaisesRegex(ValueError, 'agree'):
            t3m.MANIFOLD.transport(v, p.frame, **OPEN)
        with self.assertRaisesRegex(ValueError, 'agree'):
            t3m.MANIFOLD.project_ambient(p.frame, self.T3(_point((4, 5, 6), (2, 3, 2), (3, 3, 2, 3)), p.frame), **OPEN)
        if not self.uniform:
            with self.assertRaisesRegex(ValueError, 'must end in'):
                t3m.MANIFOLD.project_ambient(p.frame, np.zeros((3, 4, 5, 6, 3)), **OPEN)

    def test_stacks_C_and_K(self):
        """The members with the legs open on a stack ``C = (2,)`` of frames and ``K = (3,)`` vectors at each, element
        by element against the ground truth."""
        x = _point((4, 5, 6), (2, 3, 2), (2, 3, 2, 3), stack=(2,))
        p = t3m.MANIFOLD.base_point(self.T3(x), **OPEN)
        u, g = self.tangent(p.frame, (3,)), self.cotangent(p.frame, (3,))
        inner = t3m.MANIFOLD.inner(u, u, **OPEN)
        riesz = t3m.MANIFOLD.riesz(g, **OPEN)
        self.assertEqual(np.shape(inner), (3, 2))
        for c in range(2):
            for k in range(3):
                pick = lambda obj: self.ragged(obj).unstack_tangents()[k].unstack_frame()[c] \
                    if not self.uniform else self.ragged(obj)[k][c]
                uk, gk, rk = pick(u), pick(g), pick(riesz)
                F = uk.frame.data
                Pu = _phi(F, _flatten(uk.coordinates))
                self.assertAlmostEqual(float(inner[k, c]), float(np.vdot(Pu, Pu)), delta=1e-10 * np.vdot(Pu, Pu))
                np.testing.assert_allclose(_flatten(rk.coordinates), _riesz(F, _flatten(gk.coordinates)), atol=1e-9)


class TestRaggedRule(_Rule, unittest.TestCase):

    def test_the_frame_rank_methods_against_the_jacobian(self):
        """``get_tangent_space_dimension`` is the rank of the Jacobian of the map from the cores to the tensor with
        the open legs open (each core enters linearly: a column is the tensor with one core a unit array), and the
        rank of the frame map ``Phi``."""
        for name, (shape, tucker, tt, left_open, right_open) in CASES.items():
            with self.subTest(case=name):
                b = _boundaries(left_open, right_open)
                x = _point(shape, tucker, tt)
                ones = lambda size, is_open: None if is_open else np.ones(size)
                close = lambda T: _close(T, ones(tt[0], left_open), ones(tt[-1], right_open))
                cores = list(x.data[0]) + list(x.data[1])
                d = len(shape)
                columns = []
                for j, core in enumerate(cores):
                    for k in range(core.size):
                        unit = list(cores)
                        unit[j] = np.eye(core.size)[k].reshape(core.shape)
                        columns.append(close(_open_dense(unit[:d], unit[d:])).ravel())
                jacobian_rank = np.linalg.matrix_rank(np.stack(columns, axis=1), tol=1e-8)
                frame = t3m.MANIFOLD.base_point(x, **b).frame
                self.assertEqual(frame.get_tangent_space_dimension(**b), jacobian_rank)
                self.assertEqual(np.linalg.matrix_rank(_phi_matrix(frame.data), tol=1e-8), jacobian_rank)
                self.assertTrue(bool(frame.has_numerically_minimal_ranks(**b)))
                self.assertEqual(frame.get_minimal_ranks(**b)[1][0], frame.left_ranks[0])


class TestUniformRule(_Rule, unittest.TestCase):
    uniform = True

    def test_the_frame_rank_methods_agree_with_the_ragged_frame(self):
        for name, x, p, F, b in self.frames():
            with self.subTest(case=name):
                ragged = bvf.T3Frame(*F)
                self.assertEqual(int(p.frame.get_tangent_space_dimension(**b)), ragged.get_tangent_space_dimension(**b))
                self.assertEqual(bool(p.frame.has_structurally_minimal_ranks(**b)),
                                 bool(ragged.has_structurally_minimal_ranks(**b)))


class TestTheOptimizersCloseAT3Start(unittest.TestCase):
    """The optimizers and the local model take no boundary arguments: a T3 start has its legs closed with ones, so a
    start with wide legs gives what its squashed T3 gives, in both layers; a given start frame with a wide leg cannot
    be closed silently and raises."""

    def setUp(self):
        import t3toolbox.fitting as fitting
        np.random.seed(0)
        self.x = _point((4, 5, 6), (2, 3, 2), (2, 3, 2, 3))
        ww = [np.random.randn(20, n) for n in self.x.shape]
        self.batch = fitting.LeastSquaresBatch('apply', (), ww, np.random.randn(20))
        self.layers = (('ragged', self.x, self.batch),
                       ('uniform', ut3.UniformTuckerTensorTrain.from_t3(self.x), self.batch.pack()))

    def dense(self, y):
        return (y.to_t3() if isinstance(y, ut3.UniformTuckerTensorTrain) else y).to_dense()

    def test_a_wide_start_gives_what_the_squashed_start_gives(self):
        import t3toolbox.fitting as fitting
        import t3toolbox.optimizers as optimizers
        for layer, x, batch in self.layers:
            closed = x.squash_tails()
            with self.subTest(layer=layer, what='local_model'):
                a = fitting.local_model(t3m.MANIFOLD, fitting.LeastSquaresOracle(), batch, x)
                b = fitting.local_model(t3m.MANIFOLD, fitting.LeastSquaresOracle(), batch, closed)
                self.assertAlmostEqual(float(a.objective_value), float(b.objective_value), places=8)
            with self.subTest(layer=layer, what='newton_cg'):
                a, _ = optimizers.newton_cg(t3m.MANIFOLD, fitting.LeastSquaresOracle(), batch, x, max_newton=3)
                b, _ = optimizers.newton_cg(t3m.MANIFOLD, fitting.LeastSquaresOracle(), batch, closed, max_newton=3)
                np.testing.assert_allclose(self.dense(a), self.dense(b), atol=1e-8 * np.max(np.abs(self.dense(b))))
            with self.subTest(layer=layer, what='gradient_descent'):
                a, _ = optimizers.gradient_descent(t3m.MANIFOLD, fitting.LeastSquaresOracle(), batch, x, n_iter=3)
                b, _ = optimizers.gradient_descent(t3m.MANIFOLD, fitting.LeastSquaresOracle(), batch, closed, n_iter=3)
                np.testing.assert_allclose(self.dense(a), self.dense(b), atol=1e-8 * np.max(np.abs(self.dense(b))))

    def test_a_given_start_frame_with_a_wide_leg_raises(self):
        import t3toolbox.fitting as fitting
        for layer, x, batch in self.layers:
            with self.subTest(layer=layer), self.assertRaisesRegex(ValueError, 'boundary size 1.*squash_tails'):
                fitting.local_model(t3m.MANIFOLD, fitting.LeastSquaresOracle(), batch, x,
                                    frame=t3m.MANIFOLD.base_point(x, **OPEN))


class TestJoinTakesOneLayer(unittest.TestCase):

    def test_a_piece_of_the_other_layer_raises(self):
        frame = bvf.T3Frame.random_orthogonal((4, 5, 6), (2, 3, 2), (1, 2, 3, 1))
        uframe = ubv.UT3Frame.from_t3frame(frame)
        p = t3m.MANIFOLD.base_point(t3.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 3, 1)))
        up = ubv.UT3BasePoint.from_t3basepoint(p)
        v = t3m.MANIFOLD.randn(p.frame)
        uv = ubv.UT3Tangent.from_t3tangent(v)
        for cls, ragged, uniform in ((bvf.T3Frame, frame, uframe), (bvf.T3BasePoint, p, up),
                                     (bvf.T3Tangent, v, uv)):
            with self.subTest(cls=cls.__name__), self.assertRaisesRegex(TypeError, 'Convert it first'):
                cls.concatenate([ragged.segment(0, 1), uniform.segment(1)])
            ucls = type(uniform)
            with self.subTest(cls=ucls.__name__), self.assertRaisesRegex(TypeError, 'Convert it first'):
                ucls.concatenate([uniform.segment(0, 1), ragged.segment(1)])


# ------------------------------------------------------------------------------------------------ the squash
class _Squash(_Layer):

    def vectors(self, F, b):
        """Closing vectors that are not ones, at each end whose leg is open in ``b``; ``None`` keeps the other."""
        D, U, L, R = F
        a = None if b['left_boundary'] == 'ones' else self.rng.standard_normal(L[0].shape[0])
        c = None if b['right_boundary'] == 'ones' else self.rng.standard_normal(R[-1].shape[-1])
        return a, c

    def test_the_closed_tensors_do_not_change(self):
        """``v.squash_tails(a, c).to_dense() == v.to_dense(a, c)`` for a tangent; for the frame alone, the Tucker slot
        terms; ``None`` keeps a leg; the far legs are untouched."""
        for name, x, p, F, b in self.frames():
            for left, right in ((True, True), (True, False), (False, True)):
                a, c = self.vectors(F, b)
                a, c = (a if left else None), (c if right else None)
                # how the legs are read before and after: a vector, open, or of size 1 (closed with ones)
                before = [z if z is not None else (None if b[s] is None else 'ones')
                          for z, s in ((a, 'left_boundary'), (c, 'right_boundary'))]
                after = ['ones' if z is not None or b[s] == 'ones' else None
                         for z, s in ((a, 'left_boundary'), (c, 'right_boundary'))]
                dense = [z if z is not None else (None if b[s] is None else np.ones(1))
                         for z, s in ((a, 'left_boundary'), (c, 'right_boundary'))]
                with self.subTest(case=name, left=left, right=right):
                    v = self.tangent(p.frame)
                    T = _phi(F, self.flat(v))
                    expected = _close(T, *dense)
                    w = v.squash_tails(a, c)
                    np.testing.assert_allclose(w.to_dense(*after), expected, atol=1e-10 * np.max(np.abs(T)))
                    np.testing.assert_allclose(v.to_dense(*before), expected, atol=1e-10 * np.max(np.abs(T)))
                    frame = p.frame.squash_tails(a, c)                      # the frame alone: the Tucker slots
                    G = self.ragged(frame).data
                    V = [np.ravel(z) for z in self.ragged(v).coordinates[0]]
                    tucker_only = lambda frame_data: np.concatenate(V + [np.zeros(sum(
                        int(np.prod(z)) for z in _shapes(frame_data)[1]))])
                    want = _close(_phi(F, tucker_only(F)), *dense)
                    np.testing.assert_allclose(_phi(G, tucker_only(G)).reshape(want.shape), want,
                                               atol=1e-10 * np.max(np.abs(T)))
                    self.assertEqual(np.asarray(frame.right_ranks)[0].tolist(),       # the far legs are untouched
                                     np.asarray(p.frame.right_ranks)[0].tolist())
                    self.assertEqual(np.asarray(frame.left_ranks)[-1].tolist(),
                                     np.asarray(p.frame.left_ranks)[-1].tolist())

    def test_a_squashed_base_point_is_the_closed_point(self):
        for name, x, p, F, b in self.frames():
            a, c = self.vectors(F, b)
            with self.subTest(case=name):
                q = p.squash_tails(a, c)
                self.assertTrue(np.all(q.is_consistent()))
                closed = _close(_open_dense(*x.data), a if a is not None else np.ones(x.tt_ranks[0]),
                                c if c is not None else np.ones(x.tt_ranks[-1]))
                got = (q.to_ut3() if self.uniform else q.to_t3()).to_dense()
                np.testing.assert_allclose(got, closed, atol=1e-10 * np.max(np.abs(closed)))

    def test_the_two_lines_that_close_a_point(self):
        """``base_point`` of the closed tensor, then ``transport`` of the squashed vector: the closed tangent, at an
        orthonormal frame, where the coordinate dot is the inner product of the closed tensors."""
        for name, x, p, F, b in self.frames():
            a, c = self.vectors(F, b)
            with self.subTest(case=name):
                xc = t3m.MANIFOLD.base_point(p.to_ut3() if self.uniform else p.to_t3(),
                                             left_boundary='ones' if a is None else a,
                                             right_boundary='ones' if c is None else c)
                close = lambda v: t3m.MANIFOLD.transport(v.squash_tails(a, c), xc.frame)
                u, v = self.tangent(p.frame), self.tangent(p.frame)
                ends = (np.ones(1) if a is None else a, np.ones(1) if c is None else c)
                U, V = _close(_phi(F, self.flat(u)), *ends), _close(_phi(F, self.flat(v)), *ends)
                uc, vc = close(u), close(v)
                self.assertTrue(np.all(xc.frame.is_orthogonal()))
                np.testing.assert_allclose(uc.to_dense(), U, atol=1e-9 * np.max(np.abs(U)))
                self.assertAlmostEqual(float(uc.coordinate_dot(vc)), float(np.vdot(U, V)),
                                       delta=1e-9 * np.linalg.norm(U) * np.linalg.norm(V))


    def test_a_vector_per_frame_closes_a_stack_of_tangents(self):
        """With stacks ``C = (2,)`` and ``K = (3,)``: ``v.squash_tails(a, b).to_dense() == v.to_dense(a, b)`` for
        vectors ``a``, ``b`` of shape ``C + (r,)``, and against dense element by element."""
        x = _point((4, 5, 6), (2, 3, 2), (2, 3, 2, 3), stack=(2,))
        p = t3m.MANIFOLD.base_point(self.T3(x), **OPEN)
        v = self.tangent(p.frame, (3,))
        a, b = self.rng.standard_normal((2, 2)), self.rng.standard_normal((2, 3))
        V = v.to_dense(a, b)
        self.assertEqual(V.shape, (3, 2, 4, 5, 6))
        np.testing.assert_allclose(v.squash_tails(a, b).to_dense(), V, atol=1e-10 * np.max(np.abs(V)))
        Vo = v.to_dense(**OPEN)
        np.testing.assert_allclose(np.einsum('kca...z,ca,cz->kc...', Vo, a, b), V, atol=1e-10 * np.max(np.abs(V)))


class TestRaggedSquash(_Squash, unittest.TestCase):
    pass


class TestUniformSquash(_Squash, unittest.TestCase):
    uniform = True


# ------------------------------------------------------------------------------------------------ cut and join
class _CutJoin(_Layer):

    def objects(self, p):
        return {'frame': p.frame, 'base point': p, 'tangent': self.tangent(p.frame, (2,)),
                'cotangent': self.cotangent(p.frame)}

    def test_cut_then_join_is_the_identity(self):
        for name, x, p, F, b in self.frames():
            for kind, obj in self.objects(p).items():
                for k in range(1, p.d):
                    with self.subTest(case=name, kind=kind, cut=k):
                        joined = type(obj).concatenate([obj.segment(0, k), obj.segment(k)])
                        for got, want in zip(_leaves(joined.data), _leaves(obj.data)):
                            np.testing.assert_array_equal(np.asarray(got), np.asarray(want))

    def test_a_piece_of_an_orthonormal_frame_is_orthonormal(self):
        for name, x, p, F, b in self.frames():
            for start, stop in ((0, 1), (1, 3), (2, 3)):
                with self.subTest(case=name, piece=(start, stop)):
                    self.assertTrue(np.all(p.frame.segment(start, stop).is_orthogonal()))

    def test_the_pieces_reassemble_the_tangent_by_the_block_chain(self):
        """``T = Lc_1 T_2 + T_1 Rc_2``: the first piece's left chain and tangent, the second's tangent and right chain,
        each a dense tensor with its legs open, contracted over the seam bond."""
        for name, x, p, F, b in self.frames():
            v = self.tangent(p.frame)
            T = _phi(F, self.flat(v))
            for k in range(1, p.d):
                with self.subTest(case=name, cut=k):
                    first, second = self.ragged(v.segment(0, k)), self.ragged(v.segment(k))
                    F1, F2 = first.frame.data, second.frame.data
                    Lc = _open_dense(F1[0], F1[2])                           # (rL[0], modes, rL[k])
                    Rc = _open_dense(F2[0], F2[3])                           # (rR[k], modes, rR[d])
                    T1, T2 = _phi(F1, _flatten(first.coordinates)), _phi(F2, _flatten(second.coordinates))
                    whole = np.tensordot(Lc, T2, axes=([-1], [0])) + np.tensordot(T1, Rc, axes=([-1], [0]))
                    np.testing.assert_allclose(whole, T, atol=1e-10 * np.max(np.abs(T)))

    def test_pieces_gauged_separately_join_into_a_vector_not_gauged(self):
        for name, x, p, F, b in self.frames():
            v = self.tangent(p.frame)
            with self.subTest(case=name):
                joined = type(v).concatenate([v.segment(0, 1).gauged(**OPEN), v.segment(1).gauged(**OPEN)])
                self.assertFalse(bool(joined.is_gauged(**b)))
                self.assertTrue(bool(joined.gauged(**b).is_gauged(**b)))

    def test_base_points_made_separately_join_into_centers_of_no_point(self):
        x = _point((4, 5, 6), (2, 3, 2), (1, 3, 2, 1))
        y = _point((4, 5, 6), (2, 3, 2), (1, 3, 2, 1))
        p, q = (self.base_point(z, {}) for z in (x, y))
        self.assertTrue(np.all(p.is_consistent()))
        joined = type(p).concatenate([p.segment(0, 1), q.segment(1)])
        self.assertFalse(np.all(joined.is_consistent()))

    def test_a_seam_mismatch_raises(self):
        frame = (ubv.UT3Frame if self.uniform else bvf.T3Frame).random_orthogonal((4, 5, 6), (3, 3, 3), (1, 2, 3, 1))
        other = (ubv.UT3Frame if self.uniform else bvf.T3Frame).random_orthogonal((4, 5, 6), (3, 3, 3), (1, 3, 3, 1))
        with self.assertRaisesRegex(ValueError, 'seam 0'):
            type(frame).concatenate([frame.segment(0, 1), other.segment(1)])          # both bases differ at the seam
        piece = frame.segment(1)
        if self.uniform:                                         # the right mask moved by a slot at the seam
            D, U, L, R, shape, masks = piece.data
            rm = np.array(masks[3])
            rm[0] = np.roll(rm[0], 1, axis=-1)
            piece = ubv.UT3Frame(D, U, L, R, shape, ubv.UT3FrameMasks(masks[0], masks[1], masks[2], rm))
        else:                                                    # the right basis one wider at the seam
            D, U, L, R = piece.data
            R = (np.concatenate([R[0], np.zeros((1,) + R[0].shape[1:])], axis=0),) + R[1:]
            piece = bvf.T3Frame(D, U, L, R)
        with self.assertRaisesRegex(ValueError, 'right'):
            type(frame).concatenate([frame.segment(0, 1), piece])


def _leaves(tree):
    if isinstance(tree, (tuple, list)):
        return [leaf for sub in tree for leaf in _leaves(sub)]
    return [tree]


class TestRaggedCutJoin(_CutJoin, unittest.TestCase):
    pass


class TestUniformCutJoin(_CutJoin, unittest.TestCase):
    uniform = True

    def test_pieces_of_different_padded_widths_join(self):
        frame = ubv.UT3Frame.random_orthogonal((4, 5, 6), (2, 3, 2), (1, 2, 3, 1))
        wide = ubv.UT3Frame.from_t3frame(frame.segment(1).to_t3frame(), N=9, nD=5, nU=5, rL=6, rR=7)
        joined = ubv.UT3Frame.concatenate([frame.segment(0, 1), wide])
        self.assertEqual(joined.uniform_structure[1:6], (9, 5, 5, 6, 7))
        for got, want in zip(_leaves(joined.to_t3frame().data), _leaves(frame.to_t3frame().data)):
            np.testing.assert_allclose(got, want, atol=1e-14)


if __name__ == '__main__':
    unittest.main()
