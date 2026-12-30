# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""Direct tests for the tangent-coordinates stack converters and the oblique gauge projection (Phase D
of the 2026-08-22 review, finding R4-15; promoted from ``repros/R4/r4_02_tv_stacks.py`` and
``r4_03_oblique.py``): the four ``tv_{stack,unstack}_{tangent,frame}_stack`` converters at multi-axis
``K``/``C`` stacks, the frontend ``T3Tangent.stack_tangents``/``stack_frame`` round-trips, and the
projection properties of ``tv_oblique_gauge_projection``."""
import unittest
import numpy as np

import t3toolbox.tucker_tensor_train as t3
import t3toolbox.manifold as t3m
import t3toolbox.tangent_vectors as bvf
import t3toolbox.backend.base.corewise as cw
import t3toolbox.backend.algebra.tv_operations as tv

_STRUCT = ((5, 6, 7), (3, 2, 4), (1, 2, 3, 1))               # asymmetric everywhere
_NONMIN = ((6, 6, 6), (4, 4, 4), (1, 2, 2, 1))               # over-ranked Tucker: nD != nU slack


def _slice_tree(data, idx):
    if isinstance(data, (tuple, list)):
        return tuple(_slice_tree(c, idx) for c in data)
    return data[idx]


def _leaf(tree, idx):
    for i in idx:
        tree = tree[i]
    return tree


def _tree_relerr(a, b):
    return float(cw.corewise_norm(cw.corewise_sub(a, b))) / max(float(cw.corewise_norm(b)), 1e-300)


class TestStackConverters(unittest.TestCase):
    """The four converters at the R4-15 combo ``K=(2, 3)``, ``C=(2, 2)`` (multi-axis both), plus the
    single-axis and empty edges, each leaf checked against a manual slice."""

    def setUp(self):
        np.random.seed(0)

    def _fv(self, K, C):
        x = t3.TuckerTensorTrain.randn(*_STRUCT, stack_shape=C)
        frame = t3m.MANIFOLD.base_point(x).frame
        v = t3m.MANIFOLD.randn(frame, tangent_stack_shape=K, entrywise=True)
        return frame, v

    def test_tangent_stack_roundtrip_and_leaves(self):
        for K, C in [((2, 3), (2, 2)), ((2,), ()), ((2, 3), ())]:
            with self.subTest(K=K, C=C):
                frame, v = self._fv(K, C)
                fd, vd = frame.data, v.coordinates
                tree = tv.tv_unstack_tangent_stack(fd, vd)       # K-shaped tree of coordinates (stack C)
                for kk in np.ndindex(*K):
                    self.assertLess(_tree_relerr(_slice_tree(vd, kk), _leaf(tree, kk)), 1e-15)
                self.assertLess(_tree_relerr(vd, tv.tv_stack_tangent_stack(tree)), 1e-15)
                # frontend round-trip
                v2 = bvf.T3Tangent.stack_tangents(v.unstack_tangents())
                self.assertLess(_tree_relerr(vd, v2.coordinates), 1e-15)

    def test_frame_stack_roundtrip_and_leaves(self):
        for K, C in [((2, 3), (2, 2)), ((), (3,)), ((2,), (2, 2))]:
            with self.subTest(K=K, C=C):
                frame, v = self._fv(K, C)
                fd, vd = frame.data, v.coordinates
                tree = tv.tv_unstack_frame_stack(fd, vd)         # C-shaped tree of (frame, vars) pairs
                for cc in np.ndindex(*C):
                    fl, vl = _leaf(tree, cc)
                    self.assertLess(_tree_relerr(_slice_tree(fd, cc), fl), 1e-15)
                    # the coordinates leaf is the K-stacked slice at c (C peeled from the INNER stack)
                    ref_vl = tuple(tuple(
                        np.moveaxis(c_, list(range(len(K), len(K) + len(C))), list(range(len(C))))[cc]
                        for c_ in fam) for fam in vd)
                    self.assertLess(_tree_relerr(ref_vl, vl), 1e-15)
                fd2, vd2 = tv.tv_stack_frame_stack(tree)
                self.assertLess(_tree_relerr(fd, fd2), 1e-15)
                self.assertLess(_tree_relerr(vd, vd2), 1e-15)
                # frontend round-trip
                v3 = bvf.T3Tangent.stack_frame(v.unstack_frame())
                self.assertLess(_tree_relerr(vd, v3.coordinates), 1e-15)
                self.assertLess(_tree_relerr(fd, v3.frame.data), 1e-15)

    def test_leaves_with_a_frame_stack_of_their_own(self):
        """Three pairs with ``K = (2,)`` and ``C = (3,)`` stack to ``C = (3, 3)``: at ``(j, c)`` the frame and the coordinates of pair ``j`` at ``c``.
        Unstacked, the result is each pair unstacked."""
        pairs = [(frame.data, v.coordinates) for frame, v in (self._fv((2,), (3,)) for _ in range(3))]
        frame, coordinates = tv.tv_stack_frame_stack(pairs)
        tree = tv.tv_unstack_frame_stack(frame, coordinates)
        for j, (f, v) in enumerate(pairs):
            self.assertLess(_tree_relerr(f, _slice_tree(frame, j)), 1e-15)
            self.assertLess(_tree_relerr(v, _slice_tree(coordinates, (slice(None), j))), 1e-15)
            for c, leaf in enumerate(tv.tv_unstack_frame_stack(f, v)):
                self.assertLess(_tree_relerr(leaf, tree[j][c]), 1e-15)

    def test_frame_stack_empty_C_is_identity(self):
        frame, v = self._fv((2,), ())
        fd, vd = frame.data, v.coordinates
        fl, vl = tv.tv_unstack_frame_stack(fd, vd)               # C=(): a single (frame, vars) pair
        self.assertLess(_tree_relerr(fd, fl) + _tree_relerr(vd, vl), 1e-15)
        fd2, vd2 = tv.tv_stack_frame_stack((fl, vl))
        self.assertLess(_tree_relerr(fd, fd2) + _tree_relerr(vd, vd2), 1e-15)
        self.assertIsInstance(v.unstack_frame(), bvf.T3Tangent)  # frontend: C=() unstack is the tangent


class TestTheBlocksOfTheT3(unittest.TestCase):
    def test_not_yet_passed_first(self):
        """``[L, H; 0, R]`` at every site, as ``t3_pushforward`` and the uniform layer have it: ``L`` leads from first block to first block, ``R`` from
        second to second, and nothing from second to first. The legs are the frame's. That the tensor is right is tested elsewhere, against the dense sum."""
        rng = np.random.default_rng(0)
        for d, K in ((1, ()), (2, ()), (4, ()), (3, (2,))):
            N, r = (4, 5, 6, 3)[:d], ((2,) + (3, 4, 2)[:d - 1] + (3,))
            nD, nU, rR = (2, 3, 2, 3)[:d], (3, 2, 4, 2)[:d], tuple(k + 1 for k in r[:-1]) + (3,)
            draw = lambda *shapes: tuple(rng.standard_normal(s) for s in shapes)
            D, V = draw(*zip(nD, N)), draw(*(K + s for s in zip(nU, N)))
            U, L, R = draw(*zip(r[:-1], nU, rR[1:])), draw(*zip(r[:-1], nD, r[1:])), draw(*zip(rR[:-1], nD, rR[1:]))
            H = draw(*(K + s for s in zip(r[:-1], nD, rR[1:])))
            with self.subTest(d=d, K=K):
                tucker, tt = tv.tv_to_t3((D, U, L, R), (V, H))
                self.assertEqual([G.shape[-3] for G in tt] + [tt[-1].shape[-1]], [r[0]] + [a + b for a, b in zip(r[1:-1], rR[1:-1])] + [rR[-1]])
                for i in range(d):
                    a, b = (0 if i == 0 else r[i]), (0 if i == d - 1 else r[i + 1])         # where the second blocks begin
                    G = tt[i]
                    if i < d - 1:
                        np.testing.assert_array_equal(G[..., :r[i], :nD[i], :b], np.broadcast_to(L[i], K + L[i].shape))
                        self.assertFalse(G[..., :, nD[i]:, :b].any())
                    if i > 0:
                        self.assertFalse(G[..., a:, :nD[i], :b].any() or G[..., a:, nD[i]:, :].any())
                        if i < d - 1:
                            np.testing.assert_array_equal(G[..., a:, :nD[i], b:], np.broadcast_to(R[i], K + R[i].shape))


class TestObliqueGaugeProjection(unittest.TestCase):
    """R4-15 / ``r4_03``: ``tv_oblique_gauge_projection`` is a projection onto the gauged subspace
    ALONG the vertical (pure-gauge) directions: it preserves the represented tangent, lands gauged,
    is idempotent, annihilates vertical coordinates, and fixes already-gauged input."""

    def setUp(self):
        np.random.seed(1)

    def test_projection_properties(self):
        for struct in [_STRUCT, _NONMIN]:
            for K, C in [((), ()), ((2,), ()), ((), (3,)), ((2,), (3,))]:
                with self.subTest(struct=struct, K=K, C=C):
                    shape, tr, ttr = struct
                    d = len(shape)
                    x = t3.TuckerTensorTrain.randn(shape, tr, ttr, stack_shape=C)
                    frame = t3m.MANIFOLD.base_point(x).frame
                    v = t3m.MANIFOLD.randn(frame, tangent_stack_shape=K, entrywise=True)
                    fd, vd = frame.data, v.coordinates
                    ob = tv.tv_oblique_gauge_projection(fd, vd)
                    dense = tv.tv_to_dense(fd, vd)
                    self.assertLess(float(np.linalg.norm(tv.tv_to_dense(fd, ob) - dense)),
                                    1e-9 * np.linalg.norm(dense))                       # preserves
                    self.assertLess(float(np.max(tv.tv_gauge_residual(fd, ob))), 1e-9)  # gauged
                    self.assertLess(_tree_relerr(ob, tv.tv_oblique_gauge_projection(fd, ob)), 1e-9)
                    og = tv.tv_orthogonal_gauge_projection(fd, vd)
                    self.assertLess(_tree_relerr(og, tv.tv_oblique_gauge_projection(fd, og)), 1e-9)
                    # a vertical (pure-gauge) coordinate represents zero and is annihilated
                    D, U, L, R = fd
                    VV = [np.zeros_like(c) for c in vd[0]]
                    HH = [np.zeros_like(c) for c in vd[1]]
                    for i in range(d):
                        X = np.random.randn(*(K + C + (U[i].shape[-2], D[i].shape[-2])))
                        VV[i] = VV[i] + np.einsum('...ji,...io->...jo', X, D[i])
                        HH[i] = HH[i] - np.einsum('...aib,...ij->...ajb', U[i], X)
                    for i in range(d - 1):
                        Y = np.random.randn(*(K + C + (L[i].shape[-1], R[i + 1].shape[-3])))
                        HH[i] = HH[i] + np.einsum('...iaj,...jk->...iak', L[i], Y)
                        HH[i + 1] = HH[i + 1] - np.einsum('...jk,...kbl->...jbl', Y, R[i + 1])
                    gd = (tuple(VV), tuple(HH))
                    gnorm = float(cw.corewise_norm(gd))
                    self.assertLess(float(np.max(np.abs(tv.tv_to_dense(fd, gd)))), 1e-9 * max(gnorm, 1.0))
                    self.assertLess(float(cw.corewise_norm(tv.tv_oblique_gauge_projection(fd, gd))),
                                    1e-9 * gnorm)


def _tv_gauge_residual_b6ad78b(frame, coordinates):
    """Reference implementation: the pre-S7b ``tv_gauge_residual`` body (b6ad78b, numpy branch). The
    ``scale=None`` path must match it to roundoff (bitwise at S7b, checked once out-of-tree; a permanent bitwise
    test would pin the float summation order and fail on any harmless refactor)."""
    down_tucker_cores, up_tt_cores, left_tt_cores, right_tt_cores = frame
    tucker_coordinates, tt_coordinates = coordinates
    xnp = np
    norm_sq = sum(xnp.sum(V * V, axis=(-2, -1)) for V in tucker_coordinates) \
        + sum(xnp.sum(H * H, axis=(-3, -2, -1)) for H in tt_coordinates)
    scale = xnp.maximum(xnp.sqrt(norm_sq), np.finfo(float).tiny)
    devs = []
    for D, V in zip(down_tucker_cores, tucker_coordinates):
        g = xnp.einsum('...ia,...ja->...ij', D, V)
        devs.append(xnp.max(xnp.abs(g), axis=(-2, -1)))
    for L, H in zip(left_tt_cores[:-1], tt_coordinates[:-1]):
        g = xnp.einsum('...abi,...abj->...ij', L, H)
        devs.append(xnp.max(xnp.abs(g), axis=(-2, -1)))
    return xnp.max(xnp.stack(devs), axis=0) / scale


class TestGaugeResidualScale(unittest.TestCase):
    """S7b (I-38): ``tv_gauge_residual(frame, coordinates, scale=None)``. ``None`` is the self-relative residual,
    bitwise unchanged; an explicit operand ``scale`` (per ``K+C`` element, trailing-axis broadcast) is a FLOOR on
    the denominator -- the grams over ``max(||v||, scale)``."""

    def setUp(self):
        np.random.seed(0)

    _STACKS = [((), ()), ((2,), ()), ((), (3,)), ((2,), (3,)), ((2, 3), (2,))]   # (K, C)

    def _tangents(self, K, C, struct=_STRUCT):
        frame = t3m.MANIFOLD.base_point(t3.TuckerTensorTrain.randn(*struct, stack_shape=C)).frame
        return frame, (t3m.MANIFOLD.randn(frame, tangent_stack_shape=K), t3m.MANIFOLD.randn(frame, tangent_stack_shape=K, entrywise=True),
                       t3m.MANIFOLD.randn(frame, tangent_stack_shape=K) * 1e10, bvf.T3Tangent.zeros(frame, tangent_stack_shape=K))

    def test_scale_none_is_the_pre_s7b_residual(self):
        for struct in (_STRUCT, _NONMIN):
            for K, C in self._STACKS:
                frame, vs = self._tangents(K, C, struct)
                for i, v in enumerate(vs):
                    with self.subTest(struct=struct, K=K, C=C, i=i):
                        ref = _tv_gauge_residual_b6ad78b(frame.data, v.coordinates)
                        default = tv.tv_gauge_residual(frame.data, v.coordinates)
                        self.assertEqual(np.shape(default), K + C)
                        self.assertTrue(np.allclose(default, ref, rtol=1e-13, atol=0.0))
                        for got in (tv.tv_gauge_residual(frame.data, v.coordinates, scale=None),
                                    v.gauge_residual()):                      # a leaf tangent: the same code path
                            self.assertEqual(np.asarray(got).tobytes(), np.asarray(default).tobytes())

    def test_explicit_scale_is_a_floor(self):
        for K, C in self._STACKS:
            frame, (_, v, _, _) = self._tangents(K, C)                     # ungauged: residual O(1)
            fd, vd = frame.data, v.coordinates
            own = cw.corewise_stack_norm(vd, len(K + C))
            default = tv.tv_gauge_residual(fd, vd)
            with self.subTest(K=K, C=C):
                # a floor below the tangent's own norm changes nothing (bitwise): scale = 0, or half the norm
                self.assertTrue(np.array_equal(tv.tv_gauge_residual(fd, vd, scale=0.0), default))
                self.assertTrue(np.array_equal(tv.tv_gauge_residual(fd, vd, scale=0.5 * own), default))
                # a floor above it divides by the floor instead (per element)
                big = 1e6 * own * (1.0 + np.random.rand(*own.shape))
                self.assertTrue(np.allclose(tv.tv_gauge_residual(fd, vd, scale=big), default * own / big,
                                            rtol=1e-13, atol=0.0))

    def test_scale_broadcasts_over_the_stack(self):
        for K, C in self._STACKS:
            frame, (_, v, _, _) = self._tangents(K, C)
            fd, vd = frame.data, v.coordinates
            full = np.broadcast_to(7.5e3, K + C)
            ref = tv.tv_gauge_residual(fd, vd, scale=full)
            with self.subTest(K=K, C=C):
                self.assertTrue(np.array_equal(tv.tv_gauge_residual(fd, vd, scale=7.5e3), ref))      # scalar
                self.assertTrue(np.array_equal(tv.tv_gauge_residual(fd, vd, scale=np.full(C, 7.5e3)), ref))  # C
                for idx in np.ndindex(*(K + C)):                         # per element == the sliced tangent
                    fi = _slice_tree(fd, idx[len(K):])
                    vi = _slice_tree(vd, idx)
                    self.assertTrue(np.allclose(tv.tv_gauge_residual(fi, vi, scale=full[idx]), ref[idx],
                                                rtol=1e-13, atol=0.0))

    def test_edge_of_rank_zero(self):
        """An up edge of rank 0 has no ``V``, and the largest product is the one with ``H_0``: ``max |L_0^T H_0| / ||v||``."""
        L, H = np.linalg.qr(np.random.randn(2, 2))[0][None], np.random.randn(2, 1, 2, 2)
        frame = ((np.eye(2, 4), np.eye(2, 5)), (np.zeros((1, 0, 2)), np.zeros((2, 0, 1))), (L, np.ones((2, 2, 1)) / 2), (np.ones((1, 2, 2)) / 2, L.T))
        coordinates = ((np.zeros((0, 4)), np.zeros((0, 5))), (H[0], H[1].T))
        self.assertAlmostEqual(float(tv.tv_gauge_residual(frame, coordinates)), np.abs(L[0].T @ H[0, 0]).max() / np.linalg.norm(H))

    def test_bad_scale_shape_raises(self):
        frame, (_, v, _, _) = self._tangents((2,), (3,))                 # K + C = (2, 3)
        for bad in (np.ones(2), np.ones((4, 2, 3)), np.ones((2, 3, 1)), np.ones(5)):
            with self.subTest(shape=bad.shape):
                with self.assertRaises(ValueError):
                    tv.tv_gauge_residual(frame.data, v.coordinates, scale=bad)
