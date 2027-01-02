# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
"""Tests for the weighted tensor-network layer (S1: T3Weights + absorb + from_t3svd + is_consistent).

Correctness is against a dense ground-truth hand-einsum with the weights inserted, checked across
structures x stack_shapes (including non-trivial, non-square stacks -- what actually exposes an axis
mistake), plus the algebraic identities (all-ones absorb = identity; absorb W then 1/W = x)."""
import unittest

import numpy as np

import t3toolbox.experimental.weights as t3w
import t3toolbox.experimental.weights_backend as t3w_backend
import t3toolbox.tucker_tensor_train as t3
import t3toolbox.tangent_vectors as bvf
import t3toolbox.manifold as t3m
import t3toolbox.backend.base.corewise as cw


# minimal-rank structures so t3svd preserves ranks (from_t3svd stays consistent with x)
STRUCTURES = [
    ((6, 7, 8), (2, 2, 2), (1, 2, 2, 1)),
    ((5, 6, 7, 5), (2, 3, 3, 2), (1, 2, 3, 2, 1)),
    ((9,), (1,), (1, 1)),   # d=1 edge case (the single core absorbs both boundary bonds); minimal
]
STACKS = [(), (4,), (2, 3)]


def rand_weights(x, rng):
    """A random T3Weights shape-consistent with x."""
    ss = x.stack_shape
    return t3w.T3Weights(tuple(rng.standard_normal(ss + (n,)) for n in x.tucker_ranks),
                        tuple(rng.standard_normal(ss + (r,)) for r in x.tt_ranks))


def hand_weighted_dense(x, W):
    """Dense value of the weighted network via an independent hand-einsum (weights inserted on edges)."""
    d = x.d
    tk, tt = x.data
    tw, ttw = W.data
    pool = iter('abcdefghijklmnopqrstuvwxyz')
    out = [next(pool) for _ in range(d)]        # output modes
    rank = [next(pool) for _ in range(d)]       # Tucker ranks (shared: tucker core, tt core, tucker weight)
    bond = [next(pool) for _ in range(d + 1)]   # TT bonds (shared: adjacent tt cores, tt weight)
    terms, ops = [], []
    for k in range(d):
        terms.append('...' + rank[k] + out[k]); ops.append(tk[k])
    for k in range(d):
        terms.append('...' + bond[k] + rank[k] + bond[k + 1]); ops.append(tt[k])
    for k in range(d):
        terms.append('...' + rank[k]); ops.append(tw[k])
    for k in range(d + 1):
        terms.append('...' + bond[k]); ops.append(ttw[k])
    return np.einsum(','.join(terms) + '->...' + ''.join(out), *ops)


def hadamard_cores(xA, xB):
    """Hadamard (elementwise-product) combine of two T3s' UNWEIGHTED cores (physical output shared,
    internal legs Kronecker) -- the core partner of T3Weights.kronecker, done here in the test."""
    ss = xA.stack_shape
    Bc = tuple(np.einsum('...ix,...jx->...ijx', a, b).reshape(ss + (a.shape[-2] * b.shape[-2], a.shape[-1]))
               for a, b in zip(xA.data[0], xB.data[0]))
    Gc = tuple(np.einsum('...aib,...cjd->...acijbd', a, b).reshape(
                   ss + (a.shape[-3] * b.shape[-3], a.shape[-2] * b.shape[-2], a.shape[-1] * b.shape[-1]))
               for a, b in zip(xA.data[1], xB.data[1]))
    return t3.TuckerTensorTrain(Bc, Gc)


class TestT3Weights(unittest.TestCase):
    def test_absorb_dense_oracle(self):
        """absorb_weights(x, W).to_dense() == the weights-inserted hand-einsum, across structures x stacks."""
        rng = np.random.default_rng(0)
        for struct in STRUCTURES:
            for ss in STACKS:
                with self.subTest(struct=struct, stack=ss):
                    x = t3.TuckerTensorTrain.randn(*struct, stack_shape=ss)
                    W = rand_weights(x, rng)
                    xw = t3w.t3_absorb_weights(x, W)
                    self.assertEqual(xw.ranks, x.ranks)                       # shape-preserving
                    ref = hand_weighted_dense(x, W)
                    self.assertLess(np.linalg.norm(xw.to_dense() - ref) / max(np.linalg.norm(ref), 1e-30), 1e-12)

    def test_absorb_identities(self):
        """all-ones weights absorb to x; absorb W then 1/W recovers x (edge cancellation)."""
        rng = np.random.default_rng(1)
        for struct in STRUCTURES:
            for ss in STACKS:
                with self.subTest(struct=struct, stack=ss):
                    x = t3.TuckerTensorTrain.randn(*struct, stack_shape=ss)
                    ones = t3w.T3Weights(tuple(np.ones(ss + (n,)) for n in x.tucker_ranks),
                                        tuple(np.ones(ss + (r,)) for r in x.tt_ranks))
                    self.assertLess(cw.corewise_norm(cw.corewise_sub(t3w.t3_absorb_weights(x, ones).data, x.data)), 1e-12)
                    W = rand_weights(x, rng)
                    back = t3w.t3_absorb_weights(t3w.t3_absorb_weights(x, W), W.reciprocal())
                    self.assertLess(cw.corewise_norm(cw.corewise_sub(back.data, x.data)), 1e-9)

    def test_from_t3svd(self):
        """from_t3svd returns the (nonnegative) singular values, shape-consistent with a minimal x."""
        for struct in STRUCTURES:
            for ss in [(), (2,)]:
                with self.subTest(struct=struct, stack=ss):
                    x = t3.TuckerTensorTrain.randn(*struct, stack_shape=ss)
                    W = t3w.T3Weights.from_t3svd(x)
                    self.assertEqual((W.tucker_ranks, W.tt_ranks), x.ranks)
                    for w in W.tucker_weights + W.tt_weights:
                        self.assertTrue(np.all(w >= -1e-12))                  # singular values are >= 0

    def test_absorb_refuses_weights_that_do_not_fit(self):
        """A weight of a wrong rank or stack is refused by the absorption, naming the weights."""
        rng = np.random.default_rng(2)
        x = t3.TuckerTensorTrain.randn((6, 7, 8), (2, 2, 2), (1, 2, 2, 1), stack_shape=(3,))
        t3w.t3_absorb_weights(x, rand_weights(x, rng))
        bad_rank = t3w.T3Weights(tuple(rng.standard_normal((3,) + (n,)) for n in (2, 2, 2)),
                                tuple(rng.standard_normal((3,) + (r,)) for r in (1, 2, 3, 1)))  # tt bond 3 != 2
        bad_stack = t3w.T3Weights(tuple(rng.standard_normal((5,) + (n,)) for n in (2, 2, 2)),
                                 tuple(rng.standard_normal((5,) + (r,)) for r in (1, 2, 2, 1)))  # stack 5 != 3
        for bad in (bad_rank, bad_stack):
            with self.assertRaisesRegex(ValueError, 'weights'):
                t3w.t3_absorb_weights(x, bad)

    def test_validate_raises(self):
        """Structural inconsistency raises (wrong tt length; ragged stack_shape)."""
        with self.assertRaises(ValueError):
            t3w.T3Weights((np.ones((2,)),), (np.ones((1,)),))                  # tt len 1 != d+1=2
        with self.assertRaises(ValueError):
            t3w.T3Weights((np.ones((3, 2)),), (np.ones((3, 1)), np.ones((4, 1))))  # ragged stack (3 vs 4)

    def test_weighted_norm_inner(self):
        """weighted_norm/weighted_inner match the dense (weights-inserted) norm/inner, over structures x stacks."""
        rng = np.random.default_rng(4)
        for struct in STRUCTURES:
            for ss in STACKS:
                with self.subTest(struct=struct, stack=ss):
                    xA = t3.TuckerTensorTrain.randn(*struct, stack_shape=ss); WA = rand_weights(xA, rng)
                    xB = t3.TuckerTensorTrain.randn(*struct, stack_shape=ss); WB = rand_weights(xB, rng)
                    dA, dB = hand_weighted_dense(xA, WA), hand_weighted_dense(xB, WB)
                    ax = tuple(range(len(ss), dA.ndim))          # non-stack (mode) axes -> reduce to stack_shape
                    ref_norm = np.sqrt((dA ** 2).sum(axis=ax))
                    ref_inner = (dA * dB).sum(axis=ax)
                    self.assertLess(np.abs(np.asarray(t3w.t3_weighted_norm(xA, WA)) - ref_norm).max(),
                                    1e-10 * (ref_norm.max() + 1))
                    self.assertLess(np.abs(np.asarray(t3w.t3_weighted_inner(xA, WA, xB, WB)) - ref_inner).max(),
                                    1e-10 * (np.abs(ref_inner).max() + 1))

    def test_concatenate(self):
        """concatenate: ranks add; values are the per-edge last-axis concatenation (the '+' combine)."""
        rng = np.random.default_rng(6)
        x = t3.TuckerTensorTrain.randn((6, 7, 8), (2, 2, 2), (1, 2, 2, 1), stack_shape=(2, 3))
        WA, WB = rand_weights(x, rng), rand_weights(x, rng)
        C = WA.concatenate(WB)
        self.assertEqual(C.tucker_ranks, tuple(2 * n for n in x.tucker_ranks))
        self.assertEqual(C.tt_ranks, tuple(2 * r for r in x.tt_ranks))
        for a, b, c in zip(WA.tucker_weights + WA.tt_weights, WB.tucker_weights + WB.tt_weights,
                           C.tucker_weights + C.tt_weights):
            self.assertTrue(np.allclose(c, np.concatenate([a, b], axis=-1)))

    def test_kronecker_hadamard(self):
        """kronecker: ranks multiply, and it IS the weight of the Hadamard product -- absorb(kron cores,
        kron weights).to_dense() == elementwise product of the two represented tensors (verifies A-major)."""
        rng = np.random.default_rng(5)
        for struct in STRUCTURES:
            for ss in [(), (2,)]:
                with self.subTest(struct=struct, stack=ss):
                    xA = t3.TuckerTensorTrain.randn(*struct, stack_shape=ss); WA = rand_weights(xA, rng)
                    xB = t3.TuckerTensorTrain.randn(*struct, stack_shape=ss); WB = rand_weights(xB, rng)
                    dA, dB = hand_weighted_dense(xA, WA), hand_weighted_dense(xB, WB)
                    WC = WA.kronecker(WB)
                    self.assertEqual(WC.tucker_ranks, tuple(a * b for a, b in zip(xA.tucker_ranks, xB.tucker_ranks)))
                    dC = t3w.t3_absorb_weights(hadamard_cores(xA, xB), WC).to_dense()
                    self.assertLess(np.linalg.norm(dC - dA * dB) / max(np.linalg.norm(dA * dB), 1e-30), 1e-11)

    def test_kronecker_of_operands_of_different_ranks(self):
        """The ranks multiply edge by edge, also where the two operands' ranks differ."""
        rng = np.random.default_rng(6)
        xA = t3.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 3, 1))
        xB = t3.TuckerTensorTrain.randn((4, 5, 6), (3, 2, 4), (1, 3, 2, 1))
        WC = rand_weights(xA, rng).kronecker(rand_weights(xB, rng))
        self.assertEqual(WC.tucker_ranks, (6, 6, 8))
        self.assertEqual(WC.tt_ranks, (1, 6, 6, 1))

    def test_structural_ops(self):
        """reverse / stack / unstack round-trips; reverse mirrors TuckerTensorTrain.reverse."""
        rng = np.random.default_rng(3)
        x = t3.TuckerTensorTrain.randn((5, 6, 7, 5), (2, 3, 3, 2), (1, 2, 3, 2, 1), stack_shape=(2, 3))
        W = rand_weights(x, rng)
        self.assertEqual(W.reverse().tt_ranks, x.tt_ranks[::-1])
        self.assertEqual(W.reverse().reverse().tucker_ranks, W.tucker_ranks)
        Wr = t3w.T3Weights.stack(W.unstack())
        for a, b in zip(Wr.tucker_weights + Wr.tt_weights, W.tucker_weights + W.tt_weights):
            self.assertTrue(np.allclose(a, b))


def make_tangent(struct, C, K):
    x = t3.TuckerTensorTrain.randn(*struct, stack_shape=C)
    frame = bvf.t3_orthogonal_representations(x).frame
    return t3m.MANIFOLD.randn(frame, tangent_stack_shape=K, entrywise=True)   # coordinates stack = K + C


def rand_frame_weights(v, rng, stack_shape=None):
    """A random metric at v's frame. A T3FrameWeights is FRAME-LIKE: it carries the frame stack C, NOT
    the coordinates' K + C (one metric per base point, shared by the K tangents there). Pass
    ``stack_shape`` to override (the tests use it to build a deliberately non-frame-like weight)."""
    V, H = v.coordinates
    ss = v.frame.stack_shape if stack_shape is None else stack_shape   # C
    d = len(V)
    return t3w.T3FrameWeights(
        tuple(rng.standard_normal(ss + (H[i].shape[-2],)) for i in range(d)),   # down <- nD
        tuple(rng.standard_normal(ss + (V[i].shape[-2],)) for i in range(d)),   # up   <- nU
        tuple(rng.standard_normal(ss + (H[i].shape[-3],)) for i in range(d)),   # left <- rL
        tuple(rng.standard_normal(ss + (H[i].shape[-1],)) for i in range(d)))   # right<- rR


def hand_frame_metric_sq(v, W):
    """Independent hand computation of the weighted tangent metric ||v||^2_W = sum of weighted Frobenius^2.

    Does its own C -> K + C broadcast (numpy right-alignment on the reshaped weight), so it checks the
    library's broadcast rather than borrowing it."""
    V, H = v.coordinates
    ss = v.stack_shape                   # K + C
    wss = W.stack_shape                  # C (frame-like); broadcasts over the K axes by right-alignment
    ns, d = len(ss), len(V)
    down, up, lf, rt = W.data

    def wfro2(arr, wts):
        w = arr
        for k, wt in enumerate(wts):
            shp = wss + tuple(wt.shape[-1] if j == k else 1 for j in range(arr.ndim - ns))
            w = w * wt.reshape(shp)
        return (w * w).sum(axis=tuple(range(ns, arr.ndim)))

    return (sum(wfro2(V[i], [up[i]]) for i in range(d))
            + sum(wfro2(H[i], [lf[i], down[i], rt[i]]) for i in range(d)))


CK_STACKS = [((), ()), ((), (2,)), ((2,), ()), ((2,), (2, 3))]   # (C, K)


class TestT3FrameWeights(unittest.TestCase):
    def test_weighted_metric(self):
        """T3Tangent.weighted_norm matches the hand metric; all-ones weights == corewise_norm; over
        structures x (C,K) stacks (including a non-trivial K=(2,3))."""
        rng = np.random.default_rng(0)
        for struct in STRUCTURES[:2]:                 # d=3 and d=4 (skip d=1: no interior)
            for C, K in CK_STACKS:
                with self.subTest(struct=struct, C=C, K=K):
                    v = make_tangent(struct, C, K)
                    W = rand_frame_weights(v, rng)
                    ref = np.sqrt(np.asarray(hand_frame_metric_sq(v, W)))
                    self.assertLess(np.abs(np.asarray(t3w.weighted_norm(v, W)) - ref).max(), 1e-10 * (ref.max() + 1))
                    ones = t3w.T3FrameWeights(*[tuple(np.ones_like(w) for w in fam) for fam in W.data])
                    self.assertLess(np.abs(np.asarray(t3w.weighted_norm(v, ones)) - np.asarray(v.coordinate_norm())).max(), 1e-11)

    def test_weighted_inner(self):
        """weighted_inner(self) == weighted_norm^2; symmetric; matches the metric."""
        rng = np.random.default_rng(1)
        for struct in STRUCTURES[:2]:
            for C, K in [((), ()), ((2,), (2,))]:
                with self.subTest(struct=struct, C=C, K=K):
                    v = make_tangent(struct, C, K)
                    W = rand_frame_weights(v, rng)
                    self.assertLess(np.abs(np.asarray(t3w.weighted_inner(v, v, W))
                                           - np.asarray(t3w.weighted_norm(v, W)) ** 2).max(), 1e-9)
                    w2 = t3m.MANIFOLD.randn(v.frame, tangent_stack_shape=K, entrywise=True)  # another tangent at the SAME frame
                    a = np.asarray(t3w.weighted_inner(v, w2, W)); b = np.asarray(t3w.weighted_inner(w2, v, W))
                    self.assertLess(np.abs(a - b).max(), 1e-9)       # symmetry

    def test_reciprocal_identity(self):
        """up->V, down/left/right->H legs undo under reciprocal: absorb then reciprocal-absorb recovers v."""
        import t3toolbox.backend.algebra.fv_operations as fv
        rng = np.random.default_rng(2)
        v = make_tangent(STRUCTURES[0], (), (2,))
        W = rand_frame_weights(v, rng)
        wvar = t3w_backend.fv_absorb_weights(v.coordinates, W.data)
        back = t3w_backend.fv_absorb_weights(wvar, W.reciprocal().data)
        self.assertLess(cw.corewise_norm(cw.corewise_sub(back, v.coordinates)), 1e-9)

    def test_absorb_and_validate_refuse(self):
        """absorb_weights refuses a wrong rank; validate refuses a wrong family length / ragged stack."""
        rng = np.random.default_rng(3)
        v = make_tangent(STRUCTURES[0], (), ())
        W = rand_frame_weights(v, rng)
        bad = t3w.T3FrameWeights(W.down_weights, W.up_weights, W.left_weights,
                                 tuple(np.ones(r + 1) for r in W.right_ranks))   # perturb right ranks
        with self.assertRaisesRegex(ValueError, 'weights'):
            t3w.absorb_weights(v, bad)
        with self.assertRaises(ValueError):
            t3w.T3FrameWeights((np.ones(2),), (np.ones(2),), (np.ones(1),), (np.ones(2), np.ones(1)))  # ragged lengths

    def test_frame_like_stack(self):
        """A T3FrameWeights is FRAME-LIKE: a C-stacked metric pairs with a K+C tangent (the K tangents at
        one frame share the one metric) and gives the same numbers as an explicitly K-tiled weight. This is
        the canonical Grasedyck-Kramer shape -- from_t3weights(from_t3svd(x)) is C-stacked -- and was the
        case the pre-S0 predicate wrongly rejected."""
        import t3toolbox.backend.algebra.fv_operations as fv
        rng = np.random.default_rng(11)
        C, K = (3,), (5,)
        v = make_tangent(STRUCTURES[0], C, K)
        self.assertEqual(v.frame.stack_shape, C)
        self.assertEqual(v.stack_shape, K + C)

        W = rand_frame_weights(v, rng)                    # stack C -- frame-like
        self.assertEqual(W.stack_shape, C)

        # Tiling the metric over K must change nothing: the leading '...' broadcast IS the tiling.
        # (Reference via the backend, which is blind to the frame -- the frontend now rejects a K+C weight.)
        W_tiled = t3w.T3FrameWeights(*[tuple(np.broadcast_to(w, K + w.shape).copy() for w in fam)
                                       for fam in W.data])
        got = np.asarray(t3w.weighted_norm(v, W))
        ref = np.asarray(t3w_backend.fv_weighted_norm(v.coordinates, W_tiled.data, len(K + C)))
        self.assertEqual(got.shape, K + C)
        self.assertLess(np.abs(got - ref).max(), 1e-12 * (ref.max() + 1))

        # The GK metric really is C-stacked, and really does pair with a K-stack of tangents.
        x = t3.TuckerTensorTrain.randn(*STRUCTURES[0], stack_shape=C)
        frame = bvf.t3_orthogonal_representations(x).frame
        gk = t3w.T3FrameWeights.from_t3weights(t3w.T3Weights.from_t3svd(x)).reciprocal()
        self.assertEqual(gk.stack_shape, C)
        self.assertEqual(np.asarray(t3w.weighted_norm(t3m.MANIFOLD.randn(frame, tangent_stack_shape=K, entrywise=True), gk)).shape, K + C)

    def test_tangent_rejects_non_frame_stack(self):
        """The tangent's methods refuse a weight whose stack is not the frame's C: a K+C weight would silently
        weight the K tangents at ONE frame with K DIFFERENT metrics. The backend absorption is blind to the
        frame and accepts it (it reads as C_w = K+C -- that many base points, one tangent each); only the
        tangent has enough information to refuse."""
        rng = np.random.default_rng(12)
        C, K = (3,), (5,)
        v = make_tangent(STRUCTURES[0], C, K)

        W_bad = rand_frame_weights(v, rng, stack_shape=K + C)   # NOT frame-like
        for name, op in (('weighted_norm',  lambda: t3w.weighted_norm(v, W_bad)),
                         ('weighted_inner', lambda: t3w.weighted_inner(v, v, W_bad)),
                         ('absorb_weights', lambda: t3w.absorb_weights(v, W_bad))):
            with self.subTest(op=name), self.assertRaises(ValueError):
                op()

        # A stack that is not even a trailing part of the coordinate stack.
        W_worse = rand_frame_weights(v, rng, stack_shape=K)      # (5,) is not a suffix of (5, 3)
        with self.assertRaises(ValueError):
            t3w.weighted_norm(v, W_worse)

    def test_backend_norm_inner_match_frontend(self):
        """The backend fv_weighted_norm / fv_weighted_inner equal the T3Tangent methods."""
        import t3toolbox.backend.algebra.fv_operations as fv
        rng = np.random.default_rng(7)
        v = make_tangent(STRUCTURES[0], (), (2,))
        w = t3m.MANIFOLD.randn(v.frame, tangent_stack_shape=(2,), entrywise=True)
        W = rand_frame_weights(v, rng)
        ns = len(v.stack_shape)
        self.assertTrue(np.allclose(np.asarray(t3w_backend.fv_weighted_norm(v.coordinates, W.data, ns)),
                                    np.asarray(t3w.weighted_norm(v, W))))
        self.assertTrue(np.allclose(np.asarray(t3w_backend.fv_weighted_inner(v.coordinates, w.coordinates, W.data, ns)),
                                    np.asarray(t3w.weighted_inner(v, w, W))))

    def test_absorb_weights_frontend(self):
        """the backend fv_absorb_weights -> coordinates; T3Tangent.absorb_weights -> T3Tangent (same frame,
        weighted coordinates); coordinate_norm of the result equals weighted_norm."""
        import t3toolbox.backend.algebra.fv_operations as fv
        rng = np.random.default_rng(8)
        v = make_tangent(STRUCTURES[1], (), (2,))
        W = rand_frame_weights(v, rng)
        wv_s = t3w_backend.fv_absorb_weights(v.coordinates, W.data)
        vw = t3w.absorb_weights(v, W)
        self.assertIsInstance(vw, bvf.T3Tangent)
        self.assertIs(vw.frame, v.frame)                          # same frame (untouched)
        self.assertTrue(all(np.array_equal(a, b)                  # method's coordinates == the backend's
                            for fa, fb in zip(wv_s, vw.coordinates) for a, b in zip(fa, fb)))
        self.assertTrue(np.allclose(np.asarray(vw.coordinate_norm()), np.asarray(t3w.weighted_norm(v, W))))

    def test_from_t3weights(self):
        """from_t3weights: down=up=tucker, left=tt[:-1], right=tt[1:]; consistent with a minimal tangent."""
        for struct in STRUCTURES[:2]:
            with self.subTest(struct=struct):
                x = t3.TuckerTensorTrain.randn(*struct)
                Wt = t3w.T3Weights.from_t3svd(x)
                Wf = t3w.T3FrameWeights.from_t3weights(Wt)
                for a, b in zip(Wf.down_weights, Wt.tucker_weights):   self.assertTrue(np.array_equal(a, b))
                for a, b in zip(Wf.up_weights, Wt.tucker_weights):     self.assertTrue(np.array_equal(a, b))
                for a, b in zip(Wf.left_weights, Wt.tt_weights[:-1]):  self.assertTrue(np.array_equal(a, b))
                for a, b in zip(Wf.right_weights, Wt.tt_weights[1:]):  self.assertTrue(np.array_equal(a, b))
                frame = bvf.t3_orthogonal_representations(x).frame        # nU==nD for minimal x
                t3w.absorb_weights(t3m.MANIFOLD.randn(frame, entrywise=True), Wf)              # fits: not refused

    def test_concat_kron_reverse(self):
        """concatenate ranks add; kronecker ranks multiply; reverse swaps left<->right and reverses."""
        rng = np.random.default_rng(4)
        v = make_tangent(STRUCTURES[1], (2,), (2,))
        W = rand_frame_weights(v, rng)
        self.assertEqual(W.concatenate(W).down_ranks, tuple(2 * n for n in W.down_ranks))
        self.assertEqual(W.kronecker(W).left_ranks, tuple(n * n for n in W.left_ranks))
        self.assertEqual(W.reverse().left_ranks, W.right_ranks[::-1])   # left<->right swap + reverse
        Wr = t3w.T3FrameWeights.stack(W.unstack())
        self.assertTrue(all(np.allclose(a, b) for fa, fb in zip(Wr.data, W.data) for a, b in zip(fa, fb)))

    def test_stores_are_named_by_side(self):
        """T3FrameWeights' same-spelling fields and ranks (plan section 5.2), at a frame whose stores all differ, the
        weights built per store from the physical frame (``from_t3weights`` copies one Tucker vector into both):
        ``down_weights`` are sized by the Tucker factors' rows, the TT coordinates' middle leg; ``up_weights`` by the
        TT-shaped cores' middle leg, the Tucker coordinates' rows."""
        np.random.seed(0)
        F = bvf.t3_orthogonal_representations(t3.TuckerTensorTrain.randn((5, 6, 7), (3, 6, 2), (1, 2, 5, 1))).frame
        down, up, left, right = (tuple(np.arange(1.0, c.shape[axis] + 1) for c in cores)
                                 for cores, axis in zip(F.data, (0, 1, 0, 2)))
        W = t3w.T3FrameWeights(down_weights=down, up_weights=up, left_weights=left, right_weights=right)
        self.assertIs(W.data[0], down)
        self.assertIs(W.data[1], up)
        self.assertEqual(W.down_ranks, tuple(c.shape[0] for c in F.data[0]))          # (3, 6, 2)
        self.assertEqual(W.up_ranks, tuple(c.shape[1] for c in F.data[1]))            # (2, 4, 2)
        v = t3m.MANIFOLD.project_ambient(F, t3.TuckerTensorTrain.randn((5, 6, 7), (5, 6, 7), (1, 5, 7, 1)))
        self.assertEqual(W.down_ranks, tuple(h.shape[1] for h in v.tt_coordinates))
        self.assertEqual(W.up_ranks, tuple(g.shape[0] for g in v.tucker_coordinates))
        t3w.absorb_weights(v, W)                                                             # fits: not refused


class TestT3svdFrameGauge(unittest.TestCase):
    """Review 2026-08-22 (S14): the frame a singular-value metric pairs with must carry the singular basis.
    t3svd_orthogonal_representations keeps the T3-SVD gauge exactly; the default sweep does not."""

    def test_frame_is_in_the_t3svd_gauge(self):
        rng = np.random.default_rng(0)
        for structure in STRUCTURES:
            for C in STACKS:
                with self.subTest(structure=structure, stack=C):
                    np.random.seed(1)
                    x = t3.TuckerTensorTrain.randn(*structure, stack_shape=C)
                    p, *svals = bvf.t3svd_orthogonal_representations(x)
                    sigma = t3w.T3Weights(*svals)
                    frame = p.frame
                    xs, st, stt = x.t3svd()
                    for D, Bx in zip(frame.down_tucker_cores, xs.tucker_cores):
                        self.assertLess(float(np.max(np.abs(np.asarray(D) - np.asarray(Bx)))), 1e-12)
                    self.assertTrue(np.all(frame.is_orthogonal()))
                    self.assertLess(float(np.max(np.abs(np.asarray(p.to_t3().to_dense()) - np.asarray(x.to_dense())))),
                                    1e-9 * (1 + float(np.max(np.abs(np.asarray(x.to_dense()))))))
                    W = t3w.T3FrameWeights.from_t3weights(sigma)
                    t3w.absorb_weights(bvf.T3Tangent(frame, p.centers), W)                  # fits: not refused
                    self.assertTrue(all(np.allclose(a, b) for a, b in zip(sigma.tucker_weights, st)))
                    # the default sweep (no flag) is NOT in that gauge -- the bug the helper exists for
                    if max(structure[1]) > 1:
                        default_frame = bvf.t3_orthogonal_representations(xs).frame
                        dev = max(float(np.max(np.abs(np.abs(np.einsum('...ai,...bi->...ab', np.asarray(D), np.asarray(Bx)))
                                                         - np.eye(D.shape[-2]))))
                                  for D, Bx in zip(default_frame.down_tucker_cores, xs.tucker_cores) if D.shape[-2] > 1)
                        self.assertGreater(dev, 1e-3)

    def test_uniform_twin_matches_ragged(self):
        import t3toolbox.uniform as ut3
        for structure in STRUCTURES[:2]:
            for C in STACKS:
                with self.subTest(structure=structure, stack=C):
                    np.random.seed(2)
                    x = t3.TuckerTensorTrain.randn(*structure, stack_shape=C)
                    p, *svals = bvf.t3svd_orthogonal_representations(x)
                    sigma = t3w.T3Weights(*svals)
                    frame = p.frame
                    ux, x_masks = ut3.from_t3(x)
                    up, masks, *usvals = ut3.t3svd_orthogonal_representations(ux, x_masks)
                    usigma = t3w.UT3Weights(*usvals, ut3.t3svd(ux, x_masks)[1])
                    v = ut3.UT3TangentSupercores(up.frame, up.centers)
                    t3w.absorb_weights(v, t3w.UT3FrameWeights.from_ut3weights(usigma), masks)          # fits: not refused
                    self.assertTrue(np.all(ut3.frame_is_orthogonal(up.frame, masks)))
                    self.assertLess(float(np.max(np.abs(ut3.to_dense(*ut3.base_point_to_ut3(up, masks)) - np.asarray(p.to_t3().to_dense())))),
                                    1e-9 * (1 + float(np.max(np.abs(np.asarray(x.to_dense()))))))
                    if not C:                                     # to_t3frame() is a tree when stacked
                        rf = ut3.to_t3frame(up.frame, masks)
                        for D, Dr in zip(rf.down_tucker_cores, frame.down_tucker_cores):
                            self.assertLess(float(np.max(np.abs(np.abs(np.asarray(D)) - np.abs(np.asarray(Dr))))), 1e-10)


if __name__ == "__main__":
    unittest.main()


class TestWeightsConsistencyGuards(unittest.TestCase):
    """Review R1-15 / R10-6: a mismatched T3Weights fails with a structural ValueError naming the
    ranks/stacks, instead of a deep einsum broadcast error or a silent mis-stacked broadcast. The
    documented broadcast -- ONE unstacked metric over a stacked train -- still works."""

    def setUp(self):
        np.random.seed(0)
        self.x = t3.TuckerTensorTrain.randn((5, 6, 7), (2, 3, 3), (1, 2, 3, 1))
        self.W = t3w.T3Weights.from_t3svd(self.x)

    def test_wrong_ranks_raise_structurally(self):
        xbad = t3.TuckerTensorTrain.randn((5, 6, 7), (3, 3, 3), (1, 3, 3, 1))
        for op in (lambda: t3w.t3_absorb_weights(xbad, self.W),
                   lambda: t3w.t3_weighted_norm(xbad, self.W),
                   lambda: t3w.t3_weighted_inner(self.x, self.W, xbad, self.W)):
            with self.assertRaises(ValueError):
                op()

    def test_use_orthogonalization_kwarg_parity(self):
        """H2-6 / R10-7: the ragged weighted frontends take use_orthogonalization (backend/uniform
        parity)."""
        a = float(t3w.t3_weighted_norm(self.x, self.W))
        b = float(t3w.t3_weighted_norm(self.x, self.W, use_orthogonalization=False))
        self.assertLess(abs(a - b), 1e-8 * (abs(a) + 1))
        c = float(t3w.t3_weighted_inner(self.x, self.W, self.x, self.W, use_orthogonalization=False))
        self.assertLess(abs(c - a * a), 1e-6 * (a * a + 1))

    def test_one_set_of_weights_for_a_stack_is_asked_for(self):
        x3 = t3.TuckerTensorTrain.randn((5, 6, 7), (2, 3, 3), (1, 2, 3, 1), stack_shape=(3,))
        one = t3w.T3Weights.stack((self.W,))                  # an axis of size 1: one set of weights for the stack
        y, n3 = t3w.t3_absorb_weights(x3, one), t3w.t3_weighted_norm(x3, one)
        for k, xk in enumerate(x3.unstack()):
            expected = t3w.t3_absorb_weights(xk, self.W).to_dense()
            np.testing.assert_allclose(y.to_dense()[k], expected, atol=1e-10)
            np.testing.assert_allclose(n3[k], np.linalg.norm(expected), rtol=1e-8)
        with self.assertRaisesRegex(ValueError, 'axes of size 1'):
            t3w.t3_absorb_weights(x3, self.W)                 # no stack: not repeated without being asked
        x2 = t3.TuckerTensorTrain.randn((5, 6, 7), (2, 3, 3), (1, 2, 3, 1), stack_shape=(2,))
        W2 = t3w.T3Weights.from_t3svd(x2)                     # stack (2,) weights ...
        with self.assertRaises(ValueError):
            t3w.t3_absorb_weights(x3, W2)                     # ... on a stack (3,) train: structural error
        with self.assertRaises(ValueError):
            t3w.t3_weighted_norm(x3, W2)
