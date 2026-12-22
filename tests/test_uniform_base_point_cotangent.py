# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""The uniform base point, tangent and cotangent, and one geometry for both layers.

Each uniform object is the ragged one packed at padded widths above its ranks, with finite junk in every padded slot
(:func:`_junk`), so a uniform operation and the ragged one act on the same frame and coordinates. Every uniform result
is compared with the ragged operation's result and with a dense tensor contracted here with ``np.einsum`` from the
ragged cores (:func:`_dense`, :func:`_slot_terms`). Mode sizes and ranks differ from each other, ``d = 1, 2, 4``, the
frame stack ``C`` and the vector stack ``K`` are exercised, and the point is scaled far from norm 1. The last class
checks that a call mixing the layers is refused, member by member.
"""
import os
import tempfile
import unittest

import numpy as np

import t3toolbox.tucker_tensor_train as t3
import t3toolbox.uniform_tucker_tensor_train as ut3
import t3toolbox.tangent_vectors as bvf
import t3toolbox.uniform_tangent_vectors as ubv
import t3toolbox.manifold as t3m
import t3toolbox.backend.base.common as common
import t3toolbox.backend.algebra.ufv_masking as masking

M = t3m.MANIFOLD
SCALE = 37.0                     # ||x|| far from 1
#        shape            Tucker ranks     TT ranks (minimal)
SIZES = {1: ((5,),         (1,),            (1, 1)),
         2: ((5, 6),       (3, 3),          (1, 3, 1)),
         4: ((5, 6, 7, 4), (3, 4, 2, 2),    (1, 3, 4, 2, 1))}
DS = (1, 2, 4)
STACKS = (((), ()), ((2,), ()), ((), (3,)), ((2,), (3,)))     # (C, K)


# ------------------------------------------------------------------------------------------------ dense ground truth
def _dense(tucker, tt):
    """The tensor of ``1 -- G0 -- ... -- G(d-1) -- 1`` with ``B_i`` below ``G_i`` (unstacked cores)."""
    out = np.ones(tt[0].shape[0])
    for B, G in zip(tucker, tt):
        out = np.einsum('...a,anb,nN->...Nb', out, G, B)
    return out @ np.ones(out.shape[-1])


def _slot_terms(frame, coordinates):
    """The ``2d`` slot networks of an unstacked ragged frame ``(D, U, L, R)`` with coordinates ``(V, H)``."""
    D, U, L, R = frame
    V, H = coordinates
    d = len(D)
    tucker = [_dense(D[:i] + (V[i],) + D[i + 1:], L[:i] + (U[i],) + R[i + 1:]) for i in range(d)]
    tt = [_dense(D, L[:i] + (H[i],) + R[i + 1:]) for i in range(d)]
    return tucker + tt


def _at(cores, idx):
    """Nested tuples of arrays, each indexed at the leading ``idx``."""
    return tuple(_at(c, idx) if isinstance(c, tuple) else np.asarray(c)[idx] for c in cores)


def _vector_dense(v, kidx=(), cidx=()):
    """The tensor of one vector of the ragged ``v`` (``kidx`` in ``K``, ``cidx`` in ``C``), by hand."""
    return sum(_slot_terms(_at(v.frame.data, cidx), _at(v.coordinates, kidx + cidx)))


def _uniform_dense(u, kidx=(), cidx=()):
    """The tensor of one vector of the uniform ``u``, by hand from its ragged twin."""
    leaf = u.to_t3tangent()
    for i in kidx + cidx:
        leaf = leaf[i]
    return sum(_slot_terms(leaf.frame.data, leaf.coordinates))


# ------------------------------------------------------------------------------------------------ uniform, with junk
def _widths(frame: bvf.T3Frame):
    """Padded widths above the frame's ranks, so that every core has a padded region."""
    return dict(N=max(frame.shape) + 2, nD=max(frame.down_ranks) + 1, nU=max(frame.up_ranks) + 1,
                rL=max(frame.left_ranks) + 1, rR=max(frame.right_ranks) + 1)


def _junk_where(real, arrays, rng):
    return tuple(np.where(m, a, 100.0 * rng.standard_normal(np.shape(a))) for m, a in zip(real, arrays))


def _junk_frame(f: ubv.UT3Frame, rng) -> ubv.UT3Frame:
    real = common._supercore_real_slots(masking.ufv_apply_frame_masks, f.supercores, (f.shape, f.masks.data))
    return ubv.UT3Frame(*_junk_where(real, f.supercores, rng), f.shape, f.masks)


def _junk_coordinates(frame: ubv.UT3Frame, coordinates, rng):
    V, H = coordinates
    masks = masking.ufv_coordinate_masks_over_stack(frame.masks.data, frame.stack_shape, V.shape[1:-2])
    real = common._supercore_real_slots(lambda c: masking.ufv_apply_coordinates_masks(c, frame.shape, masks), (V, H))
    return _junk_where(real, (V, H), rng)


def _junk(obj, frame=None, seed=11):
    """``obj`` (a uniform base point, tangent or cotangent) with finite junk in every padded slot; ``frame``, if given,
    replaces its frame (to share one junked frame object)."""
    rng = np.random.default_rng(seed)
    if isinstance(obj, ubv.UT3BasePoint):
        f = _junk_frame(obj.frame, rng) if frame is None else frame
        return ubv.UT3BasePoint(f, _junk_coordinates(f, obj.centers, rng))
    f = _junk_frame(obj.frame, rng) if frame is None else frame
    return type(obj)(f, _junk_coordinates(f, obj.coordinates, rng))


def _random_point(d, C=(), seed=0):
    np.random.seed(seed)
    return SCALE * t3.TuckerTensorTrain.randn(*SIZES[d], stack_shape=C)


def _both(d, C=(), seed=0):
    """The ragged base point of a random ``x`` and its uniform twin, packed wide, with junk in the padding."""
    x = _random_point(d, C, seed)
    p = bvf.t3_orthogonal_representations(x)
    return x, p, _junk(ubv.UT3BasePoint.from_t3basepoint(p, **_widths(p.frame)))


def _uniform_tangent(v: bvf.T3Tangent, up: ubv.UT3BasePoint) -> ubv.UT3Tangent:
    """The ragged ``v`` at ``up``'s (junked) frame, its own padding junked."""
    w = _widths(v.frame)
    return _junk(ubv.UT3Tangent.from_t3tangent(v, **w), frame=up.frame, seed=12)


def _gappy(obj):
    """``obj`` (a uniform base point, tangent or cotangent) with every down slot and every left-basis bond slot moved
    one place along its padded leg (``np.roll``): the same objects, with masks that are not a prefix and do not
    start at slot 0."""
    f = obj.frame
    D, U, L, R = f.supercores
    dm, um, lm, rm = f.masks.data
    roll = np.roll
    frame = ubv.UT3Frame(roll(D, 1, -2), roll(U, 1, -3), roll(roll(roll(L, 1, -3), 1, -2), 1, -1), roll(R, 1, -2),
                         f.shape, ubv.UT3FrameMasks(roll(dm, 1, -1), um, roll(lm, 1, -1), rm))
    V, H = obj.centers if isinstance(obj, ubv.UT3BasePoint) else obj.coordinates
    moved = (V, roll(roll(H, 1, -3), 1, -2))
    return ubv.UT3BasePoint(frame, moved) if isinstance(obj, ubv.UT3BasePoint) else type(obj)(frame, moved)


def _varying_ranks(seed=21):
    """Two ragged base points of different ranks (one stack element each) and their uniform stack, at common
    widths with junk in the padding: ranks that vary across ``C``."""
    np.random.seed(seed)
    xs = [SCALE * t3.TuckerTensorTrain.randn((5, 6, 7, 4), n, r)
          for n, r in (((3, 4, 2, 2), (1, 3, 4, 2, 1)), ((2, 2, 2, 2), (1, 2, 2, 2, 1)))]
    ps = [bvf.t3_orthogonal_representations(x) for x in xs]
    widths = _widths(ps[0].frame)
    return ps, _junk(ubv.UT3BasePoint.stack(tuple(ubv.UT3BasePoint.from_t3basepoint(p, **widths) for p in ps)))


def _scaled_tied(x, sharing):
    """``x`` with tied Tucker factors at its own ranks, scaled by ``SCALE`` through a TT core (the factors stay tied)."""
    y = x.share(sharing, max_tucker_ranks=x.tucker_ranks, max_tt_ranks=x.tt_ranks)
    B, G = y.data
    return t3.TuckerTensorTrain(B, (SCALE * G[0],) + tuple(G[1:]))


class TestBasePoint(unittest.TestCase):

    def test_to_ut3_as_tangent_and_consistency(self):
        for d in DS:
            for C, _ in STACKS:
                with self.subTest(d=d, C=C):
                    x, p, up = _both(d, C)
                    X = x.to_dense()
                    np.testing.assert_allclose(up.to_ut3().to_dense(), X, atol=1e-10 * SCALE)
                    u = up.as_tangent()
                    self.assertTrue(np.all(u.is_gauged()))
                    for cidx in np.ndindex(*C):
                        np.testing.assert_allclose(_uniform_dense(u, (), cidx), X[cidx], atol=1e-10 * SCALE)
                    self.assertTrue(np.all(np.asarray(up.consistency_residual) < 1e-12))
                    Vc, Hc = up.centers
                    bad = ubv.UT3BasePoint(up.frame, (Vc, 1.5 * Hc))           # the TT centers of 1.5 x
                    if d > 1:
                        np.testing.assert_allclose(bad.consistency_residual,
                                                   np.asarray(bvf.T3BasePoint(p.frame, (p.centers[0], tuple(
                                                       1.5 * h for h in p.centers[1]))).consistency_residual))

    def test_native_orthogonalization_is_the_point(self):
        for d in DS:
            with self.subTest(d=d):
                x = _random_point(d, (2,))
                up = ubv.ut3_orthogonal_representations(ut3.UniformTuckerTensorTrain.from_t3(x))
                self.assertTrue(np.all(up.frame.is_orthogonal()) and np.all(up.is_consistent()))
                np.testing.assert_allclose(up.to_ut3().to_dense(), x.to_dense(), atol=1e-10 * SCALE)
                np.testing.assert_allclose(M.base_point(ut3.UniformTuckerTensorTrain.from_t3(x)).to_ut3().to_dense(),
                                           x.to_dense(), atol=1e-10 * SCALE)

    def test_converters_round_trip(self):
        for C in ((), (2,)):
            with self.subTest(C=C):
                _, p, up = _both(4, C)
                back = up.to_t3basepoint()
                leaves = [back] if not C else list(back)
                for c, q in enumerate(leaves):
                    ref = p if not C else bvf.T3BasePoint(bvf.T3Frame(*_at(p.frame.data, (c,))), _at(p.centers, (c,)))
                    self.assertTrue(bool(q.allclose(ref, rtol=0.0, atol=1e-14)))

    def test_save_load_and_allclose(self):
        _, _, up = _both(4, (2,))
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, 'p.npz')
            up.save(path)
            q = ubv.UT3BasePoint.load(path)
        self.assertTrue(np.all(q.allclose(up, rtol=0.0)))
        moved = ubv.UT3BasePoint(up.frame, (up.centers[0], up.centers[1] * 1.01))
        self.assertFalse(np.any(moved.allclose(up)))

    def test_stack_unstack_reverse(self):
        x, p, up = _both(4, (2,))
        self.assertTrue(np.all(ubv.UT3BasePoint.stack(up.unstack()).allclose(up, rtol=0.0)))
        r = up.reverse()
        np.testing.assert_allclose(r.to_ut3().to_dense(), np.transpose(x.to_dense(), (0, 4, 3, 2, 1)),
                                   atol=1e-10 * SCALE)


class TestTangent(unittest.TestCase):

    def test_gauged_inner_norm_against_ragged_and_dense(self):
        for d in DS:
            for C, K in STACKS:
                with self.subTest(d=d, C=C, K=K):
                    _, p, up = _both(d, C)
                    a, b = M.randn(p.frame, K, entrywise=True), M.randn(p.frame, K, entrywise=True)
                    ua, ub = _uniform_tangent(a, up), _uniform_tangent(b, up)
                    g = ua.gauged()
                    inner, norm = np.asarray(M.inner(ua, ub)), np.asarray(M.norm(ub))
                    self.assertEqual(inner.shape, K + C)
                    np.testing.assert_allclose(inner, M.inner(a, b), rtol=1e-10)
                    np.testing.assert_allclose(norm, M.norm(b), rtol=1e-10)
                    self.assertTrue(np.all(g.is_gauged()))
                    for kidx in np.ndindex(*K):
                        for cidx in np.ndindex(*C):
                            A, B = _vector_dense(a, kidx, cidx), _vector_dense(b, kidx, cidx)
                            np.testing.assert_allclose(_uniform_dense(g, kidx, cidx), A, atol=1e-10)
                            self.assertAlmostEqual(float(inner[kidx + cidx]), float(np.sum(A * B)), places=8)
                            self.assertAlmostEqual(float(norm[kidx + cidx]), float(np.linalg.norm(B)), places=8)
                    if d > 1:
                        self.assertFalse(np.any(ua.is_gauged()))       # the junk does not reach the gauge residual

    def test_allclose_normalized_and_coordinate_dot(self):
        _, p, up = _both(4, (2,))
        v = M.randn(p.frame, (3,), entrywise=True)
        u = _uniform_tangent(v, up)
        self.assertTrue(np.all(u.allclose(u.gauged())))
        self.assertFalse(np.any(u.allclose(u.gauged() * 1.01)))
        n = u.normalized()
        np.testing.assert_allclose(M.norm(n), np.ones((3, 2)), rtol=1e-10)
        np.testing.assert_allclose(u.coordinate_dot(u), v.coordinate_dot(v), rtol=1e-12)   # real entries only

    def test_retract_against_ragged_and_dense(self):
        for d in (2, 4):
            with self.subTest(d=d):
                x, p, up = _both(d)
                v = M.randn(p.frame, entrywise=True) * 0.1
                u = _uniform_tangent(v, up)
                y = M.retract(up, u)
                self.assertIsInstance(y, ut3.UniformTuckerTensorTrain)
                np.testing.assert_allclose(y.to_dense(), M.retract(p, v).to_dense(), atol=1e-8 * SCALE)
                ref, _, _ = t3.TuckerTensorTrain.t3svd_dense(x.to_dense() + _vector_dense(v),
                                                             max_tucker_ranks=x.tucker_ranks, max_tt_ranks=x.tt_ranks)
                np.testing.assert_allclose(y.to_dense(), ref.to_dense(), atol=1e-8 * SCALE)
                np.testing.assert_allclose(M.retract(up, ubv.UT3Tangent.zeros(up.frame)).to_dense(), x.to_dense(),
                                           atol=1e-10 * SCALE)

    def test_project_ambient_and_transport(self):
        for C, K in STACKS:
            with self.subTest(C=C, K=K):
                _, p, up = _both(4, C)
                np.random.seed(3)
                z = t3.TuckerTensorTrain.randn(SIZES[4][0], (3, 3, 3, 3), (1, 2, 3, 2, 1), stack_shape=K + C)
                uz = ut3.UniformTuckerTensorTrain.from_t3(z, N=_widths(p.frame)['N'])
                pz = M.project_ambient(up.frame, uz)
                ref = M.project_ambient(p.frame, z)
                for kidx in np.ndindex(*K):
                    for cidx in np.ndindex(*C):
                        np.testing.assert_allclose(_uniform_dense(pz, kidx, cidx), _vector_dense(ref, kidx, cidx),
                                                   atol=1e-10 * np.linalg.norm(z.to_dense()))
                # transport a tangent at another point to this frame
                _, q, uq = _both(4, C, seed=4)
                v = M.randn(q.frame, K, entrywise=True)
                tv, tr = M.transport(_uniform_tangent(v, uq), up.frame), M.transport(v, p.frame)
                for kidx in np.ndindex(*K):
                    for cidx in np.ndindex(*C):
                        np.testing.assert_allclose(_uniform_dense(tv, kidx, cidx), _vector_dense(tr, kidx, cidx),
                                                   atol=1e-10 * np.linalg.norm(_vector_dense(v, kidx, cidx)))

    def test_randn(self):
        _, p, up = _both(4, (2,))
        v = M.randn(up.frame, (3,))
        self.assertIsInstance(v, ubv.UT3Tangent)
        self.assertEqual(v.stack_shape, (3, 2))
        self.assertTrue(np.all(v.is_gauged()))
        self.assertFalse(np.any(M.randn(up.frame, (3,), entrywise=True).is_gauged()))
        real = common._supercore_real_slots(
            lambda c: masking.ufv_apply_coordinates_masks(c, v.frame.shape, v._coordinate_masks), v.coordinates)
        np.random.seed(5)
        zero = M.randn(up.frame, (3,))
        np.random.seed(5)
        raw = M.randn(up.frame, (3,), zero_padding=False)
        for m, a, b in zip(real, zero.coordinates, raw.coordinates):
            np.testing.assert_array_equal(np.where(m, a, 0.0), np.where(m, b, 0.0))    # the same real entries
            self.assertEqual(float(np.max(np.abs(np.where(m, 0.0, a)))), 0.0)           # zero padding
            self.assertGreater(float(np.max(np.abs(np.where(m, 0.0, b)))), 0.0)        # the raw draw kept


class TestCotangent(unittest.TestCase):

    def _covector(self, up, C, K=()):
        """``g = J^T c`` of the apply map at the uniform frame with ``W = 4`` samples, and the dense tensors ``A``
        (stack ``K + C``) it is the functional of: ``g(v) = <A, v>``."""
        ww = [np.random.randn(4, N) for N in up.shape]
        c = np.random.randn(*((4,) + K + C))
        g = up.frame.apply_transpose(ut3.PackedVectors.pack(ww, N=up.frame.N), c)
        letters = 'abcdefgh'[:up.d]
        A = np.einsum('w...,' + ','.join('w' + l for l in letters) + '->...' + letters, c, *ww)
        return g, A

    def test_pair_riesz_and_transpose_against_ragged_and_dense(self):
        for d in DS:
            for C, K in STACKS:
                with self.subTest(d=d, C=C, K=K):
                    _, p, up = _both(d, C)
                    g, A = self._covector(up, C, K)
                    self.assertIsInstance(g, ubv.UT3Cotangent)
                    v = M.randn(p.frame, K, entrywise=True)
                    u = _uniform_tangent(v, up)
                    paired = np.asarray(g.pair(u))
                    r = M.riesz(g)
                    self.assertTrue(np.all(r.is_gauged()))
                    rg = g.to_t3cotangent() if not (K + C) else None
                    for kidx in np.ndindex(*K):
                        for cidx in np.ndindex(*C):
                            V = _vector_dense(v, kidx, cidx)
                            self.assertAlmostEqual(float(paired[kidx + cidx]), float(np.sum(A[kidx + cidx] * V)),
                                                   places=7)
                            self.assertAlmostEqual(float(np.asarray(M.inner(r, u))[kidx + cidx]),
                                                   float(paired[kidx + cidx]), places=7)
                    if rg is not None:
                        np.testing.assert_allclose(_uniform_dense(r), _vector_dense(M.riesz(rg)),
                                                   atol=1e-10 * np.linalg.norm(A))

    def test_white_noise_covector_and_allclose(self):
        _, p, up = _both(4)
        noise = M.randn(p.frame, entrywise=True)
        g = _junk(ubv.UT3Cotangent.from_t3cotangent(bvf.T3Cotangent(p.frame, noise.coordinates),
                                                    **_widths(p.frame)), frame=up.frame)
        v = _uniform_tangent(M.randn(p.frame, entrywise=True), up)
        self.assertAlmostEqual(float(g.pair(v)), float(g.pair(v.gauged())), places=8)
        self.assertNotAlmostEqual(float(g.coordinate_dot(v)), float(g.pair(v)), places=3)
        self.assertAlmostEqual(float(g.pair(v)),
                               float(bvf.T3Cotangent(p.frame, noise.coordinates).pair(v.to_t3tangent())), places=8)
        off = g - ubv.UT3Cotangent(up.frame, M.riesz(g).coordinates)      # orthogonal to the gauged subspace
        self.assertTrue(bool(g.allclose(g + off)))
        self.assertFalse(bool(g.allclose(g * 1.01)))

    def test_converters_save_load(self):
        _, p, up = _both(4, (2,))
        g, _ = self._covector(up, (2,), (3,))
        with tempfile.TemporaryDirectory() as tmp:
            for obj in (g, _uniform_tangent(M.randn(p.frame, (3,), entrywise=True), up)):
                path = os.path.join(tmp, 'o.npz')
                obj.save(path)
                back = type(obj).load(path)
                self.assertIs(type(back), type(obj))
                self.assertTrue(np.all(back.allclose(obj, rtol=0.0)))      # the same vector / the same covector
                for a, b in zip(back.coordinates, obj.coordinates):
                    np.testing.assert_array_equal(a, b)
        v = M.randn(p.frame, (3,), entrywise=True)
        tree = _uniform_tangent(v, up).to_t3tangent()                    # K + C = (3, 2): a nested tuple
        for k in range(3):
            for c in range(2):
                np.testing.assert_allclose(sum(_slot_terms(tree[k][c].frame.data, tree[k][c].coordinates)),
                                           _vector_dense(v, (k,), (c,)), atol=1e-10)


class TestGappyAndVaryingRanks(unittest.TestCase):
    """``pair``, ``riesz`` and the covector ``allclose`` on masks that are not a prefix and on ranks that vary across
    the stack ``C``, against the ragged objects element by element."""

    def test_gappy_masks(self):
        _, p, up = _both(4, (2,))
        gp = _gappy(up)
        self.assertFalse(bool(np.all(gp.frame.masks.down_mask[..., 0])))       # not a prefix: slot 0 is padding
        np.testing.assert_allclose(gp.to_ut3().to_dense(), up.to_ut3().to_dense(), atol=1e-10 * SCALE)
        v = M.randn(p.frame, (3,), entrywise=True)
        g = bvf.T3Cotangent(p.frame, M.randn(p.frame, (3,), entrywise=True).coordinates)
        w = 1e-3
        ug = _gappy(_junk(ubv.UT3Cotangent.from_t3cotangent(g, **_widths(p.frame)), frame=up.frame))
        uv = _gappy(_uniform_tangent(v, up))
        ug = ubv.UT3Cotangent(uv.frame, ug.coordinates)                       # one frame object
        np.testing.assert_allclose(ug.pair(uv), g.pair(v), rtol=1e-10)
        r, rr = M.riesz(ug), M.riesz(g)
        for k in range(3):
            for c in range(2):
                np.testing.assert_allclose(_uniform_dense(r, (k,), (c,)), _vector_dense(rr, (k,), (c,)),
                                           atol=1e-10 * np.linalg.norm(_vector_dense(rr, (k,), (c,))))
        off = ug - ubv.UT3Cotangent(ug.frame, M.riesz(ug).coordinates)
        self.assertTrue(np.all(ug.allclose(ug + off)))
        self.assertFalse(np.any(ug.allclose(ug * (1 + w))))

    def test_ranks_varying_across_the_stack(self):
        ps, up = _varying_ranks()
        self.assertNotEqual(up.frame.down_ranks[:, 0].tolist(), up.frame.down_ranks[:, 1].tolist())
        np.random.seed(3)
        vs = [M.randn(p.frame, entrywise=True) for p in ps]
        gs = [bvf.T3Cotangent(p.frame, M.randn(p.frame, entrywise=True).coordinates) for p in ps]
        widths = _widths(ps[0].frame)
        uv = ubv.UT3Tangent.stack_frame(tuple(ubv.UT3Tangent.from_t3tangent(v, **widths) for v in vs))
        ug = ubv.UT3Cotangent.stack_frame(tuple(ubv.UT3Cotangent.from_t3cotangent(g, **widths) for g in gs))
        uv, ug = _junk(uv, frame=up.frame, seed=13), _junk(ug, frame=up.frame, seed=14)
        paired, r = np.asarray(ug.pair(uv)), M.riesz(ug)
        for c in range(2):
            self.assertAlmostEqual(float(paired[c]), float(gs[c].pair(vs[c])), places=7)
            rr = M.riesz(gs[c])
            np.testing.assert_allclose(_uniform_dense(r, (), (c,)), _vector_dense(rr),
                                       atol=1e-10 * np.linalg.norm(_vector_dense(rr)))
        off = ug - ubv.UT3Cotangent(ug.frame, r.coordinates)
        self.assertTrue(np.all(ug.allclose(ug + off)))
        self.assertFalse(np.any(ug.allclose(ug * 1.001)))


class TestGuards(unittest.TestCase):
    """Guards no other test sees, each isolated: every input good but one."""

    def test_retract_refuses_a_tangent_at_another_frame(self):
        _, p, up = _both(2)
        _, q, uq = _both(2, seed=1)
        with self.assertRaisesRegex(ValueError, 'different frames'):
            M.retract(up, _uniform_tangent(M.randn(q.frame), uq))

    def test_coordinate_dot_refuses_another_frame(self):
        _, p, up = _both(2)
        _, q, uq = _both(2, seed=1)
        u, w = _uniform_tangent(M.randn(p.frame), up), _uniform_tangent(M.randn(q.frame), uq)
        with self.assertRaisesRegex(ValueError, 'different frames'):
            u.coordinate_dot(w)

    def test_project_ambient_requires_an_orthonormal_frame(self):
        _, p, up = _both(2)
        f = up.frame
        bad = ubv.UT3Frame(2.0 * f.down_tucker_supercore, *f.supercores[1:], f.shape, f.masks)
        z = ut3.UniformTuckerTensorTrain.from_t3(p.to_t3(), N=f.N)
        M.project_ambient(f, z)                                               # the good frame passes
        with self.assertRaisesRegex(ValueError, 'orthonormal'):
            M.project_ambient(bad, z)

    def test_tied_masks_are_checked_in_every_mode(self):
        """A tied point whose two modes of a group have their Tucker slots at other positions: a structural error,
        raised in unsafe mode too."""
        import t3toolbox.safety as safety
        np.random.seed(5)
        sharing = (0, 1, 0)
        x = _scaled_tied(t3.TuckerTensorTrain.randn((5, 4, 5), (3, 2, 3), (1, 3, 3, 1)), sharing)
        geom = t3m.shared(M, sharing)
        p = geom.base_point(x)
        up = ubv.UT3BasePoint.from_t3basepoint(p, **_widths(p.frame))
        f = up.frame
        D, U, L, R = f.supercores
        dm = f.masks.down_mask.copy()
        roll0 = lambda a, axis: np.concatenate([np.roll(a[:1], 1, axis), a[1:]], axis=0)   # mode 0 only
        frame = ubv.UT3Frame(roll0(D, -2), U, roll0(L, -2), roll0(R, -2), f.shape,
                             ubv.UT3FrameMasks(roll0(dm, -1), *f.masks.data[1:]))
        bad = ubv.UT3BasePoint(frame, (up.centers[0], roll0(up.centers[1], -2)))
        v = M.randn(bad.frame, entrywise=True)
        for mode in (safety.safe, safety.unsafe):
            with self.subTest(mode=mode.__name__), mode(), self.assertRaisesRegex(ValueError, 'sharing group'):
                geom.project_tied(bad, v)
        with safety.unsafe():
            geom.project_tied(up, M.randn(up.frame, entrywise=True))          # the good point passes


class TestSaveLoadRefusesAnotherClass(unittest.TestCase):

    def test_both_layers(self):
        _, p, up = _both(2)
        v = M.randn(p.frame)
        objects = {bvf.T3Frame: p.frame, bvf.T3BasePoint: p, bvf.T3Tangent: v,
                   bvf.T3Cotangent: bvf.T3Cotangent(p.frame, v.coordinates),
                   ubv.UT3Frame: up.frame, ubv.UT3BasePoint: up, ubv.UT3Tangent: _uniform_tangent(v, up),
                   ubv.UT3Cotangent: ubv.UT3Cotangent(up.frame, _uniform_tangent(v, up).coordinates)}
        with tempfile.TemporaryDirectory() as tmp:
            for cls, obj in objects.items():
                path = os.path.join(tmp, cls.__name__ + '.npz')
                obj.save(path)
                self.assertIs(type(cls.load(path)), cls)
            pairs = ((bvf.T3Tangent, bvf.T3Cotangent), (bvf.T3BasePoint, bvf.T3Tangent),
                     (ubv.UT3Tangent, ubv.UT3Cotangent), (ubv.UT3BasePoint, ubv.UT3Tangent),
                     (ubv.UT3Frame, ubv.UT3BasePoint))
            for a, b in pairs:
                for saved, loader in ((a, b), (b, a)):
                    with self.subTest(saved=saved.__name__, loaded_as=loader.__name__), \
                            self.assertRaisesRegex(ValueError, 'holds a saved %s' % saved.__name__):
                        loader.load(os.path.join(tmp, saved.__name__ + '.npz'))


class TestSharedGeometry(unittest.TestCase):
    SHARING = (0, 1, 0)

    def _both(self, C=(), seed=5):
        np.random.seed(seed)
        x = _scaled_tied(t3.TuckerTensorTrain.randn((5, 4, 5), (3, 2, 3), (1, 3, 3, 1), stack_shape=C), self.SHARING)
        geom = t3m.shared(M, self.SHARING)
        p = geom.base_point(x)
        return x, geom, p, _junk(ubv.UT3BasePoint.from_t3basepoint(p, **_widths(p.frame)))

    def test_base_point_both_layers(self):
        x, geom, _, _ = self._both()
        up = geom.base_point(ut3.UniformTuckerTensorTrain.from_t3(x))
        self.assertIsInstance(up, ubv.UT3BasePoint)
        np.testing.assert_allclose(up.to_ut3().to_dense(), x.to_dense(), atol=1e-10 * SCALE)

    def test_members_against_ragged(self):
        for C, K in (((), ()), ((2,), (3,))):
            with self.subTest(C=C, K=K):
                _, geom, p, up = self._both(C)
                v = M.randn(p.frame, K, entrywise=True)
                u = _uniform_tangent(v, up)
                pairs = (('project_tied', geom.project_tied(up, u), geom.project_tied(p, v)),
                         ('riesz', geom.riesz(up, ubv.UT3Cotangent(up.frame, u.coordinates)),
                          geom.riesz(p, bvf.T3Cotangent(p.frame, v.coordinates))))
                for name, uw, w in pairs:
                    for kidx in np.ndindex(*K):
                        for cidx in np.ndindex(*C):
                            np.testing.assert_allclose(_uniform_dense(uw, kidx, cidx), _vector_dense(w, kidx, cidx),
                                                       atol=1e-9 * np.linalg.norm(_vector_dense(v, kidx, cidx)),
                                                       err_msg=name)
                np.random.seed(1)
                z = t3.TuckerTensorTrain.randn((5, 4, 5), (4, 3, 4), (1, 3, 3, 1), stack_shape=K + C)
                uz = ut3.UniformTuckerTensorTrain.from_t3(z, N=up.frame.N)
                tz, rz = geom.project_ambient(up, uz), geom.project_ambient(p, z)
                for kidx in np.ndindex(*K):
                    for cidx in np.ndindex(*C):
                        np.testing.assert_allclose(_uniform_dense(tz, kidx, cidx), _vector_dense(rz, kidx, cidx),
                                                   atol=1e-9 * np.linalg.norm(z.to_dense()))
                r = geom.randn(up, K)
                self.assertTrue(np.all(r.is_gauged()))
                self.assertTrue(np.all(r.allclose(geom.project_tied(up, r))))       # tied: a fixed point

    def test_shared_retract_gauges_its_vector(self):
        # a tied v and the same vector plus a gauge direction (tensor zero, coordinates not) retract to the same
        # point, near x + v
        x, geom, p, up = self._both(seed=7)
        X = x.to_dense()
        r = geom.randn(up)
        v = r * (1e-3 * np.linalg.norm(X) / float(M.norm(r)))
        w = M.randn(up.frame, entrywise=True) * (1e-3 * np.linalg.norm(X))
        gauge_direction = w - w.gauged()
        self.assertLess(np.linalg.norm(_uniform_dense(gauge_direction)), 1e-10 * np.linalg.norm(X))
        self.assertGreater(float(gauge_direction.coordinate_norm()), 0.1 * float(v.coordinate_norm()))
        y1 = geom.retract(up, v).to_dense()
        y2 = geom.retract(up, v + gauge_direction).to_dense()
        np.testing.assert_allclose(y2, y1, atol=1e-9 * np.linalg.norm(X))
        V = _uniform_dense(v)
        for y in (y1, y2):
            self.assertLess(np.linalg.norm(y - X - V), 1e-2 * np.linalg.norm(V))
        np.testing.assert_allclose(y1, geom.retract(p, v.to_t3tangent()).to_dense(), atol=1e-9 * np.linalg.norm(X))

    def test_transport(self):
        _, geom, p, up = self._both()
        _, _, q, uq = self._both(seed=6)
        v = M.randn(q.frame, entrywise=True)
        np.testing.assert_allclose(_uniform_dense(geom.transport(_uniform_tangent(v, uq), up)),
                                   _vector_dense(geom.transport(v, p)), atol=1e-9 * np.linalg.norm(_vector_dense(v)))


class TestOneLayerPerCall(unittest.TestCase):
    """A call that mixes the layers raises ``TypeError`` naming a conversion, in safe and in unsafe mode; an argument
    of one layer only raises on the other."""

    def setUp(self):
        _, self.p, self.up = _both(2, seed=8)
        self.v = M.randn(self.p.frame)
        self.u = _uniform_tangent(self.v, self.up)
        self.g = bvf.T3Cotangent(self.p.frame, self.v.coordinates)
        self.ug = ubv.UT3Cotangent(self.up.frame, self.u.coordinates)
        self.z = self.p.to_t3()
        self.uz = ut3.UniformTuckerTensorTrain.from_t3(self.z, N=self.up.frame.N)

    def _refused(self, name, call):
        import t3toolbox.safety as safety
        for mode in (safety.safe, safety.unsafe):
            with self.subTest(call=name, mode=mode.__name__), mode(), \
                    self.assertRaisesRegex(TypeError, 'one layer.*(to_t3|from_t3)'):
                call()

    def test_manifold(self):
        p, up, v, u, uz, z = self.p, self.up, self.v, self.u, self.uz, self.z
        for name, call in (('inner', lambda: M.inner(v, u)), ('inner, reversed', lambda: M.inner(u, v)),
                           ('retract', lambda: M.retract(p, u)), ('retract, reversed', lambda: M.retract(up, v)),
                           ('project_ambient', lambda: M.project_ambient(p.frame, uz)),
                           ('project_ambient, reversed', lambda: M.project_ambient(up.frame, z)),
                           ('project_ambient, dense', lambda: M.project_ambient(up.frame, z.to_dense())),
                           ('transport', lambda: M.transport(v, up.frame)),
                           ('transport, reversed', lambda: M.transport(u, p.frame))):
            self._refused(name, call)

    def test_shared(self):
        geom = t3m.shared(M, (0, 1))
        p, up, v, u, g, ug, uz, z = self.p, self.up, self.v, self.u, self.g, self.ug, self.uz, self.z
        for name, call in (('riesz', lambda: geom.riesz(p, ug)), ('riesz, reversed', lambda: geom.riesz(up, g)),
                           ('retract', lambda: geom.retract(p, u)), ('retract, reversed', lambda: geom.retract(up, v)),
                           ('project_ambient', lambda: geom.project_ambient(p, uz)),
                           ('project_ambient, reversed', lambda: geom.project_ambient(up, z)),
                           ('transport', lambda: geom.transport(v, up)),
                           ('transport, reversed', lambda: geom.transport(u, p)),
                           ('project_tied', lambda: geom.project_tied(p, u)),
                           ('project_tied, reversed', lambda: geom.project_tied(up, v)),
                           ('inner', lambda: geom.inner(v, u))):
            self._refused(name, call)

    def test_a_companion_of_the_other_layer(self):
        """``shared_data=`` of the other layer raises, in both directions, in safe and unsafe mode, for every member
        that takes it (the tight-width case included: equal shapes are not enough)."""
        import t3toolbox.safety as safety
        sharing = (0, 1, 0)
        np.random.seed(5)
        x = _scaled_tied(t3.TuckerTensorTrain.randn((5, 4, 5), (3, 2, 3), (1, 3, 3, 1)), sharing)
        geom = t3m.shared(M, sharing)
        p = geom.base_point(x)
        for widths in (_widths(p.frame), {}):                              # wide and tight padding
            up = ubv.UT3BasePoint.from_t3basepoint(p, **widths)
            v = M.randn(p.frame)
            u = ubv.UT3Tangent(up.frame, ubv.UT3Tangent.from_t3tangent(v, **widths).coordinates)
            z, uz = p.to_t3(), up.to_ut3()
            for point, tangent, ambient, other in ((p, v, z, geom.shared_frame_data(up)),
                                                    (up, u, uz, geom.shared_frame_data(p))):
                cot = (bvf.T3Cotangent if point is p else ubv.UT3Cotangent)(point.frame, tangent.coordinates)
                calls = (('riesz', lambda: geom.riesz(point, cot, shared_data=other)),
                         ('retract', lambda: geom.retract(point, tangent, shared_data=other)),
                         ('project_ambient', lambda: geom.project_ambient(point, ambient, shared_data=other)),
                         ('transport', lambda: geom.transport(tangent, point, shared_data=other)),
                         ('randn', lambda: geom.randn(point, shared_data=other)),
                         ('project_tied', lambda: geom.project_tied(point, tangent, shared_data=other)))
                for name, call in calls:
                    for mode in (safety.safe, safety.unsafe):
                        with self.subTest(widths=bool(widths), point=type(point).__name__, call=name,
                                          mode=mode.__name__), mode(), \
                                self.assertRaisesRegex(TypeError, 'one layer.*companion'):
                            call()

    def test_one_layer_arguments(self):
        geom = t3m.shared(M, (0, 1))
        for name, call in (('randn zero_padding on ragged', lambda: M.randn(self.p.frame, zero_padding=True)),
                           ('shared randn zero_padding on ragged', lambda: geom.randn(self.p, zero_padding=False)),
                           ('project_ambient method on uniform',
                            lambda: M.project_ambient(self.up.frame, self.uz, method='t3svd')),
                           ('shared project_ambient method on uniform',
                            lambda: geom.project_ambient(self.up, self.uz, method='contraction'))):
            with self.subTest(call=name), self.assertRaises(TypeError):
                call()

    def test_a_cotangent_is_refused_where_a_tangent_is_required(self):
        ug, u, up = self.ug, self.u, self.up
        for name, call in (('inner', lambda: M.inner(ug, u)), ('norm', lambda: M.norm(ug)),
                           ('retract', lambda: M.retract(up, ug)), ('transport', lambda: M.transport(ug, up.frame)),
                           ('pair', lambda: ug.pair(ug)), ('add', lambda: u + ug), ('riesz', lambda: M.riesz(u))):
            with self.subTest(call=name), self.assertRaises(TypeError):
                call()
        for name in ('to_dense', 'to_ut3', 'gauged', 'gauge_residual', 'probe', 'apply', 'entries'):
            self.assertFalse(hasattr(ug, name), name)


if __name__ == '__main__':
    unittest.main()
