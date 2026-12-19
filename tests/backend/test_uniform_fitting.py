"""Tests for the uniform-layer fitting seams (backend/optimization/uniform_fitting.py) -- optimizers-on-uniform U2.

Correctness gold standard: the backend uniform ``GeometryOps`` factories (raw supercore pairs, masks
closed over) must reproduce the already-verified frontend ``MANIFOLD`` / ``COREWISE`` (on uniform data)
geometry ``.data`` path exactly (same math through the same ``utv_operations`` primitives). The
factory captures the loop-invariant masks at ``x0``'s fixed rank; a second test evaluates the ops at a
DIFFERENT same-rank point to confirm the masks are correctly reused (the property the optimizer loop
relies on). numpy-only (jit dispatch is covered in test_dispatch)."""
import re
import unittest

import numpy as np

import t3toolbox.tucker_tensor_train as t3
import t3toolbox.uniform_tucker_tensor_train as ut3
import t3toolbox.uniform_tangent_vectors as ubv
import t3toolbox.manifold as t3m
import t3toolbox.backend.algebra.ut3_masking as ut3_masking
import t3toolbox.backend.algebra.ufv_masking as ufv_masking
import t3toolbox.corewise_vectors as cv
import t3toolbox.backend.optimization.optimizers as bopt
import t3toolbox.backend.optimization.geometry as bgeo
import t3toolbox.backend.sampling.apply as bapply
import t3toolbox.backend.optimization.fitting as bfit
import t3toolbox.backend.optimization.uniform_fitting as uf
import t3toolbox.backend.algebra.utv_operations as utv_operations
import t3toolbox.backend.sampling.packing as packing
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))   # tests/
import _derivative_data as dd       # derivative data from the merged methods (P13b)
import _fits as F                   # a backend fit (geometry, oracle, batch, regularizer) from plain specs (P16)

_STRUCT = ((10, 11, 12), (2, 4, 2), (1, 2, 2, 1))   # (shape, tucker, tt); MINIMAL ranks (tucker capped by
                                                    # the tt bonds), still rank-varied -> real padding

# name -> (frontend geometry singleton, backend GeometryOps factory)
_GEOMS = {
    'manifold': (t3m.MANIFOLD, bgeo.UniformManifoldGeometryOps.from_point),
    'corewise': (t3m.COREWISE, bgeo.UniformCorewiseGeometryOps.from_point),
}


def _uniform_x(seed):
    np.random.seed(seed)
    return ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain.randn(*_STRUCT))


def _sc_close(a, b):   # two bare supercore pairs
    return all(np.allclose(np.asarray(ai), np.asarray(bi)) for ai, bi in zip(a, b))


def _frame_close(front_data, back_data):   # UT3Frame.data vs raw frame .data: supercores + shape + masks
    return (all(np.allclose(np.asarray(front_data[i]), np.asarray(back_data[i])) for i in range(4))
            and tuple(front_data[4]) == tuple(back_data[4])
            and all(np.array_equal(fm, bm) for fm, bm in zip(front_data[5], back_data[5])))


class TestUniformGeometryOps(unittest.TestCase):
    def _compare_ops(self, geom_front, ops, x):
        """Backend ops (on bare supercore pairs) vs the frontend geometry (on typed objects), at point x."""
        x_sc = (x.data[0], x.data[1])
        manifold = geom_front is t3m.MANIFOLD
        frame_back, centers_back = ops.base_point(x_sc)
        if not manifold:                            # a corewise geometry: its frame is the point (P16), and so is the
            self.assertIs(geom_front.base_point(x), x)                   # frontend's base point
            self.assertTrue(_sc_close(x_sc, frame_back[:2]) and tuple(x.shape) == tuple(frame_back[2])
                            and all(np.array_equal(a, b) for a, b in zip(x.masks.data, frame_back[3])), 'point')
            v1 = geom_front.randn(x, zero_padding=False)                 # the raw draw in the padding
            v2 = geom_front.randn(x, zero_padding=False)
            real = lambda arrays: ufv_masking.ufv_apply_coordinates_masks(tuple(arrays[:2]), x.shape, v1._coordinate_masks)
            proj_front = geom_front.riesz(cv.UT3CorewiseCotangent(v1.coordinates, x.shape, x.masks)).coordinates
            self.assertTrue(_sc_close(real(proj_front), real(ops.riesz(frame_back, v1.coordinates))), 'riesz')
            retr_front = geom_front.retract(x, v1)
            masked = lambda y: ut3_masking.ut3_apply_masks((y[0], y[1], x.shape, x.masks.data))
            self.assertTrue(_sc_close(masked(retr_front.data), masked(ops.retract(frame_back, centers_back,
                                                                                  v1.coordinates))), 'retract')
            self.assertTrue(np.isclose(float(v1.coordinate_dot(v2)), float(ops.inner(v1.coordinates, v2.coordinates))),
                            'inner')
            return
        point_front = geom_front.base_point(x)
        frame_front = point_front.frame
        self.assertTrue(_frame_close(frame_front.data, frame_back), 'frame')
        self.assertTrue(_sc_close(point_front.centers, centers_back), 'centers')

        # ungauged, the raw draw in the padding
        v1 = t3m.MANIFOLD.randn(frame_front, entrywise=True, zero_padding=False)
        v2 = t3m.MANIFOLD.randn(frame_front, entrywise=True, zero_padding=False)

        # the backend's riesz is the Riesz map of the coordinates read as a covector
        proj_front = geom_front.riesz(ubv.UT3Cotangent(frame_front, v1.coordinates)).coordinates
        retr_front = geom_front.retract(point_front, v1)                         # UniformTuckerTensorTrain
        self.assertTrue(_sc_close(proj_front, ops.riesz(frame_back, v1.coordinates)), 'riesz')
        self.assertTrue(_sc_close((retr_front.data[0], retr_front.data[1]),
                                  ops.retract(frame_back, centers_back, v1.coordinates)), 'retract')

        # GeometryOps.inner is the check-free COORDINATE dot == UT3Tangent.coordinate_dot (not HS)
        inner_front = float(v1.coordinate_dot(v2))
        self.assertTrue(np.isclose(inner_front, float(ops.inner(v1.coordinates, v2.coordinates))), 'inner')

    def test_ops_match_frontend(self):
        for name, (geom_front, factory) in _GEOMS.items():
            with self.subTest(geometry=name):
                x = _uniform_x(0)
                self._compare_ops(geom_front, factory(x.data), x)

    def test_masks_loop_invariant_across_points(self):
        # The factory captures the fixed-rank masks at x0; the ops must still match the frontend at a
        # DIFFERENT same-rank point (the frame supercores change every optimizer step; the masks do not).
        for name, (geom_front, factory) in _GEOMS.items():
            with self.subTest(geometry=name):
                x0, x = _uniform_x(0), _uniform_x(1)
                self._compare_ops(geom_front, factory(x0.data), x)


class TestUniformSamplingTakesPackedVectors(unittest.TestCase):
    """The uniform frontend's sampling methods take a ``PackedVectors`` (the packed array with its mode sizes); probe
    returns one of the tensor's mode sizes; each agrees, unpacked, with the ragged layer on the ragged operands. The two
    forms 2026.5.0 took (a ragged sequence, one bare packed array) are refused with a ``TypeError`` naming the fix."""
    def setUp(self):
        np.random.seed(0)
        self.x = _uniform_x(0)
        self.N = self.x.data[0].shape[-1]

    def _ww(self, W=6):
        return [np.random.randn(W, n) for n in _STRUCT[0]]

    def _refused(self, call, ww_r, ww_p, who):
        head = '^' + re.escape(who + ': ww must be a PackedVectors; got ')
        note = re.escape('\n    A PackedVectors is the packed array with the mode sizes it was packed from: ')
        with self.assertRaisesRegex(TypeError, head + 'a list of 3' + note + re.escape(
                'pack it once with PackedVectors.pack(ww, N=%d).' % self.N) + '$'):
            call(ww_r)
        bare = 'wrap a packed array with its mode sizes, PackedVectors(array, %s).' % (tuple(_STRUCT[0]),)
        with self.assertRaisesRegex(TypeError, head + 'one array of shape .*' + note + re.escape(bare) + '$'):
            call(ww_p)

    def test_probe_takes_packed_vectors_and_agrees(self):
        ww_r = self._ww()
        out = self.x.probe(ut3.PackedVectors.pack(ww_r, N=self.N))
        self.assertIsInstance(out, ut3.PackedVectors)
        self.assertEqual(out.mode_sizes, tuple(_STRUCT[0]))
        self.assertTrue(all(np.allclose(a, b) for a, b in zip(out.unpack(), self.x.to_t3().probe(ww_r))))
        self._refused(self.x.probe, ww_r, packing.pack_vectors(ww_r, self.N), 'UniformTuckerTensorTrain.probe')

    def test_apply_takes_packed_vectors(self):
        ww_r = self._ww()
        self.assertTrue(np.allclose(self.x.apply(ut3.PackedVectors.pack(ww_r, N=self.N)), self.x.to_t3().apply(ww_r)))
        self._refused(self.x.apply, ww_r, packing.pack_vectors(ww_r, self.N), 'UniformTuckerTensorTrain.apply')

    def test_probe_derivatives_take_packed_vectors_and_agree(self):
        ww_r, pp_r = self._ww(), self._ww()
        out = dd.forward(self.x, 'probe', ww_r, pp_r, 3)              # the harness packs a ragged jet for a uniform x
        ref = dd.forward(self.x.to_t3(), 'probe', ww_r, pp_r, 3)
        self.assertTrue(all(np.allclose(np.asarray(a), np.asarray(b)) for a, b in zip(out, ref)))
        with self.assertRaisesRegex(TypeError, r': ww must be a PackedVectors; got one array of shape .*\n.*wrap a packed '
                                               r'array with its mode sizes'):
            dd.forward(self.x, 'probe', packing.pack_vectors(ww_r, self.N), packing.pack_vectors(pp_r, self.N), 3)


class TestUniformProblem(unittest.TestCase):
    """U4: the uniform fit (the batch packed once, pack_batch; the geometry from_point) reproduces the ragged fit's
    LocalModel -- objective, gradient (via <g, p>), and gn_quadratic(p) -- on the equivalent (up to
    gauge) frame, for every sampling kind (plain, and derivative data along lines through the oracle at a jet shape)
    and both geometries. This certifies the batch packing and the LocalModel wiring on the uniform layout."""
    _GEOMS = [('manifold', bgeo.ManifoldGeometryOps(), t3m.MANIFOLD), ('corewise', bgeo.CorewiseGeometryOps(), t3m.COREWISE)]

    def setUp(self):
        import t3toolbox.backend.base.corewise as cw
        self.cw = cw
        np.random.seed(0)
        self.x0 = t3.TuckerTensorTrain.randn(*_STRUCT)
        self.ux0 = ut3.UniformTuckerTensorTrain.from_t3(self.x0)
        self.W = 15
        # per-geometry trial tangent at x0's frame (ragged .data + its uniform supercores)
        self.trial = {}
        for name, _bg, fg in self._GEOMS:
            p = fg.randn(fg.base_point(self.x0).frame if name == 'manifold' else self.x0)
            if name == 'manifold':
                # The uniform manifold frame is gauge-EQUIVALENT to ragged, not bit-identical (the
                # pad-safe sweep, review S1b), so the same coordinate array means a DIFFERENT tangent
                # at the uniform frame. Transport p through the ambient embedding instead: project
                # p's doubled-rank T3 onto the tangent space at the frame the uniform problem builds
                # (exact -- p already lies in that tangent space, which is gauge-independent).
                uframe = ubv.ut3_orthogonal_representations(self.ux0).frame
                proj = utv_operations.utv_project_ut3_onto_tangent_space(
                    uframe.data, ut3.UniformTuckerTensorTrain.from_t3(p.to_t3()).data)
                p_u = (proj[0], proj[1])
            else:
                # corewise: the point's own cores -- identical across representations
                p_u = ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain(*p.coordinates)).supercores
            self.trial[name] = (p.coordinates, p_u)

    def _check(self, geom, prob_r):
        p_r, p_u = self.trial[geom]
        prob_u, x_u = F.uniform(prob_r, self.ux0)
        lm_r = prob_r.local_model(self.x0.data)
        lm_u = prob_u.local_model(x_u)
        self.assertTrue(np.isclose(float(lm_r.objective), float(lm_u.objective)), 'objective')
        self.assertTrue(np.isclose(float(self.cw.corewise_dot(lm_r.gradient, p_r)),
                                   float(prob_u.geom.inner(lm_u.gradient, p_u))), '<g, p>')
        self.assertTrue(np.isclose(float(lm_r.gn_quadratic(p_r)), float(lm_u.gn_quadratic(p_u))),
                        'gn_quadratic')

    def _sample_data(self, kind_name):
        SH = _STRUCT[0]
        ww = [np.random.randn(self.W, n) for n in SH]
        pp = [np.random.randn(self.W, n) for n in SH]
        idx = np.stack([np.random.randint(0, n, size=self.W) for n in SH], axis=0)
        O = 3
        return {
            'apply':   (ww, np.random.randn(self.W)),
            'entries': (tuple(idx), np.random.randn(self.W)),
            'probe':   (ww, [np.random.randn(self.W, n) for n in SH]),
            'apply_derivatives':   ((ww, pp), np.random.randn(O + 1, self.W)),
            'entries_derivatives': ((tuple(idx), pp), np.random.randn(O + 1, self.W)),
            'probe_derivatives':   ((ww, pp), [np.random.randn(O + 1, self.W, n) for n in SH]),
        }[kind_name]

    def test_plain_kinds_match_ragged(self):
        for geom, bgeom, _fg in self._GEOMS:
            for kind_name in ('apply', 'entries', 'probe'):
                with self.subTest(geometry=geom, kind=kind_name):
                    sample, data = self._sample_data(kind_name)
                    self._check(geom, F.fit(bgeom, kind_name, sample, data))

    def test_derivative_kinds_match_ragged(self):
        O, WEIGHT = 3, np.array([1.0, 0.5, 0.3, 0.2])
        for geom, bgeom, _fg in self._GEOMS:
            for kind_name in ('apply', 'entries', 'probe'):
                with self.subTest(geometry=geom, kind=kind_name):
                    (sample, pp), data = self._sample_data(kind_name + '_derivatives')
                    weight = np.tile(WEIGHT, (3, 1)) if kind_name == 'probe' else WEIGHT
                    self._check(geom, F.derivative_fit(bgeom, kind_name, O, sample, pp, data, block_weight=weight,
                                                       shape=_STRUCT[0]))


class TestUniformOptimizers(unittest.TestCase):
    """U5: the four backend optimizers run on the uniform Problem (fully packed) and reproduce / match the
    ragged run. Deliberately small + short (this suite runs a lot): correctness needs a *few* iterations,
    not deep convergence. gradient_descent is deterministic -> its trajectory matches ragged (to tolerance
    -- never rely on bit-exactness: it happens to hold on this machine, but different hardware / BLAS /
    summation orders can drift ~1e-15); newton_cg at a few steps still tracks ragged (its inner CG only
    diverges once such differences accumulate over many steps); the stochastic mc_sgd/adam descend and
    (mc_sgd) track ragged -- also exercising the packed-aware minibatch `take`. All numerical assertions
    are tolerance tests (np.allclose / np.isclose)."""
    def setUp(self):
        np.random.seed(0)
        SH, TK, TT = (4, 5, 6), (2, 2, 2), (1, 2, 2, 1)     # small + easy -> fast
        W = 25
        x_true = t3.TuckerTensorTrain.randn(SH, TK, TT)
        self.ww = [np.random.randn(W, n) for n in SH]
        self.data = bapply.t3_apply(x_true.data, self.ww)
        self.x0 = t3.TuckerTensorTrain.randn(SH, TK, TT)
        self.ux0 = ut3.UniformTuckerTensorTrain.from_t3(self.x0)
        self._x0u = (self.ux0.data[0], self.ux0.data[1])

    def _problems(self, geom):
        bg = {'manifold': bgeo.ManifoldGeometryOps(), 'corewise': bgeo.CorewiseGeometryOps()}[geom]
        pr = F.fit(bg, 'apply', self.ww, self.data)
        return pr, F.uniform(pr, self.ux0)[0]

    def test_gradient_descent_matches_ragged(self):
        pr, pu = self._problems('manifold')
        _, sr = pr.gradient_descent(self.x0.data, n_iter=8)
        _, su = pu.gradient_descent(self._x0u, n_iter=8)
        self.assertTrue(np.allclose(sr['losses'], su['losses']))   # deterministic -> matches ragged (to tol)

    def test_newton_cg_matches_ragged(self):
        pr, pu = self._problems('manifold')
        _, sr = pr.newton_cg(self.x0.data, max_newton=4)
        _, su = pu.newton_cg(self._x0u, max_newton=4)
        self.assertLess(su['losses'][-1], su['losses'][0])                          # descends
        self.assertTrue(np.isclose(su['losses'][-1], sr['losses'][-1], rtol=1e-2))  # tracks ragged

    def test_mc_sgd_matches_ragged_and_descends(self):
        # same rng + same flat draw + the packed take gives the same minibatch as ragged, so the descent
        # tracks the ragged run.
        pr, pu = self._problems('manifold')
        _, sr = pr.mc_sgd(self.x0.data, np.random.default_rng(0), 10, max_iter=100)
        _, su = pu.mc_sgd(self._x0u, np.random.default_rng(0), 10, max_iter=100)
        self.assertLess(su['losses'][-1], 0.7 * su['losses'][0])                    # descends
        self.assertTrue(np.isclose(su['losses'][-1], sr['losses'][-1], rtol=1e-3))  # tracks ragged

    def test_adam_descends(self):
        _, pu = self._problems('corewise')
        _, su = pu.adam(self._x0u, np.random.default_rng(0), 10, lr=5e-2, max_iter=200)
        self.assertLess(su['losses'][-1], 0.5 * su['losses'][0])                    # descends


class TestUniformMinimalRank(unittest.TestCase):
    """U5.6: uniform fitting requires a minimal-rank frame (from a non-minimal frame the retraction truncates
    to the realizable rank and desyncs from the fixed masks -> a mid-loop crash). uniform_minimal reduces
    to it (same tensor; a no-op if already minimal); UniformManifoldGeometryOps.from_point rejects a non-minimal
    x0 with a clear error up front (D5: where uniform_least_squares_problem's guard was; with sharing, the shared
    notion); the optimizer runs cleanly from the reduced frame. A local model at a non-minimal point (never
    retracted) builds its geometry from_frame, and its gradient, gn_quadratic and hvp work there."""
    def setUp(self):
        np.random.seed(0)
        self.ww = [np.random.randn(30, n) for n in (6, 6, 6)]
        self.data = np.random.randn(30)

    def _x0(self, TK, TT):
        return ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain.randn((6, 6, 6), TK, TT))

    def test_nonminimal_x0_rejected(self):
        x0 = self._x0((2, 2, 2), (1, 3, 3, 1))          # TT bond rank 3 unrealizable for a 2x2x2 core
        self.assertFalse(bool(np.all(x0.has_minimal_ranks())))
        with self.assertRaisesRegex(ValueError, 'requires a minimal-rank point'):
            bgeo.UniformManifoldGeometryOps.from_point(x0.data)
        bgeo.UniformCorewiseGeometryOps.from_point(x0.data)          # additive: no retraction to desync

    def test_shared_minimality_is_the_shared_notion(self):
        """With sharing, minimal means the shared notion (the group ceiling admits a group rank the per-mode bound
        clips): Tucker (2, 2, 1), TT (1, 1, 1, 1) on (6, 6, 6) with modes 0 and 1 shared is shared-minimal and not
        minimal per mode, so from_point accepts it with the sharing and raises without it."""
        import t3toolbox.backend.algebra.ranks as ranks
        shape, sharing, tk, tt = (6, 6, 6), (0, 0, 1), (2, 2, 1), (1, 1, 1, 1)
        self.assertEqual([int(n) for n in ranks.compute_minimal_ranks(shape, tk, tt, sharing=sharing)[0]], list(tk))
        self.assertNotEqual([int(n) for n in ranks.compute_minimal_ranks(shape, tk, tt)[0]], list(tk))
        x0 = self._x0(tk, tt)
        bgeo.UniformManifoldGeometryOps.from_point(x0.data, sharing)
        with self.assertRaisesRegex(ValueError, 'requires a minimal-rank point'):
            bgeo.UniformManifoldGeometryOps.from_point(x0.data)

    def test_a_local_model_at_a_nonminimal_point(self):
        """D5's other half: from_frame (the frame in hand) builds the geometry of a non-minimal point, and the model's
        gradient, gn_quadratic and hvp there agree with the ragged model's (<g, p>, <p, Hp> at the same tangent)."""
        import t3toolbox.backend.algebra.ufv_conversions as ufc
        import t3toolbox.backend.base.corewise as cw
        x = t3.TuckerTensorTrain.randn((6, 6, 6), (2, 2, 2), (1, 3, 3, 1))
        ux = ut3.UniformTuckerTensorTrain.from_t3(x)
        self.assertFalse(bool(np.all(ux.has_minimal_ranks())))
        frame, centers = ufc.ut3_orthogonal_representations(ux.data)
        geom = bgeo.UniformManifoldGeometryOps.from_frame(frame, ux.data[3])
        rfit = F.fit(bgeo.ManifoldGeometryOps(), 'apply', self.ww, self.data)
        ufit = F.uniform(F.fit(bgeo.CorewiseGeometryOps(), 'apply', self.ww, self.data), ux)[0].with_(geom=geom)
        lm = ufit.local_model((ux.data[0], ux.data[1]), base_point=(frame, (centers[0], centers[1])))
        lm_r = rfit.local_model(x.data)
        g = lm.gradient
        self.assertTrue(np.isclose(float(geom.inner(g, g)), float(rfit.geom.inner(lm_r.gradient, lm_r.gradient))))
        self.assertTrue(np.isclose(float(lm.gn_quadratic(g)), float(geom.inner(g, lm.hvp(g)))))
        self.assertTrue(np.isclose(float(lm.objective), float(lm_r.objective)))

    def test_uniform_minimal_reduces_same_tensor(self):
        x0 = self._x0((2, 2, 2), (1, 3, 3, 1))
        x0m = uf.uniform_minimal(x0)
        self.assertTrue(bool(np.all(x0m.has_minimal_ranks())))
        self.assertTrue(np.allclose(x0m.to_dense(), x0.to_dense()))   # lossless: the same tensor

    def test_uniform_minimal_noop_on_minimal(self):
        x0 = self._x0((2, 2, 2), (1, 2, 2, 1))           # already minimal
        self.assertIs(uf.uniform_minimal(x0), x0)        # returned unchanged (no re-gauge)

    def test_optimizer_runs_after_minimal(self):
        x0 = uf.uniform_minimal(self._x0((2, 2, 2), (1, 3, 3, 1)))
        prob, xc = F.uniform(F.fit(bgeo.ManifoldGeometryOps(), 'apply', self.ww, self.data), x0)
        _, s = prob.gradient_descent(xc, n_iter=10)
        self.assertLess(s['losses'][-1], s['losses'][0])



class TestPackSampleAndData(unittest.TestCase):
    """pack_batch(batch, N), the form of P16 (in place of the old kind
    names): the input jets packed with their jet axes brought to the largest size by zero coefficients and the modes
    padded to N with zeros, the probe data packed likewise (by pack_batch, K1); the index and the scalar data
    unchanged, the block weight passed through. Checked against the ragged arrays slot by slot (a jet slot beyond a
    mode's own is zero: data, O-45)."""

    def test_the_forms(self):
        rng = np.random.default_rng(0)
        shape, N, W = (4, 5, 3), 7, 6
        ww = [rng.standard_normal((F_in, W, n)) for F_in, n in zip((2, 1, 2), shape)]     # mixed jet sizes, order (2,)
        y = [rng.standard_normal((3, W, n)) for n in shape]                         # F = (3,)
        packed = uf.pack_batch(bfit.LeastSquaresBatch('probe', (2,), ww, None), N).sample
        self.assertEqual(packed.shape, (3, 2, W, N))
        for i, (w, n) in enumerate(zip(ww, shape)):
            self.assertTrue(np.array_equal(packed[i, :w.shape[0], :, :n], w))
            self.assertFalse(np.any(packed[i, w.shape[0]:]))                         # the missing jet slot: zero
            self.assertFalse(np.any(packed[i, :, :, n:]))                            # the mode padding: zero
        blocks = np.ones((3, 3))
        batch = uf.pack_batch(bfit.LeastSquaresBatch('probe', (2,), ww, y, block_weight=blocks), N)
        py = batch.y
        self.assertEqual(py.shape, (3, 3, W, N))
        self.assertTrue(all(np.array_equal(py[i, ..., :n], a) for i, (a, n) in enumerate(zip(y, shape))))
        self.assertFalse(any(np.any(py[i, ..., n:]) for i, n in enumerate(shape)))      # the mode padding: zero
        self.assertTrue(np.array_equal(batch.sample, packed))
        self.assertIs(batch.block_weight, blocks)                                     # no edge: passed through
        scalar = rng.standard_normal((3, W))
        self.assertIs(uf.pack_batch(bfit.LeastSquaresBatch('apply', (2,), ww, scalar), N).y, scalar)


class TestPackBatchPacksARaggedBatchOnce(unittest.TestCase):
    """``pack_batch`` packs a ragged batch, and only that: each per-mode member packed alone, everything else good, is
    refused naming that member (a ``TypeError``); a batch with no per-mode member is a ``ValueError``; with ``N=None``
    the width is the largest mode size of its ragged members, so a probe batch of ``y`` alone packs. The packed
    members against a pad written here (``np.zeros`` and slice assignment, not the packer)."""

    def setUp(self):
        rng = np.random.default_rng(5)
        self.shape, self.W = (4, 6, 3), (2,)
        self.ww = [rng.standard_normal(self.W + (n,)) for n in self.shape]
        self.y = [rng.standard_normal(self.W + (n,)) for n in self.shape]
        self.full = [0.5 + rng.random((1, n)) for n in self.shape]

    def padded(self, arrays, N):
        out = np.zeros((len(arrays),) + arrays[0].shape[:-1] + (N,))
        for i, a in enumerate(arrays):
            out[i, ..., :a.shape[-1]] = a
        return out

    def test_each_member_packed_alone_is_refused(self):
        good = dict(sample=self.ww, y=self.y, full_weight=self.full)
        for member in ('sample', 'y', 'full_weight'):
            given = dict(good, **{member: self.padded(good[member], 7)})
            with self.subTest(member=member):
                with self.assertRaisesRegex(TypeError, r'^pack_batch: %s must be one of: None \| len=d, .*; got one array '
                                                       r'.*\n    pack_batch packs a ragged batch, once: each per-mode '
                                                       r'member a tuple or a list of d arrays; one array is packed '
                                                       r'already\.$' % member):
                    uf.pack_batch(bfit.LeastSquaresBatch('probe', (), given['sample'], given['y'],
                                                         full_weight=given['full_weight']), 7)

    def test_a_batch_with_no_per_mode_member(self):
        for kind, what in (('probe', 'no sample, no y and no full weight'), ('apply', 'no sample'),
                           ('entries', 'no sample')):
            with self.subTest(kind=kind):
                with self.assertRaisesRegex(ValueError, r'^pack_batch: this batch has no per-mode member \(%s\): there '
                                                        r'is nothing to pack$' % what):
                    uf.pack_batch(bfit.LeastSquaresBatch(kind, (), None, None))

    def test_the_width_and_the_packed_members(self):
        y_only = uf.pack_batch(bfit.LeastSquaresBatch('probe', (), None, self.y))          # N=None: y's largest
        self.assertIsNone(y_only.sample)
        self.assertTrue(np.array_equal(y_only.y, self.padded(self.y, max(self.shape))))
        packed = uf.pack_batch(bfit.LeastSquaresBatch('probe', (), self.ww, self.y, full_weight=self.full), 8)
        for got, ragged in ((packed.sample, self.ww), (packed.y, self.y), (packed.full_weight, self.full)):
            self.assertTrue(np.array_equal(got, self.padded(ragged, 8)))
        with self.assertRaisesRegex(ValueError, 'N = 5 is below the largest mode size'):
            uf.pack_batch(bfit.LeastSquaresBatch('probe', (), self.ww, self.y), 5)


class TestSlackPaddedStart(unittest.TestCase):
    """Review 2026-08-22 (C5): a minimal-rank x0 stored with slack padding (from_t3(x, n=, r=) above the
    real ranks) must run through every uniform optimizer; the retraction used to shrink the padded dims."""

    def test_optimizers_run_from_a_slack_padded_x0(self):
        np.random.seed(9)
        x_true = t3.TuckerTensorTrain.randn((4, 5, 6), (3, 3, 2), (1, 2, 2, 1))
        ww = tuple(np.random.randn(10, n) for n in x_true.shape)
        b = x_true.apply(ww)
        x0 = t3.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1))   # minimal (the frontend reduced the
        ux0 = ut3.UniformTuckerTensorTrain.from_t3(x0, n=5, r=4)              # old (3, 3, 2) first); slack: real
        self.assertEqual((ux0.n, ux0.r), (5, 4))                              # max (3, 2)
        self.assertTrue(bool(np.all(ux0.has_minimal_ranks())))
        bp = t3m.MANIFOLD.base_point(ux0)
        y = t3m.MANIFOLD.retract(bp, t3m.MANIFOLD.randn(bp.frame) * 1e-3)
        self.assertEqual((y.n, y.r), (5, 4))                                   # the frame's padded dims
        self.assertTrue(bool(np.all(np.asarray(y.tucker_ranks) == np.asarray(ux0.tucker_ranks))))
        rng = np.random.default_rng(0)
        prob, xc = F.uniform(F.fit(bgeo.ManifoldGeometryOps(), 'apply', ww, b), ux0)
        prob.newton_cg(xc, max_newton=2)
        prob.mc_sgd(xc, rng, 5, max_iter=3)
        prob.gradient_descent(xc, n_iter=2)

if __name__ == '__main__':
    unittest.main()
