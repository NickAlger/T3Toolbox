# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""Cheap jax-dispatch tests.

The backend is written backend-agnostically (``xnp``, ``'...'`` einsums, inferred dispatch), so the
*numerical* answer is identical in numpy and jax -- it is fair to trust jax's numerics and not
duplicate every numerical sweep. What we DO need to check is that jax is actually invoked: that a jax
input dispatches to a pure-jax computation with no hidden numpy calls.

``jax.jit`` is the strong proof: a stray ``np.*`` call on a tracer raises, so a function that
jit-compiles and returns jax leaves is pure-jax. Dynamic-shape ops (rtol/atol truncation choose ranks
from the data) cannot be jitted, so they get a weaker jax-in -> jax-out output check. A handful of
numerical smoke tests guard against subtle backend divergence on the most complex ops.
"""
import dataclasses as dc
import itertools
import math
import os
import sys
import numpy as np
import unittest
import unittest.mock

from _fits import batch_of, check_batch
import _frames_as_data as frames_as_data
import t3toolbox.experimental.weights as t3w
import t3toolbox.experimental.weights_backend as t3w_backend
import t3toolbox.tucker_tensor_train as t3
import t3toolbox.uniform_tucker_tensor_train as ut3
import t3toolbox.tangent_vectors as bvf
import t3toolbox.uniform_tangent_vectors as ubv
import t3toolbox.manifold as t3m
import t3toolbox.corewise_vectors as cv
import t3toolbox.backend.algebra.fv_operations as fv_operations
import t3toolbox.backend.algebra.ufv_operations as ufvo_
import t3toolbox.backend.algebra.augmented_frames as augmented_frames
import t3toolbox.backend.algebra.uniform_augmented_frames as uniform_augmented_frames
import t3toolbox.backend.algebra.ufv_masking as ufv_masking
import t3toolbox.backend.base.corewise as _cw
import t3toolbox.backend.optimization.geometry as bgeo
import t3toolbox.backend.optimization.optimizers as bopt
import t3toolbox.backend.optimization.fitting as bfit
import t3toolbox.backend.base.common as common
import t3toolbox.backend.base.contractions as contractions
import t3toolbox.backend.algebra.tv_operations as tops
import t3toolbox.backend.base.linalg as linalg
import t3toolbox.backend.sampling.packing as packing
import t3toolbox.backend.sampling.probing as probing
import t3toolbox.backend.algebra.sharing as bsharing
import t3toolbox.fitting as fitting
import t3toolbox.optimizers as topt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _masking_caller import bare, orthogonal_representations, project_onto, retracted, tangent_chain
import _jet_contract_cases as jet_cases     # the literal jet_contract strings and their operands: test-only
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import _derivative_data as dd       # derivative data from the merged methods (P13b)
import _fits as F                   # a backend fit (geometry, oracle, batch, regularizer) from plain specs (P16)


def _tied(x, labels):   # a T3's cores (tucker_cores, tt_cores), its Tucker factors tied by the mean
    return bsharing.tucker_tie_factors(x[0], labels), tuple(x[1])


def _fmodel(geometry, x, kind, sample, data, order=None, weight=None, **kw):
    '''The frontend local model of a fit stated in the 2026.5.0 vocabulary (``F.old_vocabulary``): plain kinds at the
    jet shape (), derivative data along lines through ``prepare_probe_derivative_data`` /
    ``prepare_apply_derivative_data``.'''
    batch = F.old_vocabulary(kind, sample, data, tuple(x.shape), order, weight)
    return fitting.local_model(geometry, F.frontend_batch(batch, x), x, **kw)

try:
    import jax
    import jax.numpy as jnp
    jax.config.update("jax_enable_x64", True)
    HAS_JAX = True
except ImportError:
    HAS_JAX = False

def _release_jax_programs():
    """Free every compiled jax program (``jax.clear_caches``) after a heavy test. Each eager-jax alignment test adds
    8,000-9,500 process memory mappings (one per compiled executable section); a worker running a third of this file
    accumulated past ``vm.max_map_count`` (65,530) and aborted inside an XLA compile (measured 2026-11-10). Clearing
    returns the process to ~900 mappings. Compile-count tests measure deltas within one test, so they are unaffected."""
    jax.clear_caches()


STRUCT = ((4, 5, 6), (2, 2, 2), (1, 2, 2, 1))  # small -> fast compiles
tol = 1e-9
norm = np.linalg.norm


@unittest.skipUnless(HAS_JAX, "jax not available")
class TestDispatch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        np.random.seed(0)
        cls.x_np = t3.TuckerTensorTrain.randn(*STRUCT)
        cls.x = cls.x_np.to_jax()
        cls.p = bvf.t3_orthogonal_representations(cls.x)
        cls.frame, cls.var = cls.p.frame, cls.p.centers
        cls.v = bvf.T3Tangent(cls.frame, cls.var)
        cls.w = t3m.MANIFOLD.randn(cls.frame, entrywise=True)
        cls.v_vstack = t3m.MANIFOLD.randn(cls.frame, tangent_stack_shape=(3,), entrywise=True)  # K=(3,)
        cls.ww = tuple(jnp.array(np.random.randn(2, N)) for N in STRUCT[0])  # probe stack W=(2,)
        cls.zz = tuple(jnp.array(np.random.randn(2, N)) for N in STRUCT[0])  # W + C + (N,), C=()
        cls.zz_vstack = tuple(jnp.array(np.random.randn(2, 3, N)) for N in STRUCT[0])  # W + K + C, K=(3,)
        cls.x_other = t3.TuckerTensorTrain.randn((4, 5, 6), (3, 3, 3), (1, 2, 2, 1)).to_jax()
        # uniform fixtures: a jax UT3 (supercores jax, masks numpy/host -- slice 7) + a second one to add/inner
        cls.ux = ut3.UniformTuckerTensorTrain.from_t3(cls.x_np).to_jax()
        cls.uy = ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain.randn(*STRUCT)).to_jax()
        cls.uvecs = tuple(jnp.array(np.random.randn(N)) for N in STRUCT[0])
        cls.uww = tuple(jnp.array(np.random.randn(2, N)) for N in STRUCT[0])
        cls.uidx = jnp.array([1, 2, 3])

    # ---------------------------------------------------------------- helpers
    def _leaves_all_jax(self, out):
        leaves = jax.tree_util.tree_leaves(out)
        self.assertTrue(leaves, "output has no array leaves to check")
        for leaf in leaves:
            self.assertTrue(common.is_jax_ndarray(leaf),
                            "non-jax leaf %s -- numpy leaked into the computation" % type(leaf))

    def assert_jit_jax(self, fn, *args):
        """jit-compile fn (proves no numpy on tracers) and check every output leaf is a jax array."""
        self._leaves_all_jax(jax.jit(fn)(*args))

    def assert_eager_jax(self, fn, *args):
        """For dynamic-shape ops that can't jit: just check jax in -> jax out (eager)."""
        self._leaves_all_jax(fn(*args))

    def assert_concrete_masks(self, ut):
        """A jitted uniform op that RETURNS a ut3 must keep its masks CONCRETE (host numpy), not tracers.

        ``_leaves_all_jax`` checks only the children (supercores); the masks ride as aux_data and are
        skipped by tree_leaves -- so a mask-recomputing op (orthogonalize/svd/+) could silently leak a
        tracer mask into aux_data (the slice-7 failure mode). This catches that.
        """
        ut = getattr(ut, 'frame', ut)               # a tangent or base point: its frame's masks
        for m in ut.masks.data:
            self.assertFalse(isinstance(m, jax.core.Tracer),
                             "uniform op leaked a TRACER mask into aux_data (must stay host/numpy)")
            self.assertTrue(common.is_numpy_ndarray(m), "uniform mask must be a host numpy array")

    def assert_jit_uniform(self, fn, *args, returns_ut3=False):
        """jit-compile a uniform op; check jax leaves; if it returns a ut3, check the masks stay concrete."""
        out = jax.jit(fn)(*args)
        self._leaves_all_jax(out)
        if returns_ut3:
            self.assert_concrete_masks(out)

    # ---------------------------------------------------- jit bucket: pad-safe SVD (linalg)
    def test_jit_pad_safe_svd(self):
        """The uniform sweeps' mask-aware SVD: masks are runtime data with static shapes, so ONE
        compile must cover every mask pattern, and the bitwise pad-zero guarantee survives jit."""
        N, M = 8, 4

        def case(seed):
            r = np.random.default_rng(seed)
            rm = r.random(N) > 0.3
            cm = r.random(M) > 0.3
            n, m = int(rm.sum()), int(cm.sum())
            k = max(min(n, m) - 1, 0)
            A = np.zeros((N, M))
            if k:
                A[np.ix_(rm, cm)] = r.standard_normal((n, k)) @ r.standard_normal((k, m))
            return A, rm, cm

        f = jax.jit(linalg.pad_safe_svd)
        for seed in range(4):                                           # 4 different mask patterns
            A, rm, cm = case(seed)
            out = f(jnp.asarray(A), jnp.asarray(rm), jnp.asarray(cm))   # masks as TRACED jax arrays
            self._leaves_all_jax(out)
            U, ss, Vt = map(np.asarray, out)
            q = min(int(rm.sum()), int(cm.sum()))
            self.assertTrue(np.all(U[~rm][:, :q] == 0.0), "bitwise pad-zero lost under jit")
            self.assertTrue(np.all(Vt[:q, :][:, ~cm] == 0.0), "bitwise pad-zero lost under jit (Vt)")
            _, ss_np, _ = linalg.pad_safe_svd(A, rm, cm)                # numpy-path agreement smoke
            self.assertTrue(np.allclose(ss, ss_np, atol=tol))
        if hasattr(f, '_cache_size'):
            self.assertEqual(f._cache_size(), 1, "a mask pattern triggered a recompile")

    # ---------------------------------------------------- jit bucket: pinned completions (linalg)
    def test_pinned_primitives_dispatch(self):
        """The augmented frame's primitives: numpy in -> numpy out, jax in -> jax out, and both jit (k static)
        to pure jax that agrees with the numpy path (x64 on in this module)."""
        r = np.random.default_rng(0)
        P = np.linalg.qr(r.standard_normal((2, 7, 2)))[0]                # C = (2,), n = 7, s = 2
        A = r.standard_normal((2, 7, 4))                                 # generic: a degenerate seed's completion is
                                                                         #   backend-deterministic, not cross-backend
        for fn in (linalg.pinned_completion, linalg.pinned_leading_columns):
            with self.subTest(fn=fn.__name__):
                out_np = fn(P, A, 3)
                self.assertTrue(common.is_numpy_ndarray(out_np))
                self.assert_eager_jax(fn, jnp.asarray(P), jnp.asarray(A), 3)
                f = jax.jit(fn, static_argnums=2)
                out = f(jnp.asarray(P), jnp.asarray(A), 3)
                self._leaves_all_jax(out)
                self.assertLessEqual(norm(np.asarray(out) - out_np), 1e-12)
                self.assertEqual(f(jnp.asarray(P), jnp.asarray(A), 0).shape, (2, 7, 0))
        # "valid for any seeds" on jax's own QR (the augmented start's in-block completion runs this path under jit: its
        # coordinate seeds can lie in span(P)): degenerate seeds give an orthonormal completion orthogonal to P under
        # jit -- validity only, no numpy comparison
        degenerate = {'all zero': np.zeros((2, 7, 3)), 'too few': A[..., :1],
                      'in span(P)': P @ r.standard_normal((2, 2, 3)), 'none': np.zeros((2, 7, 0))}
        for fn in (linalg.pinned_completion, linalg.pinned_leading_columns):
            f = jax.jit(fn, static_argnums=2)
            for kind, seeds in degenerate.items():
                with self.subTest(fn=fn.__name__, seeds=kind):
                    Q = np.asarray(f(jnp.asarray(P), jnp.asarray(seeds), 3))
                    PQ = np.concatenate([P, Q], axis=-1)
                    res = norm(np.swapaxes(PQ, -2, -1) @ PQ - np.eye(5), axis=(-2, -1))
                    self.assertLessEqual(float(res.max()), 1e-14)

    # ---------------------------------------------------- jit bucket: uniform sums and weights
    def test_jit_uniform_sums_and_weights(self):
        x = t3.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1), stack_shape=(2, 3))
        ux, uy = ut3.UniformTuckerTensorTrain.from_t3(x).to_jax(), ut3.UniformTuckerTensorTrain.from_t3(x, N=8).to_jax()
        W = t3w.UT3Weights(jnp.ones((3, 2, 3, 3)), jnp.ones((4, 2, 3, 2)), ux.masks)
        self.assert_jit_jax(lambda a: a.direct_sum_stack(axis=1), ux)
        self.assert_jit_jax(lambda a, b: a.direct_sum(b), ux, uy)      # other padded widths N
        self.assert_jit_jax(lambda a, b: a.inner(b), ux, uy)
        self.assert_jit_jax(lambda a, b: a.allclose(b), ux, uy)        # evened out first
        self.assert_jit_jax(lambda a, b: a.allclose(b), x.to_jax(), x.to_jax())
        self.assert_jit_jax(lambda w: w.reverse(), W)
        self.assert_jit_jax(lambda w: t3w.UT3Weights.stack(w.unstack()), W)
        g = jax.jit(jax.grad(lambda a, b: a.inner(b).sum()))(ux, uy)   # through the widening
        self.assertEqual(g.tucker_supercore.shape, ux.tucker_supercore.shape)

    # ---------------------------------------------------- jit bucket: TuckerTensorTrain
    def test_jit_tucker_tensor_train(self):
        vecs = tuple(jnp.ones(N) for N in STRUCT[0])
        idx = tuple(jnp.array([1, 2, 3]))
        self.assert_jit_jax(lambda a: a.to_dense(), self.x)
        self.assert_jit_jax(lambda a, b: a.inner(b), self.x, self.x_other)  # T3-T3 inner (t3_linalg zipper)
        self.assert_jit_jax(lambda a, v0, v1, v2: a.apply((v0, v1, v2)), self.x, *vecs)
        self.assert_jit_jax(lambda a, i: a.entries(i), self.x, idx)
        self.assert_jit_jax(  # t3svd with FIXED ranks -> static shapes -> jit-able
            lambda a: a.t3svd(max_tucker_ranks=(2, 2, 2), max_tt_ranks=(1, 2, 2, 1)), self.x)
        self.assert_jit_jax(  # rank_adjustment_sweep: directional rank-drop, static shapes -> jit-able
            lambda a: a.t3svd(max_tt_ranks=(1, 2, 2, 1))[0].rank_adjustment_sweep('right_to_left'), self.x)
        # grouped t3svd + grouped adjustment (sharing static; fixed caps -> static shapes; the
        # safe-mode tied check skips under the trace)
        xt = t3.TuckerTensorTrain((jnp.asarray(np.random.randn(3, 5)),) * 2,
                                  (jnp.asarray(np.random.randn(1, 3, 2)),
                                   jnp.asarray(np.random.randn(2, 3, 1))))
        self.assert_jit_jax(
            lambda a: a.t3svd(max_tucker_ranks=2, max_tt_ranks=2, sharing=(0, 0)), xt)
        self.assert_jit_jax(
            lambda a: a.t3svd(sharing=(0, 0))[0].rank_adjustment_sweep('right_to_left',
                                                                       sharing=(0, 0)), xt)
        # t3m methods with FIXED max-ranks -> static shapes -> jit-able (rtol/atol stay eager)
        for mth in ('form_then_round', 'inplace_fused', 'swap'):
            self.assert_jit_jax(
                lambda a, b, m=mth: a.t3m(b, method=m, max_tucker_ranks=2, max_tt_ranks=2),
                self.x, self.x_other)
        self.assert_jit_jax(  # swap + oversample -> t3svd cleanup at fixed ranks, still static
            lambda a, b: a.t3m(b, method='swap', max_tucker_ranks=2, max_tt_ranks=2, oversample=2),
            self.x, self.x_other)
        self.assert_jit_jax(lambda a, b: a + b, self.x, self.x_other)  # T3+T3 (t3_add)
        self.assert_jit_jax(lambda a, b: a - b, self.x, self.x_other)  # T3-T3
        self.assert_jit_jax(lambda a: a + 2.5, self.x)                 # T3+scalar (t3_plus_scalar)
        self.assert_jit_jax(lambda a: 2.5 - a, self.x)                 # scalar-T3
        self.assert_jit_jax(lambda a, X: X + a, self.x, jnp.ones(STRUCT[0]))   # dense+T3
        self.assert_jit_jax(  # resize (change_tucker/tt_core_shapes); static shapes -> jit-able
            lambda a: a.resize((5, 6, 7), (3, 3, 3), (1, 3, 3, 1)), self.x)
        # weighted layer: absorb edge weights into the cores (t3_absorb_weights); T3Weights is a pytree
        Wj = t3w.T3Weights(tuple(jnp.ones(n) for n in self.x.tucker_ranks),
                          tuple(jnp.ones(r) for r in self.x.tt_ranks))
        self.assert_jit_jax(lambda a, w: t3w.t3_absorb_weights(a, w), self.x, Wj)
        self.assert_jit_jax(lambda a, w: t3w.t3_weighted_norm(a, w), self.x, Wj)
        self.assert_jit_jax(lambda a, w: t3w.t3_weighted_inner(a, w, a, w), self.x, Wj)
        self.assert_jit_jax(lambda w1, w2: w1.concatenate(w2), Wj, Wj)  # ranks add
        self.assert_jit_jax(lambda w1, w2: w1.kronecker(w2), Wj, Wj)    # ranks multiply
        self.assert_jit_jax(lambda w: t3w.T3FrameWeights.from_t3weights(w), Wj)  # T3Weights -> tangent metric
        # ambient adjoints: residual c shape W (+ C); both sum modes; returns CP factors (a pytree)
        N = STRUCT[0]
        self.assert_jit_jax(
            lambda cc, *ws: t3.TuckerTensorTrain.apply_ambient_transpose(ws, c=cc), jnp.ones(2), *self.ww)
        self.assert_jit_jax(
            lambda cc, *ws: t3.TuckerTensorTrain.apply_ambient_transpose(ws, c=cc, sum_over_samples=True),
            jnp.ones(2), *self.ww)
        self.assert_jit_jax(
            lambda cc, i: t3.TuckerTensorTrain.entries_ambient_transpose(i, N, c=cc), jnp.ones(()), idx)
        self.assert_jit_jax(
            lambda cc, i: t3.TuckerTensorTrain.entries_ambient_transpose(i, N, c=cc, sum_over_samples=True),
            jnp.ones(2), tuple(jnp.array([[1, 2], [2, 3], [3, 0]])))  # d members, W=(2,)
        # corewise (non-manifold) adjoints: gradient w.r.t. the cores (frame x passed as a traced pytree)
        self.assert_jit_jax(
            lambda xx, cc, *ws: xx.apply_corewise_transpose(ws, c=cc, sum_over_samples=False).coordinates, self.x, jnp.ones(2), *self.ww)
        self.assert_jit_jax(
            lambda xx, cc, *ws: xx.apply_corewise_transpose(ws, c=cc).coordinates,
            self.x, jnp.ones(2), *self.ww)
        self.assert_jit_jax(
            lambda xx, cc, i: xx.entries_corewise_transpose(i, c=cc, sum_over_samples=False).coordinates, self.x, jnp.ones(()), idx)
        self.assert_jit_jax(
            lambda xx, cc, i: xx.entries_corewise_transpose(i, c=cc).coordinates,
            self.x, jnp.ones(2), tuple(jnp.array([[1, 2], [2, 3], [3, 0]])))  # d members, W=(2,)
        # probe transposes: residuals zz (d vecs, W+C+(N,)), probe vecs ww; ambient -> CP, corewise -> grads
        self.assert_jit_jax(
            lambda zt, w: t3.TuckerTensorTrain.probe_ambient_transpose(w, c=zt), list(self.zz), list(self.ww))
        self.assert_jit_jax(
            lambda zt, w: t3.TuckerTensorTrain.probe_ambient_transpose(w, c=zt, sum_over_samples=True),
            list(self.zz), list(self.ww))
        self.assert_jit_jax(
            lambda xx, zt, w: xx.probe_corewise_transpose(w, c=zt, sum_over_samples=False).coordinates, self.x, list(self.zz), list(self.ww))
        self.assert_jit_jax(
            lambda xx, zt, w: xx.probe_corewise_transpose(w, c=zt).coordinates,
            self.x, list(self.zz), list(self.ww))

    def test_jit_boundary_arguments(self):
        """The boundary arguments (a traced closing vector, an open leg) on representative functions."""
        x = t3.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (2, 3, 2, 3)).to_jax()
        y = t3.TuckerTensorTrain.randn((4, 5, 6), (3, 2, 2), (2, 2, 2, 3)).to_jax()
        a, b = jnp.array(np.random.randn(2)), jnp.array(np.random.randn(3))
        self.assert_jit_jax(lambda u, va, vb: u.to_dense(va, vb), x, a, b)
        self.assert_jit_jax(lambda u, va: u.to_dense(left_boundary=va, right_boundary='open'), x, a)
        self.assert_jit_jax(lambda u, va, vb: u.squash_tails(va, vb), x, a, b)
        self.assert_jit_jax(lambda u, v: u.inner(v, left_boundary='open', right_boundary='open'), x, y)
        self.assert_jit_jax(lambda u, vb: u.norm(left_boundary='open', right_boundary=vb), x, b)
        self.assert_jit_jax(  # an open leg is kept, never truncated: static shapes -> jit-able
            lambda u: u.t3svd(max_tucker_ranks=2, max_tt_ranks=2), x)
        # a numpy T3 with a jax closing vector: the vector alone selects jax (here traced by grad)
        x_np, y_np = x.to_numpy(), y.to_numpy()
        self._leaves_all_jax(jax.grad(lambda va: x_np.norm(left_boundary=va))(a))
        self._leaves_all_jax(jax.grad(lambda vb: x_np.inner(y_np, right_boundary=jnp.outer(vb, vb)))(b))
        self._leaves_all_jax(jax.grad(lambda va: x_np.to_dense(left_boundary=va).sum())(a))
        self._leaves_all_jax(jax.grad(lambda va: x_np.sum(left_boundary=va))(a))

    # ---------------------------------------------------- jit bucket: T3Tangent
    def test_jit_tangent(self):
        frame = self.frame  # close over the fixed frame (aux_data); never a traced arg
        self.assert_jit_jax(lambda a: a.to_dense(), self.v)
        self.assert_jit_jax(lambda a: a.to_t3(), self.v)
        self.assert_jit_jax(lambda a: a.to_t3_fixed_environment(), self.v)
        self.assert_jit_jax(lambda a: a.to_t3_boundaries(), self.v)
        self.assert_jit_jax(lambda a, b: a.to_t3_boundaries(b, 'open'), self.v, jnp.ones(self.v.frame.left_ranks[0]))
        self.assert_jit_jax(lambda a: t3m.MANIFOLD.retract(self.p, a), self.v)
        self.assert_jit_jax(lambda a, b: a.coordinate_dot(b), self.v, self.w)   # binary op; same-frame guard skips under the trace
        self.assert_jit_jax(lambda a: a.coordinate_norm(), self.v)
        self.assert_jit_jax(lambda a, b: t3m.MANIFOLD.inner(a, b), self.v, self.w)
        self.assert_jit_jax(lambda a: t3m.MANIFOLD.norm(a), self.v)
        self.assert_jit_jax(lambda a: a.gauged(), self.v)
        self.assert_jit_jax(lambda a: a.allclose(a), self.v)
        self.assert_jit_jax(lambda p: p.as_tangent(), self.p)
        self.assert_jit_jax(lambda p: p.to_t3(), self.p)
        self.assert_jit_jax(lambda g, a: g.pair(a), bvf.T3Cotangent(self.frame, self.w.coordinates), self.v)
        # weighted layer: T3FrameWeights metric on the coordinates (absorb into V,H -> corewise)
        Vv, Hv = self.v.coordinates
        Wf = t3w.T3FrameWeights(tuple(jnp.ones(H.shape[-2]) for H in Hv), tuple(jnp.ones(V.shape[-2]) for V in Vv),
                                tuple(jnp.ones(H.shape[-3]) for H in Hv), tuple(jnp.ones(H.shape[-1]) for H in Hv))
        self.assert_jit_jax(lambda a, w: t3w.weighted_norm(a, w), self.v, Wf)
        self.assert_jit_jax(lambda a, b, w: t3w.weighted_inner(a, b, w), self.v, self.w, Wf)
        self.assert_jit_jax(lambda a, w: t3w.absorb_weights(a, w), self.v, Wf)  # -> weighted T3Tangent
        self.assert_jit_jax(lambda w1, w2: w1.concatenate(w2), Wf, Wf)
        self.assert_jit_jax(lambda w1, w2: w1.kronecker(w2), Wf, Wf)
        self.assert_jit_jax(lambda a, b: a + b, self.v, self.w)
        self.assert_jit_jax(lambda a, b: a - b, self.v, self.w)
        self.assert_jit_jax(lambda a: 2.5 * a, self.v)
        self.assert_jit_jax(lambda a, b: (2.5 * (a - b)).gauge_residual(), self.v, self.w)
        self.assert_eager_jax(lambda a, b: (2.5 * (a - b)).gauge_residual(), self.v, self.w)
        self.assert_jit_jax(lambda a: t3m.MANIFOLD.riesz(bvf.T3Cotangent(a.frame, a.coordinates)), self.v)
        self.assert_jit_jax(lambda a: a.gauged(), self.v)
        self.assert_jit_jax(lambda xx: t3m.MANIFOLD.project_ambient(frame, xx), self.x_other)
        self.assert_jit_jax(lambda a, w: a.probe(w), self.v, self.ww)
        self.assert_jit_jax(lambda a, w: a.probe(w), self.v_vstack, self.ww)  # 3-group (W,K,C) probe
        self.assert_jit_jax(lambda z, w: bvf.T3Frame.probe_transpose(frame, w, c=z, sum_over_samples=False), self.zz, self.ww)
        # K-stacked residuals (W+K+C) -> 3-group transpose assemble, both sum modes
        self.assert_jit_jax(
            lambda z, w: bvf.T3Frame.probe_transpose(frame, w, c=z), self.zz_vstack, self.ww)
        self.assert_jit_jax(
            lambda z, w: bvf.T3Frame.probe_transpose(frame, w, c=z, sum_over_samples=False), self.zz_vstack, self.ww)
        self.assert_jit_jax(lambda a, w: a.apply(w), self.v_vstack, self.ww)              # tangent apply
        self.assert_jit_jax(lambda a, i: a.entries(i), self.v_vstack, tuple(jnp.array([1, 2, 3])))  # tangent entries
        # tangent adjoints: c shape W (+C); both sum modes
        self.assert_jit_jax(
            lambda cc, w: bvf.T3Frame.apply_transpose(frame, w, c=cc), jnp.ones(2), self.ww)
        self.assert_jit_jax(
            lambda cc, w: bvf.T3Frame.apply_transpose(frame, w, c=cc, sum_over_samples=False), jnp.ones(2), self.ww)  # keep W
        self.assert_jit_jax(
            lambda cc, i: bvf.T3Frame.entries_transpose(frame, i, c=cc),
            jnp.ones(()), tuple(jnp.array([1, 2, 3])))

    # ---------------------------------------------------- jit bucket: the boundary rule; squash, cut and join
    def test_jit_boundary_arguments(self):
        """The members under the rule, with the legs open (``None``) on a frame of an open tensor and with the default
        at boundary size 1, and the squash, cut and join, on both layers: jax in, jax out under ``jit`` (the boundary
        arguments are static, closed over)."""
        legs = dict(left_boundary='open', right_boundary='open')
        x_open = t3.TuckerTensorTrain.randn((4, 5, 6), (3, 3, 3), (2, 2, 2, 3)).to_jax()
        for layer, x in (('ragged', x_open), ('uniform', ut3.UniformTuckerTensorTrain.from_t3(x_open))):
            with self.subTest(layer=layer):
                p = t3m.MANIFOLD.base_point(x)
                v = t3m.MANIFOLD.randn(p.frame, entrywise=True)
                g = (ubv.UT3Cotangent if layer == 'uniform' else bvf.T3Cotangent)(p.frame, v.coordinates)
                self.assert_jit_jax(lambda a, b: t3m.MANIFOLD.inner(a, b), v, v)
                self.assert_jit_jax(lambda a: a.gauged(), v)
                self.assert_jit_jax(lambda a: a.gauge_residual(), v)
                self.assert_jit_jax(lambda c: t3m.MANIFOLD.riesz(c), g)
                self.assert_jit_jax(lambda c, a: c.pair(a), g, v)
                self.assert_jit_jax(lambda y: t3m.MANIFOLD.project_ambient(p.frame, y), x)
                self.assert_jit_jax(lambda a: t3m.MANIFOLD.transport(a, p.frame), v)
                self.assert_jit_jax(lambda a: a.to_dense(**legs), v)
                self.assert_jit_jax(lambda a: a.squash_tails(jnp.ones(x.r if layer == 'uniform' else 2), jnp.ones(3)), v)
                self.assert_jit_jax(lambda q: q.squash_tails(), p)
                self.assert_jit_jax(lambda a: type(a).concatenate([a.segment(0, 1), a.segment(1)]), v)
                self.assert_jit_jax(lambda q: type(q).concatenate([q.segment(0, 2), q.segment(2)]), p)
                if layer == 'uniform':
                    self.assert_concrete_masks(jax.jit(lambda a: a.squash_tails())(v))
                closed = t3m.MANIFOLD.base_point(x)                           # boundary size 1: the default
                u = t3m.MANIFOLD.randn(closed.frame, entrywise=True)
                self.assert_jit_jax(lambda a: t3m.MANIFOLD.norm(a), u)
                self.assert_jit_jax(lambda a: a.allclose(a), u)

    def test_jit_widened_frames_and_vectors(self):
        """The uniform frame, vectors at it and a point widened, under ``jit``: the functions of the arrays, and the methods, which call them."""
        import t3toolbox.backend.algebra.ufv_operations as ufv_operations
        import t3toolbox.backend.algebra.utv_operations as utv_operations
        import t3toolbox.uniform as ut3_new
        p, _ = ut3_new.MANIFOLD.base_point(*ut3_new.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1), stack_shape=(2,), use_jax=True))
        v = ut3_new.UT3TangentSupercores(p.frame, tuple(jnp.stack([A, A], axis=1) for A in p.centers))                 # K = (2,)
        self.assert_jit_jax(lambda f: ufv_operations.ufv_widened(f, 4, 5, 6, 7, 8), p.frame.supercores)
        self.assert_jit_jax(lambda f, c: utv_operations.utv_widened(f, c, 4, 5, 6, 7, 8), v.frame.supercores, v.coordinates)
        for x in (p.frame, p, v):
            with self.subTest(type(x).__name__):
                self.assert_jit_jax(lambda y: y.widened(4, 5, 6, 7, 8), x)

    # ---------------------------------------------------- jit bucket: symmetric probe derivatives
    def test_jit_the_interpreter_on_multi_group_strings(self):
        # the grouped-einsum interpreter directly: ndim solve + expansion at trace time (static string/lens); a
        # 4-operand combine with a binomial tensor, an order-broadcast lift, a summed-W assemble, and the
        # order-threaded 3-group strings (K=(3,), C=())
        order = 3
        trs = np.zeros((order + 1,) * 3)                    # trs[t, r, s] = C(t, r) when r + s == t, else 0
        for t in range(order + 1):
            for r in range(t + 1):
                trs[t, r, t - r] = math.comb(t, r)
        trs = jnp.asarray(trs)
        mu = jnp.ones((4, 2, 5)); G = jnp.ones((5, 4, 6)); xij = jnp.ones((2, 2, 4)); nu = jnp.ones((4, 2, 6))
        self.assert_jit_jax(lambda a, b, c, e: contractions.contract('trs,rWCa,Caib,sWCi->tWCb', a, b, c, e),
                            trs[:, :, :2], mu, G, xij)
        self.assert_jit_jax(lambda a, b, c, e: contractions.contract('trs,rWCa,Caib,sWCb->tWCi', a, b, c, e),
                            trs, mu, G, nu)
        eta = jnp.ones((4, 2, 4)); D = jnp.ones((4, 7))
        self.assert_jit_jax(lambda a, b: contractions.contract('tWCi,Cio->tWCo', a, b), eta, D)
        self.assert_jit_jax(lambda a, b: contractions.contract('WCo,WCa->Cao', a, b, len_W=1),
                            jnp.ones((2, 5)), jnp.ones((2, 6)))
        sig = jnp.ones((4, 2, 3, 5)); Rc = jnp.ones((5, 4, 6)); xij2 = jnp.ones((2, 2, 4))
        self.assert_jit_jax(
            lambda a, b, c, e: contractions.contract('trs,rWKCa,Caib,sWCi->tWKCb', a, b, c, e),
            trs[:, :, :2], sig, Rc, xij2)
        dGc = jnp.ones((3, 5, 4, 6)); muc = jnp.ones((4, 2, 5))
        self.assert_jit_jax(
            lambda a, b, c, e: contractions.contract('trs,rWCa,KCaib,sWCi->tWKCb', a, b, c, e, len_C=0),
            trs[:, :, :2], muc, dGc, xij2)

    def test_jit_the_first_pair(self):
        """``contract(first=)`` and ``jet_contract(first_pairs=)``: jax out, the numbers those of numpy."""
        rng = np.random.default_rng(0)
        operands = [rng.standard_normal(shape) for shape in ((3, 5), (2, 5, 4, 6), (3, 2, 4))]
        (string, _), order = self.JET_FULL, (3,)
        jets, lens = self._jet_operands(self.JET_FULL, order)
        for pair in ((0, 1), (0, 2), (1, 2)):
            fns = [(operands, lambda *ops: contractions.contract('Wa,Caib,WCi->WCb', *ops, first=pair))]
            fns += [(jets, lambda *ops, form=form: contractions.jet_contract(string, *ops, lens=lens, order=order,
                                                                             over_orders=form, first_pairs=((string, pair),)))
                    for form in ('scan', 'loop')]
            for k, (arrays, fn) in enumerate(fns):
                with self.subTest(pair=pair, k=k):
                    jops = [jnp.asarray(a) for a in arrays]
                    self.assert_jit_jax(fn, *jops)
                    self.assert_eager_jax(fn, *jops)
                    self.assertLess(norm(np.asarray(jax.jit(fn)(*jops)) - fn(*arrays)), 1e-12 * norm(fn(*arrays)))

    # ---------------------------------------------------- jit bucket: jet_contract
    # the cases of jet_contract, as (string, the position of a leaf of two slots or None): a ride; a product with a
    # leaf; a product of two full jets and a readout of three (where the forms over the orders differ with one jet
    # variable); a readout with a leaf
    JET_RIDE, JET_LEAF, JET_FULL = ('PWKCo,Cio->PWKCi', None), ('PWCa,KCaib,PWCi->PWKCb', 2), ('PWCa,KCaib,PWCb->PWKCi', None)
    JET_READOUT, JET_READOUT_FULL = ('PWCa,PWCi,PWKCb->KCaib', 1), ('PWCa,PWCi,PWKCb->KCaib', None)
    JET_CASES = (JET_RIDE, JET_LEAF, JET_FULL, JET_READOUT, JET_READOUT_FULL)

    def _jet_operands(self, case, order, dtype=np.float64):
        string, leaf = case
        rng = np.random.default_rng(0)
        shape_of = dict(W=(2, 2), K=(3,), C=(2,))
        box = tuple(n + 1 for n in order)
        sizes = {p: (tuple(min(2, f) for f in box) if p == leaf else box) for p in jet_cases.jet_operands(string)}
        arrays = jet_cases.build(string, sizes, shape_of, rng)
        lens = contractions.GroupLengths(P=len(order), W=2, K=1, C=1)
        return [a.astype(dtype) for a in arrays], lens

    def test_jit_jet_contract(self):
        """jit each case under both forms (a stray np.* on a tracer would raise), with no jets, one jet variable and
        two; jax in gives jax out, eagerly too; float32 stays float32 with x64 on (so no array is created in a
        default dtype); and the numbers are numpy's (a smoke test).

        Then the dispatch is inferred from ALL the operands: for each operand position in turn, that operand is a
        numpy array held OUTSIDE the traced arguments while the others are traced. If jax-ness were read off a
        subset of the operands, a host numpy call would meet a tracer and raise (eagerly it would not: numpy pulls
        a concrete jax array to the host without a word, and the sum re-absorbs it)."""
        for case in self.JET_CASES:
            string = case[0]
            for order in ((3,), (), (1, 2)):
                for form in ('scan', 'loop'):
                    for dtype, smoke_tol in ((np.float64, 1e-12), (np.float32, 1e-5)):
                        arrays, lens = self._jet_operands(case, order, dtype)
                        fn = lambda *ops: contractions.jet_contract(string, *ops, lens=lens, order=order, over_orders=form)
                        on_numpy = fn(*arrays)
                        jops = [jnp.asarray(a) for a in arrays]
                        with self.subTest(case=case, order=order, over_orders=form, dtype=np.dtype(dtype).name):
                            self.assertTrue(common.is_numpy_ndarray(on_numpy))
                            self.assert_jit_jax(fn, *jops)
                            self.assert_eager_jax(fn, *jops)
                            jitted = jax.jit(fn)(*jops)
                            self.assertEqual(jitted.dtype, dtype)
                            self.assertEqual(fn(*jops).dtype, dtype)
                            self.assertEqual(on_numpy.dtype, dtype)
                            self.assertLess(norm(np.asarray(jitted) - on_numpy) / norm(on_numpy), smoke_tol)
                        for p in range(len(arrays)):
                            with self.subTest(case=case, order=order, over_orders=form,
                                              dtype=np.dtype(dtype).name, numpy_operand=p):
                                mixed = lambda *rest: fn(*rest[:p], arrays[p], *rest[p:])   # arrays[p]: numpy, closed over
                                traced = jops[:p] + jops[p + 1:]
                                out = jax.jit(mixed)(*traced)
                                self._leaves_all_jax(out)
                                self.assertEqual(out.dtype, dtype)
                                self.assertLess(norm(np.asarray(out) - on_numpy) / norm(on_numpy), smoke_tol)
                                self.assert_eager_jax(mixed, *traced)

        # Two more paths, at one jet shape, one form and float32 only (the cross-product above is what costs):
        # a lone readout whose corner its operand does not reach (the zeros of a coefficient), and a pair no
        # combination brings to the corner (the empty-sum fallback, with the looped coefficients zeroed). Each
        # jitted, and with each operand in turn closed over as numpy: a host numpy call in either branch raises.
        for string, sizes, order in (('PWCi,Cio->WCo', {0: (2,)}, (3,)),
                                     ('PWCa,PWCi,PWCb->Caib', {0: (2,), 1: (2,), 2: (2,)}, (6,))):
            shape_of = dict(W=(2, 2), K=(), C=(2,))
            arrays = [a.astype(np.float32) for a in jet_cases.build(string, sizes, shape_of, np.random.default_rng(0))]
            lens = contractions.GroupLengths(P=1, W=2, K=0, C=1)
            fn = lambda *ops: contractions.jet_contract(string, *ops, lens=lens, order=order, over_orders='loop')
            on_numpy = fn(*arrays)
            self.assertFalse(np.any(on_numpy))                  # nothing reaches the corner: zeros
            jops = [jnp.asarray(a) for a in arrays]
            with self.subTest(string=string, order=order):
                out = jax.jit(fn)(*jops)
                self._leaves_all_jax(out)
                self.assertEqual(np.float32, out.dtype)
                self.assertTrue(np.array_equal(np.asarray(out), on_numpy))
            for p in range(len(arrays)):
                with self.subTest(string=string, order=order, numpy_operand=p):
                    mixed = lambda *rest: fn(*rest[:p], arrays[p], *rest[p:])
                    out = jax.jit(mixed)(*(jops[:p] + jops[p + 1:]))
                    self._leaves_all_jax(out)
                    self.assertEqual(np.float32, out.dtype)
                    self.assertTrue(np.array_equal(np.asarray(out), on_numpy))

    def test_jet_contract_scan_is_one_lax_scan(self):
        """With one jet variable, wherever a full partner is taken one coefficient at a time (a product of two full
        jets, a readout of three), ``over_orders='scan'`` on jax operands is ONE ``lax.scan`` over the coefficients,
        so the program has one size at every order; ``'loop'`` has no scan and grows with the order. Elsewhere at
        orders of 2 and above (a ride, a product with a leaf of two slots, a readout with no third full jet) neither
        form scans, and the program has one size at every order under both. At order 1 a leaf of two slots is as
        large as the box: the product with it, and the readout whose third jet is then full, scan once, one step.
        With two jet variables neither form scans, and the program grows with the box (Part 2's, row 5.4). And the
        scan body is one stable object per set of statics, so an EAGER scan traces its body on the first call only
        (docs/contributor/scan_body_principles.md)."""
        def program(case, order, form):
            arrays, lens = self._jet_operands(case, order)
            table = ((case[0], (0, 2)),) if len(arrays) == 3 else ()    # one pair at every order: the default reads sizes
            fn = lambda *ops: contractions.jet_contract(case[0], *ops, lens=lens, order=order, over_orders=form,
                                                        first_pairs=table)
            return str(jax.make_jaxpr(fn)(*[jnp.asarray(a) for a in arrays]))

        n_lines = lambda case, order, form: len(program(case, order, form).splitlines())
        for case in (self.JET_FULL, self.JET_READOUT_FULL):
            with self.subTest(case=case):
                self.assertEqual(1, program(case, (3,), 'scan').count('scan['))
                self.assertEqual(0, program(case, (3,), 'loop').count('scan['))
                self.assertEqual(n_lines(case, (2,), 'scan'), n_lines(case, (8,), 'scan'))
                self.assertLess(n_lines(case, (2,), 'loop'), n_lines(case, (8,), 'loop'))
        for case in (self.JET_RIDE, self.JET_LEAF, self.JET_READOUT, ('PWCi,PWKCo->KCio', None)):
            for form in ('scan', 'loop'):
                with self.subTest(case=case, over_orders=form):
                    self.assertEqual(0, program(case, (3,), form).count('scan['))
                    self.assertEqual(n_lines(case, (2,), form), n_lines(case, (8,), form))
        for case in (self.JET_LEAF, self.JET_READOUT):
            with self.subTest(case=case, order=(1,)):
                at_one = program(case, (1,), 'scan')
                self.assertEqual(1, at_one.count('scan['))
                self.assertIn('length=1', at_one)
                self.assertEqual(0, program(case, (1,), 'loop').count('scan['))
        for case in (self.JET_FULL, self.JET_READOUT_FULL):
            for form in ('scan', 'loop'):
                with self.subTest(case=case, order='two variables', over_orders=form):
                    self.assertEqual(0, program(case, (1, 2), form).count('scan['))
                    self.assertLess(n_lines(case, (1, 2), form), n_lines(case, (2, 3), form))

        # eager: the first call traces the body (more `contract` calls than the one made outside the scan);
        # a second call, with new arrays of the same shapes and an equal record built anew, does not
        for case in (self.JET_FULL, self.JET_READOUT_FULL):
            _release_jax_programs()         # forget every traced body, so that the first call below is a first
            calls = []
            for trial in range(2):
                arrays, lens = self._jet_operands(case, (3,))
                jops = [jnp.asarray(a + trial) for a in arrays]
                with unittest.mock.patch.object(contractions, 'contract', wraps=contractions.contract) as spy:
                    contractions.jet_contract(case[0], *jops, lens=dc.replace(lens), order=(3,), over_orders='scan')
                calls.append(spy.call_count)
            with self.subTest(case=case):
                self.assertGreater(calls[0], 1, 'the first eager call should have traced the scan body')
                self.assertEqual(1, calls[1], 'the eager scan traced its body again: the body is not a stable object')

    # ---------------------------------------------------- jit bucket: jets and data preparation (graded messages, P3)
    def _jets_and_preparation_cases(self, dtype):
        """(name, function of arrays only, numpy arguments) for every public function of ``backend.sampling.jets`` and
        ``backend.sampling.data_preparation`` that returns arrays, for the probe type (a tuple per mode) and the apply type,
        at the jet shapes ``(3,)`` and ``(1, 2)``; the entries kind with no jets."""
        import t3toolbox.backend.sampling.jets as jets
        import t3toolbox.backend.sampling.data_preparation as prep
        to_taylor = {'probe': jets.probe_derivatives_to_taylor, 'apply': jets.apply_derivatives_to_taylor}
        to_derivatives = {'probe': jets.probe_taylor_to_derivatives, 'apply': jets.apply_taylor_to_derivatives}
        block_norms = {'probe': prep.probe_data_block_norms, 'apply': prep.apply_data_block_norms}
        direction_rescalers = {'probe': prep.probe_rescale_direction, 'apply': prep.apply_rescale_direction}
        coordinate_rescalers = {'probe': prep.probe_rescale_modes, 'apply': prep.apply_rescale_modes}
        rng = np.random.default_rng(0)
        shape, W = (4, 3, 5), (2, 2)
        f = lambda a: np.asarray(a, dtype=dtype)
        ww = [f(rng.standard_normal(W + (n,))) for n in shape]
        pp = [f(rng.standard_normal(W + (n,))) for n in shape]
        qq = [f(rng.standard_normal(W + (n,))) for n in shape]
        scales = [f(0.5 + rng.random(n)) for n in shape]
        x = t3.TuckerTensorTrain.randn(shape, (2, 2, 2), (1, 2, 2, 1), stack_shape=(2,))
        cores = tuple(tuple(f(c) for c in family) for family in x.data)
        cases = []
        for order, sample in (((3,), list(jets.affine_jet(ww, pp))), ((1, 2), list(jets.affine_jet(ww, pp, qq)))):
            F = tuple(n + 1 for n in order)
            y_probe = [f(rng.standard_normal(F + W + (n,))) for n in shape]
            y_apply = f(rng.standard_normal(F + W))
            b_probe, b_apply = f(0.5 + rng.random((3,) + F)), f(0.5 + rng.random(F))       # per block
            lengths = f(3.0) if len(order) == 1 else f([3.0, 0.5])             # one length, and one per variable
            for label, y, blocks in (('probe', y_probe, b_probe), ('apply', y_apply, b_apply)):
                tag = '/%s %s' % (label, order)
                cases += [
                    ('%s_jet_to_dual_jet' % label + tag,                 # K1 part 3: the converters, two weights
                     lambda y, blocks, fn=getattr(jets, label + '_jet_to_dual_jet'), order=order: fn(order, y, blocks, None),
                     (y, blocks)),
                    ('%s_dual_jet_to_jet' % label + tag,
                     lambda y, blocks, fn=getattr(jets, label + '_dual_jet_to_jet'), order=order: fn(order, y, blocks, None),
                     (y, blocks)),
                    ('%s_flip_jet_axes' % label + tag,                  # the bare flip, Y <-> Y flipped
                     lambda y, fn=getattr(jets, label + '_flip_jet_axes'), order=order: fn(order, y), (y,)),
                    ('%s_jet_to_dual_jet, no weight' % label + tag,
                     lambda y, fn=getattr(jets, label + '_jet_to_dual_jet'), order=order: fn(order, y, None, None), (y,)),
                    ('%s_data_metric' % label + tag,
                     lambda y, blocks, fn=getattr(jets, label + '_data_metric'), order=order: fn(order, y, blocks, None),
                     (y, blocks)),
                    ('derivative_block_weight_to_taylor' + tag,
                     lambda blocks, order=order: jets.derivative_block_weight_to_taylor(order, blocks), (blocks,)),
                    ('prepare_%s_derivative_data' % label + tag,
                     lambda y, blocks, fn=getattr(jets, 'prepare_%s_derivative_data' % label), order=order: fn(order, y, blocks, y),
                     (y, blocks)),
                    ('prepare_%s_derivative_data, no weight' % label + tag,
                     lambda y, fn=getattr(jets, 'prepare_%s_derivative_data' % label), order=order: fn(order, y)[:2], (y,)),
                    ('%s_derivatives_to_taylor' % label + tag,
                     lambda y, kind=label, order=order: to_taylor[kind](order, y), (y,)),
                    ('%s_taylor_to_derivatives' % label + tag,
                     lambda y, kind=label, order=order: to_derivatives[kind](order, y), (y,)),
                    ('%s_data_block_norms' % label + tag,
                     lambda y, kind=label, order=order: block_norms[kind](order, y), (y,)),
                    ('equalizing_weight' + tag, lambda blocks: prep.equalizing_weight(blocks), (blocks,)),
                    ('%s_rescale_direction' % label + tag,
                     lambda sample, y, kind=label, order=order: direction_rescalers[kind](order, sample, y, 3.0),
                     (sample, y)),
                    # the length: traced under jit; closed over in the mixed case
                    ('%s_rescale_direction, the length an array' % label + tag,
                     lambda sample, y, length, kind=label, order=order:
                     direction_rescalers[kind](order, sample, y, length),
                     (sample, y, lengths)),
                    ('%s_rescale_modes' % label + tag,
                     lambda sample, y, scales, kind=label, order=order:
                     coordinate_rescalers[kind](order, sample, y, scales),
                     (sample, y, scales)),
                ]
            packed = f(rng.standard_normal((3,) + F + W + (5,)))          # a probe jet packed for the uniform layout
            tag = ', a packed probe array %s' % (order,)
            cases += [
                ('probe_data_metric' + tag, lambda y, blocks, order=order: jets.probe_data_metric(order, y, blocks, None),
                 (packed, b_probe)),
                ('probe_flip_jet_axes' + tag, lambda y, order=order: jets.probe_flip_jet_axes(order, y), (packed,)),
            ]
        y_entries = f(rng.standard_normal(W))
        cases += [
            ('entries_data_metric ()', lambda y, block: jets.entries_data_metric(y, block, None),
             (y_entries, f(2.0))),
            ('entries_data_block_norms ()', lambda y: prep.entries_data_block_norms(y), (y_entries,)),
            ('probe_rescale_modes, no jets',
             lambda ww, y, scales: prep.probe_rescale_modes((), ww, y, scales),
             (ww, [f(rng.standard_normal(W + (n,))) for n in shape], scales)),
            ('apply_data_block_norms, no jets', lambda y: prep.apply_data_block_norms((), y),
             (f(rng.standard_normal(W)),)),
            ('t3_unscale_modes', lambda cores, scales: prep.t3_unscale_modes(cores, scales), (cores, scales)),
        ]
        return cases

    def _data_metric_cases(self, dtype):
        """(name, function of arrays only, numpy arguments) for the three data metrics with both weights (K1): the
        probe type (a tuple with a tuple full weight; packed with a packed one), apply and entries, with a stack
        ``C``; each full weight in a form the rule allows (a ``W`` or a ``C`` of 1); the scale a traced 0-d array, a
        number and ``None``."""
        import t3toolbox.backend.sampling.jets as jets
        rng = np.random.default_rng(1)
        shape, W, C = (4, 3, 5), (2,), (2,)
        f = lambda a: np.asarray(a, dtype=dtype)
        cases = []
        for order in ((3,), (1, 2)):
            F = tuple(n + 1 for n in order)
            r_probe = [f(rng.standard_normal(F + W + C + (n,))) for n in shape]
            w_probe = [f(0.5 + rng.random(F + W + (1,) + (n,))) for n in shape]                # a C of 1
            blocks_probe = f(0.5 + rng.random((3,) + F))
            r_apply, w_apply = f(rng.standard_normal(F + W + C)), f(0.5 + rng.random(F + (1,) + C))   # a W of 1
            blocks_apply = f(0.5 + rng.random(F))
            packed, w_packed = f(rng.standard_normal((3,) + F + W + C + (5,))), f(0.5 + rng.random((3,) + F + (1, 1, 5)))
            tag = ' %s' % (order,)
            cases += [
                ('probe_data_metric, a tuple, both weights' + tag,
                 lambda r, b, w, g, order=order: jets.probe_data_metric(order, r, b, w),
                 (r_probe, blocks_probe, w_probe, f(2.0))),
                ('probe_data_metric, packed, both weights' + tag,
                 lambda r, b, w, order=order: jets.probe_data_metric(order, r, b, w),
                 (packed, blocks_probe, w_packed)),
                ('apply_data_metric, both weights' + tag,
                 lambda r, b, w, g, order=order: jets.apply_data_metric(order, r, b, w),
                 (r_apply, blocks_apply, w_apply, f(0.5))),
                ('apply_data_metric, no weight' + tag,
                 lambda r, order=order: jets.apply_data_metric(order, r, None, None), (r_apply,)),
            ]
        r_entries = f(rng.standard_normal(W + C))
        cases += [
            ('entries_data_metric, both weights', lambda r, b, w, g: jets.entries_data_metric(r, b, w),
             (r_entries, f(2.0), f(0.5 + rng.random((1, 2))), f(4.0))),
        ]
        return cases

    def test_jit_jets_and_data_preparation(self):
        """jit every array-returning function of ``backend.sampling.jets`` and ``backend.sampling.data_preparation`` (a stray np.* on
        a tracer would raise); numpy in gives numpy out, jax in gives jax out, eagerly too; float32 stays float32
        with x64 on (no array is made in a default dtype); the numbers are numpy's (a smoke test)."""
        self._check_jit_cases(self._jets_and_preparation_cases)

    def test_jit_the_three_data_metrics(self):
        """The same for the three data metrics, the scale traced where it is an argument."""
        self._check_jit_cases(self._data_metric_cases)

    def _check_jit_cases(self, cases_of):
        to_jax = lambda tree: jax.tree_util.tree_map(jnp.asarray, tree)
        for dtype, smoke_tol in ((np.float64, 1e-12), (np.float32, 1e-5)):
            for name, fn, args in cases_of(dtype):
                on_numpy = fn(*args)
                with self.subTest(function=name, dtype=np.dtype(dtype).name):
                    for leaf in jax.tree_util.tree_leaves(on_numpy):
                        self.assertTrue(common.is_numpy_ndarray(leaf), type(leaf))
                        self.assertEqual(leaf.dtype, dtype)
                    jargs = to_jax(args)
                    self.assert_jit_jax(fn, *jargs)
                    self.assert_eager_jax(fn, *jargs)
                    for a, b, c in zip(jax.tree_util.tree_leaves(jax.jit(fn)(*jargs)), jax.tree_util.tree_leaves(on_numpy),
                                       jax.tree_util.tree_leaves(fn(*jargs))):
                        self.assertEqual(a.shape, b.shape)
                        self.assertEqual((a.dtype, c.dtype), (dtype, dtype))
                        self.assertLessEqual(norm(np.asarray(a) - b), smoke_tol * norm(b))
                # each array argument in turn a numpy array held outside the trace: the dispatch is read off all
                for k in range(len(args) if len(args) > 1 else 0):
                    with self.subTest(function=name, dtype=np.dtype(dtype).name, numpy_argument=k):
                        mixed = lambda *rest: fn(*rest[:k], args[k], *rest[k:])
                        out = jax.jit(mixed)(*(jargs[:k] + jargs[k + 1:]))
                        self._leaves_all_jax(out)
                        for a in jax.tree_util.tree_leaves(out):
                            self.assertEqual(a.dtype, dtype)

    def test_jit_the_corewise_conversions(self):
        """A ragged corewise vector placed at a uniform point, and read back, under jit: jax leaves, and the numpy
        numbers."""
        v_np = t3m.COREWISE.randn(self.x_np, (2,))
        ux_np = ut3.UniformTuckerTensorTrain.from_t3(self.x_np)
        on_numpy = cv.UT3CorewiseTangent.from_t3corewisetangent(v_np, ux_np)
        place = jax.jit(lambda v: cv.UT3CorewiseTangent.from_t3corewisetangent(v, self.ux).coordinates)
        out = place(cv.T3CorewiseTangent(jax.tree_util.tree_map(jnp.asarray, v_np.coordinates)))
        self._leaves_all_jax(out)
        self.assertLess(norm(np.asarray(out[1]) - on_numpy.coordinates[1]), 1e-12 * norm(on_numpy.coordinates[1]))
        back = jax.jit(lambda c: cv.UT3CorewiseTangent(c, self.ux.shape, self.ux.masks).to_t3corewisetangent())(out)
        self._leaves_all_jax(back)

    def test_jit_ut3_functions_of_the_chain(self):
        """The functions of the T3 without masks under jit, ``shape`` closed over, with the numpy numbers; and the frontend's methods, which pair each with
        its function of the masks: those stay host numpy arrays."""
        import t3toolbox.backend.algebra.ut3_conversions as uc
        import t3toolbox.backend.algebra.ut3_linalg as ul
        import t3toolbox.backend.algebra.ut3_operations as uo
        n, r, shape = self.ux.n + 1, self.ux.r + 2, self.ux.shape
        numpy_cores = ut3.UniformTuckerTensorTrain.from_t3(self.x_np).supercores
        for name, fn in {'reverse': uo.ut3_reverse, 'segment': lambda x: uo.ut3_segment(x, 1, 3), 'widened': lambda x: uo.ut3_widened(x, n, r, max(shape) + 1),
                         'concatenate': lambda x: uo.ut3_concatenate([x, x]), 'stack': lambda x: uo.ut3_stack((x, x)),
                         'unstack': lambda x: uo.ut3_unstack(uo.ut3_stack((x, x))),
                         'to_dense': lambda x: uc.ut3_to_dense(x, shape, 'open'), 'direct_sum': lambda x: ul.ut3_direct_sum(x, x),
                         'direct_sum_stack': lambda x: ul.ut3_direct_sum_stack(uo.ut3_stack((x, x)), 0),
                         'corewise_add': lambda x: uo.ut3_corewise_add(x, uo.ut3_stack((x, x))),
                         'squash_tails': lambda x: uo.ut3_squash_tails(x, right_boundary='open'), 'even_out': lambda x: ul.ut3_even_out(x, shape),
                         'scale': lambda x: ul.ut3_scale(x, 2.5), 'inner_product': lambda x: ul.ut3_inner_product(x, x, shape, 'open'),
                         'norm_orthogonalized': ul.ut3_norm_orthogonalized, 'norm': lambda x: ul.ut3_norm(x, shape),
                         'norm, the zipper': lambda x: ul.ut3_norm(x, shape, use_orthogonalization=False),
                         'inner': lambda x: ul.ut3_inner(x, x, shape, 'open', np.ones((self.ux.r, self.ux.r))),
                         'inner_product_corewise_transpose': lambda x: ul.ut3_inner_product_corewise_transpose(x, x, shape, 'open'),
                         'inner_product_corewise_hessian': lambda x: ul.ut3_inner_product_corewise_hessian(x, x, uo.ut3_stack((x, x)), shape, 'open'),
                         'zipper_boundary': lambda x: ul.ut3_zipper_boundary(x[1][0, :, 0], (), self.ux.r, self.ux.r, 'left', x[0])}.items():
            with self.subTest(name):
                arrays = lambda pair: jax.tree_util.tree_leaves(fn(pair))
                self.assert_jit_jax(arrays, self.ux.supercores)
                for a, b in zip(jax.jit(arrays)(self.ux.supercores), arrays(numpy_cores)):
                    self.assertIsInstance(b, (np.ndarray, np.generic))
                    np.testing.assert_allclose(a, b, rtol=1e-14, atol=1e-14 * np.max(np.abs(b)))
        U = ut3.UniformTuckerTensorTrain
        for name, fn in {'reverse': U.reverse, 'segment': lambda u: u.segment(1, 3), 'widened': lambda u: u.widened(n, r),
                         'concatenate': lambda u: U.concatenate([u.segment(0, 1), u.widened(n, r).segment(1, 3)]),
                         'stack': lambda u: U.stack((u, u)), 'unstack': lambda u: U.stack((u, u)).unstack()[1],
                         'direct_sum': lambda u: u.direct_sum(u), 'direct_sum_stack': lambda u: U.stack((u, u)).direct_sum_stack(),
                         'squash_tails': lambda u: u.squash_tails(), 'scale': lambda u: 2.5 * u}.items():
            with self.subTest(method=name):
                self.assert_jit_uniform(fn, self.ux, returns_ut3=True)

    def test_jit_ut3_unscale_modes(self):
        """The uniform twin under jit: the Tucker supercore is a jax array, and the result is the numpy one. The methods of the two tensor classes jit too."""
        import t3toolbox.backend.sampling.data_preparation as prep
        rng = np.random.default_rng(0)
        scales = [0.5 + rng.random(N) for N in STRUCT[0]]
        jscales = [jnp.asarray(s) for s in scales]
        pscales, jpscales = (packing.pack_vectors(s, N=self.ux.N) for s in (scales, jscales))   # the backend's form
        on_numpy = prep.ut3_unscale_modes(ut3.UniformTuckerTensorTrain.from_t3(self.x_np).supercores, pscales)
        self.assertTrue(common.is_numpy_ndarray(on_numpy[0]))
        self.assert_jit_jax(prep.ut3_unscale_modes, self.ux.supercores, jpscales)
        out = jax.jit(prep.ut3_unscale_modes)(self.ux.supercores, jpscales)
        self.assertLess(norm(np.asarray(out[0]) - on_numpy[0]), 1e-12 * norm(on_numpy[0]))
        mixed = jax.jit(lambda supercores: prep.ut3_unscale_modes(supercores, pscales)[0])
        self.assertTrue(common.is_jax_ndarray(mixed(self.ux.data[:2])))             # numpy scales, jax supercores
        self.assertTrue(common.is_jax_ndarray(prep.ut3_unscale_modes(self.ux.supercores, jpscales)[0]))
        unscaled = jax.jit(lambda ux, scales: ux.unscale_modes(scales))(
            self.ux, ut3.PackedVectors.pack(jscales, N=self.ux.N))                 # the method's form (K4)
        self._leaves_all_jax(unscaled)
        self.assert_concrete_masks(unscaled)
        self.assertLess(norm(np.asarray(unscaled.tucker_supercore) - on_numpy[0]), 1e-12 * norm(on_numpy[0]))
        ragged = jax.jit(lambda x, scales: x.unscale_modes(scales))(self.x, jscales)
        self._leaves_all_jax(ragged)
        reference = self.x_np.unscale_modes(scales)
        self.assertLess(norm(np.asarray(ragged.tucker_cores[1]) - reference.tucker_cores[1]),
                        1e-12 * norm(reference.tucker_cores[1]))

    def test_one_dispatch_over_all_the_inputs_of_a_call(self):
        """The house rule: numpy or jax is chosen once, over all the arrays a call is given. One jax array among
        numpy ones (one mode of a probe tuple; the weight; the validation data; the length; the scales) makes
        every array the call computes a jax array."""
        import t3toolbox.backend.sampling.jets as jets
        import t3toolbox.backend.sampling.data_preparation as prep
        rng = np.random.default_rng(0)
        shape, W, order = (4, 3, 5), (2,), (2,)
        ww = [rng.standard_normal(W + (n,)) for n in shape]
        pp = [rng.standard_normal(W + (n,)) for n in shape]
        line, plane = list(jets.affine_jet(ww, pp)), list(jets.affine_jet(ww, pp, pp))     # F_in = (2,), (2, 2)
        scales = [0.5 + rng.random(n) for n in shape]
        y = [rng.standard_normal((3,) + W + (n,)) for n in shape]
        y_plane = rng.standard_normal((2, 3) + W)                   # apply at (1, 2)
        blocks = 0.5 + rng.random((3, 3))                            # the block weight, (d,) + F
        mixed = [y[0], jnp.asarray(y[1]), y[2]]                     # one mode of the probe tuple on jax
        jscales = [scales[0], jnp.asarray(scales[1]), scales[2]]
        x = self.x_np.data
        cases = {
            'probe_jet_to_dual_jet, a mixed tuple': jets.probe_jet_to_dual_jet(order, mixed, blocks, None),
            'probe_jet_to_dual_jet, a jax block weight': jets.probe_jet_to_dual_jet(order, y, jnp.asarray(blocks),
                                                                                    None),
            'probe_dual_jet_to_jet, a mixed tuple': jets.probe_dual_jet_to_jet(order, mixed, None, None),
            'probe_dual_jet_to_jet, a jax block weight': jets.probe_dual_jet_to_jet(order, y, jnp.asarray(blocks),
                                                                                    None),
            'apply_jet_to_dual_jet, a jax block weight': jets.apply_jet_to_dual_jet(order, y[0][..., 0],
                                                                                    jnp.asarray(blocks[0]), None),
            'probe_data_metric, a jax block weight': jets.probe_data_metric(order, y, jnp.asarray(blocks), None),
            'apply_data_metric, a jax block weight': jets.apply_data_metric(order, y[0][..., 0], jnp.asarray(blocks[0]),
                                                                            None),
            'entries_data_metric, a jax block weight': jets.entries_data_metric(y[0][0, ..., 0], jnp.asarray(2.0),
                                                                                None),
            'derivative_block_weight_to_taylor, a jax table': jets.derivative_block_weight_to_taylor(
                order, jnp.asarray(blocks)),
            'prepare_probe_derivative_data, a jax block weight': jets.prepare_probe_derivative_data(
                order, y, jnp.asarray(blocks))[:2],
            'prepare_probe_derivative_data, jax validation': jets.prepare_probe_derivative_data(order, y, blocks,
                                                                                                mixed),
            'prepare_apply_derivative_data, a jax block weight': jets.prepare_apply_derivative_data(
                order, y[0][..., 0], jnp.asarray(blocks[0]))[:2],
            'probe_derivatives_to_taylor': jets.probe_derivatives_to_taylor(order, mixed),
            'probe_taylor_to_derivatives': jets.probe_taylor_to_derivatives(order, mixed),
            'probe_data_block_norms': prep.probe_data_block_norms(order, mixed),
            'probe_rescale_direction, a jax length': (lambda out: (out[0][1], out[1]))(
                prep.probe_rescale_direction(order, line, y, jnp.asarray(2.0))),
            'probe_rescale_direction, mixed data': (lambda out: (out[0][1], out[1]))(
                prep.probe_rescale_direction(order, line, mixed, 2.0)),
            'apply_rescale_direction, one jax length of two': prep.apply_rescale_direction((1, 2), plane, y_plane,
                                                                                           [2.0, jnp.asarray(3.0)]),
            'probe_rescale_modes, mixed scales': prep.probe_rescale_modes(order, line, y, jscales),
            't3_unscale_modes, mixed scales': prep.t3_unscale_modes(
                (x[0], x[1]), [0.5 + rng.random(N) if i else jnp.ones(N) for i, N in enumerate(STRUCT[0])])[0],
        }
        for name, out in cases.items():
            with self.subTest(case=name):
                self._leaves_all_jax(out)
        # and the numbers are those of the all-numpy call
        reference = jets.probe_jet_to_dual_jet(order, y, blocks, None)
        for a, b in zip(cases['probe_jet_to_dual_jet, a mixed tuple'], reference):
            self.assertLess(norm(np.asarray(a) - b), 1e-12 * norm(b))

    def test_the_block_weight_at_no_jets_is_a_new_floating_jax_array(self):
        """Review r1 of part 3, finding 1, on jax: a jax int32 block table at ``order = ()`` came back int32 (and the
        caller's own object). Through the converter and both ``prepare_*`` it is a new jax array in a floating dtype."""
        import t3toolbox.backend.sampling.jets as jets
        rng = np.random.default_rng(1)
        y_probe = [rng.standard_normal((4, N)) for N in (5, 6)]
        probe_table, apply_table = jnp.asarray([2, 3], dtype=jnp.int32), jnp.asarray(2, dtype=jnp.int32)
        cases = {'the converter': (probe_table, jets.derivative_block_weight_to_taylor((), probe_table)),
                 'prepare_probe_derivative_data': (probe_table,
                                                   jets.prepare_probe_derivative_data((), y_probe, probe_table)[1]),
                 'prepare_apply_derivative_data': (apply_table,
                                                   jets.prepare_apply_derivative_data((), y_probe[0], apply_table)[1])}
        for name, (table, out) in cases.items():
            with self.subTest(case=name):
                self.assertTrue(common.is_jax_ndarray(out))
                self.assertIsNot(out, table)
                self.assertTrue(jnp.issubdtype(out.dtype, jnp.floating))
                self.assertTrue(np.array_equal(np.asarray(out), np.asarray(table)))

    def test_a_numpy_float64_array_with_a_jax_array_when_x64_is_off(self):
        """With x64 off jax has no float64. A numpy float64 jet with a jax weight (an integer one too, which has no
        floating dtype to lower the result's) must not ask jax for float64: no warning, a float32 jax result."""
        import warnings
        import t3toolbox.backend.sampling.jets as jets
        import t3toolbox.backend.sampling.data_preparation as prep
        x64 = jax.config.read('jax_enable_x64')
        jax.config.update('jax_enable_x64', False)
        try:
            jet = np.arange(12.0).reshape(3, 4)
            with warnings.catch_warnings():
                warnings.simplefilter('error')
                outs = (jets.apply_jet_to_dual_jet((2,), jet, jnp.asarray([1, 2, 3]), None),
                        jets.apply_dual_jet_to_jet((2,), jet, jnp.asarray([1, 2, 3]), None),
                        jets.apply_jet_to_dual_jet((2,), jet, jnp.asarray([1.0, 2.0, 3.0]), None),
                        jets.probe_jet_to_dual_jet((2,), [jet, jnp.asarray(jet)], None, None)[0],
                        jets.apply_data_metric((2,), jet, None, jnp.asarray([[1.0], [2.0], [3.0]])),
                        prep.apply_rescale_direction((2,), [np.stack([jet, jet])], jet, jnp.asarray(2.0))[1],
                        prep.apply_rescale_modes((), [jet], jet, [jnp.ones(4)])[0][0])
            for out in outs:
                self.assertTrue(common.is_jax_ndarray(out))
                self.assertEqual(out.dtype, np.float32)
            expected = jets.apply_jet_to_dual_jet((2,), jet, np.array([1, 2, 3]), None)
            self.assertLess(norm(np.asarray(outs[0]) - expected), 1e-5 * 1e3)
        finally:
            jax.config.update('jax_enable_x64', x64)

    # ------------------------------------------------- jit bucket: the kind-first preparation functions (K6 part A)
    def _kind_first_cases(self, dtype):
        """(name, function of arrays only, numpy arguments) for the eleven kind-first functions of ``backend.sampling.jets`` and
        ``backend.sampling.data_preparation``: probe (a tuple per mode) and apply at the jet shapes ``(3,)`` and
        ``(1, 2)``, the entries kind's norms, the coordinates with no jets; the order and the length static where a
        number, the length traced where an array."""
        import t3toolbox.backend.sampling.jets as jets
        import t3toolbox.backend.sampling.data_preparation as prep
        rng = np.random.default_rng(0)
        shape, W = (4, 3, 5), (2, 2)
        f = lambda a: np.asarray(a, dtype=dtype)
        ww = [f(rng.standard_normal(W + (n,))) for n in shape]
        pp = [f(rng.standard_normal(W + (n,))) for n in shape]
        qq = [f(rng.standard_normal(W + (n,))) for n in shape]
        scales = [f(0.5 + rng.random(n)) for n in shape]
        cases = []
        for order, sample in (((3,), list(jets.affine_jet(ww, pp))), ((1, 2), list(jets.affine_jet(ww, pp, qq)))):
            F = tuple(n + 1 for n in order)
            lengths = f(3.0) if len(order) == 1 else f([3.0, 0.5])             # one length, and one per variable
            for kind, y in (('probe', [f(rng.standard_normal(F + W + (n,))) for n in shape]),
                            ('apply', f(rng.standard_normal(F + W)))):
                tag = ' %s' % (order,)
                for name in ('%s_derivatives_to_taylor' % kind, '%s_taylor_to_derivatives' % kind):
                    cases.append((name + tag, lambda y, fn=getattr(jets, name), order=order: fn(order, y), (y,)))
                cases += [
                    ('%s_data_block_norms' % kind + tag,
                     lambda y, fn=getattr(prep, '%s_data_block_norms' % kind), order=order: fn(order, y), (y,)),
                    ('%s_rescale_direction' % kind + tag,
                     lambda sample, y, fn=getattr(prep, '%s_rescale_direction' % kind), order=order:
                     fn(order, sample, y, 3.0), (sample, y)),
                    ('%s_rescale_direction, the length an array' % kind + tag,
                     lambda sample, y, length, fn=getattr(prep, '%s_rescale_direction' % kind), order=order:
                     fn(order, sample, y, length), (sample, y, lengths)),
                    ('%s_rescale_modes' % kind + tag,
                     lambda sample, y, scales, fn=getattr(prep, '%s_rescale_modes' % kind), order=order:
                     fn(order, sample, y, scales), (sample, y, scales)),
                ]
        cases += [
            ('entries_data_block_norms', lambda y: prep.entries_data_block_norms(y), (f(rng.standard_normal(W)),)),
            ('apply_data_block_norms, no jets', lambda y: prep.apply_data_block_norms((), y),
             (f(rng.standard_normal(W)),)),
            ('probe_rescale_modes, no jets',
             lambda ww, y, scales: prep.probe_rescale_modes((), ww, y, scales),
             (ww, [f(rng.standard_normal(W + (n,))) for n in shape], scales)),
        ]
        return cases

    def test_jit_the_kind_first_preparation_functions(self):
        """jit every kind-first function (a stray np.* on a tracer would raise); numpy in gives numpy out, jax in gives
        jax out, eagerly too; float32 stays float32 with x64 on; each array argument held outside the trace in turn
        still gives jax; the numbers are numpy's (a smoke test)."""
        self._check_jit_cases(self._kind_first_cases)

    def test_the_kind_first_probe_functions_refuse_a_packed_array_while_tracing(self):
        """The probe faces take the ragged form only: one packed array (a tracer under jit) is refused while the
        function is traced, naming ``unpack_vectors``; the apply faces refuse a tuple of tracers, naming the probe
        twin."""
        import t3toolbox.backend.sampling.jets as jets
        import t3toolbox.backend.sampling.data_preparation as prep
        rng = np.random.default_rng(1)
        order, W, shape = (2,), (2,), (4, 3, 5)
        packed = jnp.asarray(rng.standard_normal((3, 3) + W + (5,)))
        ww = [jnp.asarray(rng.standard_normal((2,) + W + (n,))) for n in shape]
        scales = [jnp.asarray(0.5 + rng.random(n)) for n in shape]
        probe = {'probe_derivatives_to_taylor': lambda v: jets.probe_derivatives_to_taylor(order, v),
                 'probe_taylor_to_derivatives': lambda v: jets.probe_taylor_to_derivatives(order, v),
                 'probe_data_block_norms': lambda v: prep.probe_data_block_norms(order, v),
                 'probe_rescale_direction': lambda v: prep.probe_rescale_direction(order, ww, v, 2.0),
                 'probe_rescale_modes': lambda v: prep.probe_rescale_modes(order, ww, v, scales)}
        for name, fn in probe.items():
            with self.subTest(function=name):
                with self.assertRaisesRegex(TypeError, '^%s: [a-z]+ must be a tuple or a list (.|\n)*'
                                            'for one packed array use packing.unpack_vectors' % name):
                    jax.jit(fn)(packed)
        ragged = [jnp.asarray(rng.standard_normal((3,) + W + (n,))) for n in shape]
        apply = {'apply_derivatives_to_taylor': lambda *v: jets.apply_derivatives_to_taylor(order, v),
                 'apply_data_block_norms': lambda *v: prep.apply_data_block_norms(order, v),
                 'apply_rescale_modes': lambda *v: prep.apply_rescale_modes(order, ww, v, scales)}
        for name, fn in apply.items():
            with self.subTest(function=name):
                with self.assertRaisesRegex(TypeError, r'call %s\.$' % name.replace('apply', 'probe', 1)):
                    jax.jit(fn)(*ragged)

    def test_one_dispatch_over_all_the_inputs_of_a_kind_first_call(self):
        """The house rule for the kind-first functions: one jax array among numpy ones (one mode of a probe tuple; the
        length; the scales; the sample) makes every array the call computes a jax array; the numbers are those of the
        all-numpy call."""
        import t3toolbox.backend.sampling.jets as jets
        import t3toolbox.backend.sampling.data_preparation as prep
        rng = np.random.default_rng(0)
        shape, W, order = (4, 3, 5), (2,), (2,)
        ww = [rng.standard_normal(W + (n,)) for n in shape]
        pp = [rng.standard_normal(W + (n,)) for n in shape]
        line, plane = list(jets.affine_jet(ww, pp)), list(jets.affine_jet(ww, pp, pp))     # F_in = (2,), (2, 2)
        scales = [0.5 + rng.random(n) for n in shape]
        y = [rng.standard_normal((3,) + W + (n,)) for n in shape]
        y_plane = rng.standard_normal((2, 3) + W)                   # apply at (1, 2)
        mixed = [y[0], jnp.asarray(y[1]), y[2]]                     # one mode of the probe tuple on jax
        jline = [line[0], jnp.asarray(line[1]), line[2]]            # one mode of the sample on jax
        jscales = [scales[0], jnp.asarray(scales[1]), scales[2]]
        cases = {
            'probe_derivatives_to_taylor': (jets.probe_derivatives_to_taylor(order, mixed),
                                            jets.probe_derivatives_to_taylor(order, y)),
            'probe_taylor_to_derivatives': (jets.probe_taylor_to_derivatives(order, mixed),
                                            jets.probe_taylor_to_derivatives(order, y)),
            'probe_data_block_norms': (prep.probe_data_block_norms(order, mixed),
                                       prep.probe_data_block_norms(order, y)),
            'probe_rescale_direction, a jax length': (prep.probe_rescale_direction(order, line, y, jnp.asarray(2.0)),
                                                      prep.probe_rescale_direction(order, line, y, 2.0)),
            'probe_rescale_direction, mixed data': (prep.probe_rescale_direction(order, line, mixed, 2.0),
                                                    prep.probe_rescale_direction(order, line, y, 2.0)),
            'apply_rescale_direction, one jax length of two': (
                prep.apply_rescale_direction((1, 2), plane, y_plane, [2.0, jnp.asarray(3.0)]),
                prep.apply_rescale_direction((1, 2), plane, y_plane, [2.0, 3.0])),
            'probe_rescale_modes, mixed scales': (prep.probe_rescale_modes(order, line, y, jscales),
                                                        prep.probe_rescale_modes(order, line, y, scales)),
            'apply_rescale_modes, a mixed sample': (
                prep.apply_rescale_modes(order, jline, y[0][..., 0], scales)[0],
                prep.apply_rescale_modes(order, line, y[0][..., 0], scales)[0]),
        }
        for name, (out, reference) in cases.items():
            with self.subTest(case=name):
                self._leaves_all_jax(out)
                for a, b in zip(jax.tree_util.tree_leaves(out), jax.tree_util.tree_leaves(reference)):
                    self.assertLess(norm(np.asarray(a) - b), 1e-12 * norm(b))

    def test_the_rescale_modes_refuse_wrong_scales_under_jit(self):
        """``probe_rescale_modes`` and ``apply_rescale_modes`` under ``jax.jit``: the parse is structural and shapes
        are static, so it is made on tracers too (a wrong count, a wrong length for a mode and a length-1 scale raise
        while the function is traced, also inside ``safety.unsafe()``), and so is the probe face's check of ``y``'s
        widths."""
        import t3toolbox.safety as safety
        import t3toolbox.backend.sampling.data_preparation as prep
        import t3toolbox.backend.sampling.jets as jets
        rng = np.random.default_rng(0)
        shape, W, order = (4, 3, 5), (2,), (2,)
        ww = [rng.standard_normal(W + (n,)) for n in shape]
        pp = [rng.standard_normal(W + (n,)) for n in shape]
        line = list(jets.affine_jet(ww, pp))                                # the input jets, F_in = (2,)
        scales = [0.5 + rng.random(n) for n in shape]
        to_jax = lambda tree: jax.tree_util.tree_map(jnp.asarray, tree)
        for kind, y in (('probe', [rng.standard_normal((3,) + W + (n,)) for n in shape]),
                        ('apply', rng.standard_normal((3,) + W))):
            f = getattr(prep, '%s_rescale_modes' % kind)
            jargs = to_jax((line, y, scales))
            wrong = {'a wrong count': lambda s: s[:2],
                     'a wrong length for a mode': lambda s: [s[0], s[0], s[2]],
                     'a length-1 scale': lambda s: [s[0], s[1][:1], s[2]]}
            for what, spoil in wrong.items():
                bad = lambda line, y, scales, f=f, spoil=spoil: f(order, line, y, spoil(scales))
                with self.subTest(kind=kind, wrong=what):
                    with self.assertRaisesRegex(ValueError, 'scales'):
                        jax.jit(bad)(*jargs)
                    with safety.unsafe():
                        with self.assertRaisesRegex(ValueError, 'scales'):
                            jax.jit(bad)(*jargs)
            if kind == 'probe':
                swapped = lambda line, y, scales: f(order, line, [y[1], y[0], y[2]], scales)
                with self.subTest(kind=kind, wrong='the modes of y in another order'):
                    with self.assertRaisesRegex(ValueError, r'\by\['):
                        jax.jit(swapped)(*jargs)

    def test_the_checkers_run_under_jit(self):
        """Shapes are static, so the checkers of a sample, its data and its two weights run on tracers: a good input
        passes inside a jitted function, a wrong one raises its ``ValueError`` while the function is traced. Input
        jets at ``(2,)`` for probe and apply; an index with no jets for entries. Since K1 part 4 the batch's ``check``
        (``check_weight`` is deleted): a full weight and a block weight, each refused at a wrong shape."""
        import t3toolbox.backend.sampling.jets as jets
        from t3toolbox.backend.optimization.fitting import ProbeBatch
        rng = np.random.default_rng(0)
        shape, W = (4, 3, 5), (2,)
        ww = [rng.standard_normal(W + (n,)) for n in shape]
        pp = [rng.standard_normal(W + (n,)) for n in shape]
        line = [jnp.asarray(w) for w in jets.affine_jet(ww, pp)]            # F_in = (2,)
        index = tuple(jnp.asarray(np.stack([rng.integers(0, n, size=W) for n in shape])))
        y_probe = [jnp.zeros((3,) + W + (n,)) for n in shape]
        y_apply = jnp.zeros((3,) + W)
        w_probe, w_apply = [jnp.ones((3, n)) for n in shape], jnp.ones(3)      # full weights: no W
        blocks = {'probe': jnp.ones((3, 3)), 'apply': jnp.ones(3), 'entries': jnp.ones(())}
        bad_y = {'probe': [jnp.zeros((3, 5, n)) for n in shape], 'apply': jnp.zeros((3, 5)), 'entries': jnp.zeros(5)}

        def check(kind, order, sample, y, full, block):
            check_batch(kind, order, sample, y, shape, block_weight=block, full_weight=full)
            return jnp.zeros(())

        for kind, order, sample, y, weight in (('probe', (2,), line, y_probe, w_probe), ('apply', (2,), line, y_apply, w_apply),
                                               ('entries', (), index, jnp.zeros(W), jnp.ones(()))):
            with self.subTest(kind=kind):
                b = blocks[kind]
                jax.jit(lambda sample, y, full, b: check(kind, order, sample, y, full, b))(sample, y, weight, b)
                with self.assertRaisesRegex(ValueError, 'disagree on d'):
                    jax.jit(lambda sample, y, full, b: check(kind, order, sample[:2], y, full, b))(sample, y, weight, b)
                with self.assertRaisesRegex(ValueError, r'y(\[0\])? and sample\[0\] disagree on W'):
                    jax.jit(lambda sample, y, full, b: check(kind, order, sample, bad_y[kind], full, b))(
                        sample, y, weight, b)
                bad_full = y                                                 # one per sample (probe: d arrays)
                with self.assertRaisesRegex(ValueError, 'full_weight'):
                    jax.jit(lambda sample, y, full, b: check(kind, order, sample, y, bad_full, b))(
                        sample, y, weight, b)
                if kind == 'probe':                         # one array: the container's TypeError (C2)
                    with self.assertRaisesRegex(TypeError, 'full_weight must be one of: '):
                        jax.jit(lambda sample, y, full, b: check(kind, order, sample, y, jnp.ones((3,)), b))(
                            sample, y, weight, b)
                with self.assertRaisesRegex(ValueError, 'block_weight'):
                    jax.jit(lambda sample, y, full, b: check(kind, order, sample, y, full, jnp.ones((7,))))(
                        sample, y, weight, b)

    def test_packing_runs_under_jit(self):
        """K2: the packers and the unpackers trace (jax in, jax out; ``N`` and ``len_P`` static), ``form_of`` reads a
        tracer as packed."""
        import t3toolbox.backend.sampling.packing as packing
        rng = np.random.default_rng(0)
        shape, W = (4, 3, 5), (2,)
        ww = [jnp.asarray(rng.standard_normal(W + (n,))) for n in shape]
        index = [jnp.asarray(rng.integers(0, n, size=W)) for n in shape]
        packed = jax.jit(lambda *v: packing.pack_vectors(list(v), N=6))(*ww)
        self.assertTrue(common.is_jax_ndarray(packed))
        self.assertEqual((3,) + W + (6,), packed.shape)
        back = jax.jit(lambda p: packing.unpack_vectors(p, shape))(packed)
        self.assertTrue(all(np.array_equal(np.asarray(a), np.asarray(b)) for a, b in zip(back, ww)))
        packed_index = jax.jit(lambda *i: packing.pack_index(list(i)))(*index)
        self.assertEqual((3,) + W, packed_index.shape)
        self.assertEqual(3, len(jax.jit(packing.unpack_index)(packed_index)))
        forms = []
        jax.jit(lambda p: (forms.append(packing.form_of(p)), p)[1])(packed)
        self.assertEqual(['uniform'], forms)

    # ---------------------------------------------------- jit bucket: the sampling engine
    def test_jit_the_least_squares_oracle(self):
        """P14: ``LeastSquaresOracle.query`` jitted on both layouts (the oracle closed over, the frame and the batch
        arguments), jax in and out, with ``held`` carried out of one compiled call into the next; the held record's
        filled slots under jit are the eager ones (they come from ``computed_names``, a query of the call's facts)."""
        import t3toolbox.backend.sampling.jets as jets
        import t3toolbox.backend.sampling.sampling_variables as sv
        import t3toolbox.uniform_tangent_vectors as ubv
        from t3toolbox.backend.optimization.fitting import ProbeBatch
        from t3toolbox.backend.optimization.uniform_fitting import pack_batch
        jet = [jnp.asarray(w) for w in jets.affine_jet(list(self.ww), list(self.zz))]
        y = [jnp.asarray(a) for a in self.x_other.probe(jet, (1,))]
        batch = ProbeBatch((1,), jet, y, block_weight=jnp.ones((3, 2)))
        uframe = ubv.UT3Frame.from_t3frame(self.frame)
        layouts = {'ragged': (self.frame.data, batch, self.var),
                   'uniform': (uframe.data, pack_batch(batch, uframe.data[0].shape[-1]),
                               ubv.UT3Tangent.from_t3tangent(bvf.T3Tangent(self.frame, self.var)).coordinates)}
        for name, (frame, b, v) in layouts.items():
            with self.subTest(layout=name):
                cores, statics = frame[:4], frame[4:]
                cen = v                                         # the centers: self.var, as the coordinates
                f_and_held = jax.jit(lambda c, cc, bb: bfit.fit_variables(tuple(c) + statics, bb, ('f',), bfit.Plan(), centers=cc))
                (f,), held = f_and_held(cores, cen, b)
                self._leaves_all_jax((f, held))
                self.assertTrue(set(held.keys()) <= {'xi', 'mu', 'nu', 'eta', 'r'} and 'r' in held)
                g_from_held = jax.jit(lambda c, cc, bb, h, vv: bfit.fit_variables(tuple(c) + statics, bb, ('g', 'JtJp'), bfit.Plan(),
                                                                            coordinates=vv, held=h, centers=cc))
                (g, JtJp), held2 = g_from_held(cores, cen, b, held, v)
                self._leaves_all_jax((g, JtJp, held2))
                (g_eager, _), _ = bfit.fit_variables(frame, b, ('g', 'JtJp'), bfit.Plan(), coordinates=v, centers=cen)
                for p, q in zip(jax.tree_util.tree_leaves(g), jax.tree_util.tree_leaves(g_eager)):
                    self.assertLess(norm(np.asarray(p) - np.asarray(q)), 1e-10 * max(norm(np.asarray(q)), 1.0))
                self.assertEqual(held.keys(), bfit.fit_variables(frame, b, ('f',), bfit.Plan(), centers=cen)[1].keys())
                # the two block sums (M3; y_block_norm_sq is the oracle's own, its C read off the frame's shapes)
                sums = jax.jit(lambda c, cc, bb: bfit.fit_variables(tuple(c) + statics, bb,
                                                              ('r_block_norm_sq', 'y_block_norm_sq'), bfit.Plan(), centers=cc)[0])
                traced = sums(cores, cen, b)
                self._leaves_all_jax(traced)
                eager, _ = bfit.fit_variables(frame, b, ('r_block_norm_sq', 'y_block_norm_sq'), bfit.Plan(), centers=cen)
                for p, q in zip(traced, eager):
                    self.assertLess(norm(np.asarray(p) - np.asarray(q)), 1e-10 * norm(np.asarray(q)))

    def test_jit_the_sampling_functions(self):
        """P12b: every backend sampling function by its signature, ragged and uniform (the six new corewise tangents
        included), at ``order = (2,)`` for probe and apply: jitted with jax in, every output leaf jax."""
        import t3toolbox.backend.sampling.apply as bapply
        import t3toolbox.backend.sampling.entries as bentries
        import t3toolbox.backend.sampling.jets as jets
        import t3toolbox.backend.sampling.ut3_sampling as ut3s
        import t3toolbox.backend.sampling.utv_sampling as utvs
        import t3toolbox.uniform_tangent_vectors as ubv
        modules = {'probe': probing, 'apply': bapply, 'entries': bentries}
        x, frame, var = self.x.data, self.frame.data, self.var
        dirs = x                                                            # a direction of the cores' shapes
        ux = self.ux.data
        uf = ubv.UT3Frame.from_t3frame(self.frame).data
        uv = ubv.UT3Tangent.from_t3tangent(bvf.T3Tangent(self.frame, self.var)).coordinates
        ww = [jnp.asarray(w) for w in jets.affine_jet(list(self.ww), list(self.zz))]     # input jets, (2,) + W
        index = jnp.array([[0, 3], [1, 4], [5, 2]])
        for kind, module in modules.items():
            s = index if kind == 'entries' else ww
            kw = {} if kind == 'entries' else {'order': (2,)}
            z = getattr(module, 't3_%s' % kind)(x, tuple(s), **kw)
            Jp = getattr(module, 'tv_%s' % kind)(frame, var, tuple(s), **kw)
            N = ux[0].shape[-1]                                             # the uniform calls: packed, to N
            su = s if kind == 'entries' else packing.pack_vectors(s, N=N, len_P=1)
            zu, Jpu = (packing.pack_vectors(z, N=N), packing.pack_vectors(Jp, N=N)) if kind == 'probe' else (z, Jp)
            calls = {
                't3': (lambda x_, s_: getattr(module, 't3_%s' % kind)(x_, s_, **kw), x, tuple(s)),
                'tv': (lambda f_, v_, s_: getattr(module, 'tv_%s' % kind)(f_, v_, s_, **kw), frame, var, tuple(s)),
                'tv_transpose': (lambda f_, s_, c_: getattr(module, 'tv_%s_transpose' % kind)(f_, s_, c_, **kw),
                                 frame, tuple(s), Jp),
                'corewise_tangent': (lambda x_, s_, d_: getattr(module, 't3_%s_corewise_tangent' % kind)(
                    x_, s_, d_, **kw), x, tuple(s), dirs),
                'corewise_transpose': (lambda x_, s_, c_: getattr(module, 't3_%s_corewise_transpose' % kind)(
                    x_, s_, c_, **kw), x, tuple(s), z),
                'corewise_hessian': (lambda x_, s_, c_, d_: getattr(module, 't3_%s_corewise_hessian' % kind)(
                    x_, s_, c_, d_, sum_over_samples=False, **kw), x, tuple(s), z, dirs),
                'ut3': (lambda x_, s_: getattr(ut3s, 'ut3_%s' % kind)(x_, s_, **kw), ux[:2], su),
                'utv': (lambda f_, v_, s_: getattr(utvs, 'utv_%s' % kind)(f_, v_, s_, **kw), uf[:4], uv, su),
                'utv_transpose': (lambda f_, s_, c_: getattr(utvs, 'utv_%s_transpose' % kind)(f_, s_, c_, **kw),
                                  uf[:4], su, Jpu),
                'ut3_corewise_tangent': (lambda x_, s_, d_: getattr(ut3s, 'ut3_%s_corewise_tangent' % kind)(
                    x_, s_, d_, **kw), ux[:2], su, ux[:2]),
                'ut3_corewise_transpose': (lambda x_, s_, c_: getattr(ut3s, 'ut3_%s_corewise_transpose' % kind)(
                    x_, s_, c_, **kw), ux[:2], su, zu),
                'ut3_corewise_hessian': (lambda x_, s_, c_, d_: getattr(ut3s, 'ut3_%s_corewise_hessian' % kind)(
                    x_, s_, c_, d_, **kw), ux[:2], su, zu, ux[:2]),
            }
            for name, (fn, *args) in calls.items():
                with self.subTest(kind=kind, function=name):
                    self.assert_jit_jax(fn, *args)

    def test_jit_sampling_variables(self):
        """The engine under ``jax.jit`` for ``('f', 'g', 'r_block_norm_sq')`` (a stray ``np.`` on a tracer would raise;
        M3's weighted block sums included): jax in, jax out;
        numpy in under the trace (the frame closed over) gives jax too; the numbers are numpy's; the jet shape
        ``(2,)`` along a line and none."""
        import t3toolbox.backend.sampling.jets as jets
        import t3toolbox.backend.sampling.sampling_variables as sv
        rng = np.random.default_rng(0)
        N, nD, nU, rL, rR = (4, 5, 3), (2, 3, 2), (3, 2, 3), (1, 2, 3, 1), (1, 3, 2, 1)
        frame = (tuple(rng.standard_normal((nD[i], N[i])) for i in range(3)),
                 tuple(rng.standard_normal((rL[i], nU[i], rR[i + 1])) for i in range(3)),
                 tuple(rng.standard_normal((rL[i], nD[i], rL[i + 1])) for i in range(3)),
                 tuple(rng.standard_normal((rR[i], nD[i], rR[i + 1])) for i in range(3)))
        ww = [rng.standard_normal((2, n)) for n in N]
        pp = [rng.standard_normal((2, n)) for n in N]
        centers = (tuple(rng.standard_normal((nU[i], N[i])) for i in range(3)),
                   tuple(rng.standard_normal((rL[i], nD[i], rR[i + 1])) for i in range(3)))
        for order, sample in (((), ww), ((2,), list(jets.affine_jet(ww, pp)))):
            F = tuple(n + 1 for n in order)
            y = [rng.standard_normal(F + (2, n)) for n in N]
            weight = 0.5 + rng.random((3,) + F)                                      # the block weight
            fn = lambda frame, sample, y, weight, centers=centers: sv.sampling_variables(
                'probe', frame, sample, ('f', 'g', 'r_block_norm_sq'), order=order, y=y, block_weight=weight,
                centers=centers)
            on_numpy, g_numpy, blocks_numpy = fn(frame, sample, y, weight)
            to_jax = lambda tree: jax.tree_util.tree_map(jnp.asarray, tree)
            with self.subTest(order=order):
                self.assert_jit_jax(fn, *to_jax((frame, sample, y, weight, centers)))
                jitted, g_jitted, blocks_jitted = jax.jit(fn)(*to_jax((frame, sample, y, weight, centers)))
                self.assertLess(abs(float(jitted) - float(on_numpy)), 1e-12 * abs(float(on_numpy)))
                self.assertLess(norm(np.asarray(blocks_jitted) - blocks_numpy), 1e-12 * norm(blocks_numpy))
                for a, b in zip(jax.tree_util.tree_leaves(g_jitted), jax.tree_util.tree_leaves(g_numpy)):
                    self.assertLess(norm(np.asarray(a) - b), 1e-12 * norm(b))
                closed, g_closed, blocks_closed = jax.jit(lambda sample, y: fn(frame, sample, y, weight))(
                    *to_jax((sample, y)))
                self._leaves_all_jax((closed, g_closed, blocks_closed))
                self.assertLess(abs(float(closed) - float(on_numpy)), 1e-12 * abs(float(on_numpy)))
            data_sums = lambda y, weight: sv.sampling_variables(                     # the data's own sums
                'probe', frame, sample, ('y_norm_sq', 'y_block_norm_sq'), order=order, y=y, block_weight=weight)
            numpy_sums = data_sums(y, weight)
            with self.subTest(order=order, sums='data'):
                self.assert_jit_jax(data_sums, *to_jax((y, weight)))
                for a, b in zip(jax.jit(data_sums)(*to_jax((y, weight))), numpy_sums):
                    self.assertLess(norm(np.asarray(a) - b), 1e-12 * norm(b))

    def test_jit_sampling_variables_with_a_stack_of_directions(self):
        """The dot grade and the adjoint seeded by ``Jp`` under ``jax.jit``, ``K = (2,)``: ``('Jp', 'JtJp',
        'Jp_norm_sq')`` jax in, jax out, the numbers numpy's."""
        import t3toolbox.backend.sampling.jets as jets
        import t3toolbox.backend.sampling.sampling_variables as sv
        rng = np.random.default_rng(1)
        N, nD, nU, rL, rR = (4, 5, 3), (2, 3, 2), (3, 2, 3), (1, 2, 3, 1), (1, 3, 2, 1)
        frame = (tuple(rng.standard_normal((nD[i], N[i])) for i in range(3)),
                 tuple(rng.standard_normal((rL[i], nU[i], rR[i + 1])) for i in range(3)),
                 tuple(rng.standard_normal((rL[i], nD[i], rL[i + 1])) for i in range(3)),
                 tuple(rng.standard_normal((rR[i], nD[i], rR[i + 1])) for i in range(3)))
        coordinates = (tuple(rng.standard_normal((2, nU[i], N[i])) for i in range(3)),
                      tuple(rng.standard_normal((2, rL[i], nD[i], rR[i + 1])) for i in range(3)))
        ww = [rng.standard_normal((2, n)) for n in N]
        pp = [rng.standard_normal((2, n)) for n in N]
        sample = list(jets.affine_jet(ww, pp))
        weight = 0.5 + rng.random((3, 3))                                              # the block weight
        fn = lambda frame, sample, weight, coordinates: sv.sampling_variables(
            'probe', frame, sample, ('Jp', 'JtJp', 'Jp_norm_sq'), order=(2,), block_weight=weight,
            coordinates=coordinates)
        on_numpy = fn(frame, sample, weight, coordinates)
        to_jax = lambda tree: jax.tree_util.tree_map(jnp.asarray, tree)
        jargs = to_jax((frame, sample, weight, coordinates))
        self.assert_jit_jax(fn, *jargs)
        for a, b in zip(jax.tree_util.tree_leaves(jax.jit(fn)(*jargs)), jax.tree_util.tree_leaves(on_numpy)):
            self.assertEqual(a.shape, b.shape)
            self.assertLess(norm(np.asarray(a) - b), 1e-12 * norm(b))

    def test_jit_sampling_variables_curvature_and_the_corewise_point(self):
        """``Kp`` under ``jax.jit`` with ``K = (2,)``, on a manifold frame and on a corewise point ``(B, G)``, with
        ``g`` and ``JtJp`` there: jax in, jax out, the numbers numpy's."""
        import t3toolbox.backend.sampling.jets as jets
        import t3toolbox.backend.sampling.sampling_variables as sv
        rng = np.random.default_rng(2)
        N, nD, nU, rL, rR = (4, 5, 3), (2, 3, 2), (3, 2, 3), (1, 2, 3, 1), (1, 3, 2, 1)
        frame = (tuple(rng.standard_normal((nD[i], N[i])) for i in range(3)),
                 tuple(rng.standard_normal((rL[i], nU[i], rR[i + 1])) for i in range(3)),
                 tuple(rng.standard_normal((rL[i], nD[i], rL[i + 1])) for i in range(3)),
                 tuple(rng.standard_normal((rR[i], nD[i], rR[i + 1])) for i in range(3)))
        core_directions = (tuple(rng.standard_normal((2, nD[i], N[i])) for i in range(3)),
                           tuple(rng.standard_normal((2, rL[i], nD[i], rL[i + 1])) for i in range(3)))
        ww = [rng.standard_normal((2, n)) for n in N]
        pp = [rng.standard_normal((2, n)) for n in N]
        sample = list(jets.affine_jet(ww, pp))
        y = [rng.standard_normal((3, 2, n)) for n in N]
        weight = 0.5 + rng.random((3, 3))                                              # the block weight
        to_jax = lambda tree: jax.tree_util.tree_map(jnp.asarray, tree)
        centers = (tuple(rng.standard_normal((nU[i], N[i])) for i in range(3)),       # G's shapes are L's here
                   tuple(rng.standard_normal((rL[i], nD[i], rR[i + 1])) for i in range(3)))
        for label, at, want, cen in (('manifold', frame, ('Kp',), centers),
                                     ('corewise', (frame[0], frame[2]), ('Kp', 'g', 'JtJp'), None)):
            fn = lambda at, sample, y, weight, core_directions, cen: sv.sampling_variables(
                'probe', at, sample, want, order=(2,), y=y, block_weight=weight, core_directions=core_directions,
                centers=cen)
            on_numpy = fn(at, sample, y, weight, core_directions, cen)
            jargs = to_jax((at, sample, y, weight, core_directions, cen))
            with self.subTest(call=label):
                self.assert_jit_jax(fn, *jargs)
                for a, b in zip(jax.tree_util.tree_leaves(jax.jit(fn)(*jargs)), jax.tree_util.tree_leaves(on_numpy)):
                    self.assertEqual(a.shape, b.shape)
                    self.assertLess(norm(np.asarray(a) - b), 1e-12 * norm(b))

    def test_jit_sampling_variables_the_apply_kind(self):
        """The apply kind under ``jax.jit`` with ``K = (2,)``: ``z``, ``f``, ``g``, ``Kp``, ``JtJp`` and ``Jp_norm_sq`` on a
        manifold frame, ``g`` and ``Kp`` on a corewise point (the seed as a start node): jax in, jax out, the numbers
        numpy's."""
        import t3toolbox.backend.sampling.jets as jets
        import t3toolbox.backend.sampling.sampling_variables as sv
        rng = np.random.default_rng(3)
        N, nD, nU, rL, rR = (4, 5, 3), (2, 3, 2), (3, 2, 3), (1, 2, 3, 2), (1, 3, 2, 3)
        frame = (tuple(rng.standard_normal((nD[i], N[i])) for i in range(3)),
                 tuple(rng.standard_normal((rL[i], nU[i], rR[i + 1])) for i in range(3)),
                 tuple(rng.standard_normal((rL[i], nD[i], rL[i + 1])) for i in range(3)),
                 tuple(rng.standard_normal((rR[i], nD[i], rR[i + 1])) for i in range(3)))
        coordinates = (tuple(rng.standard_normal((2, nU[i], N[i])) for i in range(3)),
                      tuple(rng.standard_normal((2, rL[i], nD[i], rR[i + 1])) for i in range(3)))
        core_directions = (tuple(rng.standard_normal((2, nD[i], N[i])) for i in range(3)),
                           tuple(rng.standard_normal((2, rL[i], nD[i], rL[i + 1])) for i in range(3)))
        ww = [rng.standard_normal((2, n)) for n in N]
        pp = [rng.standard_normal((2, n)) for n in N]
        sample = list(jets.affine_jet(ww, pp))
        y = rng.standard_normal((3, 2))
        weight = 0.5 + rng.random(3)                                                   # the block weight
        to_jax = lambda tree: jax.tree_util.tree_map(jnp.asarray, tree)
        centers = (tuple(rng.standard_normal((nU[i], N[i])) for i in range(3)),
                   tuple(rng.standard_normal((rL[i], nD[i], rR[i + 1])) for i in range(3)))
        G_directions = (core_directions[0], core_directions[1][:-1]           # the point's last core: rR at bond d
                        + (rng.standard_normal((2,) + centers[1][-1].shape),))
        for label, at, want, var, cen, dirs in (
                ('manifold', frame, ('z', 'f', 'g', 'Kp', 'JtJp', 'Jp_norm_sq'), coordinates, centers, G_directions),
                ('corewise', (frame[0], frame[2]), ('g', 'Kp'), None, None, core_directions)):
            fn = lambda at, sample, y, weight, var, core_directions, cen: sv.sampling_variables(
                'apply', at, sample, want, order=(2,), y=y, block_weight=weight, coordinates=var,
                core_directions=core_directions, centers=cen)
            on_numpy = fn(at, sample, y, weight, var, dirs, cen)
            jargs = to_jax((at, sample, y, weight, var, dirs, cen))
            with self.subTest(call=label):
                self.assert_jit_jax(fn, *jargs)
                for a, b in zip(jax.tree_util.tree_leaves(jax.jit(fn)(*jargs)), jax.tree_util.tree_leaves(on_numpy)):
                    self.assertEqual(a.shape, b.shape)
                    self.assertLess(norm(np.asarray(a) - b), 1e-12 * norm(b))

    def test_jit_sampling_variables_the_entries_kind(self):
        """The entries kind under ``jax.jit`` with ``K = (2,)``, the index a traced jax integer array with a repeated
        index in a mode (the gather and the scatter-add): ``z``, ``g``, ``Kp`` and ``JtJp`` on a manifold frame, ``g``
        and ``Kp`` on a corewise point; jax in, jax out, the numbers numpy's."""
        import t3toolbox.backend.sampling.sampling_variables as sv
        rng = np.random.default_rng(4)
        N, nD, nU, rL, rR = (4, 5, 3), (2, 3, 2), (3, 2, 3), (1, 2, 3, 2), (1, 3, 2, 3)
        frame = (tuple(rng.standard_normal((nD[i], N[i])) for i in range(3)),
                 tuple(rng.standard_normal((rL[i], nU[i], rR[i + 1])) for i in range(3)),
                 tuple(rng.standard_normal((rL[i], nD[i], rL[i + 1])) for i in range(3)),
                 tuple(rng.standard_normal((rR[i], nD[i], rR[i + 1])) for i in range(3)))
        coordinates = (tuple(rng.standard_normal((2, nU[i], N[i])) for i in range(3)),
                      tuple(rng.standard_normal((2, rL[i], nD[i], rR[i + 1])) for i in range(3)))
        core_directions = (tuple(rng.standard_normal((2, nD[i], N[i])) for i in range(3)),
                           tuple(rng.standard_normal((2, rL[i], nD[i], rL[i + 1])) for i in range(3)))
        index = tuple(np.array([[0, 3, 3, 1], [4, 4, 0, 2], [2, 0, 2, 2]]))
        y = rng.standard_normal(4)
        weight = np.asarray(0.7)                                                       # the block weight
        to_jax = lambda tree: jax.tree_util.tree_map(jnp.asarray, tree)
        centers = (tuple(rng.standard_normal((nU[i], N[i])) for i in range(3)),
                   tuple(rng.standard_normal((rL[i], nD[i], rR[i + 1])) for i in range(3)))
        G_directions = (core_directions[0], core_directions[1][:-1]           # the point's last core: rR at bond d
                        + (rng.standard_normal((2,) + centers[1][-1].shape),))
        for label, at, want, var, cen, dirs in (
                ('manifold', frame, ('z', 'g', 'Kp', 'JtJp'), coordinates, centers, G_directions),
                ('corewise', (frame[0], frame[2]), ('g', 'Kp'), None, None, core_directions)):
            fn = lambda at, index, y, weight, var, core_directions, cen: sv.sampling_variables(
                'entries', at, index, want, y=y, block_weight=weight, coordinates=var, core_directions=core_directions,
                centers=cen)
            on_numpy = fn(at, index, y, weight, var, dirs, cen)
            jargs = to_jax((at, index, y, weight, var, dirs, cen))
            with self.subTest(call=label):
                self.assert_jit_jax(fn, *jargs)
                for a, b in zip(jax.tree_util.tree_leaves(jax.jit(fn)(*jargs)), jax.tree_util.tree_leaves(on_numpy)):
                    self.assertEqual(a.shape, b.shape)
                    self.assertLess(norm(np.asarray(a) - b), 1e-12 * norm(b))

    def test_jit_sampling_variables_on_the_uniform_layout(self):
        """The engine on uniform data under ``jax.jit``, a manifold frame with forced
        padding and ranks varying across ``C = (2,)``, ``K = (2,)``, a line at ``(2,)``: jax in, jax out, the numbers
        numpy's; and the program has the same size at ``(2,)`` and ``(6,)`` (a real scan over the orders, ``m = 1``):
        the lines of its jaxpr."""
        import test_sampling_uniform as tsu
        import t3toolbox.backend.sampling.sampling_variables as sv

        def jitted(order, C, K, varying):
            case = tsu.UniformCase('probe', C, K, True, varying, order, (2,), '_manifold', seed=3)
            stores, s = bare(case.frame), case.supercores

            def fn(D, U, L, R, sample, y, V, H, D_dot, G_dot, Vc, Hc):
                return sv.sampling_variables('probe', (D, U, L, R), sample, ('z', 'g', 'Kp', 'JtJp'),
                                             order=order, y=y, block_weight=case.block_weight,
                                             full_weight=case.weight, coordinates=(V, H),
                                             core_directions=(D_dot, G_dot), centers=(Vc, Hc))
            args = (*stores, case.sample, case.y, s['V'], s['H'], s['D_dot'], s['G_dot'],
                    s['Vc'], s['Hc'])
            return fn, args

        fn, args = jitted((2,), (2,), (2,), True)
        jargs = [jnp.asarray(a) for a in args]
        self.assert_jit_jax(fn, *jargs)
        for a, b in zip(jax.tree_util.tree_leaves(jax.jit(fn)(*jargs)), jax.tree_util.tree_leaves(fn(*args))):
            self.assertEqual(a.shape, b.shape)
            self.assertLess(norm(np.asarray(a) - b), 1e-12 * norm(b))
        sizes = []                                      # the traced program: its lines (the compiled text also
        for order in ((2,), (6,)):                      # depends on what the process compiled before)
            fn, args = jitted(order, (), (), False)
            sizes.append(str(jax.make_jaxpr(fn)(*[jnp.asarray(a) for a in args])).count('\n'))
        self.assertEqual(sizes[0], sizes[1])

    def test_jit_sampling_with_boundary_data(self):
        """Sampling with a traced boundary vector (one per sample) and with an open leg, on both layers, the values
        and a transpose whose seed carries the legs: jax in, jax out under ``jit``, the numbers eager numpy's; and the
        gradient with respect to a boundary vector, an operand of the sweeps (never closed over)."""
        x_np = t3.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (2, 3, 2, 3))
        x, u = x_np.to_jax(), ut3.UniformTuckerTensorTrain.from_t3(x_np).to_jax()
        ww_np = [np.random.randn(2, n) for n in x.shape]
        ww = [jnp.asarray(w) for w in ww_np]
        pw = ut3.PackedVectors.pack(ww, N=u.N)
        a_np, b_np = np.random.randn(2, 2), np.random.randn(3)          # a: one per sample, W + (r0,)
        a, b = jnp.asarray(a_np), jnp.asarray(b_np)
        legs = dict(incoming_left='open', incoming_right='open')
        self.assertEqual(u.r, 3)                                        # a uniform leg is as wide as the bonds: two real slots of three
        wide = lambda va: jnp.pad(va, ((0, 0), (0, 1)))
        for y, w, a in ((x, ww, a), (u, pw, wide(a))):
            with self.subTest(layer=type(y).__name__):
                self.assert_jit_jax(lambda y, w, va, vb: y.apply(w, incoming_left=va, incoming_right=vb), y, w, a, b)
                self.assert_jit_jax(lambda y, w, va: y.probe(w, incoming_left=va, incoming_right='ones'), y, w, a)
                self.assert_jit_jax(lambda y, w: y.apply(w, **legs), y, w)
                self.assert_jit_jax(lambda y, w: y.probe(w, incoming_left='open'), y, w)
                z = y.apply(w, **legs)
                self.assert_jit_jax(lambda y, w, c: y.apply_corewise_transpose(w, c, **legs).data[:2], y, w, z)
                self.assertLess(np.max(np.abs(np.asarray(jax.jit(lambda y, w, va: y.apply(
                    w, incoming_left=va, incoming_right='open'))(y, w, a)) - x_np.apply(ww_np, incoming_left=a_np,
                                                                                    incoming_right='open'))), 1e-10)
        T = x_np.apply(ww_np, **legs)                                   # d/da sum_w a[w] T(w) b = T(w) b
        for y, w in ((x_np, ww_np), (ut3.UniformTuckerTensorTrain.from_t3(x_np), ut3.PackedVectors.pack(ww_np, N=u.N))):
            with self.subTest(layer=type(y).__name__, grad=True):
                fit = (lambda va: va) if y is x_np else wide
                g = jax.grad(lambda va: y.apply(w, incoming_left=fit(va), incoming_right=b).sum())(jnp.asarray(a_np))
                self._leaves_all_jax(g)
                self.assertLess(np.max(np.abs(np.asarray(g) - np.einsum('wab,b->wa', T, b_np))), 1e-10)

    def test_an_eager_uniform_call_twice_compiles_nothing_the_second_time(self):
        """Eager jax on the uniform layout: the scan and map bodies are module-level and memoized, so a second call
        with the same statics and shapes compiles nothing (counted through ``jax.monitoring``)."""
        import jax.monitoring as monitoring
        import test_sampling_uniform as tsu
        import t3toolbox.backend.sampling.sampling_variables as sv
        events, listening = [], [True]

        def listener(name, *args, **kwargs):            # collects only while this test listens
            if listening[0]:
                events.append(name)
        monitoring.register_event_duration_secs_listener(listener)
        try:
            case = tsu.UniformCase('apply', (), (), True, False, (2,), (2,), '_manifold', seed=4)
            frame = tuple(jnp.asarray(a) for a in bare(case.frame))
            centers = tuple(jnp.asarray(case.supercores[name]) for name in ('Vc', 'Hc'))
            call = lambda: sv.sampling_variables('apply', frame, jnp.asarray(case.sample), ('g',), order=case.order,
                                                 y=jnp.asarray(case.y), full_weight=jnp.asarray(case.weight),
                                                 centers=centers)
            call()
            compiles = lambda: sum('backend_compile' in name for name in events)
            if not compiles():
                self.skipTest('this jax records no compile events through jax.monitoring')
            before = compiles()
            call()
            self.assertEqual(compiles(), before)
        finally:
            listening[0] = False
            unregister = getattr(monitoring, 'unregister_event_duration_listener', None)   # not in older jax
            if unregister is not None:
                unregister(listener)

    def test_sampling_variables_in_sequence(self):
        """``chunk_ndim`` under jax, eager and under ``jit``, on both layouts and the three kinds, with ``K``, ``C``, a held
        variable, a message and blocks that keep ``W``: jax out, the numbers those of the plain numpy call, whose test is
        ``tests/test_samples_in_sequence.py``."""
        import test_samples_in_sequence as tis
        import t3toolbox.backend.sampling.sampling_variables as sv
        to_jax = lambda tree: jax.tree_util.tree_map(jnp.asarray, tree)
        for make in tis.MAKERS:
            for kind, call, summed in (('probe', '_manifold', True), ('apply', '_corewise', False), ('entries', '_manifold', False)):
                case, frame, sample = make(kind, call, (4, 2))
                stores = frame
                arguments = case.arguments()
                order = arguments.pop('order')
                a = np.random.randn(*(case.box if kind != 'entries' else ()), 4, 2, 2, case.frame[2][0].shape[-3]
                                    if make is tis.ragged_case else case.ends['left'][0])
                want = ('f', 'z', 'g', 'Kp', 'mu', 'w', 'outgoing_right')
                if call == '_manifold':                 # there a message is sent along the coordinates alone
                    want = want[:-1]
                mu, = sv.sampling_variables(kind, frame, sample, ('mu',), order=order, incoming_left=sv.BoundaryMessage(a))

                def fn(stores, sample, a, mu, arguments, chunk_ndim=1):
                    return sv.sampling_variables(kind, tuple(stores), sample, want, order=order, chunk_ndim=chunk_ndim,
                                                 incoming_left=sv.BoundaryMessage(a), held=sv.HeldVariables(mu=mu),
                                                 sum_over_samples=summed, **arguments)
                args = (stores, sample, a, mu, arguments)
                expected = jax.tree_util.tree_leaves(fn(*args, chunk_ndim=None))
                for k, how, run in ((1, 'eager', fn), (0, 'jit', jax.jit(fn, static_argnames='chunk_ndim'))):
                    with self.subTest(make=make.__name__, kind=kind, chunk_ndim=k, how=how):
                        got = run(*to_jax(args), chunk_ndim=k)
                        self._leaves_all_jax(got)
                        got = jax.tree_util.tree_leaves(got)
                        self.assertEqual(len(got), len(expected))
                        for x, y in zip(got, expected):
                            self.assertEqual((x.shape, x.dtype), (y.shape, y.dtype))
                            self.assertLessEqual(norm(np.asarray(x) - y), 1e-11 * norm(y))

    def test_sampling_variables_first_pairs(self):
        """``first_pairs`` under jax, eager and under ``jit``, on both layouts, at once and in sequence: jax out, the numbers
        those of the plain numpy call; and the pair is the one ``jnp.einsum`` is handed."""
        import test_samples_in_sequence as tis
        import t3toolbox.backend.sampling.sampling_steps as sampling_steps
        import t3toolbox.backend.sampling.sampling_variables as sv
        to_jax = lambda tree: jax.tree_util.tree_map(jnp.asarray, tree)
        table = {string: (0, 2) for string in sampling_steps.THREE_OPERAND_STEPS}
        for make in tis.MAKERS:
            case, frame, sample = make('probe', '_manifold', (4, 2))
            stores = frame
            arguments = case.arguments()
            order = arguments.pop('order')

            def fn(stores, sample, arguments, **options):
                return sv.sampling_variables('probe', tuple(stores), sample, ('f', 'g', 'JtJp'), order=order,
                                             **arguments, **options)
            args = (stores, sample, arguments)
            expected, paths = jax.tree_util.tree_leaves(fn(*args)), set()
            for k, how in ((None, 'eager'), (None, 'jit'), (1, 'jit')):
                with self.subTest(make=make.__name__, chunk_ndim=k, how=how):
                    run = lambda *args: fn(*args, first_pairs=table, chunk_ndim=k)
                    with unittest.mock.patch.object(jnp, 'einsum', wraps=jnp.einsum) as spy:
                        got = (jax.jit(run) if how == 'jit' else run)(*to_jax(args))
                    paths |= {tuple(call.kwargs['optimize']) for call in spy.call_args_list if len(call.args) == 4}
                    self._leaves_all_jax(got)
                    for x, y in zip(jax.tree_util.tree_leaves(got), expected):
                        self.assertEqual((x.shape, x.dtype), (y.shape, y.dtype))
                        self.assertLessEqual(norm(np.asarray(x) - y), 1e-11 * norm(y))
            with self.subTest(make=make.__name__):      # over the three runs: a body traced once is not traced again
                self.assertEqual(paths, {((0, 2), (0, 1))})

    @staticmethod
    def _engine_on_jax(make, kind, call):
        """``(run, args)``: ``run(*args, **options)`` is the engine at a case of ``tests/test_samples_in_sequence.py``, wanting
        every variable; ``args`` are its arrays, on numpy."""
        import test_samples_in_sequence as tis
        import t3toolbox.backend.sampling.sampling_variables as sv
        case, frame, sample = make(kind, call, (4, 2))
        stores = frame
        arguments = case.arguments()
        order = arguments.pop('order')

        def run(stores, sample, arguments, **options):
            return sv.sampling_variables(kind, tuple(stores), sample, tuple(sv._names(kind, call)), order=order,
                                         **arguments, **options)
        return run, (stores, sample, arguments)

    def _check_settings(self, run, args, settings):
        """Each of ``settings``, eager and under ``jit``: jax out, the numbers those of the plain numpy call."""
        expected = jax.tree_util.tree_leaves(run(*args))
        on_jax = jax.tree_util.tree_map(jnp.asarray, args)
        for options in settings:
            for how in ('eager', 'jit'):
                with self.subTest(how=how, **options):
                    fn = lambda *args: run(*args, **options)
                    got = (jax.jit(fn) if how == 'jit' else fn)(*on_jax)
                    self._leaves_all_jax(got)
                    got = jax.tree_util.tree_leaves(got)
                    self.assertEqual([(x.shape, x.dtype) for x in got], [(y.shape, y.dtype) for y in expected])
                    for x, y in zip(got, expected):
                        self.assertLessEqual(norm(np.asarray(x) - y), 1e-11 * norm(y))

    def test_sampling_variables_over_orders(self):
        """``over_orders`` under jax: on each layout the form that is not its default."""
        import test_samples_in_sequence as tis
        for make, form in ((tis.ragged_case, 'scan'), (tis.uniform_case, 'loop')):
            for kind, call in (('probe', '_manifold'), ('apply', '_corewise')):
                with self.subTest(make=make.__name__, kind=kind):
                    self._check_settings(*self._engine_on_jax(make, kind, call), [dict(over_orders=form)])
        _release_jax_programs()

    def test_sampling_variables_sites_at_once(self):
        """``sites_at_once`` on uniform jax: every variable of the three kinds, with ``K``, ``C`` and jets, and for one of them
        with the other settings too; and it changes nothing on ragged jax."""
        import test_samples_in_sequence as tis
        import t3toolbox.backend.sampling.sampling_variables as sv
        settings = [dict(sites_at_once=True), dict(sites_at_once=True, over_orders='loop', chunk_ndim=1,
                                                   first_pairs={'PWCa,Caib,P~WCi->PWCb': (1, 2)})]
        for kind, call, some in (('probe', '_manifold', settings), ('probe', '_corewise', settings[:1]),
                                 ('apply', '_manifold', settings[:1]), ('entries', '_corewise', settings[:1])):
            with self.subTest(kind=kind, call=call):
                with unittest.mock.patch.object(sv, '_at_all_sites', wraps=sv._at_all_sites) as used:
                    self._check_settings(*self._engine_on_jax(tis.uniform_case, kind, call), some)
                self.assertGreater(used.call_count, 0)
        _release_jax_programs()
        run, args = self._engine_on_jax(tis.ragged_case, 'probe', '_manifold')
        with unittest.mock.patch.object(sv, '_at_all_sites', side_effect=AssertionError('used on ragged')):
            self._check_settings(run, args, settings[:1])

    def test_an_eager_call_with_sites_at_once_twice_traces_nothing_the_second_time(self):
        import test_samples_in_sequence as tis
        import t3toolbox.backend.sampling.sampling_steps as sampling_steps
        run, args = self._engine_on_jax(tis.uniform_case, 'probe', '_manifold')
        args = jax.tree_util.tree_map(jnp.asarray, args)
        for options in ({}, {'chunk_ndim': 1}):
            first = run(*args, sites_at_once=True, **options)
            with self.subTest(**options), unittest.mock.patch.object(
                    sampling_steps, 'eta_step', side_effect=AssertionError('traced again')):
                again = run(*args, sites_at_once=True, **options)
            for x, y in zip(*map(jax.tree_util.tree_leaves, (first, again))):
                self.assertTrue(np.array_equal(x, y))

    def test_an_entries_index_out_of_range_in_sequence(self):
        """The one-hot vectors of a numpy index beyond the grid raise on a jax frame, in sequence as at once."""
        import test_samples_in_sequence as tis
        import t3toolbox.backend.sampling.sampling_variables as sv
        case, frame, sample = tis.ragged_case('entries', '_corewise', (4, 2))
        frame = jax.tree_util.tree_map(jnp.asarray, frame)
        for k in (None, 1):
            with self.subTest(chunk_ndim=k), self.assertRaises(IndexError):
                sv.sampling_variables('entries', frame, tuple(member + 9 for member in sample), ('w',), chunk_ndim=k)

    def test_a_call_on_jax_has_numpys_values(self):
        """The plain call on jax arrays, one compiled program: blocks that keep ``W`` with held variables (once also operation by
        operation, with ``compiled=False`` and under ``jax.disable_jit()``, which make no program); a vector for each sample; open legs;
        messages; every variable of an entries call. Every variable of the other kinds: the two tests of the settings above."""
        import test_samples_in_sequence as tis
        import t3toolbox.backend.sampling.sampling_variables as sv
        rng = np.random.default_rng(3)
        for make, kind, call in ((tis.ragged_case, 'probe', '_manifold'), (tis.uniform_case, 'apply', '_manifold'),
                                 (tis.ragged_case, 'entries', '_corewise')):
            case, frame, sample = make(kind, call, (4, 2))
            given = case.arguments()
            order = given.pop('order')
            if call == '_corewise':
                calls = [(tuple(sv._names(kind, call)), given, {})]
            else:
                left, right = case.ends['left'][0], case.ends['right'][0]
                names = ('xi', 'mu', 'r', 'V_tilde')
                held = dict(zip(names, sv.sampling_variables(kind, frame, sample, names, order=order, sum_over_samples=False,
                                                             **given)))
                along = {name: value for name, value in given.items() if name != 'core_directions'}
                no_data = {name: value for name, value in along.items() if name not in ('y', 'full_weight')}
                message = lambda side: tis.TestTheBoundary.message(self, rng, case, side, 'plain dot tilde')
                calls = [
                    (('f', 'g', 'JtJp', 'mu'), dict(given, held=sv.HeldVariables(**held)), dict(sum_over_samples=False)),
                    (('f', 'g', 'Jp'), dict(given, incoming_left=rng.standard_normal((4, 2) + case.C + (left,)),
                                            incoming_right=rng.standard_normal(right)), {}),
                    (('z', 'mu', 'Jp'), no_data, dict(incoming_left='open', incoming_right='open')),
                    (('z', 'g', 'Jp', 'outgoing_left', 'outgoing_right'),
                     dict(along, incoming_left=message('left'), incoming_right=message('right')), {})]
            stores = frame
            for k, (want, arrays, words) in enumerate(calls):
                run = lambda stores, sample, arrays, **options: sv.sampling_variables(
                    kind, tuple(stores), sample, want, order=order, **arrays, **words, **options)
                expected = jax.tree_util.tree_leaves(run(stores, sample, arrays))
                on_jax = jax.tree_util.tree_map(jnp.asarray, (stores, sample, arrays))
                for how in ('compiled', 'not compiled', 'disable_jit') if (kind, k) == ('apply', 0) else ('compiled',):
                    with self.subTest(make=make.__name__, kind=kind, call=call, k=k, how=how):
                        with unittest.mock.patch.object(sv, '_program_in_sequence', wraps=sv._program_in_sequence) as program:
                            with jax.disable_jit(how == 'disable_jit'):
                                got = run(*on_jax, compiled=how != 'not compiled')
                        self.assertEqual(program.call_count, int(how == 'compiled'))
                        self._leaves_all_jax(got)
                        got = jax.tree_util.tree_leaves(got)
                        self.assertEqual([(x.shape, x.dtype) for x in got], [(y.shape, y.dtype) for y in expected])
                        for x, y in zip(got, expected):
                            self.assertLessEqual(norm(np.asarray(x) - y), 1e-11 * norm(y))
        _release_jax_programs()

    @staticmethod
    def _sampling_calls(x):
        """(name, a function of ``x``, of the arrays it takes and of keywords) for every sampling method of ``x``, of its frame and of a
        tangent; and the arrays. ``x`` in numpy, on either layer."""
        rng = np.random.default_rng(4)
        uniform = isinstance(x, ut3.UniformTuckerTensorTrain)
        ww = tuple(rng.standard_normal((3, N)) for N in x.shape)                        # W = (3,)
        index = tuple(rng.integers(0, N, size=3) for N in x.shape)
        ww, index = (ut3.PackedVectors.pack(ww), np.stack(index)) if uniform else (ww, index)
        frame = t3m.MANIFOLD.base_point(x).frame
        arrays = dict(x=x, v=t3m.MANIFOLD.randn(frame), directions=t3m.COREWISE.randn(x))
        calls = []
        for kind, sample in (('probe', ww), ('apply', ww), ('entries', index)):
            arrays[kind], arrays['c_' + kind] = sample, getattr(x, kind)(sample)        # the c of the transposes: the values
            for name, of, given in ((kind, 'x', ()), (kind + '_corewise_transpose', 'x', ('c_' + kind,)),
                                    (kind + '_corewise_tangent', 'x', ('directions',)),
                                    (kind + '_corewise_hessian', 'x', ('c_' + kind, 'directions')),
                                    (kind, 'v', ()), (kind + '_transpose', 'frame', ('c_' + kind,))):
                def run(a, name=name, of=of, given=(kind,) + given, **keywords):
                    owner = a['v'].frame if of == 'frame' else a[of]
                    return getattr(owner, name)(*(a[key] for key in given), **keywords)
                calls.append((of + '.' + name, run))
        return calls, arrays

    def test_the_sampling_methods_take_compiled(self):
        """Every one gives the keyword to the engine, and numpy ignores it. On jax: numpy's values either way, and no program with
        ``compiled=False``."""
        import t3toolbox.backend.sampling.sampling_variables as sv
        on_jax_too = ('x.probe', 'x.apply', 'x.entries', 'x.probe_corewise_transpose', 'x.apply_corewise_transpose',
                      'x.entries_corewise_transpose', 'v.probe', 'frame.apply_transpose')
        for x in (self.x_np, ut3.UniformTuckerTensorTrain.from_t3(self.x_np)):
            calls, arrays = self._sampling_calls(x)
            self.assertEqual(len(calls), 18)
            arrays_jax = jax.tree_util.tree_map(jnp.asarray, arrays)
            for name, run in calls:
                expected = jax.tree_util.tree_leaves(run(arrays))
                with self.subTest(layer=type(x).__name__, name=name):
                    for compiled in (True, False):
                        with unittest.mock.patch.object(sv, 'sampling_variables', wraps=sv.sampling_variables) as engine:
                            got = jax.tree_util.tree_leaves(run(arrays, compiled=compiled))
                        self.assertEqual([call.kwargs['compiled'] for call in engine.call_args_list], [compiled])
                        for a, b in zip(got, expected):
                            np.testing.assert_array_equal(a, b)
                    for compiled in (True, False) if name in on_jax_too else ():
                        with unittest.mock.patch.object(sv, '_program_in_sequence', wraps=sv._program_in_sequence) as program:
                            got = run(arrays_jax, compiled=compiled)
                        self.assertEqual(program.call_count, int(compiled))
                        self._leaves_all_jax(got)
                        got = jax.tree_util.tree_leaves(got)
                        self.assertEqual(len(got), len(expected))
                        for a, b in zip(got, expected):
                            self.assertLessEqual(norm(np.asarray(a) - b), 1e-11 * norm(b))
        _release_jax_programs()

    def test_the_gradient_of_the_objective_through_the_engine(self):
        """``jax.grad`` of ``f`` with respect to the cores of a corewise point, eager and inside ``jax.jit``, is the engine's ``g``
        on numpy; the call is then a part of jax's trace, and makes no program of its own."""
        import test_samples_in_sequence as tis
        import t3toolbox.backend.sampling.sampling_variables as sv
        for make in tis.MAKERS:
            case, frame, sample = make('apply', '_corewise', (4, 2))
            stores = frame
            arguments = {name: value for name, value in case.arguments().items() if name != 'core_directions'}
            g, = sv.sampling_variables('apply', frame, sample, ('g',), **arguments)

            def f(stores):
                return sv.sampling_variables('apply', tuple(stores), sample, ('f',), **arguments)[0].sum()
            for how, gradient in (('eager', jax.grad(f)), ('jit', jax.jit(jax.grad(f)))):
                with self.subTest(make=make.__name__, how=how), unittest.mock.patch.object(
                        sv, '_program_in_sequence', side_effect=AssertionError('a program of its own')):
                    got = gradient(jax.tree_util.tree_map(jnp.asarray, stores))
                for x, y in zip(*map(jax.tree_util.tree_leaves, (got, g))):
                    self.assertLessEqual(norm(np.asarray(x) - y), 1e-11 * norm(y))

    def test_an_eager_call_twice_traces_nothing_the_second_time(self):
        """All the samples at once and in sequence: a first call compiles a handful of programs, not one for each operation; a
        second traces and compiles nothing (``jax.monitoring``), runs the engine's Python once, and uses its
        own numbers."""
        import jax.monitoring as monitoring
        import test_samples_in_sequence as tis
        import t3toolbox.backend.sampling.sampling_variables as sv
        events, listening = [], [True]

        def listener(name, *args, **kwargs):
            if listening[0]:
                events.append(name)
        monitoring.register_event_duration_secs_listener(listener)
        try:
            for make, chunk_ndim in itertools.product(tis.MAKERS, (None, 1)):
                case, frame, sample = make('probe', '_manifold', (4, 2))
                to_jax = lambda tree: jax.tree_util.tree_map(jnp.asarray, tree)
                arguments = to_jax({name: value for name, value in case.arguments().items() if name != 'order'})

                def prepared(scale):
                    return to_jax(tuple(frame)), to_jax(sample), dict(arguments, y=jax.tree_util.tree_map(lambda y: scale * y, arguments['y']))

                def call(at, sample, given):
                    return sv.sampling_variables('probe', at, sample, ('f', 'z', 'y_norm_sq'), order=case.order,
                                                 chunk_ndim=chunk_ndim, **given)
                args = prepared(1.0)
                start = len(events)
                first = call(*args)
                compiled = sum('backend_compile' in name for name in events[start:])
                count = lambda: sum('compile' in name or 'trace' in name for name in events)
                before = count()
                with unittest.mock.patch.object(sv, '_on_part', side_effect=AssertionError('traced again')):
                    second = call(*prepared(2.0))
                with self.subTest(make=make.__name__, chunk_ndim=chunk_ndim):
                    self.assertLess(compiled, 10)
                    self.assertEqual(count(), before)
                    self.assertLess(norm(np.asarray(second[2] - 4.0 * first[2])), 1e-12 * norm(np.asarray(second[2])))
            if not events:
                self.skipTest('this jax records no events through jax.monitoring')
        finally:
            listening[0] = False
            unregister = getattr(monitoring, 'unregister_event_duration_listener', None)   # not in older jax
            if unregister is not None:
                unregister(listener)

    def test_an_eager_call_in_sequence_makes_its_outputs_once(self):
        """XLA's figures for the one program that the call runs: it is given the call's arguments and nothing else, and its scratch
        is small beside the outputs. So at no time is there a second array of their size (zeros that they start from)."""
        import test_samples_in_sequence as tis
        import t3toolbox.backend.sampling.sampling_variables as sv
        size = lambda tree: sum(a.nbytes for a in jax.tree_util.tree_leaves(tree))
        make_program, programs = sv._program_in_sequence, []

        def spy(call):
            program = make_program(call)

            def run(arrays):
                programs.append((program, arrays))
                return program(arrays)
            return run
        for make in tis.MAKERS:
            case, frame, sample = make('probe', '_manifold', (500, 2))
            frame = jax.tree_util.tree_map(jnp.asarray, tuple(frame))
            sample = jax.tree_util.tree_map(jnp.asarray, sample)
            with self.subTest(make=make.__name__), unittest.mock.patch.object(sv, '_program_in_sequence', spy):
                programs.clear()
                out = sv.sampling_variables('probe', frame, sample, ('mu', 'nu'), order=case.order, chunk_ndim=1)
                (program, arrays), = programs
                memory = program.lower(arrays).compile().memory_analysis()
                self.assertLessEqual(memory.argument_size_in_bytes, size(frame) + size(sample))
                self.assertLess(memory.temp_size_in_bytes, 0.1 * size(out))
                self.assertLess(memory.output_size_in_bytes, 1.1 * size(out))
        _release_jax_programs()

    # ---------------------------------------------------- jit bucket: the dense sampling functions
    def test_jit_dense_sampling_functions(self):
        """jit dense_probe and dense_apply with no jets, with the input jets of a line at (3,) and with input jets of
        their own sizes at (1, 2), and dense_entries (a stray np.* on a tracer would raise), with a W and a C stack;
        jax in gives jax out, eagerly too; float32 stays float32 with x64 on (no array is made in a default dtype);
        the numbers are numpy's (a smoke test). Then with each array argument in turn a numpy array held outside the
        trace: the dispatch must be read off all of them."""
        import t3toolbox.backend.sampling.apply as bapply
        import t3toolbox.backend.sampling.entries as bentries
        rng = np.random.default_rng(0)
        shape, W, C = (4, 3, 5), (2, 2), (2,)
        index = np.stack([rng.integers(0, n, size=W) for n in shape])
        jet_cases_ = ((), [()] * 3), ((3,), [(2,)] * 3), ((1, 2), [(2, 3), (1, 1), (3, 2)])  # (order, input jet sizes)
        cases_ = [(name, function, order, sizes) for name, function in (('dense_probe', probing.dense_probe),
                                                                        ('dense_apply', bapply.dense_apply))
                  for order, sizes in jet_cases_] + [('dense_entries', bentries.dense_entries, None, None)]
        for name, function, order, sizes in cases_:
            for dtype, smoke_tol in ((np.float64, 1e-12), (np.float32, 1e-5)):
                T = rng.standard_normal(C + shape).astype(dtype)
                if order is None:
                    first = tuple(index)
                    fn = lambda T, first: function(T, first)
                    jfirst = tuple(jnp.asarray(first))
                else:
                    first = [rng.standard_normal(s + W + (n,)).astype(dtype) for s, n in zip(sizes, shape)]
                    fn = lambda T, first, order=order: function(T, first, order)
                    jfirst = [jnp.asarray(w) for w in first]
                on_numpy = fn(T, first)
                jargs = [jnp.asarray(T), jfirst]
                with self.subTest(function=name, order=order, dtype=np.dtype(dtype).name):
                    for leaf in jax.tree_util.tree_leaves(on_numpy):
                        self.assertTrue(common.is_numpy_ndarray(leaf))
                        self.assertEqual(leaf.dtype, dtype)
                    self.assert_jit_jax(fn, *jargs)
                    self.assert_eager_jax(fn, *jargs)
                    jitted = jax.jit(fn)(*jargs)
                    for a, b, c in zip(jax.tree_util.tree_leaves(jitted), jax.tree_util.tree_leaves(on_numpy),
                                       jax.tree_util.tree_leaves(fn(*jargs))):
                        self.assertEqual(a.shape, b.shape)
                        self.assertEqual(a.dtype, dtype)
                        self.assertEqual(c.dtype, dtype)
                        self.assertLess(norm(np.asarray(a) - b) / norm(b), smoke_tol)
                host = [T, first]
                for k in range(2):
                    with self.subTest(function=name, order=order, dtype=np.dtype(dtype).name, numpy_argument=k):
                        mixed = lambda *rest: fn(*rest[:k], host[k], *rest[k:])    # host[k]: numpy, closed over
                        traced = jargs[:k] + jargs[k + 1:]
                        out = jax.jit(mixed)(*traced)
                        self._leaves_all_jax(out)
                        for a, b in zip(jax.tree_util.tree_leaves(out), jax.tree_util.tree_leaves(on_numpy)):
                            self.assertEqual(a.dtype, dtype)
                            self.assertLess(norm(np.asarray(a) - b) / norm(b), smoke_tol)

    def test_jit_input_jet_helpers(self):
        """jit affine_jet (on a tuple and on packed vectors, with one direction and two) and index_to_one_hot: jax in,
        jax out, eagerly too; affine_jet keeps float32; the one-hot vectors are jax's default float for a jax index
        (float64 with x64 on), numpy's float64 for a numpy one; the numbers are numpy's. A numpy direction closed
        over beside traced ones: the dispatch is read off all the arguments."""
        import t3toolbox.backend.sampling.jets as bjets
        rng = np.random.default_rng(1)
        shape, W = (4, 3, 5), (2, 2)
        for dtype in (np.float64, np.float32):
            ww = [rng.standard_normal(W + (n,)).astype(dtype) for n in shape]
            pp = [rng.standard_normal(W + (n,)).astype(dtype) for n in shape]
            qq = [rng.standard_normal(W + (n,)).astype(dtype) for n in shape]
            packed = [np.stack([rng.standard_normal(W + (4,)).astype(dtype) for _ in range(3)]) for _ in range(3)]
            for what, args in (('a line', (ww, pp)), ('two directions', (ww, pp, qq)), ('packed', tuple(packed))):
                on_numpy = bjets.affine_jet(*args)
                jargs = [jax.tree_util.tree_map(jnp.asarray, a) for a in args]
                with self.subTest(what=what, dtype=np.dtype(dtype).name):
                    self.assert_jit_jax(bjets.affine_jet, *jargs)
                    self.assert_eager_jax(bjets.affine_jet, *jargs)
                    jitted = jax.jit(bjets.affine_jet)(*jargs)
                    for a, b in zip(jax.tree_util.tree_leaves(jitted), jax.tree_util.tree_leaves(on_numpy)):
                        self.assertEqual(a.dtype, dtype)
                        self.assertTrue(np.array_equal(np.asarray(a), b))
                    mixed = lambda *rest: bjets.affine_jet(*rest, args[-1])              # the last direction: numpy
                    out = jax.jit(mixed)(*jargs[:-1])
                    self._leaves_all_jax(out)
                    for a, b in zip(jax.tree_util.tree_leaves(out), jax.tree_util.tree_leaves(on_numpy)):
                        self.assertTrue(np.array_equal(np.asarray(a), b))
        index = np.stack([rng.integers(-n, n, size=W) for n in shape])
        on_numpy = bjets.index_to_one_hot(tuple(index), shape)
        self.assertTrue(all(common.is_numpy_ndarray(e) and e.dtype == np.float64 for e in on_numpy))
        one_hot = lambda index: bjets.index_to_one_hot(index, shape)
        self.assert_jit_jax(one_hot, tuple(jnp.asarray(index)))
        self.assert_eager_jax(one_hot, tuple(jnp.asarray(index)))
        for a, b in zip(jax.jit(one_hot)(tuple(jnp.asarray(index))), on_numpy):
            self.assertEqual(a.dtype, jnp.zeros(()).dtype)
            self.assertTrue(np.array_equal(np.asarray(a), b))

    # ---------------------------------------------------- jit bucket: backend functions
    def test_jit_backend(self):
        # one grouped contraction through the interpreter (contractions.py)
        FGa = jnp.ones((2, 3)); Gaib = jnp.ones((3, 4, 5)); FGi = jnp.ones((2, 4))
        self.assert_jit_jax(lambda a, b, c: contractions.contract('WCa,Caib,WCi->WCb', a, b, c),
                            FGa, Gaib, FGi)
        # t3_orthogonal_representations (fv_conversions.py) -> returns (T3Frame, T3Tangent)
        self.assert_jit_jax(lambda a: bvf.t3_orthogonal_representations(a), self.x)
        # tangent backend (tv_operations.py)
        self.assert_jit_jax(lambda b, v: tops.tv_to_dense(b, v), self.frame.data, self.var)
        # contraction-only dense projection (no SVD -> static shapes -> jit-able)
        dense = jnp.asarray(np.random.randn(*STRUCT[0]))
        self.assert_jit_jax(lambda b, z: tops.tv_project_dense_onto_tangent_space(b, z), self.frame.data, dense)
        # residual / checker backends -> jax scalar (raw-np dispatch fix)
        self.assert_jit_jax(lambda b: fv_operations.fv_frame_orthogonality_residual(b), self.frame.data)
        # graded messages P4: the frame checkers go through the cores (two more orthogonalizations, no dense
        # tensor); the centers' residual beside them, also with Hc alone; the frontend's cached residual
        self.assert_jit_jax(lambda b, c: fv_operations.fv_centers_consistency_residual(b, c),
                            self.frame.data, self.var)
        out = jax.jit(fv_operations.fv_centers_consistency_residual)(*(jax.tree_util.tree_map(lambda A: 1e200 * A, families)
                                                                      for families in (self.frame.data, self.var)))
        self.assertTrue(np.all(np.isnan(out)))                # finite cores, products that are not: nan, and it returns
        self.assert_jit_jax(lambda b, hc: fv_operations.fv_centers_consistency_residual(b, (None, hc)),
                            self.frame.data, self.var[1])
        # the point from the frame and its centers
        self.assert_jit_jax(lambda b, c: fv_operations.fv_point_cores(b, c), self.frame.data, self.var)
        self.assert_jit_jax(lambda c: fv_operations.fv_point_coordinates(c), self.var)
        self.assert_jit_jax(lambda b, c, v: tops.tv_retract(b, c, v), self.frame.data, self.var,
                            self.var)
        self.assert_jit_jax(lambda b: b.consistency_residual, self.p)
        self.assert_jit_jax(lambda b: b.is_consistent(), self.p)
        relative = lambda b, c: (lambda error, norm: error / norm)(*fv_operations.fv_centers_consistency_residual(b, c))
        for fn, args in ((relative, (self.frame.data, self.var)),):
            eager, jitted = fn(*args), jax.jit(fn)(*args)             # jax in -> jax out, eager and compiled alike
            self.assertTrue(common.is_jax_ndarray(eager))
            self.assertEqual(eager.dtype, self.frame.data[0][0].dtype)
            self.assertLess(float(jitted), 1e-4 if eager.dtype == np.float32 else 1e-11)   # a consistent frame
            self.assertLess(abs(float(jitted) - float(eager)), 1e-4 if eager.dtype == np.float32 else 1e-11)
        # a norm whose square is not representable (float32, norm near 1e20) does not turn a residual into 0: every
        # center scaled by 1e20 (the point 1e20 x) and Hc[0] by 1.001e20 reads 1e-3, eager and compiled
        f32 = lambda tree: jax.tree_util.tree_map(lambda a: jnp.asarray(a, dtype=jnp.float32), tree)
        frame32, (Vc, Hc) = f32(self.frame.data), f32(self.var)
        big = lambda a, f: jnp.asarray(f, dtype=a.dtype) * a
        large = (tuple(big(V, 1e20) for V in Vc), (big(Hc[0], 1.001e20),) + tuple(big(H, 1e20) for H in Hc[1:]))
        for residual in (relative(frame32, large), jax.jit(relative)(frame32, large)):
            self.assertEqual(residual.dtype, np.float32)
            self.assertLess(abs(float(residual) - 1e-3), 2e-5)
        self.assert_jit_jax(lambda b, v: tops.tv_gauge_residual(b, v), self.frame.data, self.var)
        # S7b: the operand-scaled gauge residual (a traced per-element scale; jax in -> jax out)
        self.assert_jit_jax(lambda b, v, s: tops.tv_gauge_residual(b, v, scale=s),
                            self.frame.data, self.var, jnp.asarray(3.0))
        # sharing residual / checker / mean-repair (sharing.py); `sharing` is static, closed over
        stk = (jnp.asarray(np.random.randn(3, 6)),) * 2
        stt = (jnp.asarray(np.random.randn(1, 3, 2)), jnp.asarray(np.random.randn(2, 3, 1)))
        self.assert_jit_jax(lambda a0, a1: bsharing.tucker_sharing_residual((a0, a1), (0, 0)), stk[0], stk[1])
        self.assert_jit_jax(lambda a0, a1: bsharing.tucker_factors_shared((a0, a1), (0, 0)), stk[0], stk[1])
        self.assert_jit_jax(lambda a0, a1: bsharing.tucker_tie_factors((a0, a1), (0, 0)), stk[0], stk[1])
        # the weights-compatibility residual/checker (weights carry no shape; labels-only groups)
        wv = (jnp.asarray(np.random.rand(3)),) * 2
        wtt = tuple(jnp.asarray(np.random.rand(k)) for k in (1, 2, 1))
        self.assert_jit_jax(lambda w0, w1: t3w_backend.t3_tucker_weights_sharing_residual(((w0, w1), wtt), (0, 0)),
                            wv[0], wv[1])
        self.assert_jit_jax(lambda w0, w1: t3w_backend.t3_tucker_weights_shared(((w0, w1), wtt), (0, 0)),
                            wv[0], wv[1])
        # the shared-frame companion (re-sweep + batched thin SVD); groups static, arrays leaves
        def _shared_frame_data(a, g0, g1):
            p = bvf.t3_orthogonal_representations(t3.TuckerTensorTrain((a, a), (g0, g1)))
            return bsharing.fv_shared_frame_data(p.frame.data, p.centers, ((0, 1),))
        self.assert_jit_jax(_shared_frame_data, stk[0], stt[0], stt[1])
        # the tied post-pass through the threaded gauge projection (clip-pinv solve, all einsums)
        def _tied_projection(a, g0, g1, z):
            p = bvf.t3_orthogonal_representations(t3.TuckerTensorTrain((a, a), (g0, g1)))
            sfd = bsharing.fv_shared_frame_data(p.frame.data, p.centers, ((0, 1),))
            return tops.tv_project_dense_onto_tangent_space(p.frame.data, z, shared_data=sfd)
        self.assert_jit_jax(_tied_projection, stk[0], stt[0], stt[1],
                            jnp.asarray(np.random.randn(6, 6)))

    # ---------------------------------------------------- jit bucket: the exact Hessian's lift
    def test_jit_curvature_lift(self):
        """The filters, the frame factors, the lift factors, the lift and its transpose jit to pure jax.
        ``LiftFactors`` is a pytree of leaves only (no aux; eps is a leaf), so a new frame or a new
        (traced) curvature_damping reuses ONE compile."""
        fd = self.frame.data
        spectrum = jnp.array([3.0, 1.0, 1e-20])
        self.assert_jit_jax(lambda s: linalg.filtered_reciprocal(s, None), spectrum)
        self.assert_jit_jax(lambda s, e: linalg.filtered_reciprocal(s, e), spectrum, jnp.array(0.1))
        self.assert_jit_jax(lambda m, e: linalg.damped_pseudo_inverse(m, e),
                            jnp.asarray(np.random.randn(2, 4, 3)), jnp.array([0.0, 0.5]))
        self.assert_jit_jax(lambda f, c: fv_operations.fv_center_factors(f, c), fd, self.var)
        self.assert_jit_jax(lambda f, c: fv_operations.fv_lift_factors(f, c, 1e-6), fd, self.var)
        vk = self.v_vstack.coordinates                                           # K = (3,)
        self.assert_jit_jax(lambda f, c, v: tops.tv_corewise_lift(f, v, fv_operations.fv_lift_factors(f, c, 1e-6)),
                            fd, self.var, vk)
        y = (tuple(jnp.asarray(np.random.randn(3, *D.shape)) for D in fd[0]),
             tuple(jnp.asarray(np.random.randn(3, *L.shape)) for L in fd[2]))
        self.assert_jit_jax(lambda f, c, yy: tops.tv_corewise_lift_transpose(
            f, yy, fv_operations.fv_lift_factors(f, c, 1e-6)), fd, self.var, y)

        lf = fv_operations.fv_lift_factors(fd, self.var, 1e-6)
        leaves, treedef = jax.tree_util.tree_flatten(lf)
        self.assertEqual(len(leaves), 4 * len(fd[0]))        # every array a leaf: d, d and d, d - 1 factors, and eps
        self.assertIsInstance(jax.tree_util.tree_unflatten(treedef, leaves), fv_operations.LiftFactors)

        traces = [0]

        @jax.jit
        def factors_and_lift(f, c, cd, v):
            traces[0] += 1                                                       # +1 per TRACE
            factors = fv_operations.fv_lift_factors(f, c, cd)
            return factors, tops.tv_corewise_lift(f, v, factors)

        other = bvf.t3_orthogonal_representations(t3.TuckerTensorTrain.randn(*STRUCT).to_jax())
        for f, c in ((fd, self.var), (other.frame.data, other.centers)):         # a new frame ...
            for cd in (0.0, 1e-6, 1e-2):                                         # ... and a new damping
                out_lf, out_lift = factors_and_lift(f, c, jnp.asarray(cd), vk)
                self.assertIsInstance(out_lf, fv_operations.LiftFactors)
                self._leaves_all_jax((out_lf, out_lift))
        self.assertEqual(traces[0], 1, "the lift recompiled on a new frame or damping")

    # ---------------------------------------------------- jit bucket: the exact Hessian's T3-T3 term
    def test_jit_inner_product_two_hole(self):
        """The inner product's core gradient, its sweep and two-hole Hessian (one-shot and from the sweep),
        the tangent zippers (ragged and uniform-scan), and the projection that now delegates to the moved
        kernel, all jit to pure jax; a new (z, theta) reuses the from-sweep compile; d = 1 jits too."""
        import t3toolbox.backend.algebra.t3_linalg as t3la
        import t3toolbox.backend.algebra.tt_operations as tto
        rnd = lambda *s: jnp.asarray(np.random.randn(*s))
        theta = (tuple(self.x.tucker_cores), tuple(self.x.tt_cores))
        z = (tuple(self.x_other.tucker_cores), tuple(self.x_other.tt_cores))
        dirs = (tuple(rnd(3, *B.shape) for B in theta[0]), tuple(rnd(3, *G.shape) for G in theta[1]))  # K=(3,)
        self.assert_jit_jax(t3la.t3_inner_product_corewise_transpose, z, theta)
        self.assert_jit_jax(t3la.t3_precompute_inner_product_sweep, z, theta)
        self.assert_jit_jax(t3la.t3_inner_product_corewise_hessian, z, theta, dirs)
        self.assert_jit_jax(lambda zz, th: tops.tv_project_t3_onto_tangent_space(self.frame.data, zz), z, theta)
        A = tuple(rnd(2, 3, 2) for _ in range(3))
        Ad = tuple(rnd(4, 2, 3, 2) for _ in range(3))
        for tangent in (tto.tt_zipper_tangent_left_to_right, tto.tt_zipper_tangent_right_to_left):
            self.assert_jit_jax(tangent, A, A, Ad, Ad)                                    # ragged
            self.assert_jit_jax(lambda a, ad: tangent(a, a, ad, ad), jnp.stack(A), jnp.stack(Ad))  # uniform scan
        d1_theta = ((rnd(3, 5),), (rnd(1, 3, 1),))
        d1_z = ((rnd(2, 5),), (rnd(1, 2, 1),))
        self.assert_jit_jax(t3la.t3_inner_product_corewise_hessian, d1_z, d1_theta,
                            ((rnd(2, 3, 5),), (rnd(2, 1, 3, 1),)))

        traces = [0]

        @jax.jit
        def two_hole(zz, th, dd, sweep):
            traces[0] += 1
            return t3la.t3_inner_product_corewise_hessian_from_sweep(zz, th, dd, sweep)

        other_theta = t3.TuckerTensorTrain.randn(*STRUCT).to_jax()
        other_theta = (tuple(other_theta.tucker_cores), tuple(other_theta.tt_cores))
        for th in (theta, other_theta):
            out = two_hole(z, th, dirs, t3la.t3_precompute_inner_product_sweep(z, th))
            self._leaves_all_jax(out)
        self.assertEqual(traces[0], 1, "the two-hole recompiled on a new point")

    def test_jit_plain_kind_two_holes(self):
        """S10 / S11: the plain probe / apply / entries two-holes jit to pure jax -- ragged and through the uniform
        wrappers on packed supercores (the masks closed over as host constants), jit == eager; and the exact local
        model of each kind, ragged and uniform, jits its hvp with the model as an ARGUMENT once across points."""
        import t3toolbox.backend.sampling.apply as bapply
        import t3toolbox.backend.sampling.entries as bentries
        import t3toolbox.backend.sampling.ut3_sampling as ut3s
        import t3toolbox.backend.optimization.uniform_fitting as uf
        W = 7
        rnd = lambda *s: jnp.asarray(np.random.randn(*s))
        fd = self.frame.data
        theta = (tuple(fd[0]), tuple(fd[2]))                                     # the base point (D, L)
        dirs = (tuple(rnd(3, *B.shape) for B in theta[0]), tuple(rnd(3, *G.shape) for G in theta[1]))  # K=(3,)
        ww = tuple(rnd(W, N) for N in STRUCT[0])
        index = jnp.asarray(np.stack([np.random.randint(0, N, size=W) for N in STRUCT[0]]))
        ux = ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain.randn(*STRUCT)).to_jax()
        u_dirs = (rnd(*((ux.data[0].shape[0], 2) + ux.data[0].shape[1:])),
                  rnd(*((ux.data[1].shape[0], 2) + ux.data[1].shape[1:])))
        kinds = {
            'probe': (tuple(rnd(W, N) for N in STRUCT[0]), ww, probing.t3_probe_corewise_hessian,
                      ut3s.ut3_probe_corewise_hessian),
            'apply': (rnd(W), ww, bapply.t3_apply_corewise_hessian, ut3s.ut3_apply_corewise_hessian),
            'entries': (rnd(W), index, bentries.t3_entries_corewise_hessian, ut3s.ut3_entries_corewise_hessian)}
        for name, (z, s, hess, uhess) in kinds.items():
            with self.subTest(kind=name):
                self.assert_jit_jax(lambda zz, th, dd: hess(th, tuple(s), zz, dd), z, theta, dirs)
                su = s if name == 'entries' else packing.pack_vectors(s, N=ux.N)       # the uniform calls: packed
                zu = packing.pack_vectors(z, N=ux.N) if name == 'probe' else z
                jitted = jax.jit(lambda zz, x, dd: uhess(x, su, zz, dd))(zu, ux.supercores, u_dirs)
                self._leaves_all_jax(jitted)
                to_np = lambda t: jax.tree_util.tree_map(np.asarray, t)
                eager = uhess(to_np(ux.supercores), np.asarray(su), to_np(zu), to_np(u_dirs))
                for a, b in zip(jitted, eager):
                    self.assertLess(norm(np.asarray(a) - b), 1e-12 * norm(b))
                # the exact local model, ragged and uniform: one cache key across points
                forward = {'probe': probing.t3_probe, 'apply': bapply.t3_apply, 'entries': bentries.t3_entries}[name]
                data = forward(t3.TuckerTensorTrain.randn(*STRUCT).to_jax().data, tuple(s))
                data = [d + 0.1 for d in data] if name == 'probe' else data + 0.1
                fit = F.fit(bgeo.ManifoldGeometryOps(), name, tuple(s), data,
                            block_weight=jnp.asarray([0.5, 1.0, 2.0]) if name == 'probe' else None)
                problems = ((fit, [t3.TuckerTensorTrain.randn(*STRUCT).to_jax().data for _ in range(2)]),
                            (F.uniform(fit, ux)[0],
                             [tuple(jnp.asarray(a) for a in ut3.UniformTuckerTensorTrain.from_t3(
                                 t3.TuckerTensorTrain.randn(*STRUCT)).data[:2]) for _ in range(2)]))
                for prob, points in problems:
                    mtraces = [0]

                    @jax.jit
                    def hvp(model, q):
                        mtraces[0] += 1
                        return model.hvp(q), model.curvature_quadratic(q)

                    for x in points:
                        lm = prob.local_model(x, hessian='exact')
                        out = hvp(lm, lm.gradient)
                        jax.block_until_ready(out[1])
                    self._leaves_all_jax(out)
                    self.assertEqual(mtraces[0], 1, "the %s exact LocalModel recompiled across points" % name)

    def test_jit_derivative_kind_two_holes(self):
        """S12: the exact local model of the apply / entries derivative fits (the apply kind at jets, the entries one
        at the one-hot jet: the two-hole is the oracle's ``Kp``), ragged and uniform, jits its hvp with the model as an
        ARGUMENT once across points."""
        W, order = 7, 2
        rnd = lambda *s: jnp.asarray(np.random.randn(*s))
        pp = tuple(rnd(W, N) for N in STRUCT[0])
        ux = ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain.randn(*STRUCT)).to_jax()
        samples = {'apply_derivatives': tuple(rnd(W, N) for N in STRUCT[0]),
                   'entries_derivatives': tuple(jnp.asarray(np.stack([np.random.randint(0, N, size=W) for N in STRUCT[0]])))}
        for name, first in samples.items():
            s = (first, pp)
            with self.subTest(kind=name):
                # the exact local model, ragged and uniform: one cache key across points
                base = name[:-len('_derivatives')]
                data = jnp.asarray(dd.forward(t3.TuckerTensorTrain.randn(*STRUCT).to_jax(), base, s[0], s[1],
                                              order)) + 0.1
                fit = F.derivative_fit(bgeo.ManifoldGeometryOps(), base, order, s[0], s[1], data,
                                       block_weight=np.array([1.0, 0.5, 0.25]), shape=STRUCT[0])
                problems = ((fit, [t3.TuckerTensorTrain.randn(*STRUCT).to_jax().data for _ in range(2)]),
                            (F.uniform(fit, ux)[0],
                             [tuple(jnp.asarray(a) for a in ut3.UniformTuckerTensorTrain.from_t3(
                                 t3.TuckerTensorTrain.randn(*STRUCT)).data[:2]) for _ in range(2)]))
                for prob, points in problems:
                    mtraces = [0]

                    @jax.jit
                    def hvp(model, q):
                        mtraces[0] += 1
                        return model.hvp(q), model.curvature_quadratic(q)

                    for x in points:
                        lm = prob.local_model(x, hessian='exact')
                        out = hvp(lm, lm.gradient)
                        jax.block_until_ready(out[1])
                    self._leaves_all_jax(out)
                    self.assertEqual(mtraces[0], 1, "the %s exact LocalModel recompiled across points" % name)

    def test_jit_shared_geometry_fitting(self):
        # a shared-geometry model: the geometry is value-hashed aux, the companion a leaf; the
        # matvec (tied projections on both sides) compiles clean
        xt = t3.TuckerTensorTrain((jnp.asarray(np.random.randn(2, 6)),) * 2,
                                  (jnp.asarray(np.random.randn(1, 2, 2)),
                                   jnp.asarray(np.random.randn(2, 2, 1))))
        geom = t3m.shared(t3m.MANIFOLD, (0, 0))
        ww = tuple(jnp.asarray(np.random.randn(5, 6)) for _ in range(2))
        y = jnp.asarray(np.random.randn(5))
        model = _fmodel(geom, xt, 'apply', ww, y)
        p = geom.randn(model.base_point)
        self.assert_jit_jax(lambda m, q: m.gn_hessian(q), model, p)
        self.assert_jit_jax(lambda m: m.gradient, model)

    # ---------------------------------------------------- jit bucket: Gauss-Newton fitting (fitting.py)
    def test_jit_fitting(self):
        # the geometry-generic GN model, every (kind x geometry): the model's held values and frame fold in as
        # closure constants; the trial tangent pp is the traced input. evaluate exercises the oracle's quadratic and
        # the projection; gn_hessian exercises the oracle's JtJp + geometry.project.
        index = tuple(jnp.array([[1, 2], [2, 3], [3, 0]]))       # d members, W=(2,)
        probe_y = tuple(jnp.ones((2, N)) for N in STRUCT[0])     # d probe data vectors, W=(2,)
        for geom in (t3m.MANIFOLD, t3m.COREWISE):                # corewise: NO Π; manifold: gauged
            models = [_fmodel(geom, self.x, 'apply', self.ww, jnp.ones(2)),
                      _fmodel(geom, self.x, 'entries', index, jnp.ones(2)),
                      _fmodel(geom, self.x, 'probe', self.ww, probe_y)]
            for model in models:
                _ = model.gradient; _ = model.objective_value     # warm the caches -> concrete jax constants
                p = geom.randn(model.frame if geom is t3m.MANIFOLD else model.base_point)   # a tangent there (jax)
                self.assert_jit_jax(lambda pp: model.gn_hessian(pp), p)    # H p, returns a T3Tangent
                self.assert_jit_jax(lambda pp: model.jacobian(pp), p)      # J p (forward), sample-space
                self.assert_jit_jax(lambda pp: model.gn_quadratic(pp), p)  # pᵀHp = ‖Jp‖², a jax scalar
                self.assert_jit_jax(lambda pp: model.evaluate(pp), p)      # m(p), returns a jax scalar
        # weighted probe fits jit-clean: a per-mode probe weight (d,) and a full ω[mode,order] matrix are batch
        # leaves (no tracer leak through the weighted sums and transposes).
        d, order = len(STRUCT[0]), 2
        pp = tuple(jnp.array(np.random.randn(2, N)) for N in STRUCT[0])
        jet_y = tuple(jnp.ones((order + 1, 2, N)) for N in STRUCT[0])
        wmodels = [_fmodel(t3m.MANIFOLD, self.x, 'probe', self.ww, probe_y, weight=np.linspace(0.4, 1.8, d)),
                   _fmodel(t3m.MANIFOLD, self.x, 'probe_derivatives', (self.ww, pp), jet_y, order,
                           np.linspace(0.3, 2.0, d * (order + 1)).reshape(d, order + 1))]
        for model in wmodels:
            _ = model.gradient; _ = model.objective_value
            p = t3m.MANIFOLD.randn(model.frame)
            self.assert_jit_jax(lambda pp_: model.gn_hessian(pp_), p)
            self.assert_jit_jax(lambda pp_: model.gn_quadratic(pp_), p)

    def test_jit_geometry_as_arg(self):
        # the stateless geometry singletons are zero-leaf pytrees -> pass as ordinary traced args
        self.assert_jit_jax(lambda gm, t: gm.norm(gm.riesz(bvf.T3Cotangent(t.frame, t.coordinates))), t3m.MANIFOLD,
                            self.w)
        self.assert_jit_jax(lambda gm, t: gm.norm(t), t3m.shared(t3m.MANIFOLD, (0, 0, 1)), self.w)
        g = cv.T3CorewiseCotangent(t3m.COREWISE.randn(self.x).coordinates)
        self.assert_jit_jax(lambda gm, c: gm.norm(gm.riesz(c)), t3m.COREWISE, g)

    def test_jit_corewise_vectors_and_geometry(self):
        # the core-space vectors and the corewise geometry, both layers, under jit: pushforward, retract, riesz, inner,
        # the vector arithmetic and the covector pairing (jax in, jax out; uniform masks stay host numpy)
        for x, ww in ((self.x, self.ww), (self.ux, ut3.PackedVectors.pack(self.uww))):
            v = t3m.COREWISE.randn(x, (2,))
            g = x.apply_corewise_transpose(ww, jnp.ones(2))
            self.assert_jit_jax(lambda y, u: y.pushforward(u), x, v)
            self.assert_jit_jax(lambda y, u: y.pushforward_boundaries(u), x, v)
            self.assert_jit_jax(lambda y, u: t3m.COREWISE.retract(y, u), x, v)
            self.assert_jit_jax(lambda y: y.pushforward(type(v).zeros(y)), x)
            self.assert_jit_jax(lambda u: t3m.COREWISE.inner(u, 2.0 * u - u), v)
            self.assert_jit_jax(lambda u: (u + u).coordinate_norm(), v)
            self.assert_jit_jax(lambda c, u: t3m.COREWISE.riesz(c).coordinate_dot(u), g, t3m.COREWISE.randn(x))
            self.assert_jit_jax(lambda c, u: c.pair(u), g, t3m.COREWISE.randn(x))
            self.assert_jit_jax(lambda c: t3m.shared(t3m.COREWISE, (0, 1, 2)).riesz(c).coordinate_norm(), g)
        self.assert_jit_jax(lambda y, u: y.pushforward_fixed_environment(u), self.x, t3m.COREWISE.randn(self.x, (2,)))
        v, a = t3m.COREWISE.randn(self.ux, (2,)), jnp.arange(1.0, self.ux.r + 1)
        w = t3m.MANIFOLD.randn(t3m.MANIFOLD.base_point(self.ux).frame, (2,))                 # beside pushforward, and the same of a tangent
        self.assert_jit_jax(lambda y, u: y.pushforward_boundaries(u, 'open', 'open'), self.ux, v)
        self.assert_jit_jax(lambda y, u, b: y.pushforward_boundaries(u, b), self.ux, v, a)
        self.assert_jit_jax(lambda u: t3m.MANIFOLD.project_ambient(u.frame, u.to_ut3(), None, *u.to_ut3_boundaries('open', 'open')).coordinates, w)
        self.assert_jit_jax(lambda u, b: u.to_ut3().to_dense(*u.to_ut3_boundaries(b)), w, jnp.arange(1.0, w.frame.rL + 1))
        self.assert_concrete_masks(jax.jit(lambda y, u: y.pushforward(u))(self.ux, t3m.COREWISE.randn(self.ux)))
        self.assert_concrete_masks(jax.jit(lambda y, u: t3m.COREWISE.retract(y, u))(self.ux, t3m.COREWISE.randn(self.ux)))

    def test_jit_optimizer_wholestep(self):
        # Pattern 1 (the per-step jit): jit the WHOLE step, X in / X_new out, model built INSIDE. The frame
        # is recomputed from the traced X each step, so it is traced -- the step COMPILES ONCE and is
        # reused across steps even though the frame changes every step (no model registration needed).
        ww, b = self.ww, jnp.ones(2)
        traces = [0]
        @jax.jit
        def step(X):
            traces[0] += 1                                       # +1 per TRACE (compile), not per call
            model = _fmodel(t3m.MANIFOLD, X, 'apply', ww, b)
            g = t3m.MANIFOLD.riesz(model.gradient)                       # the Riemannian gradient
            alpha = g.coordinate_dot(g) / model.gn_quadratic(g)           # Cauchy step (one forward; no H assembly)
            return t3m.MANIFOLD.retract(model.base_point, (-alpha) * g)
        X = self.x
        for _ in range(3):
            X = step(X)
        self.assertEqual(traces[0], 1, "whole-step jit recompiled -- frame should be traced-internal, not aux")
        self._leaves_all_jax(X)

    def test_jit_uniform_optimizer_wholestep(self):
        # The UNIFORM mask-holding recipe (docs/uniform_backend_jit_recipe.md): the per-step optimizer kernel
        # closes over the host-numpy masks (via the uniform geometry/kind) and traces only the SUPERCORES, so
        # with changing supercores it COMPILES ONCE -- the frame masks re-derived inside local_model
        # constant-fold; no per-step recompile. One clean trace also proves the step is jit-clean (a stray np
        # on a tracer, or a tracer leaking into the host-numpy masks, would break the compile).
        import t3toolbox.backend.optimization.uniform_fitting as uf
        import t3toolbox.backend.base.corewise as cw
        from t3toolbox.backend.sampling import apply as bapply
        SH, TK, TT = STRUCT
        W = 12
        x_true = t3.TuckerTensorTrain.randn(SH, TK, TT)
        ww = [jnp.asarray(np.random.randn(W, n)) for n in SH]
        data = jnp.asarray(bapply.t3_apply(x_true.data, [np.asarray(w) for w in ww]))
        ux0 = ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain.randn(SH, TK, TT)).to_jax()
        sc = (ux0.data[0], ux0.data[1])                     # jax supercores; masks stay host numpy
        prob = F.uniform(F.fit(bgeo.ManifoldGeometryOps(), 'apply', ww, data), ux0)[0]
        traces = [0]
        @jax.jit
        def step(supercores):
            traces[0] += 1                                  # +1 per TRACE (compile), not per call
            lm = prob.local_model(supercores)
            g = lm.gradient
            alpha = prob.geom.inner(lm.frame, g, g) / jnp.maximum(lm.gn_quadratic(g), 1e-30)   # Cauchy step
            return lm.retract(cw.corewise_scale(g, -alpha))
        for _ in range(3):
            sc = step(sc)                                   # changing supercores, fixed shape
        jax.block_until_ready(sc)
        self.assertEqual(traces[0], 1, "uniform whole-step jit recompiled -- masks must be closed-over host np")
        self._leaves_all_jax(ut3.UniformTuckerTensorTrain(sc[0], sc[1], ux0.shape, ux0.masks))

    def test_jit_uniform_local_model(self):
        # U7b (the roll-your-own surface): a uniform fitting.LocalModel matvec `jit(lambda m, p: m.gn_hessian(p))`
        # -- model AS AN ARGUMENT -- must compile ONCE across REBUILT models of the same rank. This exercises
        # the value-hashed aux design: the model's aux is the frontend geometry and the backend model's geometry
        # and oracle -- all value-hashable -- and its data (frame, batch, held) are leaves. One clean trace also
        # proves the matvec is jit-clean (UT3Tangent wrap/unwrap + gauge projection, no stray np on a tracer).
        SH, TK, TT = STRUCT
        W = 12
        ww = [np.random.randn(W, n) for n in SH]

        def build(seed):
            np.random.seed(seed)
            x = ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain.randn(SH, TK, TT)).to_jax()
            y = jnp.asarray(np.random.randn(W))
            return _fmodel(t3m.MANIFOLD, x, 'apply', ww, y)

        traces = [0]
        @jax.jit
        def Hmatvec(m, p):
            traces[0] += 1                                  # +1 per TRACE (compile), not per call
            return m.gn_hessian(p)
        for seed in (1, 2, 3):
            m = build(seed)                                 # rebuilt model (different frame supercores, same rank)
            p = t3m.MANIFOLD.randn(m.frame)
            hp = Hmatvec(m, p)
            jax.block_until_ready(hp.coordinates)
        self.assertEqual(traces[0], 1, "uniform fitting.LocalModel matvec recompiled -- aux must be value-hashed")
        self._leaves_all_jax(hp)

    def _apply_problem_jax(self):
        SH, TK, TT = STRUCT
        np.random.seed(0)
        A = t3.TuckerTensorTrain.randn(SH, TK, TT)
        cores = (tuple(jnp.asarray(c) for c in A.data[0]), tuple(jnp.asarray(c) for c in A.data[1]))
        ww = [jnp.asarray(np.random.randn(40, n)) for n in SH]
        b = jnp.asarray(np.asarray(A.apply([np.asarray(w) for w in ww])))
        return F.fit(bgeo.ManifoldGeometryOps(), 'apply', ww, b), cores

    def test_local_model_rebuilt_each_step_is_one_jit_cache_key(self):
        """A backend LocalModel is rebuilt at every Newton iteration by construction. It must flatten to the SAME
        treedef each time, or the inner CG recompiles per iteration -- which is exactly what it did before
        slices 1-3 (measured: 1 compile per Newton iteration on the probe_derivatives path).

        The mechanism is that the model's aux is (geometry, kind, n_w, regularizer) and the first two are
        now value-typed dataclasses, plus a static skeleton holding the frame's shape and rank masks --
        which must NOT be traced (`require_concrete_masks` rejects a traced mask outright)."""
        problem, cores = self._apply_problem_jax()
        traces = [0]

        @jax.jit
        def objective_of(model):
            traces[0] += 1                       # +1 per TRACE (compile), not per call
            return model.objective

        for _ in range(3):
            lm = problem.local_model(cores)      # REBUILT, as the outer loop does
            jax.block_until_ready(objective_of(lm))
        self.assertEqual(traces[0], 1, "LocalModel recompiled -- its aux must be value-stable")

        leaves, _ = jax.tree_util.tree_flatten(problem.local_model(cores))
        masks = [l for l in leaves if hasattr(l, 'dtype') and np.asarray(l).dtype == bool]
        self.assertEqual(masks, [], "rank masks must stay in the aux, never among the traced leaves")

    def _probe_derivatives_problem_jax(self, geom, seed=0):
        """A ragged probe_derivatives problem on jax data (order 1, a full omega[mode, order]) and a start point."""
        SH, TK, TT = STRUCT
        order, W = 1, 9
        rng = np.random.default_rng(seed)
        np.random.seed(seed)
        x_true = t3.TuckerTensorTrain.randn(SH, TK, TT)
        ww = [jnp.asarray(rng.standard_normal((W, n))) for n in SH]
        pp = [jnp.asarray(rng.standard_normal((W, n))) for n in SH]
        data = [jnp.asarray(z) + 0.1 for z in dd.forward(x_true.to_jax(), 'probe', ww, pp, order)]
        weight = np.linspace(0.3, 1.5, len(SH) * (order + 1)).reshape(len(SH), order + 1)
        x0 = t3.TuckerTensorTrain.randn(SH, TK, TT).to_jax().data
        return F.derivative_fit(geom, 'probe', order, ww, pp, data, block_weight=weight), x0

    def test_jit_exact_local_model(self):
        """The exact-mode backend LocalModel (hessian='exact') -- hvp, quadratic, curvature_hvp, curvature_quadratic,
        gradient -- jits to pure jax with the model as an ARGUMENT (CurvatureState and ManifoldCurvatureData flatten
        to leaves), on the manifold and corewise geometries; the inner CG loop compiles with it as loop state."""
        for geom in (bgeo.ManifoldGeometryOps(), bgeo.CorewiseGeometryOps()):
            with self.subTest(geometry=type(geom).__name__):
                problem, x0 = self._probe_derivatives_problem_jax(geom)
                lm = problem.local_model(x0, hessian='exact')
                self.assertTrue(lm.is_exact)
                p = _cw.corewise_scale(lm.gradient, 1.0)
                pk = (tuple(jnp.stack([a, 2.0 * a]) for a in p[0]), tuple(jnp.stack([a, -a]) for a in p[1]))  # K=(2,)
                every = lambda m, q: (m.hvp(q), m.quadratic(q), m.curvature_hvp(q), m.curvature_quadratic(q),
                                      m.gradient)                      # one compile per stack shape
                self.assert_jit_jax(every, lm, pk)
                jitted = jax.jit(every)(lm, p)
                self._leaves_all_jax(jitted)
                eager = lm.hvp(p)
                for a, b in zip(eager[0] + eager[1], jitted[0][0] + jitted[0][1]):     # jit == eager
                    self.assertLess(norm(np.asarray(a) - np.asarray(b)), 1e-12 * max(norm(np.asarray(a)), 1.0))
                if isinstance(geom, bgeo.ManifoldGeometryOps):                 # the CG loop carries the model
                    neg_g = _cw.corewise_scale(lm.gradient, -1.0)
                    gnorm = float(problem.geom.inner(lm.frame, lm.gradient, lm.gradient)) ** 0.5
                    self._leaves_all_jax(bopt._cg_solve(lm, neg_g, 0.1 * gnorm, 20, True)[0])

    def test_exact_local_model_rebuilt_each_step_is_one_jit_cache_key(self):
        """The exact model is rebuilt every Newton step, at a new point, and its damping may change: the curvature
        companion's arrays (lift factors with eps, grad f's doubled-rank T3 and its sweep, sigma_min) are LEAVES,
        so the hvp compiles ONCE across points and curvature_damping values; the mode is static structure (a GN
        model of the same problem is a different treedef, hence its own compile)."""
        problem, x0 = self._probe_derivatives_problem_jax(bgeo.ManifoldGeometryOps())
        traces = [0]

        @jax.jit
        def hvp(model, q):
            traces[0] += 1                       # +1 per TRACE (compile), not per call
            return model.hvp(q)

        points = [x0] + [t3.TuckerTensorTrain.randn(*STRUCT).to_jax().data for _ in range(2)]
        for x, cd in zip(points, (None, 1e-3, 0.0)):
            lm = problem.local_model(x, hessian='exact', curvature_damping=cd)
            jax.block_until_ready(hvp(lm, lm.gradient))
        self.assertEqual(traces[0], 1, "the exact LocalModel recompiled across points / dampings")
        leaves, treedef = jax.tree_util.tree_flatten(problem.local_model(x0, hessian='exact'))
        self.assertEqual([l for l in leaves if np.asarray(l).dtype == bool], [], "no static structure among the leaves")
        gn_treedef = jax.tree_util.tree_structure(problem.local_model(x0))
        self.assertNotEqual(treedef, gn_treedef)                               # the mode is tree structure
        jax.block_until_ready(hvp(problem.local_model(x0), problem.local_model(x0).gradient))
        self.assertEqual(traces[0], 2)

    def test_jit_exact_frontend_local_model(self):
        """The frontend exact model (``fitting.local_model(..., hessian='exact')``, probe derivatives), the model AS
        AN ARGUMENT: every exact action -- hessian, quadratic, curvature_hessian, curvature_quadratic, evaluate,
        gradient -- jits to pure jax, ONCE across models rebuilt at new points with new dampings (the
        ``curvature`` child's arrays are leaves); jit == eager; the mode is tree structure; and since the
        frontend flatten partitions statics, a uniform model's mode sizes are aux, not traced leaves."""
        SH, TK, TT = STRUCT
        W, ORDER = 9, 1
        rng = np.random.default_rng(3)
        ww = [jnp.asarray(rng.standard_normal((W, n))) for n in SH]
        pp = [jnp.asarray(rng.standard_normal((W, n))) for n in SH]
        target = t3.TuckerTensorTrain.randn(*STRUCT).to_jax()
        data = [z + 0.1 for z in dd.forward(target, 'probe', ww, pp, ORDER)]

        def build(seed, cd, hessian='exact'):
            np.random.seed(seed)
            x = t3.TuckerTensorTrain.randn(*STRUCT).to_jax()
            if hessian != 'exact':
                return _fmodel(t3m.MANIFOLD, x, 'probe_derivatives', (ww, pp), data, ORDER)
            return _fmodel(t3m.MANIFOLD, x, 'probe_derivatives', (ww, pp), data, ORDER, hessian=hessian,
                           curvature_damping=cd)

        traces = [0]

        @jax.jit
        def every(m, p):
            traces[0] += 1                                      # +1 per TRACE (compile), not per call
            return (m.hessian(p), m.quadratic(p), m.curvature_hessian(p), m.curvature_quadratic(p),
                    m.evaluate(p), m.gradient)

        for seed, cd in ((1, None), (2, 1e-3), (3, 0.0)):
            m = build(seed, cd)
            self.assertTrue(m.is_exact)
            p = t3m.MANIFOLD.randn(m.frame)
            out = every(m, p)
            jax.block_until_ready(out[1])
        self.assertEqual(traces[0], 1, "the exact frontend LocalModel recompiled across points / dampings")
        self._leaves_all_jax(out)
        eager = m.hessian(p)
        for a, b in zip(jax.tree_util.tree_leaves(eager.coordinates), jax.tree_util.tree_leaves(out[0].coordinates)):
            self.assertLess(norm(np.asarray(a) - np.asarray(b)), 1e-12 * max(norm(np.asarray(a)), 1.0))
        self.assertNotEqual(jax.tree_util.tree_structure(m),
                            jax.tree_util.tree_structure(build(1, None, 'gauss_newton')))   # the mode is structure
        leaves = jax.tree_util.tree_leaves(m)
        self.assertTrue(all(hasattr(l, 'dtype') and np.asarray(l).dtype != bool for l in leaves))
        ux = ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain.randn(*STRUCT)).to_jax()
        uy = [jnp.asarray(rng.standard_normal((ORDER + 1, W, n))) for n in SH]
        um = _fmodel(t3m.MANIFOLD, ux, 'probe_derivatives', (ww, pp), uy, ORDER)
        uleaves = jax.tree_util.tree_leaves(um)
        self.assertEqual([l for l in uleaves if not hasattr(l, 'dtype')], [], "a Python int traced as a leaf")
        self.assertEqual([l for l in uleaves if np.asarray(l).dtype == bool], [], "a mask traced as a leaf")

    def test_jit_shared_exact_local_model(self):
        """S7, the exact Hessian on the SHARED manifold: the tied lift factors (the companion and the tied filters
        are leaves, the partition the companion's aux), the tied lift and its transpose, and the shared exact
        model's hvp / curvature_quadratic / gradient jit to pure jax (jit == eager), ONCE across models rebuilt at
        new points and dampings (K = (2,)); and so does the frontend model's curvature_quadratic."""
        SH, TK, TT = (5, 5, 6), (2, 2, 2), (1, 2, 2, 1)
        labels = (0, 0, 1)
        order, W = 1, 9
        rng = np.random.default_rng(11)
        np.random.seed(11)

        def tied_point():
            x = t3.TuckerTensorTrain.randn(SH, TK, TT)
            return t3.TuckerTensorTrain(bsharing.tucker_tie_factors(x.tucker_cores, labels), x.tt_cores).to_jax()

        ww = [jnp.asarray(rng.standard_normal((W, n))) for n in SH]
        pp = [jnp.asarray(rng.standard_normal((W, n))) for n in SH]
        data = [z + 0.1 for z in dd.forward(tied_point(), 'probe', ww, pp, order)]
        geom = bgeo.ManifoldGeometryOps().with_sharing(labels, SH)
        problem = F.Fit(geom, F.old_vocabulary('probe_derivatives', (ww, pp), data, SH, order))
        x0 = tied_point()
        fd, fc = geom.base_point(x0.data)
        sfd = geom.precompute(fd, fc)
        self.assert_jit_jax(lambda f, c, s: bsharing.fv_tied_lift_factors(f, c, 1e-6, s), fd, fc, sfd)
        lf = bsharing.fv_tied_lift_factors(fd, fc, 1e-6, sfd)
        leaves, treedef = jax.tree_util.tree_flatten(lf)
        self.assertTrue(all(hasattr(l, 'dtype') for l in leaves))                    # partition: aux, not a leaf
        self.assertIsInstance(jax.tree_util.tree_unflatten(treedef, leaves), fv_operations.LiftFactors)
        vk = geom.riesz(fd, fv_operations.fv_coordinates_randn(fv_operations.fv_coordinate_shapes(fd), (3,)), sfd)
        vk = jax.tree_util.tree_map(jnp.asarray, vk)
        self.assert_jit_jax(lambda f, c, v, s: tops.tv_corewise_lift(f, v, bsharing.fv_tied_lift_factors(f, c, 1e-6, s)),
                            fd, fc, vk, sfd)
        y = (tuple(jnp.asarray(np.random.randn(3, *D.shape)) for D in fd[0]),
             tuple(jnp.asarray(np.random.randn(3, *L.shape)) for L in fd[2]))
        self.assert_jit_jax(lambda f, c, yy, s: tops.tv_corewise_lift_transpose(
            f, yy, bsharing.fv_tied_lift_factors(f, c, 1e-6, s)), fd, fc, y, sfd)

        traces = [0]

        @jax.jit
        def every(model, q):                                     # (quadratic / curvature_hvp: the same curvature
            traces[0] += 1                                       #  block, compiled in test_jit_exact_local_model)
            return model.hvp(q), model.curvature_quadratic(q), model.gradient

        for x, cd in ((x0, None), (tied_point(), 1e-3), (tied_point(), 0.0)):
            lm = problem.local_model(x.data, hessian='exact', curvature_damping=cd)
            q = geom.riesz(lm.frame, fv_operations.fv_coordinates_randn(fv_operations.fv_coordinate_shapes(lm.frame),
                                                                          (2,)), lm.geom_aux)
            q = jax.tree_util.tree_map(jnp.asarray, q)                                     # K = (2,)
            out = every(lm, q)
            jax.block_until_ready(out[1])
        self.assertEqual(traces[0], 1, "the shared exact LocalModel recompiled across points / dampings")
        self._leaves_all_jax(out)
        to_np = lambda tree: jax.tree_util.tree_map(np.asarray, tree)     # eager on numpy (eager jax is op-by-op slow)
        eager = to_np(lm).hvp(to_np(q))
        for a, b in zip(eager[0] + eager[1], out[0][0] + out[0][1]):                     # jit == eager
            self.assertLess(norm(np.asarray(a) - np.asarray(b)), 1e-12 * max(norm(np.asarray(a)), 1.0))

        ftraces = [0]

        @jax.jit
        def fcurvature(model, q):
            ftraces[0] += 1
            return model.curvature_quadratic(q)

        sgeom = t3m.shared(t3m.MANIFOLD, labels)
        for x, cd in ((x0, None), (tied_point(), 1e-3)):
            fm = _fmodel(sgeom, x, 'probe_derivatives', (ww, pp), data, order, hessian='exact', curvature_damping=cd)
            fout = fcurvature(fm, sgeom.randn(fm.base_point))
            jax.block_until_ready(fout)
        self.assertEqual(ftraces[0], 1, "the shared exact frontend LocalModel recompiled across points / dampings")
        self._leaves_all_jax(fout)

    def _uniform_pd_problem_jax(self, geometry, seed=0, W=9, order=1, chunk_size=100):
        """A uniform probe_derivatives problem on jax data (a full omega[mode, order]) and its jax start
        supercores; the masks stay host numpy."""
        import t3toolbox.backend.optimization.uniform_fitting as uf
        SH, TK, TT = STRUCT
        rng = np.random.default_rng(seed)
        np.random.seed(seed)
        ww = [jnp.asarray(rng.standard_normal((W, n))) for n in SH]
        pp = [jnp.asarray(rng.standard_normal((W, n))) for n in SH]
        data = [jnp.asarray(z) + 0.1 for z in dd.forward(t3.TuckerTensorTrain.randn(*STRUCT).to_jax(), 'probe', ww, pp,
                                                         order)]
        weight = np.linspace(0.3, 1.5, len(SH) * (order + 1)).reshape(len(SH), order + 1)
        ux0 = ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain.randn(SH, TK, TT)).to_jax()
        base = bgeo.ManifoldGeometryOps() if geometry == 'manifold' else bgeo.CorewiseGeometryOps()
        prob, sc = F.uniform(F.derivative_fit(base, 'probe', order, ww, pp, data, block_weight=weight), ux0)
        return prob, sc, (ww, pp), data, weight, ux0

    def test_jit_uniform_exact_ops(self):
        """S8: every uniform exact-mode op jits to pure jax with the masks closed over (host constants, never
        traced) -- the lift factors, the lift and its transpose (K = (2,)), the T3-T3 one-hole / sweep / two-hole,
        and the geometry's four exact members."""
        import t3toolbox.backend.algebra.ufv_operations as ufo
        import t3toolbox.backend.algebra.ufv_masking as ufm
        import t3toolbox.backend.algebra.utv_operations as utvo
        import t3toolbox.backend.algebra.ut3_linalg as ut3la
        order, W = 1, 7
        prob, sc, (ww, pp), _data, _w, _ux = self._uniform_pd_problem_jax('manifold', seed=5, W=W, order=order,
                                                                           chunk_size=2)
        frame, cen = prob.geom.base_point(sc)
        sc4, shape, fmasks = tuple(frame[:4]), tuple(frame[4]), frame[5]
        F = lambda s4: tuple(s4) + (shape, fmasks)
        rng = np.random.default_rng(6)
        self.assert_jit_jax(lambda s4, c: ufo.ufv_lift_factors(s4, c, shape, fmasks, 1e-6), sc4, cen)
        lf = ufo.ufv_lift_factors(frame[:4], cen, frame[4], frame[5], 1e-6)
        tk_shape, tt_shape = ufo.ufv_coordinate_shapes(frame[:4])
        v = (jnp.asarray(rng.standard_normal(tk_shape[:1] + (2,) + tk_shape[1:])),
             jnp.asarray(rng.standard_normal(tt_shape[:1] + (2,) + tt_shape[1:])))
        vmK = ufm.ufv_coordinate_masks_over_stack(fmasks, (), (2,))
        self.assert_jit_jax(lambda s4, a, b, l: utvo.utv_corewise_lift((a, b), l, shape, fmasks), sc4, *v, lf)
        D = (jnp.asarray(rng.standard_normal(frame[0].shape[:1] + (2,) + frame[0].shape[1:])),
             jnp.asarray(rng.standard_normal(frame[2].shape[:1] + (2,) + frame[2].shape[1:])))
        self.assert_jit_jax(lambda s4, a, b, l: utvo.utv_corewise_lift_transpose((a, b), l, shape, fmasks),
                            sc4, *D, lf)
        g = prob.local_model(sc).gradient
        z = tangent_chain(frame, (g[0], g[1]))
        point = frame[0], frame[2]
        self.assert_jit_jax(lambda z, x: ut3la.ut3_inner_product_corewise_transpose(z, x, shape), z[:2], point)
        self.assert_jit_jax(lambda z, x: ut3la.ut3_precompute_inner_product_sweep(z, x, shape), z[:2], point)
        self.assert_jit_jax(lambda z, x, p: ut3la.ut3_inner_product_corewise_hessian(z, x, p, shape), z[:2], point, D)
        geom = prob.geom
        self.assert_jit_jax(lambda s4, c0, c1, g0, g1: geom.curvature_precompute(F(s4), (c0, c1), (g0, g1), None,
                                                                                  1e-6), sc4, *cen, *g)
        cd = geom.curvature_precompute(frame, cen, g, None, 1e-6)
        self.assert_jit_jax(lambda s4, a, b, c: geom.lift(F(s4), (a, b), c), sc4, *v, cd)
        self.assert_jit_jax(lambda s4, a, b, c: geom.lift_transpose(F(s4), (a, b), c), sc4, *D, cd)
        self.assert_jit_jax(lambda s4, a, b, c: geom.tangential_curvature(F(s4), (a, b), c), sc4, *D, cd)

    def test_jit_uniform_exact_local_model_is_one_cache_key(self):
        """S8: the uniform exact backend LocalModel -- hvp, quadratic, curvature_hvp, curvature_quadratic,
        gradient -- jits with the model AS AN ARGUMENT to pure jax, ONCE across models rebuilt at new base points
        (each re-orthogonalizes its frame: new mask arrays, identical values -- the value-hashed static skeleton
        keeps one cache key) and dampings, on both uniform geometries, with a tangent stack K = (2,); jit == eager;
        no mask or int among the leaves; the CG loop carries the model."""
        for geometry, dampings in (('manifold', (None, 1e-3, 0.0)), ('corewise', (None, None, None))):
            with self.subTest(geometry=geometry):
                prob, sc0, _sample, _data, _w, _ux = self._uniform_pd_problem_jax(geometry, seed=7)
                traces = [0]

                @jax.jit
                def every(model, q):
                    traces[0] += 1                                      # +1 per TRACE (compile), not per call
                    return (model.hvp(q), model.quadratic(q), model.curvature_hvp(q), model.curvature_quadratic(q),
                            model.gradient)

                points = [sc0] + [tuple(jnp.asarray(a) for a in ut3.UniformTuckerTensorTrain.from_t3(
                    t3.TuckerTensorTrain.randn(*STRUCT)).data[:2]) for _ in range(2)]
                for x, cd in zip(points, dampings):
                    lm = prob.local_model(x, hessian='exact', curvature_damping=cd)
                    q = prob.geom.riesz(lm.frame, tuple(jnp.stack([a, -2.0 * a], axis=1) for a in lm.gradient))
                    out = every(lm, q)
                    jax.block_until_ready(out[1])
                self.assertEqual(traces[0], 1, "the uniform exact LocalModel recompiled across points / dampings")
                self._leaves_all_jax(out)
                leaves = jax.tree_util.tree_leaves(lm)
                self.assertTrue(all(hasattr(l, 'dtype') and np.asarray(l).dtype != bool for l in leaves))
                to_np = lambda tree: jax.tree_util.tree_map(np.asarray, tree)
                eager = to_np(lm).hvp(to_np(q))
                for a, b in zip(eager, out[0]):                                  # jit == eager (numpy)
                    self.assertLess(norm(np.asarray(a) - np.asarray(b)), 1e-12 * max(norm(np.asarray(a)), 1.0))
                neg_g = _cw.corewise_scale(lm.gradient, -1.0)
                gnorm = float(prob.geom.inner(lm.frame, lm.gradient, lm.gradient)) ** 0.5
                self._leaves_all_jax(bopt._cg_solve(lm, neg_g, 0.1 * gnorm, 20, True)[0])

    def test_uniform_exact_newton_cg_use_jit(self):
        """S8: ``newton_cg(hessian='exact', use_jit=True)`` on a uniform x0 -- backend, with the W-chunked two-hole
        engaged (W = 7 at chunk 2) -- compiles the Steihaug CG body at most ONCE per structure, across a run's
        several solves and a second run from another point; the frontend run is jax-backed. Compile time (a first run in a fresh process, CPU, x64): ~15 s
        for this structure and for (6,6,6,6) at |W| = 200, order 2, against ~9.5 s for the same Gauss-Newton runs --
        inside the GN uniform jit tests' 11-43 s band; the bound below is a 20x guard, not a benchmark."""
        import time
        prob, sc, sample, data, weight, ux0 = self._uniform_pd_problem_jax('manifold', seed=9, W=7, chunk_size=2)
        cg = bopt._jitted(bopt._cg_core, (4,))
        before = cg._cache_size() if hasattr(cg, '_cache_size') else None
        t0 = time.perf_counter()
        x, stats = prob.newton_cg(sc, max_newton=4, hessian='exact', use_jit=True)
        first = time.perf_counter() - t0
        mid = cg._cache_size() if before is not None else None
        other = tuple(jnp.asarray(a) for a in ut3.UniformTuckerTensorTrain.from_t3(
            t3.TuckerTensorTrain.randn(*STRUCT)).data[:2])
        _, stats2 = prob.newton_cg(other, max_newton=3, hessian='exact', use_jit=True)
        self._leaves_all_jax(x)
        self.assertGreaterEqual(stats['newton_steps'], 2)
        self.assertGreaterEqual(sum(row['cg_iters'] or 0 for row in stats['history'] + stats2['history']), 4)
        if before is not None:
            self.assertLessEqual(mid - before, 1, "the uniform exact CG recompiled within a run")
            self.assertEqual(cg._cache_size(), mid, "the uniform exact CG recompiled across runs")
        self.assertLess(first, 300.0)
        y, block, _ = fitting.prepare_probe_derivative_data((1,), data, weight)
        batch = fitting.ProbeBatch((1,), fitting.affine_jet(*sample), y, block_weight=block)
        xf, fst = topt.newton_cg(t3m.MANIFOLD, batch.pack(N=ux0.N), ux0,
                                 max_newton=2, hessian='exact', use_jit=True)
        self._leaves_all_jax(xf)
        self.assertEqual(fst['history'][0]['hessian'], 'exact')
        self.assertEqual(fst['history'][0]['step_control'], 'trust_region')

    def test_jit_shared_uniform_exact(self):
        """S9, the exact Hessian on the SHARED uniform layer: the uniform tied lift factors (the uniform companion and
        the tied filters are leaves, the masks host constants -- never leaves), the tied lift and its transpose
        (K = (2,)) and the geometry's curvature data jit to pure jax; the shared uniform exact LocalModel -- hvp,
        quadratic, curvature_hvp, curvature_quadratic, gradient -- jits ONCE across models rebuilt at new tied points
        (re-orthogonalized frames, new companions) and dampings, on both shared uniform geometries, jit == eager; and
        ``newton_cg(hessian='exact', use_jit=True)`` compiles the Steihaug CG body at most once across two runs, the
        result jax-backed and tied, on the backend and through the frontend."""
        import t3toolbox.backend.algebra.ufv_operations as ufo
        import t3toolbox.backend.algebra.ufv_masking as ufm
        import t3toolbox.backend.algebra.utv_operations as utvo
        import t3toolbox.backend.optimization.uniform_fitting as uf
        SH, TK, TT = (5, 5, 6), (2, 2, 2), (1, 2, 2, 1)
        labels, order, W = (0, 0, 1), 1, 9
        rng = np.random.default_rng(13)
        np.random.seed(13)

        def tied_ragged():
            return t3.TuckerTensorTrain(*_tied(t3.TuckerTensorTrain.randn(SH, TK, TT).data, labels))

        def tied_point():
            return ut3.UniformTuckerTensorTrain.from_t3(tied_ragged()).to_jax()

        ww = [jnp.asarray(rng.standard_normal((W, n))) for n in SH]
        pp = [jnp.asarray(rng.standard_normal((W, n))) for n in SH]
        data = [jnp.asarray(z) + 0.1 for z in dd.forward(tied_ragged().to_jax(), 'probe', ww, pp, order)]
        ux0 = tied_point()
        batch = F.old_vocabulary('probe_derivatives', (ww, pp), data, SH, order)
        prob = F.uniform(F.Fit(bgeo.ManifoldGeometryOps(), batch), ux0, labels)[0]
        frame, cen = prob.geom.base_point((ux0.data[0], ux0.data[1]))
        sfd = prob.geom.precompute(frame, cen)
        sc4, shape, fmasks = tuple(frame[:4]), tuple(frame[4]), frame[5]
        F4 = lambda s4: tuple(s4) + (shape, fmasks)
        self.assert_jit_jax(lambda s4, c, s: ufo.ufv_tied_lift_factors(s4, c, shape, fmasks, 1e-6, s), sc4, cen, sfd)
        lf = ufo.ufv_tied_lift_factors(frame[:4], cen, frame[4], frame[5], 1e-6, sfd)
        self.assertTrue(all(hasattr(l, 'dtype') and np.asarray(l).dtype != bool for l in jax.tree_util.tree_leaves(lf)))
        tk_shape, tt_shape = ufo.ufv_coordinate_shapes(frame[:4])
        v = (jnp.asarray(rng.standard_normal(tk_shape[:1] + (2,) + tk_shape[1:])),
             jnp.asarray(rng.standard_normal(tt_shape[:1] + (2,) + tt_shape[1:])))
        vmK = ufm.ufv_coordinate_masks_over_stack(fmasks, (), (2,))
        self.assert_jit_jax(lambda s4, a, b, l: utvo.utv_corewise_lift((a, b), l, shape, fmasks), sc4, *v, lf)
        D = (jnp.asarray(rng.standard_normal(frame[0].shape[:1] + (2,) + frame[0].shape[1:])),
             jnp.asarray(rng.standard_normal(frame[2].shape[:1] + (2,) + frame[2].shape[1:])))
        self.assert_jit_jax(lambda s4, a, b, l: utvo.utv_corewise_lift_transpose(
            (a, b), l, shape, fmasks), sc4, *D, lf)
        g = prob.local_model((ux0.data[0], ux0.data[1])).gradient
        self.assert_jit_jax(lambda s4, c0, c1, g0, g1, s: prob.geom.curvature_precompute(F4(s4), (c0, c1), (g0, g1),
                                                                                         s, 1e-6),
                            sc4, *cen, *g, sfd)

        for geometry, dampings in (('manifold', (None, 1e-3, 0.0)), ('corewise', (None, None, None))):
            with self.subTest(geometry=geometry):
                base = bgeo.ManifoldGeometryOps() if geometry == 'manifold' else bgeo.CorewiseGeometryOps()
                gprob = F.uniform(F.Fit(base, batch), ux0, labels)[0]
                traces = [0]

                @jax.jit
                def every(model, q):
                    traces[0] += 1                                      # +1 per TRACE (compile), not per call
                    return (model.hvp(q), model.quadratic(q), model.curvature_hvp(q), model.curvature_quadratic(q),
                            model.gradient)

                for ux, cd in zip((ux0, tied_point(), tied_point()), dampings):
                    lm = gprob.local_model((ux.data[0], ux.data[1]), hessian='exact', curvature_damping=cd)
                    q = gprob.geom.riesz(lm.frame, tuple(jnp.stack([a, -2.0 * a], axis=1) for a in lm.gradient),
                                           lm.geom_aux)
                    out = every(lm, q)
                    jax.block_until_ready(out[1])
                self.assertEqual(traces[0], 1,
                                 "the shared uniform exact LocalModel recompiled across points / dampings")
                self._leaves_all_jax(out)
                to_np = lambda tree: jax.tree_util.tree_map(np.asarray, tree)
                eager = to_np(lm).hvp(to_np(q))
                for a, b in zip(eager, out[0]):                                  # jit == eager (numpy)
                    self.assertLess(norm(np.asarray(a) - np.asarray(b)), 1e-12 * max(norm(np.asarray(a)), 1.0))

        cg = bopt._jitted(bopt._cg_core, (4,))
        before = cg._cache_size() if hasattr(cg, '_cache_size') else None
        x, stats = prob.newton_cg((ux0.data[0], ux0.data[1]), max_newton=4, hessian='exact', use_jit=True)
        mid = cg._cache_size() if before is not None else None
        other = tied_point()
        _, stats2 = prob.newton_cg((other.data[0], other.data[1]), max_newton=3, hessian='exact', use_jit=True)
        self._leaves_all_jax(x)
        self.assertGreaterEqual(sum(row['cg_iters'] or 0 for row in stats['history'] + stats2['history']), 4)
        if before is not None:
            self.assertLessEqual(mid - before, 1, "the shared uniform exact CG recompiled within a run")
            self.assertEqual(cg._cache_size(), mid, "the shared uniform exact CG recompiled across runs")
        self.assertTrue(bool(np.all(bsharing.ut3_tucker_factors_shared(
            (np.asarray(x[0]), np.asarray(x[1])), *ux0.data[2:], labels))))
        y, block, _ = fitting.prepare_probe_derivative_data((order,), data)
        fbatch = fitting.ProbeBatch((order,), fitting.affine_jet(ww, pp), y, block_weight=block)
        xf, fst = topt.newton_cg(t3m.shared(t3m.MANIFOLD, labels), fbatch.pack(N=ux0.N), ux0, max_newton=2, hessian='exact', use_jit=True)
        self._leaves_all_jax(xf)
        self.assertEqual(fst['history'][0]['hessian'], 'exact')
        self.assertTrue(bool(np.all(xf.has_shared_tucker_factors(labels))))

    def test_frontend_exact_newton_cg_use_jit(self):
        """The frontend ``newton_cg(hessian='exact', use_jit=True)``: the keywords pass through, the inner
        Steihaug CG jits with the exact model as loop state, and the result is jax-backed."""
        SH, TK, TT = STRUCT
        W, ORDER = 9, 1
        rng = np.random.default_rng(4)
        ww = [rng.standard_normal((W, n)) for n in SH]
        pp = [rng.standard_normal((W, n)) for n in SH]
        np.random.seed(4)
        data = [np.asarray(z) + 0.01 for z in dd.forward(t3.TuckerTensorTrain.randn(*STRUCT), 'probe', ww, pp, ORDER)]
        x0 = t3.TuckerTensorTrain.randn(*STRUCT)
        y, block, _ = fitting.prepare_probe_derivative_data((ORDER,), data)
        batch = fitting.ProbeBatch((ORDER,), fitting.affine_jet(ww, pp), y, block_weight=block)
        x, stats = topt.newton_cg(t3m.MANIFOLD, batch, x0, max_newton=3,
                                  hessian='exact', curvature_damping=1e-5, use_jit=True)
        self._leaves_all_jax(x)
        self.assertEqual(stats['history'][0]['hessian'], 'exact')
        self.assertEqual(stats['history'][0]['step_control'], 'trust_region')
        self.assertEqual(len(stats['losses']), len(stats['history']))

    def test_cg_tolerance_is_not_stale(self):
        """The CG tolerance changes every Newton iteration (it is the forcing term). A `lax.while_loop`
        body caches on its own identity, so a stable body READING a changed Python value would silently
        get the cached jaxpr with the OLD value -- solving to a stale tolerance. `tol` and `maxiter` ride
        in the loop state and are traced arguments, so that is unrepresentable.

        Tightening the tolerance must therefore cost strictly more CG iterations, not the same number."""
        problem, cores = self._apply_problem_jax()
        lm = problem.local_model(cores)
        neg_g = _cw.corewise_scale(lm.gradient, -1.0)
        gnorm = float(problem.geom.inner(lm.frame, lm.gradient, lm.gradient)) ** 0.5

        counts = []
        for frac in (0.5, 0.1, 0.02, 0.005):                      # progressively tighter
            _p, i, _rs, _ok, _boundary = bopt._cg_solve(lm, neg_g, frac * gnorm, 200, True)
            counts.append(int(i))
        self.assertEqual(counts, sorted(counts), f"iterations must grow as tol tightens; got {counts}")
        self.assertGreater(counts[-1], counts[0], f"tolerance ignored (stale): {counts}")

    def test_cg_solve_under_jit(self):
        """The CG solve compiled is the eager one (plain CG on the sandwiched system, the model's Riesz map applied to
        the direction and to its Hessian product), with jax leaves, and its solution is gauged."""
        problem, _solution = self._apply_problem_jax()
        np.random.seed(2)
        lm = problem.local_model(t3.TuckerTensorTrain.randn(*STRUCT).to_jax().data)   # away from the solution
        neg_g = _cw.corewise_scale(lm.gradient, -1.0)                                  # a covector
        g = lm.riesz(lm.gradient)
        tol = 1e-8 * float(problem.geom.inner(lm.frame, g, g)) ** 0.5
        flat = lambda t: np.concatenate([np.ravel(np.asarray(a)) for a in t[0] + t[1]])
        dense = lambda p: np.ravel(np.asarray(tops.tv_to_dense(lm.frame, p)))           # the vector's tensor
        p_jit, i, rr, _ok, _b = bopt._cg_solve(lm, neg_g, tol, 200, True)
        p_eager = bopt._cg_solve(lm, neg_g, tol, 200, False)[0]
        self._leaves_all_jax(p_jit)
        self.assertGreaterEqual(float(rr), 0.0)
        self.assertLess(norm(dense(p_jit) - dense(p_eager)), 1e-6 * norm(dense(p_eager)))   # as in
        self.assertLess(norm(flat(lm.riesz(p_jit)) - flat(p_jit)), 1e-6 * norm(flat(p_jit)))   # test_cg_radius_...

    def test_cg_radius_is_not_stale(self):
        """The trust-region radius changes every Newton step, so -- like the tolerance -- it rides in the CG loop
        state as a TRACED argument: one compiled program serves every radius, and each solve honours its own
        (a stale radius would leave ‖p‖ at the first one). Steihaug stops on the boundary, ‖p‖ = Δ, for every Δ
        below the Newton step's length; Δ = inf is the plain CG (no boundary), equal to the eager solve."""
        problem, _solution = self._apply_problem_jax()
        np.random.seed(1)
        lm = problem.local_model(t3.TuckerTensorTrain.randn(*STRUCT).to_jax().data)   # away from the solution
        neg_g = _cw.corewise_scale(lm.gradient, -1.0)
        gnorm = float(problem.geom.inner(lm.frame, lm.gradient, lm.gradient)) ** 0.5
        cg = bopt._jitted(bopt._cg_core, (4,))
        p_full, _i, _rs, _ok, boundary = bopt._cg_solve(lm, neg_g, 1e-8 * gnorm, 200, True, float('inf'))
        self.assertFalse(bool(boundary))
        full = float(problem.geom.inner(lm.frame, p_full, p_full)) ** 0.5
        p_eager = bopt._cg_solve(lm, neg_g, 1e-8 * gnorm, 200, False)[0]
        self.assertLess(norm(np.concatenate([np.ravel(np.asarray(a) - np.asarray(b))
                                             for a, b in zip(p_full[0] + p_full[1], p_eager[0] + p_eager[1])])),
                        1e-6 * full)                                     # jit == eager (CG to 1e-8: rounding)
        n_compiled = cg._cache_size() if hasattr(cg, '_cache_size') else None
        for frac in (0.5, 0.1, 0.02, 0.005):                         # progressively smaller regions
            radius = frac * full
            p, _i, _rs, _ok, boundary = bopt._cg_solve(lm, neg_g, 1e-8 * gnorm, 200, True, radius)
            self.assertTrue(bool(boundary), f"radius {radius} ignored (stale)")
            self.assertAlmostEqual(float(problem.geom.inner(lm.frame, p, p)) ** 0.5, radius, delta=1e-9 * radius)
        if n_compiled is not None:
            self.assertEqual(cg._cache_size(), n_compiled, "a new radius recompiled the CG")

    def test_inputs_moved_for_jit(self):
        """Numpy arrays become jax arrays of the dtype jax's x64 setting gives; a jax array among them is the same object."""
        np.random.seed(0)
        x0, on_jax = t3.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1)).data, jnp.ones(3)   # the cores of a T3
        before = jax.config.read('jax_enable_x64')
        try:
            for x64, dtype in ((False, 'float32'), (True, 'float64')):
                jax.config.update('jax_enable_x64', x64)
                moved, (c, e, none) = bopt._prepare_jit_inputs(True, x0, (on_jax, np.arange(5.0), None))
                self.assertIs(c, on_jax)
                self.assertIsNone(none)
                pairs = list(zip(jax.tree_util.tree_leaves(moved), jax.tree_util.tree_leaves(x0)))
                self.assertEqual(len(pairs), 6)
                for got, want in pairs + [(e, np.arange(5.0))]:
                    self.assertIsInstance(got, jnp.ndarray)
                    self.assertEqual(got.dtype, dtype)
                    np.testing.assert_array_equal(np.asarray(got), np.asarray(want, dtype=dtype))     # the nearest of that dtype
        finally:
            jax.config.update('jax_enable_x64', before)

    def test_exact_newton_cg_jit_compiles_the_cg_once_and_floors_at_float32(self):
        """Exact newton_cg(use_jit=True) with x64 OFF (the auto-convert makes the problem float32):

        * the inner Steihaug CG compiles at most ONCE across two whole runs at the same structure (several CG
          solves, each with its own tolerance and radius, and a model rebuilt at every accepted point);
        * T15(e): E2's degenerate restart (noise-free rank-2 data, the rank-2 fit zero-padded to rank 3) sits at
          float32's resolution, so the run stops 'objective_floor' at its FIRST rejection -- the pinned bound: no
          accepted step, one row, |pred| within 10x the float32 resolution (and far outside float64's)."""
        SH = STRUCT[0]
        rng = np.random.default_rng(7)
        np.random.seed(7)
        target = t3.TuckerTensorTrain.randn(SH, (2, 2, 2), (1, 2, 2, 1))
        ww = [rng.standard_normal((20, n)) for n in SH]
        pp = [rng.standard_normal((20, n)) for n in SH]
        problem = F.derivative_fit(bgeo.ManifoldGeometryOps(), 'probe', 1, ww, pp, dd.forward(target, 'probe', ww, pp, 1))
        data = problem.batch.y                                                  # order 1: Taylor = derivatives
        x1, _ = problem.newton_cg(t3.TuckerTensorTrain.randn(SH, (2, 2, 2), (1, 2, 2, 1)).data,
                               max_newton=80, gtol_rel=1e-10)               # eager float64: the level-1 fit
        restart = t3.TuckerTensorTrain(*x1).resize(SH, (3, 3, 3), (1, 3, 3, 1)).data
        start = t3.TuckerTensorTrain.randn(SH, (3, 3, 3), (1, 3, 3, 1)).data
        x64 = jax.config.read('jax_enable_x64')
        jax.config.update('jax_enable_x64', False)
        try:
            cg = bopt._jitted(bopt._cg_core, (4,))
            before = cg._cache_size() if hasattr(cg, '_cache_size') else None
            _, far = problem.newton_cg(start, max_newton=6, hessian='exact', use_jit=True)
            seen = []
            _, floor = problem.newton_cg(restart, max_newton=10, hessian='exact', g0_reference='warm_start',
                                      use_jit=True, callback=seen.append)
            after = cg._cache_size() if before is not None else None
        finally:
            jax.config.update('jax_enable_x64', x64)
        self.assertGreaterEqual(far['newton_steps'], 3)
        if before is not None:
            self.assertLessEqual(after - before, 1, "the exact CG recompiled within / across runs")
        h = floor['history']
        self.assertEqual(floor['stop_reason'], 'objective_floor')
        self.assertEqual((len(h), floor['newton_accepted']), (1, 0))
        y = float(np.sqrt(sum(np.sum(np.asarray(z, dtype=float) ** 2) for z in data)))
        pred = abs(h[0]['slope'] + 0.5 * h[0]['pHp'])
        # |r| as the floor sizes it: the model's residual (its frame-route misfit, lm.misfit). The reported misfit is the
        # point route's (D9), whose float32 rounding at the floor is a different noise of the same size.
        scale = y * np.sqrt(2.0 * float(seen[0].lm.misfit)) + abs(h[0]['objective'])
        self.assertLessEqual(pred, 10.0 * float(np.finfo(np.float32).eps) * scale)
        self.assertGreater(pred, 10.0 * float(np.finfo(np.float64).eps) * scale)


    def test_jit_ragged_local_model_parameterized_kind(self):
        # The ragged twin of the test above, for the PARAMETERIZED fits. A fitting.LocalModel carries its oracle as
        # jax aux_data (value-hashed: kind and jet shape), and jax keys the compilation cache on the aux. The old
        # derivative and weighted kinds were BUILT PER MODEL, out of fresh closures, so every rebuilt model was a
        # new cache key and the documented "roll your own optimizer" loop recompiled every outer step (measured:
        # 3 traces for 3 rebuilds). The oracle compares by its PARAMETERS; the weight is a batch leaf.
        SH, TK, TT = STRUCT
        W, ORDER = 12, 2
        ww = [np.random.randn(W, n) for n in SH]
        pp = [np.random.randn(W, n) for n in SH]
        weight = np.array([[1.0, 0.5, 0.25]] * len(SH))

        def build(seed, wt):
            np.random.seed(seed)
            x = t3.TuckerTensorTrain.randn(SH, TK, TT)
            x = t3.TuckerTensorTrain(tuple(jnp.asarray(c) for c in x.data[0]),
                                     tuple(jnp.asarray(c) for c in x.data[1]))
            y = [jnp.asarray(np.random.randn(*np.shape(z))) for z in dd.forward(x, 'probe', ww, pp, ORDER)]
            return _fmodel(t3m.MANIFOLD, x, 'probe_derivatives', (ww, pp), y, ORDER, wt)

        for label, wt in (('unweighted', None), ('weighted', weight)):
            with self.subTest(kind=label):
                traces = [0]
                @jax.jit
                def Hmatvec(m, p):
                    traces[0] += 1                          # +1 per TRACE (compile), not per call
                    return m.gn_hessian(p)
                for seed in (1, 2, 3):
                    m = build(seed, wt)                     # rebuilt model: fresh kind, same parameters
                    hp = Hmatvec(m, t3m.MANIFOLD.randn(m.frame))
                    jax.block_until_ready(hp.tucker_coordinates[0])
                self.assertEqual(traces[0], 1,
                                 'fitting.LocalModel matvec recompiled on rebuild -- the oracle must '
                                 'compare by its parameters, not by identity')

        # ... the weight is a batch LEAF (P16): a new weight value shares the compilation. Derivative data always
        # carry a block weight (prepare_probe_derivative_data's t! table, ones times t! when none is given), so the
        # unweighted fit has the same tree structure and shares it too; its numbers are its own.
        traces = [0]
        @jax.jit
        def Hmatvec2(m, p):
            traces[0] += 1
            return m.gn_hessian(p)
        outs = []
        for wt in (weight, 2.0 * weight, None):
            m = build(1, wt)
            p = t3m.MANIFOLD.randn(m.frame)
            outs.append((Hmatvec2(m, p), m.gn_hessian(p)))
        self.assertEqual(traces[0], 1, 'a new weight value recompiled -- the weight must be a batch leaf')
        for jitted, eager in outs:                                     # each compile-shared call is its own model's
            for a, b in zip(jax.tree_util.tree_leaves(jitted.coordinates), jax.tree_util.tree_leaves(eager.coordinates)):
                self.assertLess(norm(np.asarray(a) - np.asarray(b)), 1e-10 * max(norm(np.asarray(b)), 1.0))

        # ... and the weight's SHAPE is structure (M2, the data-metric plan section 4): the same weight given as a full
        # weight written out on the edge (K1 part 4: the block weight's numbers, in place of the block weight), is a new
        # program (with the same numbers); another value of that shape is not.
        def build_on_the_edge(seed, scale):
            np.random.seed(seed)
            x = t3.TuckerTensorTrain.randn(SH, TK, TT)
            x = t3.TuckerTensorTrain(tuple(jnp.asarray(c) for c in x.data[0]),
                                     tuple(jnp.asarray(c) for c in x.data[1]))
            y = [jnp.asarray(np.random.randn(*np.shape(z))) for z in dd.forward(x, 'probe', ww, pp, ORDER)]
            batch = F.old_vocabulary('probe_derivatives', (ww, pp), y, tuple(x.shape), ORDER, weight)
            b = jnp.asarray(batch.block_weight)                           # (d,) + F: the block weight
            full = [scale * jnp.broadcast_to(b[i][:, None], (ORDER + 1, n)) for i, n in enumerate(SH)]
            return fitting.local_model(t3m.MANIFOLD, F.frontend_batch(dc.replace(batch, block_weight=None, full_weight=full), x), x)

        traces = [0]
        @jax.jit
        def Hmatvec3(m, p):
            traces[0] += 1
            return m.gn_hessian(p)
        block = build(1, weight)
        p = t3m.MANIFOLD.randn(block.frame)
        on_block = Hmatvec3(block, p)
        on_W = Hmatvec3(build_on_the_edge(1, 1.0), p)
        self.assertEqual(traces[0], 2, 'a weight full on W where it had size 1 is a new shape: one new program')
        jax.block_until_ready(Hmatvec3(build_on_the_edge(1, 2.0), p).tucker_coordinates[0])
        self.assertEqual(traces[0], 2, 'a new value of the same weight shape recompiled')
        for a, b in zip(jax.tree_util.tree_leaves(on_W.coordinates), jax.tree_util.tree_leaves(on_block.coordinates)):
            self.assertLess(norm(np.asarray(a) - np.asarray(b)), 1e-10 * max(norm(np.asarray(b)), 1.0))

    def test_jit_shared_uniform_local_model(self):
        # The SHARED uniform model (slice 11): shared(MANIFOLD, sharing) is value-hashed
        # aux, the SF-T3 companion rides as the geometry_aux LEAF, and the tied matvec (companion-fed
        # projections on both sides) compiles ONCE across rebuilt same-rank models.
        SH, TK, TT = (5, 5, 4), (3, 3, 2), (1, 3, 2, 1)     # tied group {0,1}; shared-minimal
        W = 12
        ww = [np.random.randn(W, n) for n in SH]
        geom = t3m.shared(t3m.MANIFOLD, (0, 0, 1))

        def build(seed):
            np.random.seed(seed)
            xr = t3.TuckerTensorTrain.randn(SH, TK, TT)
            tk_b, tt_b = xr.data
            x = ut3.UniformTuckerTensorTrain.from_t3(
                t3.TuckerTensorTrain((tk_b[0], tk_b[0], tk_b[2]), tt_b)).to_jax()
            y = jnp.asarray(np.random.randn(W))
            return _fmodel(geom, x, 'apply', ww, y)

        traces = [0]
        @jax.jit
        def Hmatvec(m, p):
            traces[0] += 1
            return m.gn_hessian(p)
        for seed in (1, 2, 3):
            m = build(seed)
            p = geom.randn(m.base_point)
            hp = Hmatvec(m, p)
            jax.block_until_ready(hp.coordinates)
        self.assertEqual(traces[0], 1, "shared uniform fitting.LocalModel matvec recompiled -- the wrapper "
                                       "must be value-hashed aux and the companion a leaf")
        self._leaves_all_jax(hp)

    def test_jit_uniform_weighted_gn_model(self):
        # A WEIGHTED uniform fitting.LocalModel (per-mode plain probe + full ω[mode,order] probe_derivatives)
        # must keep compile-once across rebuilds: the ω matrix rides in the value-hashed aux as a nested
        # tuple (a numpy-array aux would be unhashable / a fresh object each rebuild -> a recompile).
        SH, TK, TT = STRUCT
        W, d, order = 12, len(STRUCT[0]), 2
        ww = [np.random.randn(W, n) for n in SH]
        pp = [np.random.randn(W, n) for n in SH]
        omega_mode = np.linspace(0.4, 1.8, d)                        # per-mode (d,)
        wmat = np.linspace(0.3, 2.0, d * (order + 1)).reshape(d, order + 1)   # full ω[mode,order]

        def build_probe(seed):
            np.random.seed(seed)
            x = ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain.randn(SH, TK, TT)).to_jax()
            y = [jnp.asarray(np.random.randn(W, n)) for n in SH]
            return _fmodel(t3m.MANIFOLD, x, 'probe', ww, y, weight=omega_mode)

        def build_deriv(seed):
            np.random.seed(seed)
            x = ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain.randn(SH, TK, TT)).to_jax()
            y = [jnp.asarray(np.random.randn(order + 1, W, n)) for n in SH]
            return _fmodel(t3m.MANIFOLD, x, 'probe_derivatives', (ww, pp), y, order, wmat)

        for build in (build_probe, build_deriv):
            traces = [0]
            @jax.jit
            def Hmatvec(m, p):
                traces[0] += 1
                return m.gn_hessian(p)
            for seed in (1, 2, 3):
                m = build(seed)
                p = t3m.MANIFOLD.randn(m.frame)
                hp = Hmatvec(m, p)
                jax.block_until_ready(hp.coordinates)
            self.assertEqual(traces[0], 1, "weighted uniform fitting.LocalModel recompiled -- the ω matrix aux "
                                           "must be a hashable nested tuple, value-hashed like the unweighted model")
            self._leaves_all_jax(hp)

    # ---------------------------------------------------- jit bucket: UniformTuckerTensorTrain
    def test_jit_uniform(self):
        # Slice 7: a jitted uniform op must (a) dispatch to pure jax on the supercores and (b) -- for ops
        # that RETURN a ut3 -- keep the masks CONCRETE (host numpy), never leaking a tracer into aux_data.
        # Masks ride as static aux_data (closed over via the frontend pytree), traced only via supercores.
        ux, uy = self.ux, self.uy

        # scalar / array outputs (no ut3): host-int shape/rank extraction must work under jit
        self.assert_jit_uniform(lambda u: u.to_dense(), ux)
        self.assert_jit_uniform(lambda a, b: a.inner(b), ux, uy)
        self.assert_jit_uniform(lambda a, b: a.inner(b, use_orthogonalization=False), ux, uy)
        self.assert_jit_uniform(lambda u: u.norm(), ux)
        self.assert_jit_uniform(lambda u: u.norm(use_orthogonalization=False), ux)
        self.assert_jit_uniform(lambda u, v: u.apply(v), ux, ut3.PackedVectors.pack(self.uvecs, N=ux.N))
        self.assert_jit_uniform(lambda u, i: u.entries(i), ux, self.uidx)
        self.assert_jit_uniform(lambda u, w: u.probe(w), ux, ut3.PackedVectors.pack(self.uww, N=ux.N))
        self.assert_jit_uniform(lambda u: u.sum(), ux)

        # ops returning a ut3: ALSO check the masks stay concrete (the tracer-leak failure mode)
        self.assert_jit_uniform(lambda u: u.direct_sum_stack(), ux, returns_ut3=True)
        self.assert_jit_uniform(lambda u: u.reverse(), ux, returns_ut3=True)
        self.assert_jit_uniform(lambda u: u.squash_tails(), ux, returns_ut3=True)
        self.assert_jit_uniform(lambda a, b: a.direct_sum(b), ux, uy, returns_ut3=True)
        self.assert_jit_uniform(lambda u: 2.5 * u, ux, returns_ut3=True)
        for m in ('down_orthogonalize_tucker_cores', 'up_orthogonalize_tt_cores',
                  'left_orthogonalize_tt_cores', 'right_orthogonalize_tt_cores'):
            self.assert_jit_uniform(lambda u, mm=m: getattr(u, mm)(), ux, returns_ut3=True)
        # t3svd at FIXED max-ranks -> static shapes -> jit-able; output ut3 masks stay concrete
        self.assert_jit_uniform(
            lambda u: u.t3svd(max_tucker_ranks=2, max_tt_ranks=2)[0], ux, returns_ut3=True)
        self.assert_jit_uniform(lambda u: u.widened(n=u.n + 1, r=u.r + 2), ux, returns_ut3=True)
        self.assert_jit_uniform(
            lambda u: u.t3svd(max_tucker_ranks=2, max_tt_ranks=2)[0].narrowed(n=2, r=2), ux, returns_ut3=True)

        # grouped (SF-T3) ut3svd / adjustment / residual under jit: the partition + masks are static
        # (closed over / aux), the supercores trace; output masks stay concrete; safe mode is skipped
        # under the trace (checks_active is trace-aware)
        xr = t3.TuckerTensorTrain.randn((5, 5, 4), (3, 3, 2), (1, 2, 2, 1))
        tk_r, tt_r = xr.data
        uxt = ut3.UniformTuckerTensorTrain.from_t3(
            t3.TuckerTensorTrain((tk_r[0], tk_r[0], tk_r[2]), tt_r)).to_jax()
        self.assert_jit_jax(lambda u: bsharing.ut3_sharing_residual(u.supercores, u.shape, u.masks.data, (0, 0, 1)), uxt)
        self.assert_jit_uniform(
            lambda u: u.t3svd(max_tucker_ranks=2, max_tt_ranks=2, sharing=(0, 0, 1))[0],
            uxt, returns_ut3=True)
        self.assert_jit_uniform(
            lambda u: u.t3svd(sharing=(0, 0, 1))[0].rank_adjustment_sweep('right_to_left',
                                                                          sharing=(0, 0, 1)),
            uxt, returns_ut3=True)

        # the uniform companion + tied projection + tied retraction (slice 10): masks/groups closed
        # over (static), the frame/coordinate supercores traced; the companion (a registered pytree:
        # arrays leaves, partition aux) flows through the trace
        import t3toolbox.backend.algebra.ufv_conversions as ufvc
        import t3toolbox.backend.algebra.utv_operations as utvo
        frame_u, var_u = orthogonal_representations(uxt.data)
        groups = bsharing.validate_sharing((0, 0, 1), uxt.shape)
        f_shape, f_masks = frame_u[4], frame_u[5]

        def tied_step(down, up, lf, rt, Vc, Hc, tkv, ttv):
            frame_d = (down, up, lf, rt, f_shape, f_masks)
            centers_u = (Vc, Hc)
            var_d = (tkv, ttv)
            sfd = bsharing.ufv_shared_frame_data(frame_d[:4], centers_u, frame_d[4], frame_d[5], groups)
            tied = utvo.utv_orthogonal_gauge_projection(frame_d[:4], var_d, frame_d[4], frame_d[5], shared_data=sfd)
            out = retracted(frame_d, centers_u, tied, shared_data=sfd)
            return out[0], out[1]

        tkv0 = jnp.asarray(np.random.randn(*np.shape(var_u[0])))
        self.assert_jit_jax(tied_step, *frame_u[:4], *var_u[:2], tkv0, var_u[1])

        # array-in constructor under jit: a jax TuckerTensorTrain in -> jax supercores out, masks stay
        # concrete. (from_t3 is the array-taking uniform constructor; from_canonical / from_tensor_train
        # were removed as ambiguous ragged round-trips. Pure zeros/ones/randn have no array input ->
        # jax-out only, covered by test_jax_out_uniform_ctors.)
        self.assert_jit_uniform(lambda x: ut3.UniformTuckerTensorTrain.from_t3(x), self.x_np.to_jax(), returns_ut3=True)

    def test_jit_the_outgoing_messages(self):
        """What a piece sends, both layers: the parts that move; on the uniform layer as wide as the padding."""
        import t3toolbox.backend.sampling.sampling_variables as sv
        x = t3.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (2, 3, 2, 3)).to_jax()
        ww = tuple(jnp.array(np.random.randn(7, N)) for N in x.shape)
        u, uw = ut3.UniformTuckerTensorTrain.from_t3(x, r=4), jnp.stack([jnp.pad(w, ((0, 0), (0, 6 - w.shape[1]))) for w in ww])
        send = lambda at, sample, dx: [part for message in sv.sampling_variables(
            'probe', at, sample, ('outgoing_left', 'outgoing_right'), core_directions=dx) for part in message.parts[:2]]
        ragged = jax.jit(lambda y, w: send(y.data, w, y.data))(x, ww)
        uniform = jax.jit(lambda y, w: send(y.apply_masks().supercores, w, y.supercores))(u, uw)
        self._leaves_all_jax((ragged, uniform))
        for a, b in zip(ragged, uniform):
            self.assertEqual(b.shape, a.shape[:-1] + (4,))
            self.assertLess(float(jnp.abs(a - b[..., :a.shape[-1]]).max()), 1e-9 * float(jnp.abs(a).max()))

    def test_jit_the_incoming_messages(self):
        """A message with every part traced, both layers: the exact curvature in an environment that moves; and its gradient."""
        import t3toolbox.backend.sampling.probing as probing
        import t3toolbox.backend.sampling.ut3_sampling as ut3_sampling
        from t3toolbox.backend.sampling.sampling_variables import BoundaryMessage
        x = t3.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (2, 3, 2, 3)).to_jax()
        ww, c = (tuple(jnp.array(np.random.randn(7, N)) for N in x.shape) for _ in range(2))
        left, right = (BoundaryMessage(*(jnp.array(np.random.randn(7, k)) for _ in range(4))) for k in (2, 3))
        ragged = lambda y, l, r: probing.t3_probe_corewise_hessian(y.data, ww, c, y.data, incoming_left=l, incoming_right=r)
        self.assert_jit_jax(ragged, x, left, right)
        u, pad = ut3.UniformTuckerTensorTrain.from_t3(x, r=4), lambda vs: jnp.stack([jnp.pad(v, ((0, 0), (0, 6 - v.shape[1]))) for v in vs])
        self.assert_jit_jax(lambda y, l, r: ut3_sampling.ut3_probe_corewise_hessian(
            y.supercores, pad(ww), pad(c), y.supercores, incoming_left=l, incoming_right=r), u,
            *(BoundaryMessage(*(jnp.pad(part, ((0, 0), (0, 4 - part.shape[1]))) for part in message.parts)) for message in (left, right)))
        self._leaves_all_jax(jax.grad(lambda l: sum(jnp.sum(b) for part in ragged(x.to_numpy(), l, right) for b in part))(left))

    def test_jit_uniform_boundary_arguments(self):
        """The boundary arguments on the uniform layer: a traced closing vector, an open leg, end masks with gaps."""
        import t3toolbox.backend.algebra.ut3_linalg as ut3_linalg
        x = t3.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (2, 3, 2, 3))
        y = t3.TuckerTensorTrain.randn((4, 5, 6), (3, 2, 2), (2, 2, 2, 3))
        ux, uy = ut3.UniformTuckerTensorTrain.from_t3(x, r=4), ut3.UniformTuckerTensorTrain.from_t3(y)
        s = ux.direct_sum(uy).to_jax()                                   # legs of 4 and 6 real slots, both end masks with gaps
        a, b = jnp.array(np.random.randn(s.r)), jnp.array(np.random.randn(s.r))
        self.assert_jit_uniform(lambda u, va, vb: u.to_dense(va, vb), s, a, b)
        self.assert_jit_uniform(lambda u, va: u.to_dense(left_boundary=va, right_boundary='open'), s, a)
        self.assert_jit_uniform(lambda u, va, vb: u.squash_tails(va, vb), s, a, b, returns_ut3=True)
        self.assert_jit_uniform(lambda u, v: u.inner(v, left_boundary='open', right_boundary='open'), s, s)
        self.assert_jit_uniform(lambda u, vb: u.norm(left_boundary='open', right_boundary=vb), s, b)
        self.assert_jit_uniform(  # an open leg is kept, never truncated: static shapes -> jit-able
            lambda u: u.t3svd(max_tucker_ranks=2, max_tt_ranks=2)[0], s, returns_ut3=True)
        self.assert_jit_uniform(lambda u, v, va: ut3_linalg.ut3_inner_product_corewise_transpose(
            u.supercores, v.supercores, u.shape, jnp.outer(va, va), 'open'), s, s, a)
        self.assert_jit_uniform(lambda u: ut3.UniformTuckerTensorTrain.concatenate(
            [u.segment(0, 1), u.segment(1, 3)]), s, returns_ut3=True)
        # a numpy uniform T3 with a jax closing vector: the vector alone selects jax (here traced by grad)
        s_np = s.to_numpy()
        self._leaves_all_jax(jax.grad(lambda va: s_np.norm(left_boundary=va))(a))
        self._leaves_all_jax(jax.grad(lambda vb: s_np.inner(s_np, right_boundary=jnp.outer(vb, vb)))(b))
        self._leaves_all_jax(jax.grad(lambda va: s_np.to_dense(left_boundary=va).sum())(a))
        self._leaves_all_jax(jax.grad(lambda va: ut3_linalg.ut3_inner_product_corewise_transpose(
            s_np.supercores, s_np.supercores, s_np.shape, jnp.outer(va, va))[1].sum())(a))

    # ---------------------------------------------------- jit bucket: ragged <-> uniform bv converters (2c-A)
    def test_jit_cross_layer_fv_converters(self):
        # from_t3frame / from_t3basepoint / from_t3tangent: jax ragged cores in -> jax supercores out, masks stay host
        # (same pad+stack-via-xnp / np-host-mask machinery as from_t3). to_t3frame / to_t3basepoint / to_t3tangent:
        # argwhere on host masks indexes jax supercores -> jax ragged out.
        import t3toolbox.uniform_tangent_vectors as ubv
        self.assert_jit_uniform(lambda b: ubv.UT3Frame.from_t3frame(b), self.frame, returns_ut3=True)
        self.assert_jit_uniform(lambda p: ubv.UT3BasePoint.from_t3basepoint(p), self.p, returns_ut3=True)
        self.assert_jit_uniform(lambda v: ubv.UT3Tangent.from_t3tangent(v), self.v, returns_ut3=True)
        self.assert_jit_uniform(lambda g: ubv.UT3Cotangent.from_t3cotangent(g),
                                bvf.T3Cotangent(self.frame, self.w.coordinates), returns_ut3=True)
        UB = ubv.UT3Frame.from_t3frame(self.frame)
        UP = ubv.UT3BasePoint.from_t3basepoint(self.p)
        UV = ubv.UT3Tangent.from_t3tangent(self.v)
        UG = ubv.UT3Cotangent.from_t3cotangent(bvf.T3Cotangent(self.frame, self.w.coordinates))
        self.assert_jit_jax(lambda b: b.to_t3frame(), UB)
        self.assert_jit_jax(lambda p: p.to_t3basepoint(), UP)
        self.assert_jit_jax(lambda v: v.to_t3tangent(), UV)
        self.assert_jit_jax(lambda g: g.to_t3cotangent(), UG)
        # 2c-B base-point conversions: to_ut3 returns a ut3 (masks must stay concrete); to_dense -> array;
        # the orthogonal-representation sweep runs under jit (the base point's frame masks stay concrete too).
        self.assert_jit_uniform(lambda p: p.to_ut3(), UP, returns_ut3=True)
        self.assert_jit_uniform(lambda p: p.to_ut3().to_dense(), UP)
        self.assert_jit_uniform(lambda u: ubv.ut3_orthogonal_representations(u), self.ux, returns_ut3=True)
        self.assert_jit_uniform(lambda u: ubv.ut3_orthogonal_representations(u).to_ut3(), self.ux, returns_ut3=True)
        self.assert_jit_uniform(lambda p: p.as_tangent(), UP, returns_ut3=True)
        # 2c-E: reverse (every class) and re-orthogonalizing -- masks reverse/rebuild on the host, stay concrete
        self.assert_jit_uniform(lambda b: b.reverse(), UB, returns_ut3=True)
        self.assert_jit_uniform(lambda p: p.reverse(), UP, returns_ut3=True)
        self.assert_jit_uniform(lambda v: v.reverse(), UV, returns_ut3=True)
        self.assert_jit_uniform(lambda p: ubv.ut3_orthogonal_representations(p.to_ut3()), UP, returns_ut3=True)
        # 2c-G2: uniform-native per-element checkers jit to jax (masked-Gram residual; masks stay np const)
        self.assert_jit_jax(lambda b: b.is_orthogonal(), UB)
        self.assert_jit_jax(lambda p: p.is_consistent(), UP)
        self.assert_jit_jax(lambda p: p.consistency_residual, UP)
        self.assert_jit_jax(lambda a, b: a.allclose(b), UB, ubv.UT3Frame.from_t3frame(self.frame))
        self.assert_jit_jax(lambda a, b: a.allclose(b), UP, ubv.UT3BasePoint.from_t3basepoint(self.p))

    # ---------------------------------------------------- jit bucket: the uniform geometries (3b-5)
    def test_jit_uniform_geometry(self):
        # 3b-5: the manifold on the uniform layer, and the uniform corewise geometry, jit cleanly -- supercores
        # trace to jax, masks stay host constants, and the per-element safe-mode preconditions skip under the
        # trace (the uniform mirror of test_jit_tangent).
        import t3toolbox.uniform_tangent_vectors as ubv
        M, C = t3m.MANIFOLD, t3m.COREWISE
        ux_np = ut3.UniformTuckerTensorTrain.from_t3(self.x_np)
        base_np = M.base_point(ux_np)
        v = M.randn(base_np.frame).to_jax()                  # gauged jax tangent (built on numpy then to_jax)
        w = M.randn(base_np.frame).to_jax()
        cv = C.randn(ux_np).to_jax()                         # a core-space vector at the uniform point (jax)
        bp = base_np.to_jax()                                # a jax base point
        frame, g = bp.frame, self.uy                         # an orthogonal jax frame + a jax UniformTTT grad
        cot = ubv.UT3Cotangent(frame, v.coordinates)

        # base_point returns a UT3BasePoint (the corewise one the point); retract a UniformTTT -- masks must stay
        # concrete (the tracer-leak mode)
        self.assert_jit_uniform(lambda u: M.base_point(u), self.ux, returns_ut3=True)
        self.assert_jit_uniform(lambda u: C.base_point(u), self.ux, returns_ut3=True)
        self.assert_jit_uniform(lambda p, t: M.retract(p, t), bp, v, returns_ut3=True)
        self.assert_jit_uniform(lambda p, t: C.retract(p, t), ux_np.to_jax(), cv, returns_ut3=True)
        self.assert_jit_uniform(lambda p: p.to_ut3(), bp, returns_ut3=True)                 # UT3BasePoint.to_ut3
        self.assert_jit_uniform(lambda p: p.as_tangent(), bp, returns_ut3=True)             # ... as_tangent
        self.assert_jit_jax(lambda p: p.consistency_residual, bp)                           # ... consistency_residual

        # tangent-returning ops: jit op().to_dense() (no numpy on a tracer) + the returned tangent's frame masks
        # stay concrete (a UT3Tangent has no .masks of its own: they are its frame's)
        for op in (M.riesz, lambda c: ubv.UT3Tangent(c.frame, c.coordinates).gauged()):
            self.assert_jit_jax(lambda c, o=op: o(c).to_dense(), cot)
            gt = jax.jit(lambda c, o=op: o(c))(cot)
            self._leaves_all_jax(gt)
            self.assert_concrete_masks(gt.frame)
        self.assert_jit_jax(lambda t: t.gauged().to_dense(), v)                              # UT3Tangent.gauged

        # scalar metrics + ambient projection + transport (all -> jax, preconditions skip under trace)
        self.assert_jit_jax(lambda a, b: M.inner(a, b), v, w)
        self.assert_jit_jax(lambda t: M.norm(t), v)
        self.assert_jit_jax(lambda a, b: a.coordinate_dot(b), v, w)                          # UT3Tangent.coordinate_dot
        self.assert_jit_jax(lambda a: a.coordinate_norm(), v)
        self.assert_jit_jax(lambda c, t: c.pair(t), cot, w)                                  # UT3Cotangent.pair
        self.assert_jit_jax(lambda c, t: c.coordinate_dot(t), cot, w)
        # S7b: the uniform operand-scaled gauge residual (traced scale; a backend function) + the arithmetic path
        import t3toolbox.backend.algebra.utv_operations as utvo
        self.assert_jit_jax(lambda t, s: utvo.utv_gauge_residual(t.frame.supercores, t.coordinates, t.frame.shape, t.frame.masks.data, scale=s),
                            v, jnp.asarray(3.0))
        self.assert_jit_jax(lambda a, b: (2.5 * (a - b)).gauge_residual(), v, w)
        self.assert_eager_jax(lambda a, b: (2.5 * (a - b)).gauge_residual(), v, w)
        self.assert_jit_jax(lambda a, b: C.inner(a, b), cv, cv)
        self.assert_jit_jax(lambda b, gg: M.project_ambient(b, gg).to_dense(), frame, g)
        self.assert_jit_jax(lambda t, b: M.transport(t, b).to_dense(), v, frame)
        # randn on a uniform frame: the draw is of the frame's shapes (the frame is the jit argument, masks static)
        self.assert_jit_jax(lambda b: M.randn(b), frame)
        self.assert_jit_jax(lambda b: M.randn(b, (2,), entrywise=True), frame)
        self.assert_jit_jax(lambda b: M.randn(b, zero_padding=False), frame)

    # ---------------------------------------------------- jit bucket: uniform tangent probing (3b-6b)
    def test_jit_uniform_probing(self):
        # 3b-6b: the bare forward 𝒥 (probe / apply / entries on UT3Tangent) jits -- the supercores trace to
        # jax (through the d-prefixed WKC contractions + the scan sweeps), the masks stay host, and pack /
        # unpack slice with static shapes (the int-tuple shape). K-stacked to exercise the W/K/C blocks.
        frame = t3m.MANIFOLD.base_point(ut3.UniformTuckerTensorTrain.from_t3(self.x_np)).frame
        v = t3m.MANIFOLD.randn(frame, tangent_stack_shape=(2,), entrywise=True).to_jax()   # K = (2,)
        ww = tuple(jnp.array(np.random.randn(2, N)) for N in STRUCT[0])     # W = (2,)
        idx = jnp.array([[1, 2], [2, 3], [3, 0]])                           # (d,) + W
        pw = ut3.PackedVectors.pack(ww, N=v.frame.N)                        # the uniform methods' form (K4)
        self.assert_jit_jax(lambda t, w: t.probe(w), v, pw)
        self.assert_jit_jax(lambda t, w: t.apply(w), v, pw)
        self.assert_jit_jax(lambda t, i: t.entries(i), v, idx)

        # 3b-6c transposes 𝒥ᵀ: residual -> UT3Cotangent (on the frame); jit the whole op, and its Riesz image's
        # .to_dense() (supercores trace, the gauge masks stay host constants). The frame is the jit argument.
        bj = v.frame
        rr = tuple(jnp.array(np.random.randn(2, N)) for N in STRUCT[0])   # probe residual, W=(2,), K=C=()
        cc = jnp.array(np.random.randn(2))                                # scalar residual, W=(2,)
        M = t3m.MANIFOLD
        self.assert_jit_jax(
            lambda r, w: M.riesz(bj.probe_transpose(w, c=r)).to_dense(),
            ut3.PackedVectors.pack(rr, N=bj.N), pw)
        self.assert_jit_jax(
            lambda c, w: M.riesz(bj.apply_transpose(w, c=c)).to_dense(), cc, pw)
        self.assert_jit_jax(
            lambda c, i: M.riesz(bj.entries_transpose(i, c=c)).to_dense(), cc, idx)
        # the frame as the jit argument, the cotangent returned (UT3Frame.{probe,apply,entries}_transpose)
        self.assert_jit_jax(lambda f, c, w: f.probe_transpose(w, c), bj, ut3.PackedVectors.pack(rr, N=bj.N), pw)
        self.assert_jit_jax(lambda f, c, w: f.apply_transpose(w, c), bj, cc, pw)
        self.assert_jit_jax(lambda f, c, i: f.entries_transpose(i, c), bj, cc, idx)

    # ---------------------------------------------------- jit bucket: uniform corewise transposes (3b-6c)
    def test_jit_uniform_corewise_transpose(self):
        # 3b-6c: the corewise (non-manifold) sampling transposes on UniformTuckerTensorTrain (gradient w.r.t.
        # the cores, the §6.3 substitution through the tangent transpose) jit to jax supercores; masks host.
        xu = ut3.UniformTuckerTensorTrain.from_t3(self.x_np).to_jax()
        ww = tuple(jnp.array(np.random.randn(2, N)) for N in STRUCT[0])    # W = (2,)
        idx = jnp.array([[1, 2], [2, 3], [3, 0]])
        cc = jnp.array(np.random.randn(2))
        pw = ut3.PackedVectors.pack(ww, N=xu.N)                             # the uniform methods' form (K4)
        self.assert_jit_jax(lambda u, c, w: u.apply_corewise_transpose(w, c=c).coordinates, xu, cc, pw)
        self.assert_jit_jax(lambda u, c, i: u.entries_corewise_transpose(i, c=c).coordinates, xu, cc, idx)
        self.assert_jit_jax(lambda u, w, c: u.probe_corewise_transpose(w, c=c).coordinates,
                            xu, pw, pw)

    # ---------------------------------------------------- jit bucket: uniform forward derivatives (3b-6'b)
    def test_jit_uniform_derivatives(self):
        # 3b-6'b: the forward jets of probe / apply / entries along a line (through _derivative_data: the merged
        # methods at an input jet, the engine) jit -- the supercores trace through the engine's jet sweeps, the
        # masks stay host constants. order is a Python int (static; sets the jet axis' length). Plain UT3 and a
        # K-stacked UT3Tangent.
        import t3toolbox.uniform_tangent_vectors as ubv
        ww = tuple(jnp.array(np.random.randn(2, N)) for N in STRUCT[0])    # W = (2,)
        pp = tuple(jnp.array(np.random.randn(2, N)) for N in STRUCT[0])
        idx = jnp.array([[1, 2], [2, 3], [3, 0]])                          # (d,) + W

        xu = ut3.UniformTuckerTensorTrain.from_t3(self.x_np).to_jax()     # plain layer
        self.assert_jit_jax(lambda u, *w: dd.forward(u, 'probe', w[:3], w[3:], 2), xu, *ww, *pp)
        self.assert_jit_jax(lambda u, *w: dd.forward(u, 'apply', w[:3], w[3:], 2), xu, *ww, *pp)
        self.assert_jit_jax(lambda u, i, *w: dd.forward(u, 'entries', i, w, 2), xu, idx, *pp)

        v = t3m.MANIFOLD.randn(t3m.MANIFOLD.base_point(xu).frame, tangent_stack_shape=(2,), entrywise=True).to_jax()  # K=(2,)
        self.assert_jit_jax(lambda t, *w: dd.forward(t, 'probe', w[:3], w[3:], 2), v, *ww, *pp)
        self.assert_jit_jax(lambda t, *w: dd.forward(t, 'apply', w[:3], w[3:], 2), v, *ww, *pp)
        self.assert_jit_jax(lambda t, i, *w: dd.forward(t, 'entries', i, w, 2), v, idx, *pp)

        # 3b-6'c transpose derivatives 𝒥ᵀ: residual jets -> UT3Tangent (jit the whole op + .to_dense()); the
        # supercores trace through the engine's adjoint jet sweeps, the gauge masks stay host constants.
        bj = v.frame                                                     # jax frame, C=()
        rj = tuple(jnp.array(np.random.randn(3, 2, N)) for N in STRUCT[0])   # probe residual jets, (order+1,W,Ni)
        cj = jnp.array(np.random.randn(3, 2))                            # scalar residual jet, (order+1,W)
        self.assert_jit_jax(
            lambda r0, r1, r2, *w: t3m.MANIFOLD.riesz(dd.tangent_transpose(ubv.UT3Frame, 'probe', (r0, r1, r2), w[:3], w[3:], bj, 2, sum_over_probes=True)).to_dense(), *rj, *ww, *pp)
        self.assert_jit_jax(
            lambda c, *w: t3m.MANIFOLD.riesz(dd.tangent_transpose(ubv.UT3Frame, 'apply', c, w[:3], w[3:], bj, 2, sum_over_probes=True)).to_dense(),
            cj, *ww, *pp)
        self.assert_jit_jax(
            lambda c, i, *w: t3m.MANIFOLD.riesz(dd.tangent_transpose(ubv.UT3Frame, 'entries', c, i, w, bj, 2, sum_over_probes=True)).to_dense(),
            cj, idx, *pp)

        # corewise (non-manifold) derivative transposes on the plain UT3 (gradient w.r.t. cores; §6.3)
        self.assert_jit_jax(
            lambda u, c, *w: dd.corewise_transpose(u, 'apply', c, w[:3], w[3:], 2, sum_over_probes=True), xu, cj, *ww, *pp)
        self.assert_jit_jax(
            lambda u, c, i, *w: dd.corewise_transpose(u, 'entries', c, i, w, 2, sum_over_probes=True), xu, cj, idx, *pp)
        self.assert_jit_jax(
            lambda u, r0, r1, r2, *w: dd.corewise_transpose(u, 'probe', (r0, r1, r2), w[:3], w[3:], 2, sum_over_probes=True),
            xu, *rj, *ww, *pp)

    # ---------------------------------------------------- stack/unstack: masks must stay host under jax
    def test_stack_unstack_keeps_masks_host(self):
        # stacking.stack infers ONE backend per call, so stacking a jax object's supercores together with
        # its host masks would promote the masks to jax. The uniform stack ops split the two calls; this
        # eager check (stack/unstack are tree ops, not jit targets) guards that masks stay host numpy.
        import t3toolbox.uniform_tangent_vectors as ubv
        xs = t3.TuckerTensorTrain.randn(*STRUCT, stack_shape=(2,)).to_jax()
        ux = ut3.UniformTuckerTensorTrain.from_t3(xs)
        ru = ut3.UniformTuckerTensorTrain.stack(ux.unstack())          # plain UT3
        self._leaves_all_jax(ru); self.assert_concrete_masks(ru)
        p = ubv.ut3_orthogonal_representations(ux)                     # a base point
        for r in (ubv.UT3Frame.stack(p.frame.unstack()), ubv.UT3BasePoint.stack(p.unstack())):
            self._leaves_all_jax(r); self.assert_concrete_masks(r)

    # ---------------------------------------------------- jit bucket: UT3Tangent vector-space ops (2c-D)
    def test_jit_coordinate_linear_algebra(self):
        # corewise ops return a UT3Tangent at the SAME frame (unchanged masks) -> masks stay concrete; the
        # same-frame precondition runs on host-static structure (no tracer branch).
        import t3toolbox.uniform_tangent_vectors as ubv
        UV = ubv.UT3Tangent.from_t3tangent(self.v)
        UW = ubv.UT3Tangent.from_t3tangent(self.w)                     # same frame -> addable
        self.assert_jit_uniform(lambda a, b: a + b, UV, UW, returns_ut3=True)
        self.assert_jit_uniform(lambda a, b: a - b, UV, UW, returns_ut3=True)
        self.assert_jit_uniform(lambda a: 2.5 * a, UV, returns_ut3=True)
        self.assert_jit_uniform(lambda a: -a, UV, returns_ut3=True)
        UVS = ubv.UT3Tangent.from_t3tangent(self.v_vstack)                   # stacked (K=3)
        self.assert_jit_uniform(lambda a: a.sum_tangents(), UVS, returns_ut3=True)

    # ------------------------------------------- performance contract: value-hashed masks => no recompile
    def test_mask_rebuild_does_not_recompile(self):
        # A uniform object's masks ride as jax aux_data, so their __hash__/__eq__ are part of the jit cache
        # key. Rebuilding the masks (a fresh-but-array-identical holder -- e.g. re-orthogonalizing the frame
        # every optimization step) must NOT recompile, or the loop pays a recompile every iteration. The
        # ValueHashedMasks mixin makes the key reflect rank STRUCTURE, not object identity. (The Python body
        # of a jitted fn runs once per TRACE, so the counter == number of compilations.)
        import t3toolbox.uniform_tangent_vectors as ubv

        n_plain = [0]
        @jax.jit
        def fn_plain(u):
            n_plain[0] += 1
            return u.norm()
        for _ in range(4):
            fn_plain(ut3.UniformTuckerTensorTrain.from_t3(self.x_np).to_jax())   # fresh UT3Masks each call, identical structure
        self.assertEqual(n_plain[0], 1, 'plain UT3 recompiled on mask rebuild (mask hash/eq not value-based)')

        # same for the orthogonal frame's UT3FrameMasks (the optimization-loop case)
        d, N, nD, nU, rL, rR = 3, 6, 4, 5, 3, 2
        pm = lambda r, p: np.arange(p) < np.asarray(r)[..., None]
        def make_frame():
            down  = jnp.asarray(np.random.randn(d, nD, N))
            up    = jnp.asarray(np.random.randn(d, rL, nU, rR))
            left  = jnp.asarray(np.random.randn(d, rL, nD, rL))
            right = jnp.asarray(np.random.randn(d, rR, nD, rR))
            masks = ubv.UT3FrameMasks(pm([2,3,4],nD), pm([3,4,5],nU), pm([1,2,3,1],rL), pm([1,2,2,1],rR))
            return ubv.UT3Frame(down, up, left, right, (4,5,6), masks)
        n_frame = [0]
        @jax.jit
        def fn_frame(B):
            n_frame[0] += 1
            return sum(jnp.sum(c) for c in B.data[:4])
        for _ in range(4):
            fn_frame(make_frame())                        # fresh UT3FrameMasks each call, identical structure
        self.assertEqual(n_frame[0], 1, 'UT3Frame recompiled on frame rebuild (mask hash/eq not value-based)')

    # ---------------------------------------------------- jax-out bucket: pure uniform constructors
    def test_jax_out_uniform_ctors(self):
        # pure constructors (no array input) take use_jax=True -> jax supercores out, masks numpy (host).
        for ctor in (
            lambda: ut3.UniformTuckerTensorTrain.zeros((4, 5, 6), (2, 2, 2), (1, 2, 2, 1), use_jax=True),
            lambda: ut3.UniformTuckerTensorTrain.ones((4, 5, 6), use_jax=True),
            lambda: ut3.UniformTuckerTensorTrain.randn((4, 5, 6), (2, 2, 2), (1, 2, 2, 1), use_jax=True),
        ):
            u = ctor()
            self._leaves_all_jax(u)        # supercores are jax
            self.assert_concrete_masks(u)  # masks stay host numpy

    # ---------------------------------------------------- output-check bucket: dynamic-shape ops
    def test_dynamic_shape_dispatch(self):
        # rtol/atol truncation chooses ranks from the data -> dynamic shapes -> cannot jit.
        self.assert_eager_jax(lambda a: a.t3svd(rtol=0.05), self.x)
        A = jnp.array(np.random.randn(8, 9))
        self.assert_eager_jax(lambda m: linalg.truncated_svd(m, rtol=0.05), A)
        # MANIFOLD.project_ambient (dense grad, 'contraction'/'t3svd'): t3svd_dense picks ranks from the data
        # -> dynamic shapes. Dispatch is pushed down (no top-level jax check), so the output is jax
        # whenever ANY input is jax. jax dense + jax frame:
        dense = jnp.array(np.random.randn(*STRUCT[0]))
        self.assert_eager_jax(lambda z: t3m.MANIFOLD.project_ambient(self.frame, z), dense)
        self.assert_eager_jax(lambda z: t3m.MANIFOLD.project_ambient(self.frame, z), dense)
        # jax dense + NUMPY frame: the COMPUTED coordinates must be jax (any input jax -> jax); the old
        # code coerced the dense down to the frame's numpy here -- the regression this fix prevents. With
        # frame-as-leaf the tangent also carries the (numpy) frame as leaves, so check the coordinates only.
        frame_np = self.frame.to_numpy()
        self._leaves_all_jax(t3m.MANIFOLD.project_ambient(frame_np, dense).coordinates)

    def test_zero_point_frame_dispatch(self):
        # The canonical zero-point frame is HOST-side and eager by design (a convention built from the
        # template's shapes, never traced), so it gets the jax-in -> jax-out check, not a jit: a jax template
        # gives a jax frame on both layers (the uniform masks stay host numpy), and newton_cg(use_jit=True)
        # resolves the zero reference eagerly, to the numpy run's value (x64 is on in this module).
        import t3toolbox.backend.algebra.ufv_operations as ufv_operations
        geom = bgeo.ManifoldGeometryOps()
        self.assert_eager_jax(fv_operations.fv_zero_point_frame, self.frame.data)
        self.assert_eager_jax(geom.zero_base_point, self.frame.data)
        ugeom = bgeo.UniformManifoldGeometryOps.from_point(self.ux.data)
        uframe = ugeom.base_point((self.ux.data[0], self.ux.data[1]))[0]
        uzero = ufv_operations.ufv_zero_point_frame(uframe[4], uframe[0].shape[-1], uframe[5])       # from the sizes and the masks: on the host, as the masks are
        self.assertEqual(tuple(A.shape for A in uzero), tuple(A.shape for A in uframe[:4]))
        self._leaves_all_jax(ugeom.zero_base_point(uframe)[0][:4])
        ww = [np.random.randn(30, N) for N in STRUCT[0]]
        data = np.asarray(self.x_np.apply(ww))
        x0 = t3.TuckerTensorTrain.zeros(*STRUCT).data
        problem = F.fit(geom, 'apply', ww, data)
        row_np = problem.newton_cg(x0, max_newton=1)[1]['history'][0]
        row_jit = problem.newton_cg(x0, max_newton=1, use_jit=True)[1]['history'][0]
        self.assertEqual((row_np['g0_reference'], row_jit['g0_reference']), ('zero', 'zero'))
        self.assertAlmostEqual(row_jit['g0norm'], row_np['g0norm'], delta=1e-10 * row_np['g0norm'])

    def test_empty_frame_dispatch(self):
        """The zero tensor's frame, an array-free constructor: use_jax chooses the output type (numpy by default),
        and it jits (all arguments static) to jax leaves."""
        for C in ((), (2,)):
            with self.subTest(C=C):
                out_np = augmented_frames.fv_empty_frame(STRUCT[0], C)
                self.assertTrue(all(common.is_numpy_ndarray(c) for c in jax.tree_util.tree_leaves(out_np)))
                self._leaves_all_jax(augmented_frames.fv_empty_frame(STRUCT[0], C, use_jax=True))
                f = jax.jit(augmented_frames.fv_empty_frame, static_argnums=(0, 1, 2))
                out = f(STRUCT[0], C, True)
                self._leaves_all_jax(out)
                self.assertEqual([c.shape for c in jax.tree_util.tree_leaves(out)],
                                 [c.shape for c in jax.tree_util.tree_leaves(out_np)])

    def test_orthonormalized_dispatch(self):
        """A frame made orthonormal with coordinates at it, on both layers: numpy in, numpy out; jax in, jax out; under jit, on the uniform layer with the masks as
        data and as constants, the numbers of numpy. The ranks do not fit, and there are stacks C and K."""
        rng = np.random.default_rng(0)
        randn = lambda *shapes: tuple(rng.standard_normal(shape) for shape in shapes)
        to_jax = lambda tree: jax.tree_util.tree_map(jnp.asarray, tree)
        frame = (randn((2, 2, 4), (2, 3, 5)), randn((2, 1, 2, 2), (2, 3, 2, 1)), randn((2, 1, 2, 3), (2, 3, 3, 1)), randn((2, 1, 2, 2), (2, 2, 3, 1)))
        coordinates = randn((3, 2, 2, 4), (3, 2, 2, 5)), randn((3, 2, 1, 2, 2), (3, 2, 3, 3, 1))
        supercores = randn((2, 2, 3, 5), (2, 2, 3, 2, 3), (2, 2, 3, 3, 3), (2, 2, 3, 3, 3))
        masks = tuple(np.stack([m, m], axis=1) for m in ufv_masking.ufv_make_frame_masks((2, 3), (1, 2), (1, 3, 1), (1, 2, 1), 3, 2, 3, 3))
        uniform = lambda supercores, masks, coordinates: ufvo_.ufv_orthonormalized(supercores, (4, 5), masks, coordinates)
        at_constants = lambda supercores, coordinates: uniform(supercores, masks, coordinates)[::2]
        for name, f, args in [('ragged', fv_operations.fv_orthonormalized, (frame, coordinates)),
                              ('uniform, the masks data', uniform, (supercores, masks, randn((2, 3, 2, 2, 5), (2, 3, 2, 3, 3, 3)))),
                              ('uniform, the masks constants', at_constants, (supercores, randn((2, 3, 2, 2, 5), (2, 3, 2, 3, 3, 3))))]:
            with self.subTest(name):
                out_np = jax.tree_util.tree_leaves(f(*args))
                self.assertTrue(all(common.is_numpy_ndarray(a) for a in out_np))
                self.assert_eager_jax(f, *to_jax(args))
                out = jax.jit(f)(*to_jax(args))
                self._leaves_all_jax(out)
                for a, b in zip(jax.tree_util.tree_leaves(out), out_np):
                    np.testing.assert_allclose(np.asarray(a), b, atol=1e-10)

    def test_augmented_frame_dispatch(self):
        """The seeded augmented frame: numpy in -> numpy out, jax in -> jax out, and it jits (ranks, sharing and seed
        static) to pure jax equal to the eager numpy result (x64 on in this module): the zero tensor's empty frame
        shared, a nonzero old frame with an in-block completion, and a stack C = (2,)."""
        np.random.seed(1)
        shape, old_ranks, new_ranks = (4, 4, 4, 4), ((2, 2, 2, 2), (1, 2, 2, 2, 1)), ((2, 2, 2, 3), (1, 2, 3, 2, 1))
        x_old = t3.TuckerTensorTrain.randn(shape, *old_ranks)                  # -> L_1 in-block; D_3 Haar-completed
        x_old_C = t3.TuckerTensorTrain.randn(shape, *old_ranks, stack_shape=(2,))
        to_jax = lambda f: jax.tree_util.tree_map(jnp.asarray, f)
        f = jax.jit(augmented_frames.fv_augmented_frame, static_argnames=('tucker_ranks', 'tt_ranks', 'sharing', 'seed'))
        cases = {'zero, shared': (augmented_frames.fv_empty_frame(shape), (0, 1, 0, 2)),
                 'old, unshared': (bvf.t3_orthogonal_representations(x_old).frame.data, None),
                 'old, C = (2,)': (bvf.t3_orthogonal_representations(x_old_C).frame.data, None)}
        for name, (old_frame, sharing) in cases.items():
            with self.subTest(case=name):
                out_np = augmented_frames.fv_augmented_frame(old_frame, *new_ranks, sharing=sharing, seed=3)
                self.assertTrue(all(common.is_numpy_ndarray(c) for c in jax.tree_util.tree_leaves(out_np)))
                self.assert_eager_jax(augmented_frames.fv_augmented_frame, to_jax(old_frame), *new_ranks)
                out = f(to_jax(old_frame), tucker_ranks=new_ranks[0], tt_ranks=new_ranks[1], sharing=sharing, seed=3)
                self._leaves_all_jax(out)
                for a, b in zip(jax.tree_util.tree_leaves(out), jax.tree_util.tree_leaves(out_np)):
                    self.assertLessEqual(norm(np.asarray(a) - b), 1e-12)

    def test_align_augmented_frame_dispatch(self):
        """One alignment step: numpy in -> numpy out, and jax in jits (ranks, sharing and update static) to pure jax
        that agrees with numpy (x64 on in this module): the movement directly, the frames gauge-invariantly
        through the dense tangent projection P_{T_F} Y of a fixed Y (a new column's sign follows its SVD's, which is
        backend-dependent). Generic hints, so the content determines the subspaces. A truncating step, a shared
        two-colour half (right and up transported), the zero tensor's empty frame, and a stack C = (2,)."""
        self.addCleanup(_release_jax_programs)
        np.random.seed(4)
        r = np.random.default_rng(4)
        x_old = t3.TuckerTensorTrain.randn((4, 5, 6, 3), (2, 2, 2, 2), (1, 2, 2, 2, 1))
        x_tied = t3.TuckerTensorTrain.randn((5, 4, 5, 4), (2, 2, 2, 2), (1, 2, 2, 2, 1)).share(
            (0, 1, 0, 1), max_tucker_ranks=2, max_tt_ranks=2)
        x_stacked = t3.TuckerTensorTrain.randn((4, 5, 6, 3), (2, 2, 2, 2), (1, 2, 2, 2, 1), stack_shape=(2,))
        cases = {   # old frame, its ranks, working ranks, output ranks, sharing, update
            'truncating': (bvf.t3_orthogonal_representations(x_old).frame.data, ((2, 2, 2, 2), (1, 2, 2, 2, 1)),
                           ((3, 4, 4, 3), (1, 3, 4, 3, 1)), ((3, 3, 3, 3), (1, 3, 3, 3, 1)), None, ('D', 'U', 'L', 'R')),
            'shared, DL': (bvf.t3_orthogonal_representations(x_tied).frame.data, ((2, 2, 2, 2), (1, 2, 2, 2, 1)),
                           ((3, 3, 3, 3), (1, 3, 4, 3, 1)), (None, None), (0, 1, 0, 1), ('D', 'L')),
            'empty':      (augmented_frames.fv_empty_frame((4, 5, 6, 3)), ((0, 0, 0, 0), (1, 0, 0, 0, 1)),
                           ((2, 3, 3, 2), (1, 2, 3, 2, 1)), (None, None), None, ('D', 'U', 'L', 'R')),
            'C = (2,)':   (bvf.t3_orthogonal_representations(x_stacked).frame.data, ((2, 2, 2, 2), (1, 2, 2, 2, 1)),
                           ((3, 4, 4, 3), (1, 3, 4, 3, 1)), ((3, 3, 3, 3), (1, 3, 3, 3, 1)), None, ('D', 'U', 'L', 'R')),
        }
        to_jax = lambda f: jax.tree_util.tree_map(jnp.asarray, f)

        def tangent_projection(frame, Y):                                  # P_{T_F} Y, dense, in float64
            frame = jax.tree_util.tree_map(lambda a: np.asarray(a, dtype=float), frame)
            return tops.tv_to_dense(frame, tops.tv_project_dense_onto_tangent_space(frame, Y))

        f = jax.jit(augmented_frames.tv_align_augmented_frame,
                    static_argnames=('old_tucker_ranks', 'old_tt_ranks', 'tucker_ranks', 'tt_ranks', 'sharing', 'update'))
        for name, (old, old_ranks, work, out_ranks, sharing, update) in cases.items():
            with self.subTest(case=name):
                shape, C = tuple(u.shape[-1] for u in old[0]), tuple(old[0][0].shape[:-2])
                start = augmented_frames.fv_augmented_frame(old, *work, sharing=sharing)
                coordinates = tops.tv_project_dense_onto_tangent_space(start, r.standard_normal(C + shape))
                kw = dict(old_tucker_ranks=old_ranks[0], old_tt_ranks=old_ranks[1], tucker_ranks=out_ranks[0],
                          tt_ranks=out_ranks[1], sharing=sharing, update=update)
                F_np, mv_np = augmented_frames.tv_align_augmented_frame(start, coordinates, **kw)
                self.assertTrue(all(common.is_numpy_ndarray(c) for c in jax.tree_util.tree_leaves(F_np)))
                self.assertIsInstance(mv_np, (np.ndarray, np.generic))          # C = (): numpy's scalar
                F, mv = f(to_jax(start), to_jax(coordinates), **kw)             # (no eager row: jit is the strong
                                                                                #  proof, and eager jax costs ~50 s)
                self._leaves_all_jax((F, mv))
                self.assertEqual(np.shape(mv), C)
                self.assertLessEqual(float(np.max(np.abs(np.asarray(mv) - mv_np))), 1e-12)
                Y = r.standard_normal(shape)
                for idx in np.ndindex(*C):                                     # per stack element
                    element = lambda tree: jax.tree_util.tree_map(lambda a: a[idx], tree)
                    ref = tangent_projection(element(F_np), Y)
                    self.assertLessEqual(norm(tangent_projection(element(F), Y) - ref), 1e-12 * norm(ref))

    def test_aligned_augmented_frame_dispatch(self):
        """The alignment loop (a host loop): numpy in -> numpy out and jax in -> jax out through the whole schedule,
        every leaf -- two oversampled passes, the truncating pass and one ('D', 'L') / ('U', 'R') pair (tol 0,
        max_passes 5), at d = 2, with the dense projection of a hint of the matching array type -- eagerly, and with
        use_jit=True (the memoized jitted step; numpy in is converted to jax, the numpy hint handed on as is, jax out).
        The movements are floats equal to numpy's (x64 on in this module; they do not depend on the gauge)."""
        self.addCleanup(_release_jax_programs)
        np.random.seed(5)
        x_old = t3.TuckerTensorTrain.randn((3, 4), (1, 1), (1, 1, 1))
        old = bvf.t3_orthogonal_representations(x_old).frame.data
        S = np.random.randn(3, 4)
        kw = dict(max_passes=5, tol=0.0)
        project = tops.tv_project_dense_onto_tangent_space
        F_np, mv_np = augmented_frames.fv_aligned_augmented_frame(old, (2, 2), (1, 2, 1), S, project, **kw)
        self.assertEqual(len(mv_np), 5)
        self.assertTrue(all(common.is_numpy_ndarray(c) for c in jax.tree_util.tree_leaves(F_np)))
        self.assertTrue(all(type(m) is float for m in mv_np))
        for use_jit in (False, True):
            with self.subTest(use_jit=use_jit):
                F, mv = augmented_frames.fv_aligned_augmented_frame(jax.tree_util.tree_map(jnp.asarray, old), (2, 2),
                                                              (1, 2, 1), jnp.asarray(S), project, use_jit=use_jit, **kw)
                self.assertEqual(len(mv), 5)
                self._leaves_all_jax(F)
                self.assertLessEqual(max(abs(float(a) - float(b)) for a, b in zip(mv, mv_np)), 1e-10)
        F_n, mv_n = augmented_frames.fv_aligned_augmented_frame(old, (2, 2), (1, 2, 1), S, project, use_jit=True, **kw)
        self._leaves_all_jax(F_n)
        self.assertLessEqual(max(abs(float(a) - float(b)) for a, b in zip(mv_n, mv_np)), 1e-12)

    def test_tree_block_until_ready_dispatch(self):
        """The timers' synchronization helper waits (``jax.block_until_ready`` on the whole tree) exactly when a leaf is
        a jax array -- a jax tree, a mixed tree (numpy arrays, Python scalars, None, a string beside a jax array), a
        registered frontend dataclass of jax cores -- and does nothing otherwise (numpy, empty, None, numpy cores);
        it returns None and leaves the tree as it was. (Without jax installed: ``tests/test_jax_absent.py``.)"""
        waits = {'jax': (jnp.ones(3), (jnp.zeros((2, 2)),)),
                 'mixed': (jnp.ones(3), np.ones(2), 3, None, 'D', (1.5, [np.zeros(1)])),
                 'frontend frame (jax)': self.frame}
        skips = {'numpy': (np.ones(2), (np.zeros(3), 3)), 'empty': (), 'None': None, 'numpy cores': self.x_np.data}
        real = jax.block_until_ready
        for name, tree in list(waits.items()) + list(skips.items()):
            with self.subTest(tree=name), unittest.mock.patch.object(jax, 'block_until_ready', wraps=real) as wait:
                before = jax.tree_util.tree_leaves(tree)
                self.assertIsNone(common.tree_block_until_ready(tree))
                if name in waits:
                    wait.assert_called_once_with(tree)
                else:
                    wait.assert_not_called()
                after = jax.tree_util.tree_leaves(tree)
                self.assertTrue(len(after) == len(before) and all(a is b for a, b in zip(after, before)))

    # ---------------------------------------------------- the uniform augmented frame
    def test_pad_safe_pinned_completion_dispatch(self):
        """The pad-safe completion: numpy in -> numpy out, jax in -> jax out, and it jits (masks closed over as host
        constants, the arrays traced) to pure jax equal to numpy to 1e-12, with junk rows and unselected columns
        exactly 0; a stack C = (2,) with a seed mask per element. A traced mask raises the actionable error."""
        self.addCleanup(_release_jax_programs)
        r = np.random.default_rng(7)
        rm = np.array([True, False, True, True, True, False, True])      # 5 real rows of 7
        pm = np.array([True, False, True])                               # 2 real pins of 3
        sm = np.array([[True, True, False], [False, True, True]])        # per element
        P = r.standard_normal((2, 7, 3))
        P[:, np.flatnonzero(rm)[:, None], np.flatnonzero(pm)[None, :]] = np.linalg.qr(r.standard_normal((2, 5, 2)))[0]
        S = r.standard_normal((2, 7, 3))
        out_np = linalg.pad_safe_pinned_completion(P, pm, S, sm, rm)
        self.assertTrue(common.is_numpy_ndarray(out_np))
        self.assert_eager_jax(linalg.pad_safe_pinned_completion, jnp.asarray(P), pm, jnp.asarray(S), sm, rm)
        out = jax.jit(lambda P_, S_: linalg.pad_safe_pinned_completion(P_, pm, S_, sm, rm))(jnp.asarray(P), jnp.asarray(S))
        self._leaves_all_jax(out)
        out = np.asarray(out)
        self.assertLessEqual(float(np.max(np.abs(out - out_np))), 1e-12)
        self.assertTrue(np.all(out[:, ~rm] == 0.0) and np.all(out[~sm[:, None, :].repeat(7, axis=1)] == 0.0))
        with self.assertRaisesRegex(ValueError, 'uniform masks must be concrete'):
            jax.jit(lambda m: linalg.pad_safe_pinned_completion(P, pm, S, sm, m))(jnp.asarray(rm))

    def test_frame_widths_dispatch(self):
        """Integers in, integers out (no arrays): the widths are host structure, usable as static shapes under jit."""
        for args in ((8, 5, 3), (np.int64(4), np.int64(6), np.int64(2))):
            with self.subTest(args=tuple(int(a) for a in args), numpy_ints=isinstance(args[0], np.integer)):
                widths = ufv_masking.ufv_frame_widths(*args)                      # (subTest labels must serialize)
                self.assertTrue(all(isinstance(w, (int, np.integer)) for w in widths))
                self.assertEqual(jax.jit(lambda: jnp.zeros(ufv_masking.ufv_frame_widths(*args)))().shape, widths)

    def test_uniform_empty_frame_dispatch(self):
        """The zero tensor's uniform frame, an array-free constructor: use_jax chooses the supercore type (numpy by
        default); the masks are host numpy either way; it jits (all arguments static) to jax supercores."""
        for C in ((), (2,)):
            with self.subTest(C=C):
                out_np = frames_as_data.ufv_empty_frame(STRUCT[0], None, C)
                self.assertTrue(all(common.is_numpy_ndarray(c) for c in out_np[:4]))
                out = frames_as_data.ufv_empty_frame(STRUCT[0], None, C, use_jax=True)
                self._leaves_all_jax(out[:4])
                self.assertTrue(all(common.is_numpy_ndarray(m) for m in out[5]))
                f = jax.jit(lambda: frames_as_data.ufv_empty_frame(STRUCT[0], None, C, True)[:4])
                jit_out = f()
                self._leaves_all_jax(jit_out)
                self.assertEqual([c.shape for c in jit_out], [c.shape for c in out_np[:4]])

    def test_uniform_augmented_frame_dispatch(self):
        """The uniform seeded start: numpy supercores in -> numpy out, jax in -> jax out, the masks host numpy either
        way; it jits (supercores traced, masks closed over, ranks static) to jax supercores equal to numpy to 1e-12,
        the old block bitwise and the junk exactly 0 (x64 on in this module): a gappy old frame with garbage, the zero
        tensor shared, and a stack C = (2,) with ranks varying per element. A traced mask raises the actionable
        error."""
        self.addCleanup(_release_jax_programs)
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'backend'))
        import _uniform_augmented_frame_testing as testing
        import t3toolbox.backend.algebra.fv_conversions as fvc
        rng = np.random.default_rng(8)
        np.random.seed(8)
        shape = (4, 5, 6)
        olds = [fvc.t3_orthogonal_representations(t3.TuckerTensorTrain.randn(shape, *ranks).data)[0]
                for ranks in (((2, 2, 2), (1, 2, 2, 1)), ((2, 3, 2), (1, 2, 3, 1)))]
        gappy = [testing.scatter_frame(rng, old, (4, 5, 5, 4, 6))[0] for old in olds]
        cases = {'gappy, garbage': (gappy[0], ((3, 3, 3), (1, 3, 3, 1)), None),
                 'zero, shared': (frames_as_data.ufv_empty_frame((5, 5, 6)), ((2, 2, 3), (1, 2, 3, 1)),
                                  (0, 0, 1)),
                 'C = (2,), per-element ranks': (testing.stack_frames(gappy), (np.array([[3, 3], [2, 3], [3, 3]]),
                                                                             np.array([[1, 1], [3, 3], [2, 3], [1, 1]])),
                                                 None)}
        for name, (old, target, sharing) in cases.items():
            blocks = dict(tucker_block=3, tt_block=3) if name == 'zero, shared' else {}
            with self.subTest(case=name):
                (F_np, split) = frames_as_data.ufv_augmented_frame(old, *target, sharing=sharing, **blocks)
                self.assertTrue(all(common.is_numpy_ndarray(a) for a in F_np[:4] + F_np[5]))
                jax_old = tuple(jnp.asarray(a) for a in old[:4]) + tuple(old[4:])
                F_e, _ = frames_as_data.ufv_augmented_frame(jax_old, *target, sharing=sharing, **blocks)
                self._leaves_all_jax(F_e[:4])
                self.assertTrue(all(common.is_numpy_ndarray(m) for m in F_e[5]))
                f = jax.jit(lambda sc: frames_as_data.ufv_augmented_frame(
                    tuple(sc) + tuple(old[4:]), *target, sharing=sharing, **blocks)[0][:4])
                F_j = f(jax_old[:4])
                self._leaves_all_jax(F_j)
                F_j = tuple(np.asarray(a) for a in F_j)
                for a, b in zip(F_j, F_np[:4]):
                    self.assertLessEqual(float(np.max(np.abs(a - b), initial=0.0)), 1e-12)
                Na, Rb = split                                           # the old block: the masked old frame, a copy
                self.assertTrue(np.array_equal(F_j[0][..., :Na, :], F_np[0][..., :Na, :]))
                self.assertTrue(all(np.array_equal(a[..., :Rb, :Na, :Rb], b[..., :Rb, :Na, :Rb])
                                    for a, b in zip(F_j[1:], F_np[1:4])))
        traced = lambda data: frames_as_data.ufv_augmented_frame(data, (3, 3, 3), (1, 3, 3, 1))[0][:4]
        with self.assertRaisesRegex(                  # the parse, at the first traced value that is due static
                TypeError, r'^ufv_augmented_frame: shape holds a traced value.*close over it'):
            jax.jit(traced)(gappy[0])

    def test_uniform_align_augmented_frame_dispatch(self):
        """The uniform step: numpy in -> numpy out, jax in -> jax out (the masks host numpy either way), and it jits --
        the public function with the masks closed over, and its kernel directly with the host data static (the
        whole-loop jit's path) -- to jax supercores equal to numpy (frames by the largest principal-angle sine per
        directed edge, movements, 1e-12; x64 on in this module): d = 3 truncating, the empty old
        frame shared, a stack C = (2,). A traced mask raises the actionable error."""
        self.addCleanup(_release_jax_programs)
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'backend'))
        import _augmented_frame_oracles as oracles
        import _uniform_augmented_frame_testing as testing
        import test_uniform_augmented_frame as uniform_tests
        to_jax = lambda data, n: tuple(jnp.asarray(a) for a in data[:n]) + tuple(data[n:])
        distance = lambda Fa, Fb: max(oracles.distances(oracles.dense_frames(testing.ragged(Fa)),
                                                        oracles.dense_frames(testing.ragged(Fb))).values())
        cases = {
            'd=3, truncating': (((4, 5, 4), ((1, 2, 1), (1, 1, 2, 1)), ((2, 3, 2), (1, 2, 2, 1))), {},
                                ((2, 2, 2), (1, 2, 2, 1))),
            'empty, shared': (((4, 4, 5), None, ((2, 2, 2), (1, 2, 2, 1))), {'zero_old': True, 'sharing': (0, 0, 1)},
                              None),
        }
        for name, (args, options, out) in cases.items():
            with self.subTest(case=name):
                _, _, _, _, frame, var, split = uniform_tests.step_case(*args, **options)
                kw = dict(sharing=options.get('sharing'))
                out = out or (None, None)
                F_np, mv_np = frames_as_data.utv_align_augmented_frame(frame, var, split, *out, **kw)
                self.assertTrue(all(common.is_numpy_ndarray(a) for a in F_np[:4] + F_np[5]))
                F_e, mv_e = frames_as_data.utv_align_augmented_frame(to_jax(frame, 4), to_jax(var, 2), split,
                                                                        *out, **kw)
                self._leaves_all_jax((F_e[:4], mv_e))
                self.assertTrue(all(common.is_numpy_ndarray(m) for m in F_e[5]))
                def traced(sc, vv):                                     # the masks closed over, the arrays traced
                    F, mv = frames_as_data.utv_align_augmented_frame(tuple(sc) + tuple(frame[4:]),
                                                                         tuple(vv) + tuple(var[2:]), split, *out, **kw)
                    return F[:4] + (mv,)
                F_j = jax.jit(traced)(to_jax(frame[:4], 4), to_jax(var[:2], 2))
                self._leaves_all_jax(F_j)
                for F_x, mv_x in ((F_e[:4], mv_e), (F_j[:4], F_j[4])):
                    F_x = tuple(np.asarray(a) for a in F_x) + tuple(F_np[4:])
                    self.assertLessEqual(distance(F_x, F_np), 1e-12)
                    self.assertLessEqual(abs(float(mv_x) - float(mv_np)), 1e-12)
        # the kernel under jit, its host data static (a hashable skeleton), as the uniform loop will call it
        _, _, _, _, frame, var, split = uniform_tests.step_case((4, 5, 4), ((1, 2, 1), (1, 1, 2, 1)),
                                                                ((2, 3, 2), (1, 2, 2, 1)))
        captured = {}
        kernel = uniform_augmented_frames._utv_align_kernel

        def capture(dynamic, skeleton, split_, update):
            captured.update(dynamic=dynamic, skeleton=skeleton, split=split_, update=update)
            return kernel(dynamic, skeleton, split_, update)
        with unittest.mock.patch.object(uniform_augmented_frames, '_utv_align_kernel', side_effect=capture):
            F_np, mv_np = frames_as_data.utv_align_augmented_frame(frame, var, split)
        hash(captured['skeleton'])
        out = jax.jit(kernel, static_argnums=(1, 2, 3))(tuple(jnp.asarray(a) for a in captured['dynamic']),
                                                        captured['skeleton'], captured['split'], captured['update'])
        self._leaves_all_jax(out)
        self.assertLessEqual(distance(tuple(np.asarray(a) for a in out[:4]) + tuple(F_np[4:]), F_np), 1e-12)
        self.assertLessEqual(abs(float(out[4]) - float(mv_np)), 1e-12)
        # a stack C = (2,): the stacked jitted step against the stacked numpy one, element by element
        elements = uniform_tests.TestStacks.ELEMENTS[:2]
        _, _, _, frame, var, out_ranks = uniform_tests.TestStacks().stacked_case(elements, (2,))
        F_np, mv_np = frames_as_data.utv_align_augmented_frame(frame, var, (4, 4), *out_ranks)
        g = jax.jit(lambda sc, vv: frames_as_data.utv_align_augmented_frame(
            tuple(sc) + tuple(frame[4:]), tuple(vv) + tuple(var[2:]), (4, 4), *out_ranks))
        F_j, mv_j = g(to_jax(frame[:4], 4), to_jax(var[:2], 2))
        self._leaves_all_jax((F_j[:4], mv_j))
        self.assertEqual(mv_j.shape, (2,))
        for e in range(2):
            self.assertLessEqual(distance(testing.element(tuple(np.asarray(a) for a in F_j[:4]) + tuple(F_np[4:]), e),
                                          testing.element(F_np, e)), 1e-12)
        self.assertLessEqual(float(np.max(np.abs(np.asarray(mv_j) - mv_np))), 1e-12)
        with self.assertRaisesRegex(                  # the parse, at the first traced value that is due static
                TypeError, r'^utv_align_augmented_frame: shape holds a traced value.*close over it'):
            jax.jit(lambda data: frames_as_data.utv_align_augmented_frame(data, var, (4, 4), *out_ranks)[1])(frame)

    def test_compact_frame_dispatch(self):
        """The compaction (gathers and a mask multiply, so bitwise across backends): numpy in -> numpy out, jax in ->
        jax out (masks host numpy), and it jits with the masks closed over; a stack C = (2,)."""
        self.addCleanup(_release_jax_programs)
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'backend'))
        import test_uniform_augmented_frame as uniform_tests
        import _uniform_augmented_frame_testing as testing
        frames = [uniform_tests.TestCompaction().padded(seed=s)[2] for s in (1, 2)]
        for name, frame in (('C = ()', frames[0]), ('C = (2,)', testing.stack_frames(frames))):
            with self.subTest(case=name):
                F_np = frames_as_data.ufv_compact_frame(frame, (5, 5, 5, 5))
                self.assertTrue(all(common.is_numpy_ndarray(a) for a in F_np[:4] + F_np[5]))
                jax_frame = tuple(jnp.asarray(a) for a in frame[:4]) + tuple(frame[4:])
                F_e = frames_as_data.ufv_compact_frame(jax_frame, (5, 5, 5, 5))
                self._leaves_all_jax(F_e[:4])
                self.assertTrue(all(common.is_numpy_ndarray(m) for m in F_e[5]))
                F_j = jax.jit(lambda sc: frames_as_data.ufv_compact_frame(
                    tuple(sc) + tuple(frame[4:]), (5, 5, 5, 5))[:4])(jax_frame[:4])
                self._leaves_all_jax(F_j)
                for F_x in (F_e[:4], F_j):
                    self.assertTrue(all(np.array_equal(np.asarray(a), b) for a, b in zip(F_x, F_np[:4])))

    def test_uniform_aligned_augmented_frame_dispatch(self):
        """The uniform loop at d = 2: numpy in -> numpy out, eagerly; jax in -> jax out, eagerly and under use_jit
        (the whole-loop jit); numpy in with use_jit converted, jax out. The masks host numpy, the movements one per
        pass, equal to numpy's (x64 on in this module)."""
        self.addCleanup(_release_jax_programs)
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'backend'))
        import test_uniform_augmented_frame as uniform_tests
        import t3toolbox.backend.algebra.utv_operations as utvo
        shape, target = (5, 6), ((3, 4), (1, 3, 1))
        _, _, uold, _, uhint, widths = uniform_tests.loop_case(shape, ((2, 2), (1, 2, 1)), target)
        project = project_onto
        kw = dict(max_passes=5, tol=0.0)
        F_np, mv_np = frames_as_data.ufv_aligned_augmented_frame(uold, *target, uhint.data, project, widths, **kw)
        self.assertTrue(all(common.is_numpy_ndarray(a) for a in F_np[:4] + F_np[5] + (mv_np,)))
        self.assertEqual(mv_np.shape, (5,))
        jax_old = tuple(jnp.asarray(a) for a in uold[:4]) + tuple(uold[4:])
        jax_hint = tuple(jnp.asarray(a) for a in uhint.data[:2]) + tuple(uhint.data[2:])
        for name, old, hint, use_jit in (('jax, eager', jax_old, jax_hint, False), ('jax, use_jit', jax_old, jax_hint, True),
                                         ('numpy, use_jit', uold, uhint.data, True)):
            with self.subTest(case=name):
                F, mv = frames_as_data.ufv_aligned_augmented_frame(old, *target, hint, project, widths,
                                                                       use_jit=use_jit, **kw)
                self._leaves_all_jax((F[:4], mv))
                self.assertTrue(all(common.is_numpy_ndarray(m) for m in F[5]))
                self.assertLessEqual(float(np.max(np.abs(np.asarray(mv) - mv_np))), 1e-10)
        for name, kw_short, target_short in (('zero passes', dict(max_passes=0), target),
                                             ('nothing to complete', dict(max_passes=5), ((2, 2), (1, 2, 1)))):
            with self.subTest(case='numpy, use_jit, ' + name):                 # the eager returns convert too
                F, _ = frames_as_data.ufv_aligned_augmented_frame(uold, *target_short, uhint.data, project, widths,
                                                                      use_jit=True, **kw_short)
                self._leaves_all_jax(F[:4])

    # ---------------------------------------------------- numerical smoke tests (jax == numpy)
    def test_jax_matches_numpy_smoke(self):
        # A few complex ops: jax must agree with numpy (guards subtle backend divergence).
        _p = bvf.t3_orthogonal_representations(self.x_np)
        frame_np, var_np = _p.frame, _p.centers
        v_np = bvf.T3Tangent(frame_np, var_np)
        ww_np = tuple(np.asarray(w) for w in self.ww)

        def close(a, b):
            a, b = np.asarray(a), np.asarray(b)
            self.assertLessEqual(norm(a - b), tol * max(1.0, norm(b)))

        x_other_np = self.x_other.to_numpy()
        for m in ('inplace_fused', 'swap'):                                   # t3m: jax == numpy (max-rank)
            close(self.x.t3m(self.x_other, method=m, max_tucker_ranks=2, max_tt_ranks=2, **(
                      {'oversample': 2} if m == 'swap' else {})).to_dense(),
                  self.x_np.t3m(x_other_np, method=m, max_tucker_ranks=2, max_tt_ranks=2, **(
                      {'oversample': 2} if m == 'swap' else {})).to_dense())
        close(self.x.to_dense(), self.x_np.to_dense())                       # TTT.to_dense
        close(self.v.to_dense(), v_np.to_dense())                            # Tangent.to_dense
        close(t3m.MANIFOLD.retract(self.p, self.v).to_dense(), t3m.MANIFOLD.retract(_p, v_np).to_dense())   # retract
        frame_one = self.v.frame.to_numpy()                                  # one frame, both backends
        v_one = bvf.T3Tangent(frame_one, self.v.to_numpy().coordinates)
        w_one = bvf.T3Tangent(frame_one, self.w.to_numpy().coordinates)
        close(self.v.coordinate_dot(self.w), v_one.coordinate_dot(w_one))    # inner (binary, shared frame)
        close(t3m.MANIFOLD.inner(self.v, self.w), t3m.MANIFOLD.inner(v_one, w_one))
        for a, b in zip(self.v.probe(self.ww), v_np.probe(ww_np)):           # probe
            close(a, b)


@unittest.skipUnless(HAS_JAX, "jax not available")
class TestAlignedLoopJit(unittest.TestCase):
    """The ragged alignment loop under ``use_jit=True`` (the plan's T6 eager = jit and T13 (a); here because x64 is on
    in this module). Frames are compared by the largest principal-angle sine per directed edge (the plan's measure):
    the step's gauge follows its SVD's, and a column's sign may differ between the jitted and the eager kernels."""

    def setUp(self):
        self.addCleanup(_release_jax_programs)

    # shape, old ranks (None: the zero tensor), target ranks, sharing, oversampling, alternate, tol -- T6's cases,
    # capped at 12 passes: oversampled and truncating passes, pairs, the final ('D', 'L') (12 = 3 + 4 pairs + 1 and
    # 1 + 5 pairs + 1), early stops (d = 4 at 9 and the simultaneous one at 8, both at tol 0.1)
    CASES = {
        'two-colour, p=0':   ((4, 5, 4), ((2, 2, 2), (1, 2, 2, 1)), ((3, 4, 3), (1, 3, 3, 1)), None, 0, True, 0.05),
        'two-colour, p=5':   ((4, 5, 4), ((2, 2, 2), (1, 2, 2, 1)), ((3, 4, 3), (1, 3, 3, 1)), None, 5, True, 0.05),
        'simultaneous, p=5': ((4, 5, 4), ((2, 2, 2), (1, 2, 2, 1)), ((3, 4, 3), (1, 3, 3, 1)), None, 5, False, 0.1),
        'two-colour, d=4':   ((4, 5, 4, 3), ((2, 2, 2, 2), (1, 2, 2, 2, 1)), ((3, 3, 3, 2), (1, 3, 3, 2, 1)), None, 5,
                              True, 0.1),
        'empty old frame':   ((4, 5, 4), None, ((2, 3, 2), (1, 2, 2, 1)), None, 5, True, 0.05),
        'sharing':           ((4, 4, 5), ((2, 2, 2), (1, 2, 2, 1)), ((3, 3, 3), (1, 3, 3, 1)), (0, 0, 1), 0, True, 0.05),
    }

    @staticmethod
    def case(shape, old_ranks, sharing=None, seed=7):
        """(the old frame, a generic dense hint): a random point at old_ranks (shared under ``sharing``) or the zero
        tensor."""
        np.random.seed(seed)
        if old_ranks is None:
            old = augmented_frames.fv_empty_frame(shape)
        else:
            x = t3.TuckerTensorTrain.randn(shape, *old_ranks)
            if sharing is not None:
                x = x.share(sharing, max_tucker_ranks=old_ranks[0], max_tt_ranks=old_ranks[1])
            old = bvf.t3_orthogonal_representations(x).frame.data
        return old, np.random.default_rng(seed).standard_normal(shape)

    def test_eager_equals_jit(self):
        """numpy eager vs use_jit=True on jax inputs (and, for one case, on numpy inputs, converted): the same passes;
        frames to 1e-12; movements to 1e-10; every leaf of the jitted frame jax, the movements floats."""
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'backend'))
        import _augmented_frame_oracles as oracles
        project = tops.tv_project_dense_onto_tangent_space
        to_jax = lambda tree: jax.tree_util.tree_map(jnp.asarray, tree)
        lengths = {}
        for name, (shape, old_ranks, target, sharing, p, alternate, tol) in self.CASES.items():
            old, S = self.case(shape, old_ranks, sharing)
            kw = dict(sharing=sharing, oversampling=p, max_passes=12, alternate=alternate, tol=tol)
            F, movements = augmented_frames.fv_aligned_augmented_frame(old, *target, S, project, **kw)
            lengths[name] = len(movements)
            inputs = [('jax', to_jax(old), jnp.asarray(S))] + ([('numpy', old, S)] if name == 'sharing' else [])
            for kind, old_in, S_in in inputs:
                with self.subTest(case=name, inputs=kind):
                    F_j, movements_j = augmented_frames.fv_aligned_augmented_frame(old_in, *target, S_in, project,
                                                                             use_jit=True, **kw)
                    self.assertEqual(len(movements_j), len(movements))
                    self.assertTrue(all(common.is_jax_ndarray(c) for c in jax.tree_util.tree_leaves(F_j)))
                    self.assertTrue(all(type(m) is float for m in movements_j))
                    F_j = tuple(tuple(np.asarray(c) for c in cores) for cores in F_j)
                    self.assertLessEqual(max(oracles.distances(oracles.dense_frames(F_j),
                                                               oracles.dense_frames(F)).values()), 1e-12)
                    self.assertLessEqual(max(abs(float(a) - float(b)) for a, b in zip(movements_j, movements)), 1e-10)
        self.assertEqual((lengths['two-colour, p=5'], lengths['two-colour, p=0']), (12, 12))    # the final ('D', 'L')
        self.assertEqual((lengths['two-colour, d=4'], lengths['simultaneous, p=5']), (9, 8))    # early stops

    def test_the_step_is_chosen_by_use_jit(self):
        """use_jit=True takes the memoized jitted step (static: the old ranks, the output ranks, sharing, update) on jax
        inputs and on numpy ones, converted to jax; without use_jit the step runs eagerly and nothing is jitted."""
        old, _ = self.case((3, 4), ((1, 1), (1, 1, 1)))
        seen = []

        def fake_step(frame, coordinates, *args):
            seen.append((args[5], common.is_jax_ndarray(frame[0][0])))
            return frame, np.zeros(())
        for inputs, use_jit in (('jax', True), ('numpy', True), ('jax', False), ('numpy', False)):
            with self.subTest(inputs=inputs, use_jit=use_jit):
                seen.clear()
                frame = jax.tree_util.tree_map(jnp.asarray, old) if inputs == 'jax' else old
                with unittest.mock.patch.object(augmented_frames, 'tv_align_augmented_frame', side_effect=fake_step) as step, \
                        unittest.mock.patch.object(augmented_frames, '_jitted', return_value=fake_step) as wrap:
                    augmented_frames.fv_aligned_augmented_frame(frame, (2, 2), (1, 2, 1), None, lambda F, h: None,
                                                          max_passes=4, tol=0.0, use_jit=use_jit)
                on_jax = use_jit or inputs == 'jax'
                self.assertEqual(seen, [(u, on_jax) for u in (('D', 'U', 'L', 'R'),) * 3 + (('D', 'L'),)])
                if use_jit:
                    wrap.assert_called_once_with(step, augmented_frames._STEP_STATICS)
                else:
                    wrap.assert_not_called()

    def test_compile_count(self):
        """T13 (a): a 10-pass jitted run (p = 5, so all four kinds of pass) compiles at most four step programs -- the
        oversampled all-store, the truncating all-store, ('D', 'L'), ('U', 'R') -- and a second run at the same
        structure, other values, compiles none. A structure no other test uses, so the count is this run's. The wrapper
        is memoized (one object), the house ``_jitted`` contract; jax 0.10 would share the programs across wrappers
        anyway."""
        step = augmented_frames._jitted(augmented_frames.tv_align_augmented_frame, augmented_frames._STEP_STATICS)
        self.assertIs(augmented_frames._jitted(augmented_frames.tv_align_augmented_frame, augmented_frames._STEP_STATICS), step)
        if not hasattr(step, '_cache_size'):
            self.skipTest("this jax has no jit _cache_size()")
        shape, old_ranks, target = (3, 4, 5), ((1, 2, 2), (1, 1, 2, 1)), ((2, 3, 3), (1, 2, 3, 1))
        project = tops.tv_project_dense_onto_tangent_space
        counts = []
        for seed in (11, 12):
            old, S = self.case(shape, old_ranks, seed=seed)
            before = step._cache_size()
            _, movements = augmented_frames.fv_aligned_augmented_frame(jax.tree_util.tree_map(jnp.asarray, old), *target,
                                                                 jnp.asarray(S), project, max_passes=10, tol=0.0,
                                                                 use_jit=True)
            self.assertEqual(len(movements), 10)
            counts.append(step._cache_size() - before)
        self.assertLessEqual(counts[0], 4)
        self.assertGreater(counts[0], 0)
        self.assertEqual(counts[1], 0)


@unittest.skipUnless(HAS_JAX, "jax not available")
class TestUniformAlignedLoopJit(unittest.TestCase):
    """The uniform loop under use_jit=True, the WHOLE loop one jax.jit (the plan's T12 eager = jit and T13 (b, c); here
    because x64 is on in this module). Frames are compared by the largest principal-angle sine per directed edge."""

    def setUp(self):
        self.addCleanup(_release_jax_programs)

    def test_eager_equals_jit(self):
        """T12's cases, plus the odd remainder's final ('D', 'L') (tol 0, cap 10: 2 + 1 + 3 pairs + 1): the numpy
        (eager) loop and the jitted loop run the same passes, frames to 1e-12, movements to 1e-10; early stops included
        (the defaults stop at 9)."""
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'backend'))
        import test_uniform_augmented_frame as uniform_tests
        import _uniform_augmented_frame_testing as testing
        import t3toolbox.backend.algebra.utv_operations as utvo
        project = project_onto
        cases = dict(uniform_tests.TestLoopAgainstRagged.CASES)
        cases['the final DL'] = cases['defaults'][:4] + ({'tol': 0.0},)
        lengths = {}
        for name, (shape, old_ranks, target, sharing, kw) in cases.items():
            with self.subTest(case=name):
                _, _, uold, _, uhint, widths = uniform_tests.loop_case(shape, old_ranks, target, sharing)
                F, mv = frames_as_data.ufv_aligned_augmented_frame(uold, *target, uhint.data, project, widths,
                                                                       sharing=sharing, **kw)
                F_j, mv_j = frames_as_data.ufv_aligned_augmented_frame(uold, *target, uhint.data, project, widths,
                                                                           sharing=sharing, use_jit=True, **kw)
                mv_j = np.asarray(mv_j)
                lengths[name] = len(mv)
                self.assertEqual(mv_j.shape, mv.shape)
                self.assertLessEqual(float(np.max(np.abs(mv_j - mv))), 1e-10)
                F_j = tuple(np.asarray(a) for a in F_j[:4]) + tuple(F_j[4:])
                self.assertLessEqual(uniform_tests.frame_distance(testing.ragged(F_j), testing.ragged(F)), 1e-12)
        self.assertEqual((lengths['defaults'], lengths['the final DL']), (9, 10))

    def test_compile_count(self):
        """T13 (b): the whole-loop jit compiles ONCE per structure; another run at that structure -- other values
        (the old frame negated, so the same masks: the masks ARE the structure), another tol (traced), another hint of
        the same shapes -- compiles nothing; another max_passes (static) one more. A structure no other test uses
        (d = 3)."""
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'backend'))
        import test_uniform_augmented_frame as uniform_tests
        import t3toolbox.backend.algebra.utv_operations as utvo
        loop = augmented_frames._jitted(uniform_augmented_frames._ufv_aligned_loop_kernel, (2, 3, 4, 5))
        if not hasattr(loop, '_cache_size'):
            self.skipTest("this jax has no jit _cache_size()")
        shape, old_ranks, target = (4, 5, 3), ((1, 2, 2), (1, 1, 2, 1)), ((2, 3, 3), (1, 2, 3, 1))
        _, _, uold, _, uhint, widths = uniform_tests.loop_case(shape, old_ranks, target, seed=1)
        other_values = tuple(-a for a in uold[:4]) + tuple(uold[4:])      # the same masks (the structure)
        other_hint = uniform_tests.uniform_hint(uniform_tests.full_rank_hint(shape, 9), uold)
        counts = []
        for old, hint, tol, max_passes in ((uold, uhint, 0.05, 6), (other_values, other_hint, 1e-3, 6),
                                           (uold, uhint, 0.05, 7)):
            before = loop._cache_size()
            frames_as_data.ufv_aligned_augmented_frame(old, *target, hint.data,
                                                           project_onto, widths, tol=tol,
                                                           max_passes=max_passes, use_jit=True)
            counts.append(loop._cache_size() - before)
        self.assertEqual(counts, [1, 0, 1])

    def test_eager_jax_compiles_nothing_twice(self):
        """T13 (c): use_jit=False on jax inputs runs every scan body and kernel eagerly; a second run at the same
        structure (other values) issues no backend compilation (module-level bodies, jax's per-operation caches)."""
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'backend'))
        import test_uniform_augmented_frame as uniform_tests
        import t3toolbox.backend.algebra.utv_operations as utvo
        import jax.monitoring as monitoring
        if not hasattr(monitoring, 'unregister_event_duration_listener'):        # the CI floor (jax 0.4.30) lacks it
            self.skipTest('jax %s: jax.monitoring cannot unregister a listener' % jax.__version__)
        shape, old_ranks, target = (4, 5, 4), ((2, 2, 2), (1, 2, 2, 1)), ((3, 4, 3), (1, 3, 3, 1))
        compiles = []
        listener = lambda name, secs, **kw: compiles.append(name) if name.endswith('backend_compile_duration') else None
        counts = []
        monitoring.register_event_duration_secs_listener(listener)
        try:
            for seed in (1, 2):
                _, _, uold, _, uhint, widths = uniform_tests.loop_case(shape, old_ranks, target, seed=seed)
                old = tuple(jnp.asarray(a) for a in uold[:4]) + tuple(uold[4:])
                hint = tuple(jnp.asarray(a) for a in uhint.data[:2]) + tuple(uhint.data[2:])
                compiles.clear()
                frames_as_data.ufv_aligned_augmented_frame(old, *target, hint,
                                                               project_onto, widths,
                                                               max_passes=5, tol=0.0)
                counts.append(len(compiles))
        finally:
            monitoring.unregister_event_duration_listener(listener)
        self.assertGreater(counts[0], 0)
        self.assertEqual(counts[1], 0)


@unittest.skipUnless(HAS_JAX, "jax not available")
class TestAugmentedStartSeam(unittest.TestCase):
    """The augmented start's dispatch (T16) and T14 (i): ``fitting.augmented_start`` takes numpy and jax in and gives the
    same out; its ``use_jit`` (the ragged jitted step, the uniform whole-loop jit, the misfit gradient inside it) equals
    the eager run (x64 on in this module)."""

    TARGET = ((3, 3, 3), (1, 3, 3, 1))

    def setUp(self):
        self.addCleanup(_release_jax_programs)

    @staticmethod
    def case(layer, shape=(4, 5, 4), M=40):
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'backend'))
        import test_augmented_start as seam
        return seam.fit_case(layer, shape=shape, old=((2, 2, 2), (1, 2, 2, 1)), target=((3, 3, 3), (1, 3, 3, 1)), M=M)

    def test_augmented_start(self):
        """numpy in -> numpy out, jax in -> jax out (eagerly and under use_jit, and numpy in under use_jit converted),
        the same movements; a start the geometry's frame check accepts."""
        to_jax = lambda tree: jax.tree_util.tree_map(jnp.asarray, tree)
        for layer in ('ragged', 'uniform'):
            with self.subTest(layer=layer):
                setup, old, _, _ = self.case(layer)
                problem, x = setup.problem, setup.x0_cores
                arrays = (lambda F: F) if layer == 'ragged' else (lambda F: F[:4])
                (F_np, C_np), m_np, _ = problem.augmented_start(old, *self.TARGET, max_passes=2, tol=0.0)
                self.assertTrue(all(common.is_numpy_ndarray(a) for a in jax.tree_util.tree_leaves((arrays(F_np), C_np))))
                problem.geom.require_frame_structure(x, F_np)
                jold = to_jax(old) if layer == 'ragged' else tuple(jnp.asarray(a) for a in old[:2]) + tuple(old[2:])
                jproblem = problem.with_(batch=bopt._prepare_jit_inputs(True, x, problem.batch)[1])
                for name, old_in, use_jit in (('jax', jold, False), ('jax, use_jit', jold, True),
                                              ('numpy, use_jit', old, True)):
                    with self.subTest(case=name):
                        (F, C), m, seconds = jproblem.augmented_start(old_in, *self.TARGET, max_passes=2, tol=0.0,
                                                                   use_jit=use_jit)
                        self._leaves((arrays(F), C))
                        problem.geom.require_frame_structure(to_jax(x), F)
                        self.assertEqual(len(m), len(m_np))
                        self.assertLessEqual(max(abs(a - b) for a, b in zip(m, m_np)), 1e-10)
                        self.assertTrue(type(seconds) is float and seconds > 0.0)

    def _leaves(self, tree):
        for leaf in jax.tree_util.tree_leaves(tree):
            self.assertTrue(common.is_jax_ndarray(leaf), 'a numpy leaf: %s' % type(leaf))

    def test_uniform_use_jit_runs_the_alignment_jitted(self):
        """T14 (i): on the uniform layer, the augmented start with use_jit=True (the whole loop one program, the misfit
        gradient inside it) equals use_jit=False: the same passes and the frame (the plan's frame measure), from the old
        point and from the zero tensor."""
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'backend'))
        import test_augmented_start as seam
        setup, old, _, _ = self.case('uniform')
        zero = seam.padded_like(setup.x0_cores, t3.TuckerTensorTrain.zeros((4, 5, 4), (0, 0, 0), (1, 0, 0, 1))).data
        for name, x_old in (('the old point', old), ('the zero tensor', zero)):
            with self.subTest(old=name):
                (F_e, _), m_e, _ = setup.problem.augmented_start(x_old, *self.TARGET)
                (F_j, _), m_j, _ = setup.problem.augmented_start(x_old, *self.TARGET, use_jit=True)
                self.assertEqual(len(m_j), len(m_e))
                self.assertTrue(common.is_jax_ndarray(F_j[0]))
                self.assertLessEqual(seam.frame_distance(seam.ragged_view('uniform', F_j),
                                                         seam.ragged_view('uniform', F_e)), 1e-12)


@unittest.skipUnless(HAS_JAX, "jax not available")
class TestNewtonTiming(unittest.TestCase):
    """The Newton timing plan's jax rows (x64 on in this module): T2 and T3 on eager jax and under use_jit (the records
    tile the run; timing changes no number), T5 (the compile wait per phase where jax.monitoring can unregister a
    listener, else None -- the floor's jax 0.4.30; the listener is unregistered when a callback raises) and T6
    (timing adds no compiled program: CG's and the uniform whole-loop alignment's program caches are those of the
    untimed run)."""

    def setUp(self):
        self.addCleanup(_release_jax_programs)

    @staticmethod
    def jax_case(layer):
        """(problem, x0, old) on jax: TestAugmentedStartSeam's level, moved to jax as use_jit would."""
        setup, old, _, _ = TestAugmentedStartSeam.case(layer)
        x0, problem = bopt._prepare_jit_inputs(True, setup.x0_cores, setup.problem)
        if layer == 'ragged':
            old = jax.tree_util.tree_map(jnp.asarray, old)
        else:                                                               # the supercores; host shape and masks
            old = tuple(jnp.asarray(a) for a in old[:2]) + tuple(old[2:])
        return problem, x0, old

    @staticmethod
    def listening():
        import jax.monitoring as monitoring
        return hasattr(monitoring, 'unregister_event_duration_listener')    # jax 0.4.30 (the CI floor) cannot

    @staticmethod
    def listeners():
        import jax._src.monitoring as monitoring
        return len(monitoring.get_event_duration_listeners())

    def timed(self, problem, x0, **kw):
        seen = []
        out = problem.newton_cg(x0, timing=True, callback=seen.append, **kw)
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'backend'))
        import test_optimizers as optimizer_tests
        optimizer_tests.check_timing(self, out[1], seen, compiled=self.listening())
        return out, seen, optimizer_tests.untimed

    def test_eager_jax(self):
        """Eager jax (ragged, line search): the records tile the run, timing changes no number, and the listener count
        is back to its baseline after a timed run, and after one whose callback raises."""
        problem, x0, _ = self.jax_case('ragged')
        before = self.listeners()
        (x, stats), seen, untimed = self.timed(problem, x0, max_newton=2)
        self.assertEqual(self.listeners(), before)
        self.assertTrue(common.is_jax_ndarray(x[0][0]))
        self.assertEqual(untimed((x, stats)), untimed(problem.newton_cg(x0, max_newton=2)))

        def raising(info):
            raise RuntimeError('a failing callback')
        with self.assertRaisesRegex(RuntimeError, 'a failing callback'):
            problem.newton_cg(x0, max_newton=1, timing=True, callback=raising)
        self.assertEqual(self.listeners(), before)

    def check_no_new_program(self, problem, x0, layer, **kw):
        """T6 + T3 at one structure on empty program caches: an untimed run, then a timed one that compiles no new
        program (CG's cache keeps its size) and has no CG compile on any row; the two runs bitwise equal
        (stats['timing'] and wall_time aside). Returns the timed run's rows."""
        cg = bopt._jitted(bopt._cg_core, (4,))
        _release_jax_programs()
        off = problem.newton_cg(x0, use_jit=True, **kw)
        size = cg._cache_size()
        self.assertGreater(size, 0, 'the untimed run did not use this CG program')
        on, seen, untimed = self.timed(problem, x0, use_jit=True, **kw)
        self.assertEqual(cg._cache_size(), size, 'timing=True compiled another program')
        if self.listening():
            self.assertTrue(all(i.timing.compile_seconds.cg in (None, 0.0) for i in seen))
        self.assertEqual(untimed(on), untimed(off))
        return seen

    def test_use_jit_ragged(self):
        """use_jit, ragged: a timed run on empty program caches has CG's compile in row 0 (T5; None where the listener
        is unavailable), and equals the untimed run; then T6 + T3 (check_no_new_program)."""
        if not hasattr(bopt._jitted(bopt._cg_core, (4,)), '_cache_size'):
            self.skipTest("this jax has no jit _cache_size()")
        problem, x0, _ = self.jax_case('ragged')
        _release_jax_programs()
        first, seen, untimed = self.timed(problem, x0, max_newton=3, use_jit=True)
        if self.listening():
            self.assertGreater(seen[0].timing.compile_seconds.cg, 0.0)
            self.assertGreater(first[1]['timing']['compile']['cg'], 0.0)
        else:
            self.assertIsNone(seen[0].timing.compile_seconds)
            self.assertIsNone(first[1]['timing']['compile'])
        self.check_no_new_program(problem, x0, 'ragged', max_newton=3)
        self.assertEqual(untimed(first), untimed(problem.newton_cg(x0, max_newton=3, use_jit=True)))

    def test_use_jit_uniform_padded(self):
        """use_jit, uniform, from an augmented start (computed before the run, under its own use_jit): T6 + T3
        (check_no_new_program)."""
        if not hasattr(bopt._jitted(bopt._cg_core, (4,)), '_cache_size'):
            self.skipTest("this jax has no jit _cache_size()")
        problem, x0, old = self.jax_case('uniform')
        start, _, _ = problem.augmented_start(old, *TestAugmentedStartSeam.TARGET, use_jit=True)
        self.check_no_new_program(problem, x0, 'uniform', max_newton=3, start_base_point=start)


@unittest.skipUnless(HAS_JAX, "jax not available")
class TestPlanUnderJit(unittest.TestCase):
    """A fit on a chunked batch under a plan, on jax: the numbers are numpy's (whose test is ``tests/test_plan.py``), an
    equal plan compiles nothing new, another plan does."""

    def setUp(self):
        np.random.seed(0)
        self.addCleanup(_release_jax_programs)

    @staticmethod
    def case(layer):
        import test_plan as tp
        batch, x = tp.on_layer(layer, tp.batch_of('probe', 30, tp.point(), noise=0.05), tp.point())
        return batch.chunked(8), x                                       # W = (4, 8), two padded

    @staticmethod
    def programs(fn, static_argnums):
        jitted = bopt._jitted(fn, static_argnums)
        return jitted._cache_size() if hasattr(jitted, '_cache_size') else None

    def check_compiles(self, cached, run):
        """``run(plan)``: a new program for a first plan, none for an equal one, one more for another plan."""
        _release_jax_programs()
        run(bfit.Plan(chunk_ndim=1))
        first = cached()
        if first is None:
            self.skipTest('this jax has no jit _cache_size()')
        self.assertEqual(first, 1)
        run(bfit.Plan(chunk_ndim=1))
        self.assertEqual(cached(), 1, 'an equal plan compiled again')
        run(bfit.Plan(chunk_ndim=2))
        self.assertEqual(cached(), 2, 'another plan was given the first plan\'s program')

    def test_newton_cg(self):
        for layer in ('ragged', 'uniform'):
            batch, x = self.case(layer)
            run = lambda plan, **kw: topt.newton_cg(t3m.MANIFOLD, batch, x, max_newton=2, hessian='exact', plan=plan, **kw)
            with self.subTest(layer=layer):
                got, stats = run(bfit.Plan(chunk_ndim=1), use_jit=True)
                want, expected = run(None)
                self.assertTrue(common.is_jax_ndarray(got.data[0][0]))
                self.assertLess(norm(np.asarray(got.to_dense()) - want.to_dense()), 1e-8 * norm(want.to_dense()))
                self.assertLess(norm(np.subtract(stats['losses'], expected['losses'])), 1e-8 * norm(expected['losses']))
                self.check_compiles(lambda: self.programs(bopt._cg_core, (4,)), lambda plan: run(plan, use_jit=True))

    def test_a_plan_that_is_not_compiled(self):
        """``Plan(compiled=)`` reaches the engine from a fit on jax: with ``False`` no query makes a program."""
        import test_plan as tp
        import t3toolbox.backend.sampling.sampling_variables as sv
        batch, x = tp.batch_of('apply', 30, tp.point(), noise=0.05), tp.point()
        run = lambda batch, x, plan: topt.newton_cg(t3m.MANIFOLD, batch, x, max_newton=1, plan=plan)[0].to_dense()
        want = run(batch, x, None)
        on_jax = dc.replace(batch, sample=tuple(map(jnp.asarray, batch.sample)), y=jnp.asarray(batch.y))
        for compiled in (True, False):
            with self.subTest(compiled=compiled):
                with unittest.mock.patch.object(sv, '_program_in_sequence', wraps=sv._program_in_sequence) as program:
                    got = run(on_jax, x.to_jax(), bfit.Plan(compiled=compiled))
                self.assertEqual(program.call_count > 0, compiled)
                self.assertLess(norm(np.asarray(got) - want), 1e-8 * norm(want))

    def test_all_settings_together(self):
        """Every setting away from its default, eager and under ``use_jit``: the steps of the plain numpy fit."""
        import test_plan as tp
        for layer in ('ragged', 'uniform'):
            batch, x = self.case(layer)
            run = lambda b, x, plan, **kw: topt.newton_cg(t3m.MANIFOLD, b, x, max_newton=2, hessian='exact', plan=plan, **kw)[0]
            want = run(batch, x, None).to_dense()
            on_jax = jax.tree_util.tree_map(jnp.asarray, (batch, x))
            for use_jit in (False, True):
                with self.subTest(layer=layer, use_jit=use_jit):
                    got = run(*on_jax, tp.all_settings(), use_jit=use_jit)
                    self.assertTrue(common.is_jax_ndarray(got.data[0][0]))
                    self.assertLess(norm(np.asarray(got.to_dense()) - want), 1e-8 * norm(want))

    def test_the_stochastic_steps(self):
        batch, x = self.case('uniform')
        for optimizer, geometry in ((topt.mc_sgd, t3m.MANIFOLD), (topt.adam, t3m.COREWISE)):
            draw = lambda rng: (batch.take(rng.integers(0, 32, 12)).chunked(4), 32 / 12)
            run = lambda plan, **kw: optimizer(geometry, batch, x, np.random.default_rng(0), 12, draw=draw, max_iter=2,
                                               plan=plan, **kw)
            with self.subTest(optimizer=optimizer.__name__):
                got, want = run(bfit.Plan(chunk_ndim=1), use_jit=True)[0].to_dense(), run(None)[0].to_dense()
                self.assertLess(norm(np.asarray(got) - want), 1e-8 * norm(want))

    def test_the_stochastic_steps_compile_once_per_plan(self):
        batch, x = self.case('uniform')
        for optimizer, geometry, step in ((topt.mc_sgd, t3m.MANIFOLD, bopt._mc_sgd_step), (topt.adam, t3m.COREWISE, bopt._adam_step)):
            with self.subTest(optimizer=optimizer.__name__):
                self.check_compiles(lambda: self.programs(step, (0, 1, 2)), lambda plan: optimizer(
                    geometry, batch, x, np.random.default_rng(0), 12, max_iter=2, use_jit=True, plan=plan))

    def test_a_model_through_jit(self):
        """The plan is static under a model's treedef: it survives ``jit``, and another plan is another program."""
        batch, x = self.case('ragged')
        batch, x = jax.tree_util.tree_map(jnp.asarray, (batch, x))
        traced = []

        @jax.jit
        def hvp(model, p):
            traced.append(model.backend.plan)
            return model.hessian(p)
        plans = [bfit.Plan(chunk_ndim=1), bfit.Plan(chunk_ndim=1), None]
        models = [fitting.local_model(t3m.MANIFOLD, batch, x, plan=plan) for plan in plans]
        p = t3m.MANIFOLD.randn(models[0].frame)
        results = [hvp(model, bvf.T3Tangent(model.frame, p.coordinates)) for model in models]
        self.assertEqual(traced, [bfit.Plan(chunk_ndim=1), bfit.Plan()])
        for got in results[1:]:
            for a, b in zip(*(jax.tree_util.tree_leaves(r.coordinates) for r in (got, results[0]))):
                self.assertLess(norm(np.asarray(a - b)), 1e-11 * norm(np.asarray(b)))

    def test_chunked(self):
        """A jax batch in chunks is jax, on both layouts and the three kinds, eager and under ``jit``, and is numpy's."""
        import test_plan as tp
        for kind in tp.KINDS:
            for layer in tp.LAYERS:
                batch, _ = tp.on_layer(layer, tp.batch_of(kind, tp.samples(kind, 11, 4), tp.point()), tp.point())
                on_jax = jax.tree_util.tree_map(jnp.asarray, batch)
                want = jax.tree_util.tree_leaves(batch.chunked(4))
                for how, chunked in (('eager', lambda b: b.chunked(4)), ('jit', jax.jit(lambda b: b.chunked(4)))):
                    with self.subTest(kind=kind, layer=layer, how=how):
                        got = jax.tree_util.tree_leaves(chunked(on_jax))
                        self.assertTrue(all(common.is_jax_ndarray(a) for a in got))
                        self.assertEqual([(a.shape, a.dtype) for a in got], [(a.shape, a.dtype) for a in want])
                        self.assertTrue(all(np.array_equal(a, b) for a, b in zip(got, want)))

    def test_augmented_start(self):
        """Under ``use_jit`` the uniform loop is one program, whose queries run under the plan too."""
        import functools
        import t3toolbox.backend.sampling.sampling_variables as sv
        real, received = sv.sampling_variables, []

        def recording(*args, **kwargs):
            if 'chunk_ndim' in kwargs:                       # a query's call, not the engine's own on a slice
                received.append(kwargs['chunk_ndim'])
            return real(*args, **kwargs)
        for layer in ('ragged', 'uniform'):
            batch, x = jax.tree_util.tree_map(jnp.asarray, self.case(layer))
            x = x if layer == 'ragged' else x.widened(n=4, r=3)                  # room for the target ranks
            with self.subTest(layer=layer):
                run = lambda plan: fitting.augmented_start(t3m.MANIFOLD, batch, x, (3, 4, 3), (1, 3, 3, 1), max_passes=2,
                                                           use_jit=True, plan=plan)[1]
                with unittest.mock.patch.object(sv, 'sampling_variables', functools.wraps(real)(recording)):
                    received.clear()
                    got = run(bfit.Plan(chunk_ndim=1))
                self.assertEqual(set(received), {1})
                self.assertLess(norm(np.subtract(got, run(None))), 1e-8)


_COMPILED = []                                    # jax's backend compiles so far, once a test below listens


def _count_compiles(run):
    """``(the programs jax compiled during run(), its value)``. The listener stays registered: jax 0.4.30 cannot remove one."""
    if not _COMPILED:
        _COMPILED.append('listening')
        jax.monitoring.register_event_duration_secs_listener(
            lambda event, seconds, **kw: _COMPILED.append(event) if 'backend_compile' in event else None)
    before = len(_COMPILED)
    value = run()
    return len(_COMPILED) - before, value


@unittest.skipUnless(HAS_JAX, "jax not available")
class TestNewtonStepInPrograms(unittest.TestCase):
    """``newton_cg(use_jit=True)`` runs each part of a step as one compiled program (``Plan(compiled=True)``): a second run at one
    structure compiles nothing, ``compiled=False`` compiles many more, and the numbers are the numpy fit's."""

    def setUp(self):
        np.random.seed(0)
        self.addCleanup(_release_jax_programs)

    @staticmethod
    def case(layer, shape=(4, 5, 6), sharing=None):
        """A fit to noisy applies along lines, and its start, on numpy."""
        import test_plan as tp
        target, x = (tp.point(shape, ((2, 2, 2), (1, 2, 2, 1))) for _ in range(2))
        if sharing is not None:
            x = t3.TuckerTensorTrain(*_tied(x.data, sharing))
        return tp.on_layer(layer, tp.batch_of('apply', 40, target, noise=0.05), x)

    def assert_same_run(self, got, want, rtol):
        (x, stats), (y, expected) = got, want
        x, y = np.asarray(x.to_dense()), np.asarray(y.to_dense())
        self.assertLess(norm(x - y), rtol * norm(y))
        self.assertLess(norm(np.subtract(stats['losses'], expected['losses'])), rtol * norm(expected['losses']))

    def test_a_second_run_compiles_nothing(self):
        for layer in ('ragged', 'uniform'):
            batch, x = self.case(layer)
            for name, geometry in (('manifold', t3m.MANIFOLD), ('corewise', t3m.COREWISE)):
                run = lambda compiled=True: topt.newton_cg(geometry, batch, x.to_jax(), max_newton=3, use_jit=True,
                                                           plan=bfit.Plan(compiled=compiled))
                with self.subTest(layer=layer, geometry=name):
                    _release_jax_programs()
                    first, result = _count_compiles(run)
                    self.assertGreater(first, 0)
                    self.assertEqual(_count_compiles(run)[0], 0)
                    _release_jax_programs()
                    by_operation, other = _count_compiles(lambda: run(compiled=False))
                    self.assertLess(first, by_operation / 2)
                    self.assert_same_run(result, other, 1e-9)

    def test_the_steps_are_the_numpy_fits(self):
        """Every geometry on both layers, over the three Hessian modes, the two step controls, a regularizer, the clock and a
        given start. The callback finds the model's masks on the host."""
        labels, equal = ('a', 'b', 'a'), (5, 4, 5)
        reg = bopt.IdentityRegularizer(1e-3)
        cases = (('manifold', t3m.MANIFOLD, None, dict(regularizer=reg, timing=True)),
                 ('manifold, exact, a start', t3m.MANIFOLD, None, dict(hessian='exact', curvature_damping=1e-5, start=True)),
                 ('shared manifold, exact', t3m.shared(t3m.MANIFOLD, labels), labels, dict(hessian='exact', regularizer=reg)),
                 ('shared manifold, switch', t3m.shared(t3m.MANIFOLD, labels), labels, dict(hessian='switch', switch_track='all')),
                 ('corewise, exact', t3m.COREWISE, None, dict(hessian='exact', timing=True)),
                 ('shared corewise', t3m.shared(t3m.COREWISE, labels), labels, dict(regularizer=reg)))
        for layer in ('ragged', 'uniform'):
            for name, geometry, sharing, options in cases:
                options = dict(options)
                batch, x = self.case(layer, equal, sharing)
                if options.pop('start', False):
                    options['start_base_point'] = geometry.base_point(x)
                seen = []
                run = lambda **kw: topt.newton_cg(geometry, batch, x, max_newton=3, callback=seen.append, **options, **kw)
                with self.subTest(layer=layer, case=name):
                    want = run()
                    seen.clear()
                    got = run(use_jit=True)
                    self.assertTrue(common.is_jax_ndarray(got[0].data[0][0]))
                    self.assert_same_run(got, want, 1e-7)
                    self.assertEqual(len(seen), len(got[1]['history']))
                    if layer == 'uniform':
                        self.assertTrue(all(isinstance(m, np.ndarray) for m in seen[-1].lm.frame[-1]))
                    if 'timing' in options:
                        phases = seen[0].timing.seconds
                        for phase in ('frame', 'fit_variables', 'companion', 'gradient', 'reference', 'cg', 'forms',
                                      'trial_retraction', 'trial_objective'):
                            self.assertGreater(getattr(phases, phase), 0.0, phase)

    def test_a_refusal_inside_a_program(self):
        """A value a member refuses is refused with the same words from inside its program, and is part of its key."""
        for layer in ('ragged', 'uniform'):
            batch, x = self.case(layer)
            run = lambda damping, **kw: topt.newton_cg(t3m.MANIFOLD, batch, x, max_newton=1, hessian='exact',
                                                       curvature_damping=damping, **kw)[1]['history'][0]['lift_eps']
            with self.subTest(layer=layer):
                messages = []
                for use_jit in (False, True):
                    with self.assertRaises(ValueError) as caught:
                        run(-1.0, use_jit=use_jit)
                    messages.append(str(caught.exception))
                self.assertEqual(*messages)
                for damping in (1e-6, 1e-3):
                    self.assertAlmostEqual(run(damping, use_jit=True) / run(damping), 1.0, delta=1e-9)


@unittest.skipUnless(HAS_JAX, "jax not available")
class TestPlanWithinOnJax(unittest.TestCase):
    """``fitting.plan_within`` on jax arrays: what it predicts for the chunk size it returns, against XLA's own figures for each
    query compiled at that size, and the arrays a model then holds. The choice itself: ``tests/test_plan_within.py``."""

    def setUp(self):
        np.random.seed(0)
        self.addCleanup(_release_jax_programs)

    def check(self, kind, layer, hessian, times_the_batch=None):
        import test_plan as tp
        import test_plan_within as tw
        batch, x = tp.on_layer(layer, tp.batch_of(kind, tp.samples(kind, 3000, 1024), tp.point()), tp.point())
        on_jax = jax.tree_util.tree_map(jnp.asarray, (batch, x))
        holds = times_the_batch is None                              # the memory binds, or only the cap on the working memory
        memory, enough = (1e9, 3e6) if holds else (times_the_batch * tw.bytes_of_batch(batch), None)
        with unittest.mock.patch.object(bfit, '_measured_memory', side_effect=AssertionError('nothing is run')):
            plan, B, account = fitting.plan_within(t3m.MANIFOLD, *on_jax, memory, hessian=hessian, enough=enough)
        self.assertIsNotNone(B)
        self.assertEqual((plan.chunk_ndim, plan.hold), (1, bfit.Plan().hold if holds else ()))
        self.assertLessEqual(account['total'], memory)

        chunks, x = on_jax[0].chunked(B), on_jax[1]
        build = lambda batch, cores: fitting.local_model(t3m.MANIFOLD, batch, dc.replace(x, **cores), hessian=hessian, plan=plan).backend
        cores = {f.name: getattr(x, f.name) for f in dc.fields(x)[:2]}
        model = build(chunks, cores)
        held = tw.bytes_held(model)
        self.assertEqual((account['batch'], account['held']), (tw.bytes_of_batch(chunks), held))
        scratch = lambda fn, *args: jax.jit(fn).lower(*args).compile().memory_analysis().temp_size_in_bytes
        g = model.gradient
        queries = [scratch(build, chunks, cores), scratch(lambda m: m.gradient, model), scratch(bfit.LocalModel.hvp, model, g)]
        self.assertLess(abs(account['working'] - max(queries)), 0.01 * max(queries), (account, queries))
        self.assertEqual(account['total'], account['batch'] + held + account['working'])
        return batch, x, chunks, plan

    def test_what_does_not_fit_when_compiled(self):
        """Where XLA's figure at the chosen size is more than the lines said, the next choice is taken; the account is that figure."""
        import test_plan as tp
        batch, x = jax.tree_util.tree_map(jnp.asarray, (tp.batch_of('apply', 1000, tp.point()), tp.point()))
        lines = lambda *problem, use_jax: (0.0, {'product': lambda B: 100 * B})
        compiled = []

        def query(geom, batch, x_cores, regularizer, hessian, plan, size, use_jax, samples):
            compiled.append((size, bool(plan.hold)))
            return 0.0, {'product': 150 * size}
        with unittest.mock.patch.multiple(bfit, _memory_lines=lines, _query_memory=query):
            _, _, whole = fitting.plan_within(t3m.MANIFOLD, batch, x, 1e9)
            plan, B, account = fitting.plan_within(t3m.MANIFOLD, batch, x, whole['batch'] + 100 * 1000 + 1)
        self.assertEqual((B, account['working']), (512, 150 * 512))
        self.assertEqual(compiled, [(1000, True), (1000, True), (1000, False), (512, True)])

    def test_one_model_at_a_time(self):
        import test_plan as tp
        import test_plan_within as tw
        batch, x = jax.tree_util.tree_map(jnp.asarray, tp.on_layer('uniform', tp.batch_of('probe', 200, tp.point()), tp.point()))
        for use_jit, hessian in ((True, 'exact'), (False, 'gauss_newton')):
            with self.subTest(use_jit=use_jit):
                counts, _ = tw.models_alive(lambda: topt.newton_cg(
                    t3m.MANIFOLD, batch.chunked(50), x, max_newton=3, cg_maxiter=5, hessian=hessian, use_jit=use_jit,
                    plan=bfit.Plan(chunk_ndim=1)))
                self.assertGreater(len(counts), 1)
                self.assertEqual(counts, [0] * len(counts))

    def test_a_uniform_exact_fit_of_probes(self):
        self.check('probe', 'uniform', 'exact')

    def test_a_ragged_exact_fit_of_applies(self):
        self.check('apply', 'ragged', 'exact')

    def test_a_uniform_fit_of_entries(self):
        self.check('entries', 'uniform', 'gauss_newton', 6)

    def test_a_ragged_fit_of_probes(self):
        """And the fit itself, on jax with the plan returned, is the plain numpy fit."""
        batch, x, chunks, plan = self.check('probe', 'ragged', 'gauss_newton', 3)
        fit = lambda *args, **kw: topt.newton_cg(t3m.MANIFOLD, *args, max_newton=2, **kw)[0].to_dense()
        got, want = fit(chunks, x, plan=plan, use_jit=True), fit(batch, x.to_numpy())
        self.assertLess(norm(np.asarray(got) - want), 1e-8 * norm(want))


@unittest.skipUnless(HAS_JAX, "jax not available")
class TestSwitchNewton(unittest.TestCase):
    """The Gauss-Newton-to-exact switch plan's jax rows (x64 on in this module): T5 (the rounding gate at float32, under
    use_jit with x64 off) and T9 (jax in, jax out; the Gauss-Newton phase runs the Gauss-Newton CG program, so a
    switch run adds at most one compiled CG program per structure, the exact one; eager jax equals jit)."""

    def setUp(self):
        self.addCleanup(_release_jax_programs)

    @staticmethod
    def cases():
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'backend'))
        import test_optimizers as optimizer_tests
        return optimizer_tests

    def test_rounding_gate_at_float32(self):
        """T5: a noise-free fit at the true rank, run to its floor with use_jit=True and x64 off (float32). Every tracked
        row's rounding floor is 1000·ε·(‖ω⊙y‖·‖ω⊙r‖ + |f|) with float32's ε (recorded at the call), and the gate's
        verdict (recorded) is uninformative exactly on the rows whose two errors are below it (a margin of ``tol`` each
        side, derived below); every countable row whose two errors are at or below it has switch_count 0 (such rows
        exist: the run reaches its floor); if the switch fires, its last switch_k rows are informative.

        ``r`` and ``f`` are the model's (the frame route's, ``lm.misfit``, read through the callback), which is what the
        floor reads (``_objective_resolution`` queries ``f_resolution`` at the model's frame). The row's ``misfit`` /
        ``objective`` are the point route's (D9): at the floor its float32 residual is a different rounding noise of
        the same size, so a hand floor built from it is off by O(1) on the last rows (measured: 6.6e-5 relative on this
        laptop, 5.9e-4 to 0.47 under a 1e-7 relative perturbation of the start, 4.8e-4 and 7.3e-4 on CI)."""
        SH = STRUCT[0]
        rng = np.random.default_rng(7)
        np.random.seed(7)
        target = t3.TuckerTensorTrain.randn(SH, (2, 2, 2), (1, 2, 2, 1))
        ww, pp = ([rng.standard_normal((20, n)) for n in SH] for _ in range(2))
        problem = F.derivative_fit(bgeo.ManifoldGeometryOps(), 'probe', 1, ww, pp, dd.forward(target, 'probe', ww, pp, 1))
        data = problem.batch.y                                                  # order 1: Taylor = derivatives
        start = t3.TuckerTensorTrain.randn(SH, (2, 2, 2), (1, 2, 2, 1)).data
        floors, verdicts, models = [], [], []
        real = bopt._switch_sample

        def recording(delta_f, predicted, curvature, floor, tau):
            floors.append(floor)
            sample = real(delta_f, predicted, curvature, floor, tau)
            verdicts.append(sample[2])
            return sample
        x64 = jax.config.read('jax_enable_x64')
        jax.config.update('jax_enable_x64', False)
        try:
            with unittest.mock.patch.object(bopt, '_switch_sample', recording):
                x, stats = problem.newton_cg(start, max_newton=30, gtol_rel=1e-12, hessian='switch', use_jit=True,
                                             callback=lambda info: models.append(float(info.lm.misfit)))
        finally:
            jax.config.update('jax_enable_x64', x64)
        self.assertEqual(np.asarray(x[0][0]).dtype, np.float32)
        y = float(np.sqrt(sum(np.sum(np.asarray(z, dtype=float) ** 2) for z in data)))
        eps = float(np.finfo(np.float32).eps)
        # The hand floor is the run's formula on the run's own |r| and f (the model's, the frame route: see the
        # docstring), so it differs from the recorded floor only by rounding, which bounds tol relative:
        # * ‖y‖: float64 here, float32 in the run. Rounding the N data to float32 moves ‖y‖ by <= u (u = ε/2); the
        #   float32 sum of N squares is off by <= (N-1)u + u relative (worst case, recursive summation), its square
        #   root by half that: <= (N/2 + 2)u in all.
        # * the float32 evaluation of eps·(‖y‖·sqrt(2f) + |f|) from those values: a few roundings, <= 8u.
        # tol = (N/2 + 16)·ε covers both with room (N = 600 here: tol ~ 3.8e-5; measured: <= 1.2e-7). A wrong formula
        # misses by far more: a dropped term, or a factor off by 1 %, fails here (the mutants in P16_CI_FIX.md).
        n_data = sum(np.size(z) for z in data)
        tol = (n_data / 2 + 16) * eps
        tracked = [(row, f) for row, f in zip(stats['history'], models) if row['switch_e_n'] is not None]
        self.assertEqual(len(tracked), len(floors))

        def hand_floor(f):                                                   # f: the model's misfit (unregularized)
            return 1000.0 * eps * (y * np.sqrt(2.0 * f) + abs(f))
        at_floor = 0
        for (row, f), floor, informative in zip(tracked, floors, verdicts):
            expected = hand_floor(f)
            self.assertAlmostEqual(floor, expected, delta=tol * expected)
            error = max(row['switch_e_gn'], row['switch_e_n'])
            if error <= (1.0 - tol) * expected:
                self.assertFalse(informative)
            elif error > (1.0 + tol) * expected:
                self.assertTrue(informative)
            if error <= expected:
                at_floor += 1
                self.assertEqual(row['switch_count'], 0)
        self.assertGreater(at_floor, 0)
        self.assertIn(False, verdicts)
        if stats['switched_at'] is not None:
            for row, f in list(zip(stats['history'], models))[stats['switched_at'] - 2:stats['switched_at']]:
                self.assertGreater(max(row['switch_e_gn'], row['switch_e_n']), hand_floor(f))

    def check_use_jit(self, layer, geometry):
        """T9 at one structure: jax in, jax out; after a pure Gauss-Newton trust-region run there, a switch_tau=0 run
        compiles no CG program (the Gauss-Newton view's structure is a Gauss-Newton model's), a firing run at most one
        (the exact phase's), a second firing run none; and (ragged) the eager-jax run equals the jit run: the same
        switch row, the objectives to 1e-9 relative. Every run starts at the test module's ``_untied_radius``, where
        row 0 stops on the boundary by a factor: at the Cauchy length itself rounding decides, and eager and jit differed
        on some CI machines (switched_at 6 against 7)."""
        cg = bopt._jitted(bopt._cg_core, (4,))
        if not hasattr(cg, '_cache_size'):
            self.skipTest("this jax has no jit _cache_size()")
        problem, x0 = self.cases()._switch_case(layer, geometry)
        kw = dict(tr_radius0=self.cases()._untied_radius(problem, x0), use_jit=True)
        problem.newton_cg(x0, max_newton=3, step_control='trust_region', **kw)
        size = cg._cache_size()
        x, stats = problem.newton_cg(x0, max_newton=3, hessian='switch', switch_tau=0.0, **kw)
        self.assertEqual(cg._cache_size(), size, 'the Gauss-Newton phase compiled another CG program')
        self._leaves(x)
        self.assertTrue(any(row['switch_e_n'] is not None for row in stats['history']))
        x, stats = problem.newton_cg(x0, max_newton=16, hessian='switch', **kw)
        self._leaves(x)
        self.assertIsNotNone(stats['switched_at'])
        self.assertLessEqual(cg._cache_size() - size, 1, 'the switch compiled more than the exact CG program')
        size = cg._cache_size()
        again = problem.newton_cg(x0, max_newton=16, hessian='switch', **kw)
        self.assertEqual(cg._cache_size(), size, 'a second switch run compiled a CG program')
        self.assertEqual(again[1]['switched_at'], stats['switched_at'])
        if layer == 'ragged':
            jx, jproblem = bopt._prepare_jit_inputs(True, x0, problem)
            _, eager = jproblem.newton_cg(jx, max_newton=16, hessian='switch', tr_radius0=kw['tr_radius0'])
            self.assertEqual(eager['switched_at'], stats['switched_at'])
            self.assertEqual(len(eager['losses']), len(stats['losses']))
            for a, b in zip(eager['losses'], stats['losses']):
                self.assertAlmostEqual(a, b, delta=1e-9 * abs(b))

    def test_use_jit_ragged(self):
        """T9 on the ragged manifold, with the eager-jax comparison."""
        self.check_use_jit('ragged', 'manifold')

    def test_use_jit_uniform(self):
        """T9 on the uniform manifold."""
        self.check_use_jit('uniform', 'manifold')

    def test_use_jit_shared_uniform(self):
        """T9 on the shared uniform manifold."""
        self.check_use_jit('uniform', 'shared')

    def _leaves(self, tree):
        leaves = [leaf for leaf in jax.tree_util.tree_leaves(tree) if hasattr(leaf, 'dtype') and leaf.dtype != bool]
        self.assertTrue(leaves)
        self.assertTrue(all(common.is_jax_ndarray(leaf) for leaf in leaves))


@unittest.skipUnless(HAS_JAX, "jax not available")
class TestAlignedAugmentedFrameFrontend(unittest.TestCase):
    """The frontend twins of the aligned augmented frame: jax in -> jax out (the uniform masks host numpy), eagerly and
    under use_jit, equal to the numpy twins' results (frames by the plan's frame measure; x64 on in this module)."""

    def setUp(self):
        self.addCleanup(_release_jax_programs)

    def test_twins(self):
        import t3toolbox.tangent_vectors as bvf_
        import t3toolbox.uniform_tangent_vectors as ubv
        import t3toolbox.backend.algebra.augmented_frames as pf
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'backend'))
        import _augmented_frame_oracles as oracles
        import _uniform_augmented_frame_testing as testing
        distance = lambda a, b: max(oracles.distances(oracles.dense_frames(a), oracles.dense_frames(b)).values())
        np.random.seed(6)
        shape, old, target = (4, 5, 4), ((2, 2, 2), (1, 2, 2, 1)), ((3, 3, 3), (1, 3, 3, 1))
        x_old = t3.TuckerTensorTrain.randn(shape, *old)
        hint = t3.TuckerTensorTrain.randn(shape, (4, 5, 4), (1, 4, 4, 1))
        jx_old, jhint = x_old.to_jax(), hint.to_jax()
        ux_old, uhint = ut3.UniformTuckerTensorTrain.from_t3(x_old), ut3.UniformTuckerTensorTrain.from_t3(hint)
        kw = dict(max_passes=3, tol=0.0)
        with self.subTest(twin='T3Frame.padded'):
            F = bvf_.T3BasePoint.augmented(jx_old, *target)
            self.assertTrue(all(common.is_jax_ndarray(a) for a in jax.tree_util.tree_leaves(F.data)))
        project = t3m.MANIFOLD.project_ambient
        with self.subTest(twin='fv_aligned_augmented_frame'):
            F_np, m_np = bvf_.fv_aligned_augmented_frame(t3m.MANIFOLD.base_point(x_old).frame, *target, hint, project, **kw)
            for use_jit in (False, True):
                F, m = bvf_.fv_aligned_augmented_frame(t3m.MANIFOLD.base_point(jx_old).frame, *target, jhint, project,
                                                    use_jit=use_jit, **kw)
                self.assertTrue(all(common.is_jax_ndarray(a) for a in jax.tree_util.tree_leaves(F.data)))
                self.assertEqual(len(m), len(m_np))
                self.assertLessEqual(distance(tuple(tuple(np.asarray(c) for c in cores) for cores in F.data), F_np.data),
                                     1e-12)
        with self.subTest(twin='T3Tangent.align_augmented'):
            v = t3m.MANIFOLD.project_ambient(bvf_.T3BasePoint.augmented(jx_old, *target).frame, jhint)
            F1, mv = v.align_augmented(*old)
            self.assertTrue(all(common.is_jax_ndarray(a) for a in jax.tree_util.tree_leaves((F1.data, mv))))
        jux_old, juhint = ux_old.to_jax(), uhint.to_jax()
        with self.subTest(twin='UT3BasePoint.augmented'):
            UF, split = ubv.UT3BasePoint.augmented(jux_old, *target)
            self.assertTrue(all(common.is_jax_ndarray(a) for a in UF.frame.data[:4]))
            self.assertTrue(all(common.is_jax_ndarray(a) for a in UF.centers))
            self.assertTrue(all(common.is_numpy_ndarray(m) for m in UF.frame.data[5]))
        with self.subTest(twin='ufv_aligned_augmented_frame'):
            widths = ufv_masking.ufv_frame_widths(ux_old.N, 3, 3)
            UF_np, um_np = ubv.ufv_aligned_augmented_frame(t3m.MANIFOLD.base_point(ux_old).frame, *target, uhint, project,
                                                        widths, **kw)
            for use_jit in (False, True):
                UF, um = ubv.ufv_aligned_augmented_frame(t3m.MANIFOLD.base_point(jux_old).frame, *target, juhint, project,
                                                      widths, use_jit=use_jit, **kw)
                self.assertTrue(all(common.is_jax_ndarray(a) for a in UF.data[:4] + (um,)))
                self.assertLessEqual(distance(testing.ragged(tuple(np.asarray(a) for a in UF.data[:4]) + UF.data[4:]),
                                              testing.ragged(UF_np.data)), 1e-12)
        with self.subTest(twin='UT3Tangent.align_augmented'):
            UF, split = ubv.UT3BasePoint.augmented(jux_old, *target)
            uv = t3m.MANIFOLD.project_ambient(UF.frame, juhint)
            UF1, umv = uv.align_augmented(split)
            self.assertTrue(all(common.is_jax_ndarray(a) for a in UF1.data[:4] + (umv,)))

    def test_augmented_start_and_newton_cg(self):
        """The frontend augmented_start, and newton_cg from it, under use_jit: a jax start and result equal to the eager
        run's."""
        import t3toolbox.optimizers as topt_
        np.random.seed(7)
        shape = (4, 5, 4)
        ww = [np.random.randn(50, n) for n in shape]
        data = t3.TuckerTensorTrain.randn(shape, (3, 3, 3), (1, 3, 3, 1)).probe(ww)
        x_old = t3.TuckerTensorTrain.randn(shape, (2, 2, 2), (1, 2, 2, 1))
        x0 = x_old.resize(shape, (3, 3, 3), (1, 3, 3, 1))
        for layer in ('ragged', 'uniform'):
            with self.subTest(layer=layer):
                geometry = t3m.MANIFOLD
                start = x0 if layer == 'ragged' else ut3.UniformTuckerTensorTrain.from_t3(x0)
                old = x_old if layer == 'ragged' else ut3.UniformTuckerTensorTrain.from_t3(x_old, N=start.N, n=3, r=3)
                batch = fitting.ProbeBatch((), ww, data)
                batch = batch if layer == 'ragged' else batch.pack(N=start.N)
                runs = []
                for use_jit in (False, True):
                    P, movements, _ = fitting.augmented_start(geometry, batch, old,
                                                           (3, 3, 3), (1, 3, 3, 1), use_jit=use_jit)
                    runs.append((movements,) + topt_.newton_cg(geometry, batch, start,
                                                               max_newton=2, start_base_point=P, use_jit=use_jit))
                (m_e, _, eager), (m_j, x_j, jitted) = runs
                leaves = x_j.data if layer == 'ragged' else x_j.data[:2]
                self.assertTrue(all(common.is_jax_ndarray(a) for a in jax.tree_util.tree_leaves(leaves)))
                self.assertEqual(len(m_j), len(m_e))
                self.assertLessEqual(abs(jitted['losses'][-1] - eager['losses'][-1]), 1e-8 * eager['losses'][0])


class TestJitStack(unittest.TestCase):
    """Review 2026-08-22 (C4): stack() inside jit (moveaxis used to get a traced arange as its source)."""

    def test_jit_stack_unstack_roundtrip(self):
        """R1-17 / R10-5 (fixed by the static-axes moveaxis of the review; pinned here):
        stack(unstack(x)) traces under jit for the train and the weight classes."""
        np.random.seed(0)
        x = t3.TuckerTensorTrain.randn((4, 5), (2, 2), (1, 2, 1), stack_shape=(3,)).to_jax()
        out = jax.jit(lambda a: t3.TuckerTensorTrain.stack(a.unstack()).data)(x)
        self.assertTrue(all(common.is_jax_ndarray(l) for l in jax.tree_util.tree_leaves(out)))
        W = t3w.T3Weights.from_t3svd(t3.TuckerTensorTrain.randn((4, 5), (2, 2), (1, 2, 1),
                                                              stack_shape=(3,)))
        outw = jax.jit(lambda w: t3w.T3Weights.stack(w.unstack()).data)(
            t3w.T3Weights(tuple(jnp.asarray(a) for a in W.tucker_weights),
                         tuple(jnp.asarray(a) for a in W.tt_weights)))
        self.assertTrue(all(common.is_jax_ndarray(l) for l in jax.tree_util.tree_leaves(outw)))

    def test_jit_stack_and_stack_tangents(self):
        import jax
        np.random.seed(9)
        x = t3.TuckerTensorTrain.randn((4, 5), (2, 2), (1, 2, 1)).to_jax()
        y = t3.TuckerTensorTrain.randn((4, 5), (2, 2), (1, 2, 1)).to_jax()
        st = jax.jit(lambda u, v: t3.TuckerTensorTrain.stack((u, v)).data)(x, y)
        self.assertEqual(tuple(st[0][0].shape), (2, 2, 4))
        frame = t3m.MANIFOLD.base_point(x).frame
        a, b = t3m.MANIFOLD.randn(frame), t3m.MANIFOLD.randn(frame)
        out = jax.jit(lambda p, q: bvf.T3Tangent.stack_tangents((p, q)).coordinates)(a, b)
        self.assertEqual(tuple(out[0][0].shape)[:1], (2,))


@unittest.skipUnless(HAS_JAX, "jax not available")
class TestJetDtypeUnderX64(unittest.TestCase):
    """A float32 jet pipeline stays float32 with jax_enable_x64 on (this module turns it on at import): the engine's
    start values (the ones that close an end bond, the zero starts) and every intermediate are built in their
    operands' dtype; built in the default dtype they would promote every float32 jet to float64 under x64 (and every
    numpy float32 jet to float64 always) -- 2026.2.0's kernels did. The engine's faces at a line, ragged and on
    uniform supercores, numpy eager, jax eager and jitted."""

    def test_float32_in_float32_out(self):
        import t3toolbox.backend.sampling.apply as bapply
        import t3toolbox.backend.sampling.entries as bentries
        import t3toolbox.backend.sampling.ut3_sampling as ut3s
        import t3toolbox.backend.sampling.utv_sampling as utvs
        from t3toolbox.backend.sampling.jets import affine_jet
        np.random.seed(0)
        rng = np.random.default_rng(0)
        shape, order, W = (5, 4, 6), (2,), 8
        x = t3.TuckerTensorTrain.randn(shape, (3, 3, 3), (1, 3, 3, 1))
        ux = ut3.UniformTuckerTensorTrain.from_t3(x, N=7, n=4, r=4)
        tangent = t3m.MANIFOLD.randn(t3m.MANIFOLD.base_point(x).frame)
        utangent = t3m.MANIFOLD.randn(t3m.MANIFOLD.base_point(ux).frame)
        line = affine_jet([rng.standard_normal((W, n)) for n in shape], [rng.standard_normal((W, n)) for n in shape])
        F = order[0] + 1
        cp = [rng.standard_normal((F, W, n)) for n in shape]                   # a probe c, F + W + (Ni,)
        ca = rng.standard_normal((F, W))                                       # an apply c, F + W
        index = tuple(rng.integers(0, n, size=W) for n in shape)
        ce = rng.standard_normal((W,))
        dirs = tuple(tuple(rng.standard_normal(c.shape) for c in cores) for cores in x.data)
        udirs = tuple(rng.standard_normal(c.shape) for c in ux.data[:2])

        def cast(tree, xnp):                    # floating arrays to float32 (jax or numpy); masks, ints as they are
            if isinstance(tree, (tuple, list)):
                return tuple(cast(t, xnp) for t in tree)
            if isinstance(tree, np.ndarray) and tree.dtype.kind == 'f':
                return xnp.asarray(tree, dtype=xnp.float32)
            return tree

        ops = {
            't3_probe': lambda X: probing.t3_probe(X['x'], X['line'], order),
            'tv_probe': lambda X: probing.tv_probe(X['frame'], X['v'], X['line'], order),
            'tv_probe_transpose': lambda X: probing.tv_probe_transpose(X['frame'], X['line'], X['cp'], order),
            't3_probe_corewise_hessian': lambda X: probing.t3_probe_corewise_hessian(X['x'], X['line'], X['cp'],
                                                                                    X['dirs'], order),
            'tv_apply': lambda X: bapply.tv_apply(X['frame'], X['v'], X['line'], order),
            'tv_apply_transpose': lambda X: bapply.tv_apply_transpose(X['frame'], X['line'], X['ca'], order),
            'tv_entries_transpose': lambda X: bentries.tv_entries_transpose(X['frame'], index, X['ce']),
            'ut3_probe_corewise_hessian': lambda X: ut3s.ut3_probe_corewise_hessian(X['ux'], X['uline'], X['ucp'],
                                                                                   X['udirs'], order),
            'utv_probe_transpose': lambda X: utvs.utv_probe_transpose(X['uframe'], X['uline'], X['ucp'], order),
            'utv_apply': lambda X: utvs.utv_apply(X['uframe'], X['uv'], X['uline'], order),
        }
        base = dict(x=x.data, frame=tangent.frame.data, v=tangent.coordinates, line=line, cp=cp, ca=ca, ce=ce,
                    dirs=dirs, ux=ux.supercores, udirs=udirs, uframe=utangent.frame.data[:4], uv=utangent.coordinates,
                    uline=packing.pack_vectors(line, N=ux.N, len_P=1), ucp=packing.pack_vectors(cp, N=ux.N))
        for xnp in (np, jnp):
            X = {k: cast(v, xnp) for k, v in base.items()}
            for name, op in ops.items():
                runs = [op(X)] + ([jax.jit(lambda: op(X))()] if xnp is jnp else [])
                for k, out in enumerate(runs):
                    with self.subTest(op=name, backend=xnp.__name__, jit=bool(k)):
                        self.assertEqual({str(leaf.dtype) for leaf in jax.tree_util.tree_leaves(out)}, {'float32'})


if __name__ == "__main__":
    unittest.main()


class TestTracedMaskGuard(unittest.TestCase):
    """What cannot take a TRACED mask says so. The backend takes masks as data (tests/backend/test_traced_masks.py), but for a function whose
    result has the ranks as sizes, and the weights. `jax.jit(op)(obj.data)` traces every leaf, the shape included, and without a guard that surfaces as
    jax's cryptic TracerArrayConversionError from deep inside a numpy call."""

    def _assert_parsed(self, name, fn, data):      # fn parses its arguments: data whole, then its masks alone, traced
        import jax
        for traced, call in ((data, fn), (data[-1], lambda masks: fn(data[:-1] + (masks,)))):
            with self.subTest(op=name, masks_alone=traced is not data):
                with self.assertRaisesRegex(                  # the masks are in an object, or an argument of their own
                        TypeError, r'^%s: (\w+\.)?(shape holds|\w*masks(\.\w+)? (is|holds)) a traced value.*close over' % name):
                    jax.jit(call)(traced)

    def test_traced_masks_rejected_everywhere(self):
        if not common.jax_available:
            self.skipTest('jax not available')
        import t3toolbox.uniform_tangent_vectors as ubvf
        import t3toolbox.backend.algebra.ut3_conversions as ut3_conversions
        import t3toolbox.backend.algebra.ufv_conversions as ufv_conversions

        np.random.seed(0)
        x = t3.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1))
        ux = ut3.UniformTuckerTensorTrain.from_t3(x).to_jax()
        base = ubvf.ut3_orthogonal_representations(ux)
        tangent = base.as_tangent()
        frame = base.frame
        coordinates = (tuple(tangent.coordinates), frame.shape, tangent._coordinate_masks)   # (V, H), shape, masks
        uW = t3w.UT3Weights.from_t3weights(
            t3w.T3Weights.from_t3svd(x), n=ux.n, r=ux.r)
        jW = t3w.UT3Weights(common.to_jax(uW.tucker_weight_supercore),
                            common.to_jax(uW.tt_weight_supercore), uW.masks)

        # plain layer
        self._assert_parsed('ut3_to_t3', lambda x: ut3_conversions.ut3_to_t3(x[:2], x[2], x[3]), ux.data)
        # frame / coordinates
        self._assert_parsed('ut3frame_to_t3frame', lambda f: ufv_conversions.ut3frame_to_t3frame(f[:4], f[4], f[5]), frame.data)
        self._assert_parsed('ut3coordinates_to_t3coordinates',
                            lambda a: ufv_conversions.ut3coordinates_to_t3coordinates(*a), coordinates)
        # weights
        self._assert_parsed('ut3weights_to_t3weights', t3w_backend.ut3weights_to_t3weights, jW.data)
        self._assert_parsed('ut3_reciprocal_weights', t3w_backend.ut3_reciprocal_weights, jW.data)

    def test_the_right_form_works(self):
        """The counterpart: close over the masks, trace only the supercores -- the documented recipe."""
        if not common.jax_available:
            self.skipTest('jax not available')
        import jax
        import t3toolbox.backend.algebra.ufv_masking as ufv_masking
        import t3toolbox.uniform_tangent_vectors as ubvf

        np.random.seed(0)
        ux = ut3.UniformTuckerTensorTrain.from_t3(
            t3.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1))).to_jax()
        frame = ubvf.ut3_orthogonal_representations(ux).frame
        shape, masks = frame.shape, frame.masks.data

        masked = jax.jit(lambda down, up, lf, rt: ufv_masking.ufv_apply_frame_masks(
            (down, up, lf, rt), shape, masks))(*frame.supercores)
        self.assertTrue(all(common.is_jax_ndarray(a) for a in masked))


class TestJitUniformWeighted(unittest.TestCase):
    """Positive jit coverage for the uniform weighted layer (Phase D of the 2026-08-22 review; the
    HANDOFF gap 'the uniform weighted layer has zero positive jit coverage in test_dispatch' -- it
    appeared only in the negative traced-mask test), plus the T3-SVD-gauge representations (S14's
    additions). Supercores traced, masks host aux."""

    def setUp(self):
        np.random.seed(0)
        import t3toolbox.uniform_tangent_vectors as ubv
        self.ubv = ubv
        self.x = t3.TuckerTensorTrain.randn(*STRUCT, use_jax=True)
        self.ux = ut3.UniformTuckerTensorTrain.from_t3(self.x)
        self.W = t3w.UT3Weights.from_ut3svd(self.ux)
        self.frame = t3m.MANIFOLD.base_point(self.ux).frame
        self.v = t3m.MANIFOLD.randn(self.frame)
        self.w2 = t3m.MANIFOLD.randn(self.frame)
        self.Wf = t3w.UT3FrameWeights.from_ut3weights(self.W)

    def _leaves_all_jax(self, out):
        leaves = jax.tree_util.tree_leaves(out)
        self.assertTrue(len(leaves) > 0)
        for leaf in leaves:
            self.assertTrue(common.is_jax_ndarray(leaf), type(leaf))

    def assert_jit_jax(self, fn, *args):
        self._leaves_all_jax(jax.jit(fn)(*args))

    def test_jit_uniform_tensor_weights(self):
        self.assert_jit_jax(lambda u, w: t3w.ut3_absorb_weights(u, w), self.ux, self.W)
        self.assert_jit_jax(lambda u, w: t3w.ut3_weighted_norm(u, w), self.ux, self.W)
        self.assert_jit_jax(lambda u, w: t3w.ut3_weighted_norm(u, w, use_orthogonalization=False),
                            self.ux, self.W)
        self.assert_jit_jax(lambda u, wu, y, wy: t3w.ut3_weighted_inner(u, wu, y, wy),
                            self.ux, self.W, self.ux, self.W)
        self.assert_jit_jax(lambda w1, w2: w1.concatenate(w2), self.W, self.W)
        self.assert_jit_jax(lambda w1, w2: w1.kronecker(w2), self.W, self.W)
        self.assert_jit_jax(lambda w: w.sqrt(), self.W)
        self.assert_jit_jax(lambda w: w.reciprocal(), self.W)
        self.assert_jit_jax(lambda w: t3w.UT3FrameWeights.from_ut3weights(w), self.W)

    def test_jit_uniform_tangent_metric(self):
        self.assert_jit_jax(lambda a, w: t3w.weighted_norm(a, w), self.v, self.Wf)
        self.assert_jit_jax(lambda a, b, w: t3w.weighted_inner(a, b, w), self.v, self.w2, self.Wf)
        self.assert_jit_jax(lambda a, w: t3w.absorb_weights(a, w), self.v, self.Wf)

    def test_jit_svd_gauge_representations(self):
        # the S14 additions: the frame in the T3-SVD gauge, with its singular-value weights
        out = jax.jit(lambda a: bvf.t3svd_orthogonal_representations(a))(self.x)
        self._leaves_all_jax(out)
        outu = jax.jit(lambda u: self.ubv.ut3svd_orthogonal_representations(u))(self.ux)
        self._leaves_all_jax(outu)
        for m in outu[0].frame.masks.data:                            # masks must stay HOST numpy aux
            self.assertTrue(common.is_numpy_ndarray(np.asarray(m)))
            self.assertFalse(common.tree_contains_jax((m,)))

    def test_jit_uniform_frame_helpers(self):
        import t3toolbox.backend.algebra.ufv_operations as ubvo
        self.assert_jit_jax(lambda b: b.reverse(), self.frame)
        self.assert_jit_jax(lambda b: ubvo.ufv_frame_orthogonality_residual(b.supercores, b.shape, b.masks.data), self.frame)
        # graded messages P4: the uniform twins of the frame checkers (supercores traced, masks host constants)
        base = self.ubv.ut3_orthogonal_representations(self.ux)
        Vc_sc, Hc_sc = base.centers
        self.assert_jit_jax(lambda b, vc, hc: ubvo.ufv_centers_consistency_residual(b.supercores, (vc, hc), b.shape, b.masks.data),
                            self.frame, Vc_sc, Hc_sc)
        self.assert_jit_jax(lambda b, vc, hc: ubvo.ufv_point_cores(b.supercores, (vc, hc)), self.frame, Vc_sc, Hc_sc)
        self.assert_jit_jax(lambda vc, hc: ubvo.ufv_point_coordinates((vc, hc)), Vc_sc, Hc_sc)
        self.assert_jit_jax(lambda b, hc: ubvo.ufv_centers_consistency_residual(b.supercores, (None, hc), b.shape, b.masks.data), self.frame, Hc_sc)
        self.assert_jit_jax(lambda p: p.consistency_residual, base)
        tol = 1e-4 if self.frame.supercores[0].dtype == np.float32 else 1e-11
        fn = lambda b, vc, hc: (lambda error, norm: error / norm)(*ubvo.ufv_centers_consistency_residual(b.supercores, (vc, hc), b.shape, b.masks.data))
        eager, jitted = fn(self.frame, Vc_sc, Hc_sc), jax.jit(fn)(self.frame, Vc_sc, Hc_sc)
        self.assertTrue(common.is_jax_ndarray(eager))
        self.assertEqual(np.shape(eager), self.frame.stack_shape)     # 0-d when unstacked
        self.assertLess(float(eager), tol)                            # the library's own centers are consistent
        self.assertLess(float(jitted), tol)
        self.assertLess(abs(float(jitted) - float(eager)), tol)
        # float32, a norm near 1e20 (its square not representable): Hc[0] off by 1e-3 reads 1e-3, eager and compiled
        f32 = lambda a: jnp.asarray(a, dtype=jnp.float32)
        frame32 = self.ubv.UT3Frame(*(f32(sc) for sc in self.frame.supercores), self.frame.shape, self.frame.masks)
        large_Hc = jnp.concatenate([f32(Hc_sc[:1]) * f32(1.001e20), f32(Hc_sc[1:]) * f32(1e20)], axis=0)
        for residual in (fn(frame32, f32(Vc_sc) * f32(1e20), large_Hc),
                         jax.jit(fn)(frame32, f32(Vc_sc) * f32(1e20), large_Hc)):
            self.assertEqual(residual.dtype, np.float32)
            self.assertLess(abs(float(residual) - 1e-3), 2e-5)


@unittest.skipUnless(HAS_JAX, "jax not available")
class TestCurvatureJvpOracle(unittest.TestCase):
    """The jvp oracle (2026.3.0): every two-hole is the DERIVATIVE of its corewise transpose along raw core
    directions, so forward-mode autodiff of the one-hole -- ``jax.jvp`` through the engine's transpose rows,
    independent of its two-hole rows -- must reproduce it. float64 (x64 is on in this module), raw unsquashed cores
    (``TuckerTensorTrain.randn``: boundary bonds of size 1, no orthogonality), a ``K = (2,)`` direction stack (one
    ``jvp`` per direction), ``W`` summed. The ragged two-holes of the three kinds, of probe and apply at a line
    (jet shape ``(2,)``), of apply at the one-hot line (the entries kind has no jets), and of the T3-to-T3 inner
    product; and the uniform probe two-hole at a line (whose transpose masks theta, so the jvp along an UNMASKED
    direction is the masked one the two-hole computes)."""

    def setUp(self):
        np.random.seed(97)

    def _check(self, name, transpose, hessian, core_pair, directions):
        """``jvp(transpose)(core_pair; directions[k]) == hessian(core_pair, directions)[k]`` for every ``k``."""
        got = hessian(core_pair, directions)
        flat = lambda t: jax.tree_util.tree_leaves(t)
        for k in range(2):
            dk = jax.tree_util.tree_map(lambda a: a[k], directions)
            _, jvp = jax.jvp(transpose, (core_pair,), (dk,))
            ref = flat(jvp)
            out = [a[k] for a in flat(got)]
            self.assertEqual(len(out), len(ref))
            num = np.sqrt(sum(norm(np.asarray(a) - np.asarray(b)) ** 2 for a, b in zip(out, ref)))
            den = np.sqrt(sum(norm(np.asarray(b)) ** 2 for b in ref))
            with self.subTest(two_hole=name, k=k):
                self.assertGreater(den, 1e-3)
                self.assertLess(num / den, 1e-12)

    def test_every_two_hole_is_the_jvp_of_its_transpose(self):
        import t3toolbox.backend.sampling.apply as bapply
        import t3toolbox.backend.sampling.entries as bentries
        import t3toolbox.backend.algebra.t3_linalg as t3la
        from t3toolbox.backend.sampling.jets import affine_jet, index_to_one_hot
        W, order = 6, 2
        rnd = lambda *s: jnp.asarray(np.random.randn(*s))
        x = t3.TuckerTensorTrain.randn(*STRUCT).to_jax()
        core_pair = x.data
        dirs = (tuple(rnd(2, *B.shape) for B in core_pair[0]), tuple(rnd(2, *G.shape) for G in core_pair[1]))
        ww = tuple(rnd(W, N) for N in STRUCT[0])
        pp = tuple(rnd(W, N) for N in STRUCT[0])
        index = tuple(jnp.asarray(np.stack([np.random.randint(0, N, size=W) for N in STRUCT[0]])))
        zt = tuple(rnd(W, N) for N in STRUCT[0])
        zt_jets = tuple(rnd(order + 1, W, N) for N in STRUCT[0])
        c, c_jets = rnd(W), rnd(order + 1, W)
        line = affine_jet(ww, pp)                                                              # the jet shape (order,)
        one_hot_line = affine_jet([jnp.asarray(e) for e in index_to_one_hot(index, STRUCT[0])], pp)
        z = t3.TuckerTensorTrain.randn((4, 5, 6), (3, 2, 3), (1, 3, 2, 1)).to_jax().data      # the T3-T3 operand
        cases = {
            'probe': (lambda th: probing.t3_probe_corewise_transpose(th, ww, zt),
                      lambda th, dd: probing.t3_probe_corewise_hessian(th, ww, zt, dd)),
            'apply': (lambda th: bapply.t3_apply_corewise_transpose(th, ww, c),
                      lambda th, dd: bapply.t3_apply_corewise_hessian(th, ww, c, dd)),
            'entries': (lambda th: bentries.t3_entries_corewise_transpose(th, index, c),
                        lambda th, dd: bentries.t3_entries_corewise_hessian(th, index, c, dd)),
            'probe at a line': (
                lambda th: probing.t3_probe_corewise_transpose(th, line, zt_jets, order=(order,)),
                lambda th, dd: probing.t3_probe_corewise_hessian(th, line, zt_jets, dd, order=(order,))),
            'apply at a line': (
                lambda th: bapply.t3_apply_corewise_transpose(th, line, c_jets, order=(order,)),
                lambda th, dd: bapply.t3_apply_corewise_hessian(th, line, c_jets, dd, order=(order,))),
            'apply at the one-hot line': (
                lambda th: bapply.t3_apply_corewise_transpose(th, one_hot_line, c_jets, order=(order,)),
                lambda th, dd: bapply.t3_apply_corewise_hessian(th, one_hot_line, c_jets, dd, order=(order,))),
            'inner_product': (lambda th: t3la.t3_inner_product_corewise_transpose(z, th),
                              lambda th, dd: t3la.t3_inner_product_corewise_hessian(z, th, dd))}
        for name, (transpose, hessian) in cases.items():
            self._check(name, transpose, hessian, core_pair, dirs)

    def test_uniform_probe_two_hole_at_jets_is_the_jvp_of_its_transpose(self):
        import t3toolbox.backend.sampling.ut3_sampling as ut3s
        from t3toolbox.backend.sampling.jets import affine_jet
        W, order = 6, 2
        rnd = lambda *s: jnp.asarray(np.random.randn(*s))
        ux = ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 3, 1)))
        Usc, Gsc, shape, _ = ux.data
        ww = tuple(rnd(W, N) for N in shape)
        pp = tuple(rnd(W, N) for N in shape)
        zt = tuple(rnd(order + 1, W, N) for N in shape)
        dirs = (rnd(*((Usc.shape[0], 2) + Usc.shape[1:])), rnd(*((Gsc.shape[0], 2) + Gsc.shape[1:])))  # garbage pad
        line = affine_jet(ww, pp)                                                      # the jet shape (order,)
        line, zt = packing.pack_vectors(line, N=ux.N, len_P=1), packing.pack_vectors(zt, N=ux.N)   # packed (K5)
        transpose = lambda th: ut3s.ut3_probe_corewise_transpose(
            th, line, zt, order=(order,))
        hessian = lambda th, dd: tuple(jnp.moveaxis(a, 1, 0) for a in ut3s.ut3_probe_corewise_hessian(
            th, line, zt, dd, order=(order,)))               # (d, K, ...) -> (K, d, ...)
        dirs_k = tuple(jnp.moveaxis(a, 1, 0) for a in dirs)                            # K leading, for _check
        self._check('uniform probe at a line', transpose,
                    lambda th, dd: hessian(th, tuple(jnp.moveaxis(a, 0, 1) for a in dd)),
                    (jnp.asarray(Usc), jnp.asarray(Gsc)), dirs_k)


def _n_equations(jaxpr):
    """The equations of a jaxpr, counted recursively through every sub-jaxpr (scan, cond, pjit, custom rules): a
    per-mode loop nested in a sub-program must show."""
    total = 0
    for equation in jaxpr.eqns:
        total += 1
        for value in equation.params.values():
            for item in (value if isinstance(value, (tuple, list)) else (value,)):
                inner = getattr(item, 'jaxpr', item)
                if hasattr(inner, 'eqns'):
                    total += _n_equations(inner)
    return total


def _n_instructions(text):
    """The instructions of an optimized program's text: its lines ``name = ...``, the ``ROOT`` line included."""
    import re
    return sum(1 for line in text.splitlines() if re.match(r'\s+(ROOT\s+)?%?[\w.\-]+ = ', line))


@unittest.skipUnless(HAS_JAX, "jax not available")
class TestTheProgramIsTheSameInD(unittest.TestCase):
    """The rule that no step loops over the modes in Python (the plan's §1.6), pinned: the program of the uniform engine
    and of the oracle's query has the same size at ``d = 3`` and ``d = 5``, for every row of the data-space steps (the
    probe kind's ``f``, ``g``, ``r_block_norm_sq``, ``w_tilde``, ``Jp_norm_sq``, ``JtJp``; the entries one-hot ``'w'``;
    the oracle's sums) and controls with no data-space step. Two counts: the instructions of the OPTIMIZED program
    (``jax.jit(f).lower(...).compile().as_text()``), which a loop over the modes in a step enlarges, and the equations
    of the traced program counted recursively, which shows a shape read made slice by slice (XLA removes those from
    the optimized one). A count, not a number: the counts differ between jax releases, their sameness in ``d`` does
    not. ``d = 1`` and ``2`` are poor points (XLA simplifies a loop of one trip away)."""

    N = 7
    CASES = (   # (kind, want, extra): extra in None, 'coordinates', 'held Jp', 'oracle'
        ('probe', ('xi',), None), ('probe', ('z',), None),                      # controls: no data-space step
        ('probe', ('f',), None), ('probe', ('f', 'g'), None), ('probe', ('r_block_norm_sq',), None),
        ('probe', ('w_tilde',), None), ('probe', ('Jp_norm_sq',), 'coordinates'), ('probe', ('JtJp',), 'coordinates'),
        ('probe', ('JtJp',), 'held Jp'), ('probe', ('w',), None),
        ('apply', ('f', 'g'), None), ('apply', ('Jp_norm_sq', 'JtJp'), 'coordinates'),
        ('entries', ('w',), None), ('entries', ('f', 'g'), None),
        ('probe', ('f', 'g', 'y_block_norm_sq', 'f_resolution'), 'oracle'),
        ('apply', ('f', 'y_block_norm_sq'), 'oracle'),
    )

    def setting(self, d, kind):
        import t3toolbox.backend.sampling.packing as packing
        import t3toolbox.backend.algebra.ufv_conversions as ufvc
        rng = np.random.default_rng(0)
        np.random.seed(0)
        shape = tuple(4 + (i % 3) for i in range(d))
        x = t3.TuckerTensorTrain.randn(shape, (2,) * d, (1,) + (2,) * (d - 1) + (1,))
        ux = ut3.UniformTuckerTensorTrain.from_t3(x, N=self.N)
        frame = t3m.MANIFOLD.base_point(ux).frame
        V, H = t3m.MANIFOLD.randn(frame).coordinates
        frame_data, (Vc, Hc) = orthogonal_representations(ux.data)
        if kind == 'entries':
            order, block, full = (), None, None
            sample = np.stack([rng.integers(0, n, size=(3,)) for n in shape])
            y = rng.standard_normal((3,))
        else:
            order = (1,)
            sample = packing.pack_vectors([rng.standard_normal((2, 3, n)) for n in shape], self.N, len_P=1)
            y = (packing.pack_vectors([rng.standard_normal((2, 3, n)) for n in shape], self.N) if kind == 'probe'
                 else rng.standard_normal((2, 3)))
            block = rng.standard_normal((d, 2) if kind == 'probe' else (2,))
            full = (packing.pack_vectors([rng.standard_normal((2, n)) for n in shape], self.N)
                    if kind == 'probe' else None)
        return frame_data, V, H, (Vc, Hc), sample, y, block, full, order

    def counts(self, kind, want, extra, d):
        import t3toolbox.backend.sampling.sampling_variables as sv
        frame, V, H, centers, sample, y, block, full, order = self.setting(d, kind)
        statics = frame[4:]                                 # shape and masks: closed over, host constants
        if extra == 'oracle':                           # given centers, as the optimizers give them
            def f(D, U, L, R, w, yy, bw, fw, Vc, Hc):
                batch = batch_of(bfit, kind, order, w, yy, block_weight=bw, full_weight=fw)
                return bfit.fit_variables((D, U, L, R) + statics, batch, want, bfit.Plan(), centers=(Vc, Hc))[0]
            extras = tuple(centers)
        else:
            def f(D, U, L, R, w, yy, bw, fw, VV, HH, Vc, Hc):
                given = dict(order=order, y=yy, block_weight=bw, full_weight=fw, centers=(Vc, Hc))
                if extra == 'coordinates':
                    given['coordinates'] = (VV, HH)
                if extra == 'held Jp':
                    given.update(held=sv.HeldVariables(Jp=yy), y=None)
                return sv.sampling_variables(kind, (D, U, L, R), w, want, **given)
            extras = (V, H) + tuple(centers)
        args = [None if a is None else jnp.asarray(a) for a in tuple(frame[:4]) + (sample, y, block, full) + extras]
        return (_n_instructions(jax.jit(f).lower(*args).compile().as_text()),
                _n_equations(jax.make_jaxpr(f)(*args).jaxpr))

    def test_the_counts_are_the_same_at_d_3_and_5(self):
        for kind, want, extra in self.CASES:
            with self.subTest(kind=kind, want=','.join(want), extra=extra):
                self.assertEqual(self.counts(kind, want, extra, 3), self.counts(kind, want, extra, 5))
        _release_jax_programs()


@unittest.skipUnless(HAS_JAX, "jax not available")
class TestTheCorewiseMask(unittest.TestCase):
    """The corewise ``mask=`` under jax: ``jax.jit`` of a masked ``corewise_stack_dot`` with the mask a host constant
    (jax in, jax out, the value of the reference on the real entries), and ``jax.grad`` of a masked norm with junk
    outside the mask: zero there."""

    def test_jit_and_grad(self):
        rng = np.random.default_rng(0)
        X = (rng.standard_normal((2, 3, 4)), rng.standard_normal((2, 5)))
        M = (rng.random((2, 3, 4)) < 0.6, rng.random((2, 5)) < 0.6)         # HOST bool, per stack slice
        J = tuple(jnp.asarray(np.where(m, x, j)) for x, m, j in zip(X, M, (7.0, -3.0)))
        out = jax.jit(lambda a, b: _cw.corewise_stack_dot(a, b, 1, mask=M))(J, J)
        self.assertIsInstance(out, jnp.ndarray)
        ref = sum(np.sum(np.where(m, x, 0.0) ** 2, axis=tuple(range(1, x.ndim))) for x, m in zip(X, M))
        self.assertTrue(np.allclose(np.asarray(out), ref, rtol=1e-13, atol=0.0))
        g = jax.grad(lambda a: _cw.corewise_norm(a, mask=M))(J)
        for gi, x, m in zip(g, X, M):
            gi = np.asarray(gi)
            self.assertFalse(gi[~m].any())
            self.assertTrue(np.allclose(gi[m], x[m] / np.sqrt(np.sum(ref)), rtol=1e-12, atol=0.0))

    def test_jit_the_norms_and_the_quotient(self):
        """Under jit, with a stack: the norms also where the squares are out of range, and ``X / s`` by a number per stack element."""
        rng = np.random.default_rng(0)
        X = (rng.standard_normal((2, 3, 4)), rng.standard_normal((2, 5)))
        norms = np.linalg.norm(np.concatenate([x.reshape(2, -1) for x in X], axis=1), axis=1)
        for size in (1.0, 1e200, 1e-200):
            J = tuple(jnp.asarray(size * x) for x in X)
            for out, expected in ((jax.jit(lambda a: _cw.corewise_stack_norm(a, 1))(J), norms), (jax.jit(_cw.corewise_norm)(J), np.linalg.norm(norms))):
                self.assertIsInstance(out, jnp.ndarray)
                np.testing.assert_allclose(np.asarray(out) / size, expected, rtol=1e-12)
        J, s = tuple(jnp.asarray(x) for x in X), jnp.asarray([2.0, -4.0])
        for f, op in ((_cw._divided, np.divide), (_cw.corewise_stack_scale, np.multiply)):
            for q, x in zip(jax.jit(f)(J, s), X):
                np.testing.assert_allclose(np.asarray(q), op(x, np.array([2.0, -4.0]).reshape((2,) + (1,) * (x.ndim - 1))), rtol=1e-14)

    def test_jit_vectors_by_a_stack_of_numbers(self):
        """Under jit, ``v * s`` and ``v / s`` of a ragged and of a uniform tangent with a stack K + C, by one number for each vector."""
        import t3toolbox.uniform as ut3_new
        np.random.seed(0)
        frame = t3m.MANIFOLD.base_point(t3.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1), stack_shape=(2,))).frame
        v = t3m.MANIFOLD.randn(frame, (3,))
        s = np.random.uniform(0.5, 2.0, (3, 2))
        for f, op in ((lambda w, s: w * s, np.multiply), (lambda w, s: w / s, np.divide)):
            V, H = jax.jit(lambda c, s: f(bvf.T3Tangent(frame, c), s).coordinates)(v.to_jax().coordinates, jnp.asarray(s))
            for q, x in zip(V + H, v.coordinates[0] + v.coordinates[1]):
                self.assertIsInstance(q, jnp.ndarray)
                np.testing.assert_allclose(np.asarray(q), op(x, s.reshape(s.shape + (1,) * (x.ndim - 2))), rtol=1e-14)
            J = tuple(jnp.asarray(np.random.randn(3, 3, 2, *slot)) for slot in ((2, 6), (2, 2, 2)))          # (d,) + K + C + slot
            w = ut3_new.UT3CorewiseTangentSupercores(J, (4, 5, 6))
            for q, x in zip(jax.jit(lambda c, s: f(ut3_new.UT3CorewiseTangentSupercores(c, (4, 5, 6)), s).coordinates)(w.coordinates, jnp.asarray(s)), J):
                self.assertIsInstance(q, jnp.ndarray)
                np.testing.assert_allclose(np.asarray(q), op(np.asarray(x), s.reshape(s.shape + (1,) * (x.ndim - 3))), rtol=1e-14)


@unittest.skipUnless(HAS_JAX, "jax not available")
class TestMatchTypes(unittest.TestCase):
    """``match_types`` on jax arrays. It reads shapes and dtypes and no values, so under ``jax.jit`` it runs once, at
    trace time, and what it returns is static structure; under ``jax.vmap`` it sees the arrays without the mapped
    axis. A refusal raises while tracing; a traced integer where a size is due is refused."""

    def test_jit_and_vmap(self):
        from t3toolbox.backend.base.type_patterns import match_types
        chain, left = 'len=d, elm_shape=C+(r[i], n[i], r[i+1])', "'open' | 'ones' | (r[0],) | C+(r[0],)"
        cores = (jnp.zeros((7, 2, 4, 3)), jnp.zeros((7, 3, 5, 6)))          # C = (7,)
        b = jnp.ones((7, 2))
        seen = []

        def f(cores, b):
            s = match_types('f', cores=(cores, chain), left_boundary=(b, left))
            seen.append((s['d'], s['C'], s['n'], s['r'], s.took['left_boundary']))
            return jnp.zeros(s['C'] + (s['d'],)) + jnp.sum(b)               # the parse result as static structure

        self.assertEqual(f(cores, b).shape, (7, 2))                          # eager, on jax arrays
        jitted = jax.jit(f)
        out = jitted(cores, b)
        jitted(cores, b)
        self.assertEqual(seen, [(2, (7,), (4, 5), (2, 3, 6), 'shape=C+(r[0],)')] * 2)     # eager; then once, at trace time
        self.assertTrue(common.is_jax_ndarray(out))
        self.assertEqual(out.shape, (7, 2))
        mapped = jax.vmap(f)(cores, b)                                       # C is the mapped axis: the match does not see it
        self.assertEqual(seen[-1], (2, (), (4, 5), (2, 3, 6), 'shape=(r[0],)'))
        self.assertEqual(mapped.shape, (7, 2))
        with self.assertRaisesRegex(ValueError, r'^f: cores\[1\] and cores\[0\] disagree on r\[1\]'):
            jitted((cores[0], jnp.zeros((7, 9, 5, 6))), b)                   # refused while tracing
        with self.assertRaisesRegex(TypeError, r'^f: shape holds a traced value'):
            jax.jit(lambda k: match_types('f', shape=((k, 3), 'value=(a, b)'))['a'])(4)
        with self.assertRaisesRegex(TypeError, r'^f: shape is a traced value'):
            jax.jit(lambda k: match_types('f', shape=(k, 'value=(a, b)'))['a'])(jnp.array([4, 3]))
        self.assertEqual(match_types('f', shape=(jnp.array([4, 3]), 'value=(a, b)'))['a'], 4)    # concrete: read
        self.assertEqual(match_types('f', x=(jnp.zeros(3, dtype=bool), 'bool, shape=(k,)'))['k'], 3)
        host = lambda x: match_types('f', x=(x, 'HOST bool, shape=(k,)'))['k']                     # noqa: E731
        with self.assertRaisesRegex(TypeError, r'^f: x must be a host \(numpy\) array'):
            host(jnp.zeros(3, dtype=bool))                                                         # concrete: refused too
        with self.assertRaisesRegex(TypeError, r'^f: x is a traced value, where a host \(numpy\) array is due'):
            jax.jit(host)(jnp.zeros(3, dtype=bool))
