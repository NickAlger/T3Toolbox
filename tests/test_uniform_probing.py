# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
"""Tests for uniform tangent probing (UT3Tangent probe / apply / entries), uniform-fix slice 3b-6.

The bare Riemannian Jacobian 𝒥 (3b-6b: forward) -- and, once landed, 𝒥ᵀ (3b-6c) -- on the uniform
(supercore + mask) tangent layer, verified per stack element against the ragged T3Tangent (the
equivalence contract). The hard, historically-untrusted part is the W (probe) / K (tangent) / C (frame)
multi-block stacking, so every op is swept over the full _CONFIGS matrix (incl. K, multi-axis) and the
varying-C rank sweep. The underlying d-prefixed WKC contractions are unit-tested in
tests/backend/test_contractions.py (3b-6a)."""
import unittest
import unittest.mock
import numpy as np

import t3toolbox.tucker_tensor_train as t3
import t3toolbox.tangent_vectors as bvf
import t3toolbox.manifold as t3m
import t3toolbox.backend.algebra.fv_conversions as fv_conversions
import t3toolbox.backend.algebra.ufv_conversions as ufv_conversions
import t3toolbox.uniform_tucker_tensor_train as ut3
import t3toolbox.uniform_tangent_vectors as ubv
import t3toolbox.backend.sampling.apply as bapply
import t3toolbox.backend.sampling.entries as bentries
import t3toolbox.backend.sampling.packing as packing
import t3toolbox.backend.sampling.probing as bprobing
import t3toolbox.backend.sampling.sampling_variables as sampling_variables
import t3toolbox.backend.algebra.ufv_masking as ufv_masking
import t3toolbox.backend.base.common as common
import t3toolbox.backend.algebra.ut3_masking as ut3_masking
import t3toolbox.backend.algebra.ut3_operations as uops
import t3toolbox.backend.sampling.ut3_sampling as ut3s
import t3toolbox.backend.sampling.utv_sampling as utvs
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import _derivative_data as dd       # derivative data from the merged methods (P13b)

_STRUCT = ((4, 5, 6), (2, 3, 2), (1, 2, 2, 1))   # (shape, tucker_ranks, tt_ranks)
# (frame stack C, tangent stack K): unstacked / C / K / K+C / multi-axis C / multi-axis K
_CONFIGS = [((), ()), ((2,), ()), ((), (3,)), ((2,), (3,)), ((2, 3), ()), ((), (2, 3))]

# varying-C rank sweep: two models of DIFFERENT frame ranks padded to common dims (so they stack on one C)
_HETERO = [((4, 5, 6), (2, 2, 2), (1, 2, 2, 1)), ((4, 5, 6), (3, 3, 2), (1, 1, 2, 1))]
_HETERO_PAD = dict(N=6, nD=4, nU=4, rL=3, rR=3)

# forced padding STRICTLY above the real max ranks of _STRUCT (nD=3, rL=rR=2, N=6) so EVERY core has a
# padded region (the default from_t3 pads to max(ranks), leaving the max-rank cores clean) -- 3b-6d (E)
_PAD_T3 = dict(N=8, n=5, r=4)


def _uniform_tangent(C=(), K=(), force_pad=False, seed=0):
    """A random uniform tangent at an orthogonal frame (forward 𝒥 is linear in the coordinate, so the
    corewise -- ungauged -- random tangent is a fine test input; gauge is irrelevant to 𝒥)."""
    np.random.seed(seed)
    x = t3.TuckerTensorTrain.randn(*_STRUCT, stack_shape=C)
    xu = ut3.UniformTuckerTensorTrain.from_t3(x, **_PAD_T3) if force_pad \
        else ut3.UniformTuckerTensorTrain.from_t3(x)
    return t3m.MANIFOLD.randn(t3m.MANIFOLD.base_point(xu).frame, tangent_stack_shape=K, entrywise=True)


def _corrupt(obj, scale=1e3):
    """Add ``scale`` * garbage to ``obj``'s masked-out (padding) region; the real region is unchanged.
    A correct (mask-once) probing op must be UNAFFECTED. ``obj``: UT3Frame / UniformT3."""
    scs = obj.supercores
    ind = type(obj)(*([np.ones_like(s) for s in scs] + [obj.shape, obj.masks])).apply_masks().supercores
    new = [sc + scale * (1.0 - i) for sc, i in zip(scs, ind)]
    return type(obj)(*(new + [obj.shape, obj.masks]))


def _corrupt_tangent(v, scale=1e3):
    """``v`` with ``scale`` * garbage in the padding of its frame and of its coordinates."""
    V, H = v.coordinates
    real = common._supercore_real_slots(
        lambda c: ufv_masking.ufv_apply_coordinates_masks(c, v.frame.shape, v._coordinate_masks), (V, H))
    new = tuple(a + scale * (1.0 - m) for a, m in zip((V, H), real))
    return ubv.UT3Tangent(_corrupt(v.frame, scale), new)


def _prefix(ranks, size):  # int ranks -> boolean prefix mask of width `size` (canonical form)
    return np.arange(size) < np.asarray(ranks)[..., None]


def _bc_over_K(m, K):  # (d,)+C+(size,) -> (d,)+K+C+(size,)
    return np.broadcast_to(m.reshape(m.shape[:1] + (1,) * len(K) + m.shape[1:]),
                           m.shape[:1] + tuple(K) + m.shape[1:])


def _expected_gauge_masks(frame, K_new=()):
    """The coordinate gauge masks built INDEPENDENTLY from the frame ranks + the gauge rule (prefix; the
    left/right boundary-shifted [:-1] / [1:]), broadcast over the new tangent stack -- a different
    derivation than the impl's slice of the stored masks, so the comparison catches a boundary slip."""
    down = _prefix(np.asarray(frame.down_ranks), frame.nD)
    up = _prefix(np.asarray(frame.up_ranks), frame.nU)
    left = _prefix(np.asarray(frame.left_ranks)[:-1], frame.rL)
    right = _prefix(np.asarray(frame.right_ranks)[1:], frame.rR)
    return tuple(_bc_over_K(m, K_new) for m in (down, up, left, right))


def _varying_C_tangent(seed=0):
    np.random.seed(seed)
    us = []
    for s in _HETERO:
        _p = bvf.t3_orthogonal_representations(t3.TuckerTensorTrain.randn(*s))
        us.append(ubv.UT3Tangent.from_t3tangent(bvf.T3Tangent(_p.frame, _p.centers), **_HETERO_PAD))
    return ubv.UT3Tangent.stack_frame(us)


def _full_unstack(v):
    """Fully unstack a UT3Tangent into a FLAT list of single-element tangents, K-major then C (the order
    of the W+K+C row-major flattening of a probe/apply/entries output)."""
    if not v.stack_shape:
        return [v]
    sub = v.unstack_tangents() if v.tangent_stack_shape else v.unstack_frame()
    out = []
    for leaf in ubv._flatten_leaves(sub, ubv.UT3Tangent):
        out.extend(_full_unstack(leaf))
    return out


def _probe_vectors(W, seed=1):
    np.random.seed(seed)
    return [np.random.randn(*(tuple(W) + (N,))) for N in _STRUCT[0]]


def _index(W):
    frame = np.array([1, 2, 3])                      # one valid multi-index (< every Ni)
    if not W:
        return frame
    return np.broadcast_to(frame[:, None], (len(frame),) + tuple(W)) + np.zeros((1,) + tuple(W), int)


class TestUT3TangentForward(unittest.TestCase):
    """3b-6b: the bare forward Jacobian 𝒥 (probe / apply / entries on UT3Tangent), per stack element vs
    the ragged T3Tangent over the _CONFIGS matrix + varying-C, with the probe stack W = (2,)."""

    def _leaves(self, v):
        return [leaf.to_t3tangent() for leaf in _full_unstack(v)]

    def _check_probe(self, v, ww, W):
        zz = v.probe(ut3.PackedVectors.pack(ww, N=v.frame.N)).unpack()
        nW = int(np.prod(W)) if W else 1
        leaves = self._leaves(v)
        for i, leaf in enumerate(leaves):
            rzz = leaf.probe(ww)
            for m in range(len(rzz)):
                Nm = rzz[m].shape[-1]
                u = np.asarray(zz[m]).reshape((nW, -1, Nm))[:, i, :]
                self.assertTrue(np.allclose(u, np.asarray(rzz[m]), atol=1e-9),
                                msg='probe mode %d, element %d' % (m, i))

    def _check_apply(self, v, ww, W):
        aa = np.asarray(v.apply(ut3.PackedVectors.pack(ww, N=v.frame.N)))
        nW = int(np.prod(W)) if W else 1
        for i, leaf in enumerate(self._leaves(v)):
            u = aa.reshape((nW, -1))[:, i]
            self.assertTrue(np.allclose(u, np.asarray(leaf.apply(ww)), atol=1e-9), msg='apply element %d' % i)

    def _check_entries(self, v, index, W):
        ee = np.asarray(v.entries(index))
        nW = int(np.prod(W)) if W else 1
        for i, leaf in enumerate(self._leaves(v)):
            u = ee.reshape((nW, -1))[:, i]
            self.assertTrue(np.allclose(u, np.asarray(leaf.entries(tuple(index))), atol=1e-9),
                            msg='entries element %d' % i)

    def test_probe(self):
        W = (2,)
        ww = _probe_vectors(W)
        for C, K in _CONFIGS:
            with self.subTest(C=C, K=K):
                self._check_probe(_uniform_tangent(C, K), ww, W)
        with self.subTest('varying_C'):
            self._check_probe(_varying_C_tangent(), ww, W)

    def test_apply(self):
        W = (2,)
        ww = _probe_vectors(W)
        for C, K in _CONFIGS:
            with self.subTest(C=C, K=K):
                self._check_apply(_uniform_tangent(C, K), ww, W)
        with self.subTest('varying_C'):
            self._check_apply(_varying_C_tangent(), ww, W)

    def test_entries(self):
        W = (2,)
        index = _index(W)
        for C, K in _CONFIGS:
            with self.subTest(C=C, K=K):
                self._check_entries(_uniform_tangent(C, K), index, W)
        with self.subTest('varying_C'):
            self._check_entries(_varying_C_tangent(), index, W)

    def test_no_probe_stack(self):
        # W = () (a single probe / index, no probe stack) -- apply & entries return a scalar per K+C element
        ww = _probe_vectors(())
        index = _index(())
        for C, K in [((), ()), ((2,), ()), ((), (3,)), ((2,), (3,))]:
            with self.subTest(C=C, K=K):
                v = _uniform_tangent(C, K)
                self._check_apply(v, ww, ())
                self._check_entries(v, index, ())
                self._check_probe(v, ww, ())


_ORDER = 2   # highest derivative order for the jet tests (>=2 exercises the binomial convolution)


def _pert_vectors(W, seed=3):
    np.random.seed(seed)
    return [np.random.randn(*(tuple(W) + (N,))) for N in _STRUCT[0]]


class TestUT3TangentForwardDerivatives(unittest.TestCase):
    """3b-6'b: the forward Jacobian DERIVATIVES 𝒥 (probe/apply/entries_derivatives on UT3Tangent), per
    stack element vs the ragged T3Tangent over the _CONFIGS matrix + varying-C. The output carries a
    leading derivative-order axis (order + W + K + C [+ Ni]); order 0 == the plain forward sample."""

    def _leaves(self, v):
        return [leaf.to_t3tangent() for leaf in _full_unstack(v)]

    def _check_probe(self, v, ww, pp, W):
        zz = dd.forward(v, 'probe', ww, pp, _ORDER)
        nW = int(np.prod(W)) if W else 1
        O = _ORDER + 1
        for i, leaf in enumerate(self._leaves(v)):
            rzz = dd.forward(leaf, 'probe', ww, pp, _ORDER)
            for m in range(len(rzz)):
                Nm = rzz[m].shape[-1]
                u = np.asarray(zz[m]).reshape((O, nW, -1, Nm))[:, :, i, :]
                self.assertTrue(np.allclose(u, np.asarray(rzz[m]).reshape((O, nW, Nm)), atol=1e-8),
                                msg='probe_deriv mode %d, element %d' % (m, i))
            # order 0 == plain probe
            z0 = leaf.probe(ww)
            for m in range(len(rzz)):
                self.assertTrue(np.allclose(np.asarray(rzz[m])[0], np.asarray(z0[m]), atol=1e-9))

    def _check_apply(self, v, ww, pp, W):
        aa = np.asarray(dd.forward(v, 'apply', ww, pp, _ORDER))
        nW, O = (int(np.prod(W)) if W else 1), _ORDER + 1
        for i, leaf in enumerate(self._leaves(v)):
            u = aa.reshape((O, nW, -1))[:, :, i]
            self.assertTrue(np.allclose(u, np.asarray(dd.forward(leaf, 'apply', ww, pp, _ORDER)).reshape((O, nW)),
                                        atol=1e-8), msg='apply_deriv element %d' % i)

    def _check_entries(self, v, index, pp, W):
        ee = np.asarray(dd.forward(v, 'entries', tuple(index), pp, _ORDER))
        nW, O = (int(np.prod(W)) if W else 1), _ORDER + 1
        for i, leaf in enumerate(self._leaves(v)):
            u = ee.reshape((O, nW, -1))[:, :, i]
            self.assertTrue(np.allclose(u, np.asarray(dd.forward(leaf, 'entries', tuple(index), pp, _ORDER)).reshape((O, nW)),
                                        atol=1e-8), msg='entries_deriv element %d' % i)

    def test_probe(self):
        W = (2,); ww, pp = _probe_vectors(W), _pert_vectors(W)
        for C, K in _CONFIGS:
            with self.subTest(C=C, K=K):
                self._check_probe(_uniform_tangent(C, K), ww, pp, W)
        with self.subTest('varying_C'):
            self._check_probe(_varying_C_tangent(), ww, pp, W)

    def test_apply(self):
        W = (2,); ww, pp = _probe_vectors(W), _pert_vectors(W)
        for C, K in _CONFIGS:
            with self.subTest(C=C, K=K):
                self._check_apply(_uniform_tangent(C, K), ww, pp, W)
        with self.subTest('varying_C'):
            self._check_apply(_varying_C_tangent(), ww, pp, W)

    def test_entries(self):
        W = (2,); index, pp = _index(W), _pert_vectors(W)
        for C, K in _CONFIGS:
            with self.subTest(C=C, K=K):
                self._check_entries(_uniform_tangent(C, K), index, pp, W)
        with self.subTest('varying_C'):
            self._check_entries(_varying_C_tangent(), index, pp, W)

    def test_no_probe_stack(self):
        ww, pp, index = _probe_vectors(()), _pert_vectors(()), _index(())
        for C, K in [((), ()), ((2,), ()), ((), (3,)), ((2,), (3,))]:
            with self.subTest(C=C, K=K):
                v = _uniform_tangent(C, K)
                self._check_apply(v, ww, pp, ())
                self._check_entries(v, index, pp, ())
                self._check_probe(v, ww, pp, ())


class TestUniformT3PlainDerivatives(unittest.TestCase):
    """3b-6'b: the PLAIN (non-tangent) forward derivatives (UniformTuckerTensorTrain.{probe,apply,entries}
    _derivatives) vs the ragged TuckerTensorTrain, per frame-stack (C) element. Output order + W + C [+ Ni]."""

    def _models(self, C, force_pad=False):
        np.random.seed(5)
        x = t3.TuckerTensorTrain.randn(*_STRUCT, stack_shape=C)
        xu = ut3.UniformTuckerTensorTrain.from_t3(x, **_PAD_T3) if force_pad \
            else ut3.UniformTuckerTensorTrain.from_t3(x)
        return x, xu

    def test_probe(self):
        W = (2,); ww, pp = _probe_vectors(W), _pert_vectors(W)
        for C in [(), (2,), (2, 3)]:
            for fp in [False, True]:
                with self.subTest(C=C, force_pad=fp):
                    x, xu = self._models(C, fp)
                    zr, zu = dd.forward(x, 'probe', ww, pp, _ORDER), dd.forward(xu, 'probe', ww, pp, _ORDER)
                    for m in range(len(zr)):
                        self.assertTrue(np.allclose(np.asarray(zu[m]), np.asarray(zr[m]), atol=1e-9))

    def test_apply_entries(self):
        W = (2,); ww, pp, index = _probe_vectors(W), _pert_vectors(W), _index(W)
        for C in [(), (2,), (2, 3)]:
            for fp in [False, True]:
                with self.subTest(C=C, force_pad=fp):
                    x, xu = self._models(C, fp)
                    self.assertTrue(np.allclose(np.asarray(dd.forward(xu, 'apply', ww, pp, _ORDER)),
                                                np.asarray(dd.forward(x, 'apply', ww, pp, _ORDER)), atol=1e-9))
                    self.assertTrue(np.allclose(np.asarray(dd.forward(xu, 'entries', tuple(index), pp, _ORDER)),
                                                np.asarray(dd.forward(x, 'entries', tuple(index), pp, _ORDER)), atol=1e-9))


class TestUT3TangentTranspose(unittest.TestCase):
    """3b-6c: the bare transpose Jacobian 𝒥ᵀ (probe / apply / entries transpose) -- the adjoint identity
    ``<r, 𝒥V> = <𝒥ᵀr, V>`` (the defining property), the ``Σ_W(sum=False) == sum=True`` relation, and a
    per-element comparison to the ragged 𝒥ᵀ. Probe stack W = (2,)."""

    def setUp(self):
        np.random.seed(2)

    def _meas_dot_sumW(self, r, y):
        # measurement inner product summed over the probe stack W (axis 0), keeping K+C: for probe r/y are
        # d vectors (sum the mode too); for apply/entries r/y are single arrays shape W+K+C.
        if isinstance(y, (tuple, list)):
            return sum((np.asarray(a) * np.asarray(b)).sum(axis=(0, -1)) for a, b in zip(r, y))
        return (np.asarray(r) * np.asarray(y)).sum(axis=0)

    def _adjoint(self, v, forward, transpose):
        y = forward()                                          # 𝒥V
        r = [np.random.randn(*np.asarray(a).shape) for a in y] if isinstance(y, (tuple, list)) \
            else np.random.randn(*np.asarray(y).shape)
        JTr = transpose(r)                                     # 𝒥ᵀr (sum_over_probes=True -> tangent stack K)
        lhs = self._meas_dot_sumW(r, y)
        rhs = np.asarray(JTr.coordinate_dot(v))
        self.assertTrue(np.allclose(np.asarray(lhs), rhs, atol=1e-9))

    def test_probe_transpose_adjoint(self):
        ww = _probe_vectors((2,))
        for C, K in _CONFIGS:
            with self.subTest(C=C, K=K):
                v = _uniform_tangent(C, K)
                pw = ut3.PackedVectors.pack(ww, N=v.frame.N)
                self._adjoint(v, lambda: v.probe(pw).unpack(),
                              lambda r: v.frame.probe_transpose(
                                  pw, c=ut3.PackedVectors.pack(r, N=v.frame.N)))
        with self.subTest('varying_C'):
            v = _varying_C_tangent()
            pw = ut3.PackedVectors.pack(ww, N=v.frame.N)
            self._adjoint(v, lambda: v.probe(pw).unpack(),
                          lambda r: v.frame.probe_transpose(
                              pw, c=ut3.PackedVectors.pack(r, N=v.frame.N)))

    def test_apply_transpose_adjoint(self):
        ww = _probe_vectors((2,))
        for C, K in _CONFIGS:
            with self.subTest(C=C, K=K):
                v = _uniform_tangent(C, K)
                pw = ut3.PackedVectors.pack(ww, N=v.frame.N)
                self._adjoint(v, lambda: v.apply(pw),
                              lambda r: v.frame.apply_transpose(pw, c=r))
        with self.subTest('varying_C'):
            v = _varying_C_tangent()
            pw = ut3.PackedVectors.pack(ww, N=v.frame.N)
            self._adjoint(v, lambda: v.apply(pw),
                          lambda r: v.frame.apply_transpose(pw, c=r))

    def test_entries_transpose_adjoint(self):
        index = _index((2,))
        for C, K in _CONFIGS:
            with self.subTest(C=C, K=K):
                v = _uniform_tangent(C, K)
                self._adjoint(v, lambda: v.entries(index),
                              lambda r: v.frame.entries_transpose(index, c=r))
        with self.subTest('varying_C'):
            v = _varying_C_tangent()
            self._adjoint(v, lambda: v.entries(index),
                          lambda r: v.frame.entries_transpose(index, c=r))

    def test_sum_over_probes_is_W_sum(self):
        # sum_over_probes=True == Σ_W (sum_over_probes=False): the kept-W result summed over its W axis
        ww = _probe_vectors((2,))
        for C, K in [((), ()), ((2,), ()), ((), (3,)), ((2,), (3,))]:
            with self.subTest(C=C, K=K):
                v = _uniform_tangent(C, K)
                pw = ut3.PackedVectors.pack(ww, N=v.frame.N)
                zz = v.probe(pw).unpack()
                r = [np.random.randn(*z.shape) for z in zz]
                pr = ut3.PackedVectors.pack(r, N=v.frame.N)
                kept = v.frame.probe_transpose(pw, c=pr, sum_over_samples=False)    # stack W+K+C
                summ = v.frame.probe_transpose(pw, c=pr)     # stack K+C
                for k, s in zip(kept.coordinates, summ.coordinates):
                    self.assertTrue(np.allclose(k.sum(axis=1), s, atol=1e-9))   # sum the W axis (axis 1)

    def test_transpose_masks_are_gauge(self):
        # the transpose output is at the frame: its slot masks are the frame's gauge masks (over the new tangent stack)
        ww = _probe_vectors((2,))
        v = _uniform_tangent((), ())
        pw = ut3.PackedVectors.pack(ww, N=v.frame.N)
        r = [np.random.randn(*z.shape) for z in v.probe(pw).unpack()]
        JTr = v.frame.probe_transpose(pw, c=ut3.PackedVectors.pack(r, N=v.frame.N))
        gauge = _expected_gauge_masks(v.frame)         # derived from the frame's ranks, not from its stored masks
        for got, exp in zip(JTr._coordinate_masks, gauge):
            self.assertTrue(np.array_equal(got, exp))


class TestUT3CorewiseTranspose(unittest.TestCase):
    """3b-6c: the corewise (non-manifold) sampling transposes on UniformTuckerTensorTrain -- the Section 6.3
    (U,L,R)->G substitution. The raw gradient supercores match the ragged TuckerTensorTrain corewise
    gradients per stack element (in the real/masked region), across frame stacks; sum_over_probes=True (the
    residual c is shape W+C, shared by both layers)."""

    def setUp(self):
        np.random.seed(3)

    def _xs(self, C):
        x = t3.TuckerTensorTrain.randn(*_STRUCT, stack_shape=C)
        return x, ut3.UniformTuckerTensorTrain.from_t3(x)

    def _cmp(self, du, dg, rdu, rdg):
        # uniform grad supercores (d,)+C+(p,N) / (d,)+C+(rL,nD,rR); compare the real region to the ragged
        for i in range(len(_STRUCT[0])):
            self.assertTrue(np.allclose(
                np.asarray(du)[i][..., :rdu[i].shape[-2], :rdu[i].shape[-1]], np.asarray(rdu[i]), atol=1e-9))
            self.assertTrue(np.allclose(
                np.asarray(dg)[i][..., :rdg[i].shape[-3], :rdg[i].shape[-2], :rdg[i].shape[-1]],
                np.asarray(rdg[i]), atol=1e-9))

    def test_apply_corewise(self):
        ww = _probe_vectors((2,))
        for C in [(), (2,)]:
            with self.subTest(C=C):
                x, xu = self._xs(C)
                c = np.random.randn(*((2,) + C))                       # residual W+C
                self._cmp(*xu.apply_corewise_transpose(ut3.PackedVectors.pack(ww, N=xu.N), c=c).coordinates,
                          *x.apply_corewise_transpose(ww, c=c).coordinates)

    def test_entries_corewise(self):
        index = _index((2,))
        for C in [(), (2,)]:
            with self.subTest(C=C):
                x, xu = self._xs(C)
                c = np.random.randn(*((2,) + C))
                self._cmp(*xu.entries_corewise_transpose(index, c=c).coordinates,
                          *x.entries_corewise_transpose(tuple(index), c=c).coordinates)

    def test_probe_corewise(self):
        ww = _probe_vectors((2,))
        for C in [(), (2,)]:
            with self.subTest(C=C):
                x, xu = self._xs(C)
                zt = [np.random.randn(*((2,) + C + (N,))) for N in _STRUCT[0]]
                self._cmp(*xu.probe_corewise_transpose(ut3.PackedVectors.pack(ww, N=xu.N),
                                                       c=ut3.PackedVectors.pack(zt, N=xu.N)).coordinates,
                          *x.probe_corewise_transpose(ww, c=zt).coordinates)


class TestUT3TangentTransposeDerivatives(unittest.TestCase):
    """3b-6'c: the transpose DERIVATIVES 𝒥ᵀ (probe/apply/entries_derivatives_transpose on UT3Tangent). The
    residual jets carry the order axis; the transpose sums it into a SINGLE coordinate gradient. Verified by
    the adjoint identity ``<r, 𝒥V> = <𝒥ᵀr, V>`` (the measurement dot now sums the order axis too) over the
    _CONFIGS matrix + varying-C, plus the Σ_W(sum=False)==sum=True relation. Probe stack W = (2,)."""

    def setUp(self):
        np.random.seed(2)

    def _meas_dot(self, r, y, nW):
        # measurement inner product summed over the ORDER axis (0) + the probe stack W (1..1+nW), keeping
        # K+C: probe r/y are d vectors (also sum the mode -1); apply/entries r/y are single arrays.
        sax = tuple(range(1 + nW))
        if isinstance(y, (tuple, list)):
            return sum((np.asarray(a) * np.asarray(b)).sum(axis=sax + (-1,)) for a, b in zip(r, y))
        return (np.asarray(r) * np.asarray(y)).sum(axis=sax)

    def _adjoint(self, v, forward, transpose, nW=1):
        y = forward()                                          # 𝒥V (order-stacked)
        r = [np.random.randn(*np.asarray(a).shape) for a in y] if isinstance(y, (tuple, list)) \
            else np.random.randn(*np.asarray(y).shape)
        JTr = transpose(r)                                     # 𝒥ᵀr (sum_over_probes=True -> tangent stack K)
        lhs = self._meas_dot(r, y, nW)
        rhs = np.asarray(JTr.coordinate_dot(v))
        self.assertTrue(np.allclose(np.asarray(lhs), rhs, atol=1e-8))

    def test_probe_transpose_adjoint(self):
        ww, pp = _probe_vectors((2,)), _pert_vectors((2,))
        for C, K in _CONFIGS:
            with self.subTest(C=C, K=K):
                v = _uniform_tangent(C, K)
                self._adjoint(v, lambda: dd.forward(v, 'probe', ww, pp, _ORDER),
                              lambda r: dd.tangent_transpose(ubv.UT3Frame, 'probe', r, ww, pp, v.frame, _ORDER, sum_over_probes=True))
        with self.subTest('varying_C'):
            v = _varying_C_tangent()
            self._adjoint(v, lambda: dd.forward(v, 'probe', ww, pp, _ORDER),
                          lambda r: dd.tangent_transpose(ubv.UT3Frame, 'probe', r, ww, pp, v.frame, _ORDER, sum_over_probes=True))

    def test_apply_transpose_adjoint(self):
        ww, pp = _probe_vectors((2,)), _pert_vectors((2,))
        for C, K in _CONFIGS:
            with self.subTest(C=C, K=K):
                v = _uniform_tangent(C, K)
                self._adjoint(v, lambda: dd.forward(v, 'apply', ww, pp, _ORDER),
                              lambda r: dd.tangent_transpose(ubv.UT3Frame, 'apply', r, ww, pp, v.frame, _ORDER, sum_over_probes=True))
        with self.subTest('varying_C'):
            v = _varying_C_tangent()
            self._adjoint(v, lambda: dd.forward(v, 'apply', ww, pp, _ORDER),
                          lambda r: dd.tangent_transpose(ubv.UT3Frame, 'apply', r, ww, pp, v.frame, _ORDER, sum_over_probes=True))

    def test_entries_transpose_adjoint(self):
        index, pp = _index((2,)), _pert_vectors((2,))
        for C, K in _CONFIGS:
            with self.subTest(C=C, K=K):
                v = _uniform_tangent(C, K)
                self._adjoint(v, lambda: dd.forward(v, 'entries', tuple(index), pp, _ORDER),
                              lambda r: dd.tangent_transpose(ubv.UT3Frame, 'entries', r, tuple(index), pp, v.frame, _ORDER, sum_over_probes=True))
        with self.subTest('varying_C'):
            v = _varying_C_tangent()
            self._adjoint(v, lambda: dd.forward(v, 'entries', tuple(index), pp, _ORDER),
                          lambda r: dd.tangent_transpose(ubv.UT3Frame, 'entries', r, tuple(index), pp, v.frame, _ORDER, sum_over_probes=True))

    def test_sum_over_probes_is_W_sum(self):
        # sum_over_probes=True == Σ_W (sum_over_probes=False): the kept-W gradient summed over its W axis
        ww, pp = _probe_vectors((2,)), _pert_vectors((2,))
        for C, K in [((), ()), ((2,), ()), ((), (3,)), ((2,), (3,))]:
            with self.subTest(C=C, K=K):
                v = _uniform_tangent(C, K)
                r = [np.random.randn(*z.shape) for z in dd.forward(v, 'probe', ww, pp, _ORDER)]
                kept = dd.tangent_transpose(ubv.UT3Frame, 'probe', r, ww, pp, v.frame, _ORDER, sum_over_probes=False)
                summ = dd.tangent_transpose(ubv.UT3Frame, 'probe', r, ww, pp, v.frame, _ORDER, sum_over_probes=True)
                for k, s in zip(kept.coordinates, summ.coordinates):
                    self.assertTrue(np.allclose(k.sum(axis=1), s, atol=1e-8))   # sum the W axis (axis 1)


class TestUT3CorewiseTransposeDerivatives(unittest.TestCase):
    """3b-6'c: the corewise (non-manifold) DERIVATIVE transposes on UniformTuckerTensorTrain (the §6.3
    substitution into the tangent derivative transpose). Raw gradient supercores match the ragged per stack
    element (real region), across frame stacks; sum_over_probes=True (residual jets shape (order+1)+W+C[+Ni])."""

    def setUp(self):
        np.random.seed(3)

    def _xs(self, C):
        x = t3.TuckerTensorTrain.randn(*_STRUCT, stack_shape=C)
        return x, ut3.UniformTuckerTensorTrain.from_t3(x)

    def _cmp(self, du, dg, rdu, rdg):  # compare the real region of the uniform grad supercores to the ragged
        for i in range(len(_STRUCT[0])):
            self.assertTrue(np.allclose(
                np.asarray(du)[i][..., :rdu[i].shape[-2], :rdu[i].shape[-1]], np.asarray(rdu[i]), atol=1e-8))
            self.assertTrue(np.allclose(
                np.asarray(dg)[i][..., :rdg[i].shape[-3], :rdg[i].shape[-2], :rdg[i].shape[-1]],
                np.asarray(rdg[i]), atol=1e-8))

    def test_apply_corewise(self):
        ww, pp = _probe_vectors((2,)), _pert_vectors((2,))
        for C in [(), (2,)]:
            with self.subTest(C=C):
                x, xu = self._xs(C)
                c = np.random.randn(*((_ORDER + 1, 2) + C))            # residual jet (order+1)+W+C
                self._cmp(*dd.corewise_transpose(xu, 'apply', c, ww, pp, _ORDER, sum_over_probes=True),
                          *dd.corewise_transpose(x, 'apply', c, ww, pp, _ORDER, sum_over_probes=True))

    def test_entries_corewise(self):
        index, pp = _index((2,)), _pert_vectors((2,))
        for C in [(), (2,)]:
            with self.subTest(C=C):
                x, xu = self._xs(C)
                c = np.random.randn(*((_ORDER + 1, 2) + C))
                self._cmp(*dd.corewise_transpose(xu, 'entries', c, tuple(index), pp, _ORDER, sum_over_probes=True),
                          *dd.corewise_transpose(x, 'entries', c, tuple(index), pp, _ORDER, sum_over_probes=True))

    def test_probe_corewise(self):
        ww, pp = _probe_vectors((2,)), _pert_vectors((2,))
        for C in [(), (2,)]:
            with self.subTest(C=C):
                x, xu = self._xs(C)
                zt = [np.random.randn(*((_ORDER + 1, 2) + C + (N,))) for N in _STRUCT[0]]  # residual jets
                self._cmp(*dd.corewise_transpose(xu, 'probe', zt, ww, pp, _ORDER, sum_over_probes=True),
                          *dd.corewise_transpose(x, 'probe', zt, ww, pp, _ORDER, sum_over_probes=True))


class TestUT3ProbingHardening(unittest.TestCase):
    """3b-6d: mask-strict + garbage-robust hardening of the uniform probing path (per
    docs/contributor/testing_strategy.md). Dense/numerical tests on clean padding are blind to too-permissive masks;
    these close that with (A) garbage-padded inputs -- mask-once must make every op's output UNCHANGED
    (clean == dirty, since the garbage contracts to zero) -- and (B) exact transpose output masks derived
    independently from the frame ranks. Forced padding (E) exercises masking on every core."""

    def setUp(self):
        np.random.seed(4)

    @staticmethod
    def _equal_supercores(a, b):
        return all(np.allclose(np.asarray(x), np.asarray(y), atol=1e-9) for x, y in zip(a, b))

    def test_forward_garbage_robust(self):
        ww = _probe_vectors((2,))
        index = _index((2,))
        for C, K, fp in [((), (), False), ((2,), (3,), False), ((), (), True), ((2, 3), (), False)]:
            with self.subTest(C=C, K=K, fp=fp):
                v = _uniform_tangent(C, K, force_pad=fp)
                d = _corrupt_tangent(v)
                pw = ut3.PackedVectors.pack(ww, N=v.frame.N)
                self.assertTrue(self._equal_supercores(v.probe(pw).unpack(), d.probe(pw).unpack()))
                self.assertTrue(np.allclose(np.asarray(v.apply(pw)), np.asarray(d.apply(pw)), atol=1e-9))
                self.assertTrue(np.allclose(np.asarray(v.entries(index)), np.asarray(d.entries(index)), atol=1e-9))

    def test_transpose_garbage_robust(self):
        ww = _probe_vectors((2,))
        index = _index((2,))
        for C, K, fp in [((), (), False), ((2,), (3,), False), ((), (), True)]:
            with self.subTest(C=C, K=K, fp=fp):
                v = _uniform_tangent(C, K, force_pad=fp)
                bd = _corrupt(v.frame)                                    # corrupt the frame padding only
                pw = ut3.PackedVectors.pack(ww, N=v.frame.N)
                r = [np.random.randn(*z.shape) for z in v.probe(pw).unpack()]
                c = np.random.randn(*np.asarray(v.apply(pw)).shape)
                pairs = [(ubv.UT3Frame.probe_transpose, (pw, ut3.PackedVectors.pack(r, N=v.frame.N))),
                         (ubv.UT3Frame.apply_transpose, (pw, c)),
                         (ubv.UT3Frame.entries_transpose, (index, c))]
                for op, (sample, res) in pairs:
                    clean = op(v.frame, sample, c=res)
                    dirty = op(bd, sample, c=res)
                    self.assertTrue(self._equal_supercores(clean.coordinates, dirty.coordinates))
                    for ma, mb in zip(clean._coordinate_masks, dirty._coordinate_masks):
                        self.assertTrue(np.array_equal(ma, mb))

    def test_transpose_exact_masks(self):
        ww = _probe_vectors((2,))
        index = _index((2,))
        for C, K, fp in [((), (), False), ((2,), (3,), False), ((), (), True), ((2, 3), (), False), ((), (2, 3), False)]:
            with self.subTest(C=C, K=K, fp=fp):
                v = _uniform_tangent(C, K, force_pad=fp)
                pw = ut3.PackedVectors.pack(ww, N=v.frame.N)
                r = [np.random.randn(*z.shape) for z in v.probe(pw).unpack()]
                c = np.random.randn(*np.asarray(v.apply(pw)).shape)
                pr = ut3.PackedVectors.pack(r, N=v.frame.N)
                for sop in (True, False):
                    K_new = tuple(K) if sop else (2,) + tuple(K)         # sum: K ; keep: W + K (W = (2,))
                    exp = _expected_gauge_masks(v.frame, K_new)
                    outs = [v.frame.probe_transpose(pw, c=pr, sum_over_samples=sop),
                            v.frame.apply_transpose(pw, c=c, sum_over_samples=sop),
                            v.frame.entries_transpose(index, c=c, sum_over_samples=sop)]
                    for JT in outs:
                        for got, e in zip(JT._coordinate_masks, exp):
                            self.assertTrue(np.array_equal(got, e), msg='sop=%s' % sop)

    def test_corewise_garbage_robust(self):
        ww = _probe_vectors((2,))
        index = _index((2,))
        for C, fp in [((), False), ((2,), False), ((), True)]:
            with self.subTest(C=C, fp=fp):
                x = t3.TuckerTensorTrain.randn(*_STRUCT, stack_shape=C)
                xu = ut3.UniformTuckerTensorTrain.from_t3(x, **_PAD_T3) if fp \
                    else ut3.UniformTuckerTensorTrain.from_t3(x)
                xd = _corrupt(xu)
                c = np.random.randn(*((2,) + C))
                zt = [np.random.randn(*((2,) + C + (N,))) for N in _STRUCT[0]]
                pw, pz = ut3.PackedVectors.pack(ww, N=xu.N), ut3.PackedVectors.pack(zt, N=xu.N)
                self.assertTrue(self._equal_supercores(xu.apply_corewise_transpose(pw, c=c).coordinates,
                                                       xd.apply_corewise_transpose(pw, c=c).coordinates))
                self.assertTrue(self._equal_supercores(xu.entries_corewise_transpose(index, c=c).coordinates,
                                                       xd.entries_corewise_transpose(index, c=c).coordinates))
                self.assertTrue(self._equal_supercores(xu.probe_corewise_transpose(pw, c=pz).coordinates,
                                                       xd.probe_corewise_transpose(pw, c=pz).coordinates))


class TestUT3DerivativeHardening(unittest.TestCase):
    """3b-6'd: mask-strict + garbage-robust hardening of the uniform DERIVATIVE probing path (per
    docs/contributor/testing_strategy.md), the jet twin of TestUT3ProbingHardening. Same three guards -- (A)
    garbage-padded inputs leave every derivative op UNCHANGED, (B) exact transpose output masks (the
    derivative gradient carries no order axis, so its masks are the plain gauge masks over K_new), (C)
    forced padding on every core. The perturbation pp is a second garbage-robustness surface."""

    def setUp(self):
        np.random.seed(4)

    @staticmethod
    def _equal_supercores(a, b):
        return all(np.allclose(np.asarray(x), np.asarray(y), atol=1e-8) for x, y in zip(a, b))

    def test_forward_garbage_robust(self):
        ww, pp, index = _probe_vectors((2,)), _pert_vectors((2,)), _index((2,))
        for C, K, fp in [((), (), False), ((2,), (3,), False), ((), (), True), ((2, 3), (), False)]:
            with self.subTest(C=C, K=K, fp=fp):
                v = _uniform_tangent(C, K, force_pad=fp)
                d = _corrupt_tangent(v)
                self.assertTrue(self._equal_supercores(dd.forward(v, 'probe', ww, pp, _ORDER),
                                                       dd.forward(d, 'probe', ww, pp, _ORDER)))
                self.assertTrue(np.allclose(np.asarray(dd.forward(v, 'apply', ww, pp, _ORDER)),
                                            np.asarray(dd.forward(d, 'apply', ww, pp, _ORDER)), atol=1e-8))
                self.assertTrue(np.allclose(np.asarray(dd.forward(v, 'entries', tuple(index), pp, _ORDER)),
                                            np.asarray(dd.forward(d, 'entries', tuple(index), pp, _ORDER)), atol=1e-8))

    def test_transpose_garbage_robust(self):
        ww, pp, index = _probe_vectors((2,)), _pert_vectors((2,)), _index((2,))
        for C, K, fp in [((), (), False), ((2,), (3,), False), ((), (), True)]:
            with self.subTest(C=C, K=K, fp=fp):
                v = _uniform_tangent(C, K, force_pad=fp)
                bd = _corrupt(v.frame)                                    # corrupt the frame padding only
                r = [np.random.randn(*z.shape) for z in dd.forward(v, 'probe', ww, pp, _ORDER)]
                c = np.random.randn(*np.asarray(dd.forward(v, 'apply', ww, pp, _ORDER)).shape)
                T = ubv.UT3Frame
                pairs = [('probe', (r, ww, pp)), ('apply', (c, ww, pp)), ('entries', (c, tuple(index), pp))]
                for kind, args in pairs:
                    clean = dd.tangent_transpose(T, kind, *args, v.frame, _ORDER, sum_over_probes=True)
                    dirty = dd.tangent_transpose(T, kind, *args, bd, _ORDER, sum_over_probes=True)
                    self.assertTrue(self._equal_supercores(clean.coordinates, dirty.coordinates))
                    for ma, mb in zip(clean._coordinate_masks, dirty._coordinate_masks):
                        self.assertTrue(np.array_equal(ma, mb))

    def test_transpose_exact_masks(self):
        ww, pp, index = _probe_vectors((2,)), _pert_vectors((2,)), _index((2,))
        for C, K, fp in [((), (), False), ((2,), (3,), False), ((), (), True), ((2, 3), (), False), ((), (2, 3), False)]:
            with self.subTest(C=C, K=K, fp=fp):
                v = _uniform_tangent(C, K, force_pad=fp)
                r = [np.random.randn(*z.shape) for z in dd.forward(v, 'probe', ww, pp, _ORDER)]
                c = np.random.randn(*np.asarray(dd.forward(v, 'apply', ww, pp, _ORDER)).shape)
                T = ubv.UT3Frame
                for sop in (True, False):
                    K_new = tuple(K) if sop else (2,) + tuple(K)         # the gradient has no order axis
                    exp = _expected_gauge_masks(v.frame, K_new)
                    outs = [dd.tangent_transpose(T, 'probe', r, ww, pp, v.frame, _ORDER, sum_over_probes=sop),
                            dd.tangent_transpose(T, 'apply', c, ww, pp, v.frame, _ORDER, sum_over_probes=sop),
                            dd.tangent_transpose(T, 'entries', c, tuple(index), pp, v.frame, _ORDER, sum_over_probes=sop)]
                    for JT in outs:
                        for got, e in zip(JT._coordinate_masks, exp):
                            self.assertTrue(np.array_equal(got, e), msg='sop=%s' % sop)

    def test_corewise_garbage_robust(self):
        ww, pp, index = _probe_vectors((2,)), _pert_vectors((2,)), _index((2,))
        for C, fp in [((), False), ((2,), False), ((), True)]:
            with self.subTest(C=C, fp=fp):
                x = t3.TuckerTensorTrain.randn(*_STRUCT, stack_shape=C)
                xu = ut3.UniformTuckerTensorTrain.from_t3(x, **_PAD_T3) if fp \
                    else ut3.UniformTuckerTensorTrain.from_t3(x)
                xd = _corrupt(xu)
                c = np.random.randn(*((_ORDER + 1, 2) + C))
                zt = [np.random.randn(*((_ORDER + 1, 2) + C + (N,))) for N in _STRUCT[0]]
                self.assertTrue(self._equal_supercores(
                    dd.corewise_transpose(xu, 'apply', c, ww, pp, _ORDER, sum_over_probes=True),
                    dd.corewise_transpose(xd, 'apply', c, ww, pp, _ORDER, sum_over_probes=True)))
                self.assertTrue(self._equal_supercores(
                    dd.corewise_transpose(xu, 'entries', c, tuple(index), pp, _ORDER, sum_over_probes=True),
                    dd.corewise_transpose(xd, 'entries', c, tuple(index), pp, _ORDER, sum_over_probes=True)))
                self.assertTrue(self._equal_supercores(
                    dd.corewise_transpose(xu, 'probe', zt, ww, pp, _ORDER, sum_over_probes=True),
                    dd.corewise_transpose(xd, 'probe', zt, ww, pp, _ORDER, sum_over_probes=True)))


# ----------------------------------------------------------------- S0c: transpose output hygiene
_NONMIN = ((5, 7, 6), (2, 3, 2), (1, 2, 3, 1))   # TT slack: r2 = 3 > n2 * r3 = 2 (non-minimal frame)
_GARBAGE = 1e6                                   # the 1e6*(1 - mask) padding fill of the garbage inputs


def _ragged_frame_ranks(rframe):
    """Per-core (down, up, coordinate-left, coordinate-right) ranks read off a RAGGED frame's core SHAPES --
    the ground truth for a transpose output's real extent, derived without touching any uniform mask. The
    coordinate of core i spans ``(rL_i, nD_i, rR_(i+1))``: the left frame core's left rank and the right
    frame core's right rank (the gauge shift)."""
    return ([D.shape[-2] for D in rframe.down_tucker_cores], [U.shape[-2] for U in rframe.up_tt_cores],
            [L.shape[-3] for L in rframe.left_tt_cores], [R.shape[-1] for R in rframe.right_tt_cores])


def _stacked_prefix(ranks_per_element, C, size):
    """Prefix masks ``(len,)+C+(size,)`` from one rank list per ``C`` element (row-major), or from a single
    rank list shared by every element (a stack of one ragged object)."""
    R = np.asarray(ranks_per_element).T                                  # (len, n_elements)
    R = R.reshape((R.shape[0],) + (tuple(C) if R.shape[1] > 1 else (1,) * len(C)))
    return _prefix(np.broadcast_to(R, (R.shape[0],) + tuple(C)), size)


def _indicator(rows, left, middle, right, shape, N):
    """Real-slot indicators of a (tucker, tt) supercore pair from per-axis masks, each ``(d,)+S+(size,)``:
    ``rows x physical prefix`` on the tucker supercore ``(d,)+S+(rows, N)``, ``left x middle x right`` on
    the tt supercore ``(d,)+S+(left, middle, right)``."""
    sm = _prefix(np.asarray(shape), N).reshape((len(shape),) + (1,) * (rows.ndim - 2) + (1, N))
    return (rows[..., :, None] & sm,
            left[..., :, None, None] & middle[..., None, :, None] & right[..., None, None, :])


class TestTransposeOutputHygiene(unittest.TestCase):
    """S0c: every uniform transpose that holds the frame's / point's masks returns its padding as exact zeros. Per
    face (probe, apply, entries; the tangent transposes ``utv_*_transpose`` and the corewise ones
    ``ut3_*_corewise_transpose``), over default and forced padding, C stacks (multi-axis), a tangent stack K, both
    ``sum_over_samples``, a varying-rank C stack and a non-minimal frame:

    (a) the exact output masks, derived from the RAGGED frame's / point's core shapes (not from any uniform
        mask, so the check is not circular);
    (b) the real block is the ragged face's, per stack element (on the element's ragged frame or point, read off
        the uniform one with ``to_t3frame`` / ``to_t3``), to 1e-12;
    (c) every padded slot is exactly zero;
    (d) garbage (``1e6 * (1 - mask)``) in the frame's / point's padding leaves the whole output unchanged.

    Without the masks (the engine's on entry and exit, and the tangent faces' own re-mask), (c) fails: the negative
    control, so that (c) and (d) cannot pass vacuously. Together (b) and (c) pin the effective output mask exactly
    wherever the real value is nonzero."""

    _W = (2,)

    def _vectors(self, shape, seed):
        np.random.seed(seed)
        return [np.random.randn(*(self._W + (n,))) for n in shape]

    def _index(self, shape):
        np.random.seed(12)
        return np.stack([np.random.randint(0, n, size=self._W) for n in shape], axis=0)

    def _assert_hygiene(self, out, ind, dirty):
        for j in range(2):
            o = np.asarray(out[j])
            self.assertEqual(o.shape, ind[j].shape)
            self.assertTrue(np.all(o[~ind[j]] == 0), 'padding not zero')                            # (c)
            self.assertTrue(np.array_equal(np.asarray(dirty[j]), o), 'garbage leaked')              # (d)

    def _assert_real_block(self, out, ragged_of, lead, C):
        """(b): element ``cc`` of the output's ``C`` stack, cut to the ragged blocks' extents, is the ragged face's."""
        for cc in np.ndindex(*C):
            ragged = ragged_of(cc)                                     # (tucker blocks, tt blocks), stack ``lead``
            for j in range(2):
                for i, block in enumerate(ragged[j]):
                    block = np.asarray(block)
                    real = np.asarray(out[j][i])[(slice(None),) * len(lead) + cc
                                                 + tuple(slice(0, n) for n in block.shape[len(lead):])]
                    scale = max(float(np.abs(block).max(initial=0.0)), 1.0)
                    self.assertLess(float(np.abs(real - block).max(initial=0.0)), 1e-12 * scale, 'real block')

    def _assert_needs_the_masks(self, op, dirty, ind):
        """The negative control: with every mask removed -- the engine's entry masks (``_UNIFORM_MASKS`` emptied), its
        exit mask (``_mask_variable`` the identity) and the tangent faces' own re-mask -- (c) fails on the garbage."""
        identity = lambda name, value, setting: value
        with unittest.mock.patch.object(sampling_variables, '_UNIFORM_MASKS', {}), \
                unittest.mock.patch.object(sampling_variables, '_mask_variable', identity), \
                unittest.mock.patch.object(ufv_masking, 'ufv_apply_coordinates_masks', lambda c, shape, masks: tuple(c)):
            unmasked = op(dirty)
        with self.assertRaisesRegex(AssertionError, 'padding not zero'):
            self._assert_hygiene(unmasked, ind, unmasked)

    @staticmethod
    def _element(tree, cc):
        """Element ``cc`` of a nested tree shaped like the stack (``to_t3frame`` / ``to_t3`` of a stacked object)."""
        for k in cc:
            tree = tree[k]
        return tree

    # -- the tangent transposes (utv_*_transpose) -------------------------------------------------------------
    def _frames(self):
        """(label, uniform frame, the ragged frame(s) it represents)."""
        np.random.seed(7)
        cases = []
        for C in [(), (2,), (2, 3)]:
            x = t3.TuckerTensorTrain.randn(*_STRUCT, stack_shape=C)
            for fp in (False, True):
                xu = ut3.UniformTuckerTensorTrain.from_t3(x, **_PAD_T3) if fp \
                    else ut3.UniformTuckerTensorTrain.from_t3(x)
                cases.append(('manifold C=%s pad=%s' % (C, fp), t3m.MANIFOLD.base_point(xu).frame, [t3m.MANIFOLD.base_point(x).frame]))
                cases.append(('corewise C=%s pad=%s' % (C, fp), ubv._frame_of(ufv_conversions.ut3_corewise_frame(xu.data)),
                              [bvf.T3Frame(*fv_conversions.t3_corewise_frame(x.data))]))
        rfs = [bvf.t3_orthogonal_representations(t3.TuckerTensorTrain.randn(*s)).frame for s in _HETERO]
        cases.append(('varying C', ubv.UT3Frame.stack([ubv.UT3Frame.from_t3frame(f, **_HETERO_PAD) for f in rfs]), rfs))
        xn = t3.TuckerTensorTrain.randn(*_NONMIN)
        self.assertFalse(bool(np.all(xn.has_minimal_ranks())))
        cases.append(('non-minimal', t3m.MANIFOLD.base_point(ut3.UniformTuckerTensorTrain.from_t3(xn)).frame,
                      [t3m.MANIFOLD.base_point(xn).frame]))
        return cases

    def _tangent_wrappers(self, shape, N, C, K):
        """(name, uniform face, ragged face, residual) -- each face a function of (frame data, sum_over_samples); the
        uniform faces take the sample and the probe residual packed to the frame's ``N``."""
        ww, index = self._vectors(shape, 9), self._index(shape)
        np.random.seed(13)
        S = self._W + tuple(K) + tuple(C)
        z = [np.random.randn(*(S + (n,))) for n in shape]
        c = np.random.randn(*S)
        ww_u, z_u = packing.pack_vectors(ww, N=N), packing.pack_vectors(z, N=N)
        return [
            ('probe', lambda f, s: utvs.utv_probe_transpose(f, ww_u, z_u, sum_over_samples=s),
             lambda f, r, s: bprobing.tv_probe_transpose(f, ww, r, sum_over_samples=s), z),
            ('apply', lambda f, s: utvs.utv_apply_transpose(f, ww_u, c, sum_over_samples=s),
             lambda f, r, s: bapply.tv_apply_transpose(f, ww, r, sum_over_samples=s), c),
            ('entries', lambda f, s: utvs.utv_entries_transpose(f, index, c, sum_over_samples=s),
             lambda f, r, s: bentries.tv_entries_transpose(f, tuple(index), r, sum_over_samples=s), c),
        ]

    @staticmethod
    def _residual_element(res, n_lead, cc):
        """Element ``cc`` of a residual's ``C`` stack, which sits after its ``n_lead`` axes (W + K)."""
        sl = (slice(None),) * n_lead + tuple(cc)
        return [r[sl] for r in res] if isinstance(res, list) else res[sl]

    def test_tangent_transposes(self):
        for label, uframe, rframes in self._frames():
            C = tuple(uframe.stack_shape)
            tabs = [_ragged_frame_ranks(f) for f in rframes]
            sizes = (uframe.nD, uframe.nU, uframe.rL, uframe.rR)
            gauge_C = [_stacked_prefix([t[fam] for t in tabs], C, sizes[fam]) for fam in range(4)]
            dirty_frame = _corrupt(uframe, _GARBAGE).data
            elements = uframe.to_t3frame()
            for K in [(), (3,)]:
                for name, op, ragged, res in self._tangent_wrappers(uframe.shape, uframe.N, C, K):
                    for sop in (True, False):
                        with self.subTest(case=label, K=K, op=name, sum_over_samples=sop):
                            out = op(uframe.data, sop)
                            K_new = tuple(K) if sop else self._W + tuple(K)
                            exp = tuple(_bc_over_K(m, K_new) for m in gauge_C)
                            read = ufv_masking.ufv_coordinate_masks_over_stack(uframe.data[5], C, K_new + C)
                            self.assertEqual(len(out), 2)                                        # (a) bare (V, H)
                            for got, e in zip(read, exp):                    # read through the frame's gauge masks
                                self.assertTrue(np.array_equal(got, e), 'coordinate masks')
                            down, up, left, right = exp
                            ind = _indicator(up, left, down, right, uframe.shape, uframe.N)
                            dirty = op(dirty_frame, sop)
                            self._assert_hygiene(out, ind, dirty)                                # (c), (d)
                            self._assert_real_block(                                             # (b)
                                out, lambda cc: ragged(self._element(elements, cc).data,
                                                       self._residual_element(res, len(self._W) + len(K), cc), sop),
                                K_new, C)
                            self._assert_needs_the_masks(lambda f: op(f, sop), dirty_frame, ind)

    # -- the corewise transposes (ut3_*_corewise_transpose) ---------------------------------------------------
    def _points(self):
        """(label, uniform point, the ragged point(s) it represents)."""
        np.random.seed(8)
        cases = []
        for C in [(), (2,), (2, 3)]:
            x = t3.TuckerTensorTrain.randn(*_STRUCT, stack_shape=C)
            for fp in (False, True):
                xu = ut3.UniformTuckerTensorTrain.from_t3(x, **_PAD_T3) if fp \
                    else ut3.UniformTuckerTensorTrain.from_t3(x)
                cases.append(('C=%s pad=%s' % (C, fp), xu, [x]))
        xs = [t3.TuckerTensorTrain.randn(*s) for s in _HETERO]
        pad = dict(N=_HETERO_PAD['N'], n=_HETERO_PAD['nD'], r=_HETERO_PAD['rL'])
        cases.append(('varying C', ut3.UniformTuckerTensorTrain.stack(
            [ut3.UniformTuckerTensorTrain.from_t3(x, **pad) for x in xs]), xs))
        xn = t3.TuckerTensorTrain.randn(*_NONMIN)
        cases.append(('non-minimal', ut3.UniformTuckerTensorTrain.from_t3(xn), [xn]))
        return cases

    def _corewise_wrappers(self, shape, N, C, K):
        """(name, uniform face, ragged face, residual) -- each face a function of (point data, sum_over_samples); the
        uniform faces take the sample and the probe residual packed to the point's ``N``."""
        ww, index = self._vectors(shape, 9), self._index(shape)
        np.random.seed(14)
        S = self._W + tuple(K) + tuple(C)
        z = [np.random.randn(*(S + (n,))) for n in shape]
        c = np.random.randn(*S)
        ww_u, z_u = packing.pack_vectors(ww, N=N), packing.pack_vectors(z, N=N)
        return [
            ('probe', lambda d, s: ut3s.ut3_probe_corewise_transpose(d, ww_u, z_u, sum_over_samples=s),
             lambda x, r, s: bprobing.t3_probe_corewise_transpose(x, ww, r, sum_over_samples=s), z),
            ('apply', lambda d, s: ut3s.ut3_apply_corewise_transpose(d, ww_u, c, sum_over_samples=s),
             lambda x, r, s: bapply.t3_apply_corewise_transpose(x, ww, r, sum_over_samples=s), c),
            ('entries', lambda d, s: ut3s.ut3_entries_corewise_transpose(d, index, c, sum_over_samples=s),
             lambda x, r, s: bentries.t3_entries_corewise_transpose(x, tuple(index), r, sum_over_samples=s), c),
        ]

    def test_corewise_transposes(self):
        for label, xu, xs in self._points():
            C = tuple(xu.stack_shape)
            tk_C = _stacked_prefix([list(x.tucker_ranks) for x in xs], C, xu.n)       # (d,)+C+(n,)
            tt_C = _stacked_prefix([list(x.tt_ranks) for x in xs], C, xu.r)           # (d+1,)+C+(r,)
            dirty_data = _corrupt(xu, _GARBAGE).data
            elements = xu.to_t3()
            for K in [(), (3,)]:
                for name, op, ragged, res in self._corewise_wrappers(xu.shape, xu.N, C, K):
                    for sop in (True, False):
                        with self.subTest(case=label, K=K, op=name, sum_over_samples=sop):
                            out = op(xu.data, sop)
                            lead = tuple(K) if sop else self._W + tuple(K)                # the output's extra stack
                            tk, tt = _bc_over_K(tk_C, lead), _bc_over_K(tt_C, lead)
                            ind = _indicator(tk, tt[:-1], tk, tt[1:], xu.shape, xu.N)     # (a) the point's masks
                            self._assert_hygiene(out, ind, op(dirty_data, sop))           # (c), (d)
                            self._assert_real_block(                                      # (b)
                                out, lambda cc: ragged(self._element(elements, cc).data,
                                                       self._residual_element(res, len(self._W) + len(K), cc), sop),
                                lead, C)
                            self._assert_needs_the_masks(lambda d: op(d, sop), dirty_data, ind)


if __name__ == '__main__':
    unittest.main()
