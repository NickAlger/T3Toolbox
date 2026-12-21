'''Tests for the frontend local model, ``fitting.local_model`` / ``fitting.LocalModel`` (P16: over the oracle).

One ``fitting.LocalModel`` serves every **oracle** (here the least-squares one, of the kinds apply / entries / probe,
plain or along lines) and every **geometry** (manifold / corewise, ragged / uniform, shared). The headline oracle is
**exact dense ground truth**: the sampling forward is linear in the ambient tensor, so the least-squares objective is
exactly quadratic and the Gauss-Newton model is the exact restriction of the objective to the affine tangent space
``r + 𝒥(dense p)``, where ``dense p`` is ``p.to_dense()`` for *both* geometries (manifold: the vector's tensor, the
same for every representative; corewise: the sum-of-core-swaps at ``(B,G,G,G)``). On a manifold geometry the gradient
and the Hessian products are covectors (``T3Cotangent``), applied to a vector with ``pair``. Derivative data are
checked against the independent dense oracle ``tests/oracle_sweeps/oracle.py`` (exact polynomial interpolation, no
library jet code). We also check the two-form consistency, that the model reads the vector (any representative of
``p`` gives its gauged form's result), the matched pair (manifold covectors annihilate the gauge directions, corewise
is the bare transpose), GN symmetry, the ``J`` / ``Jᵀ`` adjoint against the frame's transposes, the residual weights,
and that the frontend model is its backend twin (``bfit.local_model`` on the same oracle and batch, built here).
'''

import contextlib
import functools
import dataclasses as dc
import unittest

import numpy as np

import t3toolbox.tucker_tensor_train as t3
import t3toolbox.uniform_tucker_tensor_train as ut3
import t3toolbox.uniform_tangent_vectors as ubv
import t3toolbox.tangent_vectors as bvf
import t3toolbox.manifold as t3m
import t3toolbox.corewise_vectors as cv
import t3toolbox.backend.optimization.geometry as bgeo
import t3toolbox.backend.algebra.sharing as bsharing
import t3toolbox.backend.optimization.optimizers as bopt
import t3toolbox.backend.optimization.fitting as bfit
import t3toolbox.backend.optimization.uniform_fitting as ufit
import t3toolbox.fitting as fitting
import t3toolbox.backend.base.corewise as cw
import t3toolbox.safety as safety
from t3toolbox.backend.base.common import jax_available
from t3toolbox.fitting import LeastSquaresOracle, LeastSquaresBatch
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), 'oracle_sweeps'))
import _derivative_data as dd       # derivative data from the merged methods (P13b)
import _fits as F                   # the 2026.5.0 vocabulary (kind names, derivative data) in the new form (P16)
import oracle as dense_oracle       # independent dense oracles for the six old kinds (no library jet code)

SHAPE = (7, 8, 9)
TUCKER_RANKS = (3, 4, 2)
TT_RANKS = (1, 2, 3, 1)
N_SAMPLES = 20
KINDS = ('apply', 'entries', 'probe')
GEOMS = {'manifold': t3m.MANIFOLD, 'corewise': t3m.COREWISE}
# tol: manifold matches to ~1e-13, corewise to ~1e-9 (large raw-core magnitudes) -> a relative band.
RTOL, ATOL = 1e-9, 1e-9


def _tied(x, labels):   # a T3's cores (tucker_cores, tt_cores), its Tucker factors tied by the mean
    return bsharing.tucker_tie_factors(x[0], labels), tuple(x[1])


def _ragged(t):
    return isinstance(t, (bvf.T3Tangent, bvf.T3Cotangent))


def _raw(t):
    """The coordinates of a tangent of either layer: ``(V, H)``, cores (ragged) or supercores (uniform)."""
    return t.coordinates


def _dot(a, b):
    """The bare coordinate dot of two tangents of either layer."""
    return a.coordinate_dot(b)


def _norm(a):
    return a.coordinate_norm()


def _act(c, v):
    '''A covector applied to a vector: ``c.pair(v)``, what a model's gradient and Hessian products are on every
    geometry.'''
    return c.pair(v)


def _cnorm(t):
    '''The bare coordinate norm of a tangent or a cotangent, per stack element.'''
    return cw.corewise_stack_norm(tuple(t.coordinates[:2]), len(t.stack_shape))


def _vector_of(geometry, blm, p):
    '''The coordinates of the tangent ``p`` as the backend model reads a vector: gauged on a manifold geometry; on a
    corewise one the geometry's Riesz image (the tied projection when shared, else ``p`` itself).'''
    return p.gauged().coordinates if fitting._is_manifold(geometry) else blm.riesz(p.coordinates)


def _view_of(geometry, blm, c):
    '''What the frontend model returns for the backend model's covector ``c``: ``c``'s coordinates, on every
    geometry.'''
    return c


def _coordinates_close(a, b, rtol, atol):
    """Per stack element, ``||a - b|| <= atol + rtol * max(||a||, ||b||)`` on the coordinates of two tangents at one
    frame (what the corewise geometry's vectors are; on the manifold the model's outputs are gauged, so this compares
    the vectors there too)."""
    n = len(a.stack_shape)
    ra, rb = _raw(a)[:2], _raw(b)[:2]
    dn = cw.corewise_stack_norm(cw.corewise_sub(ra, rb), n)
    return dn <= atol + rtol * np.maximum(cw.corewise_stack_norm(ra, n), cw.corewise_stack_norm(rb, n))


def _at(model):
    """Where the model's vectors live: its frame on a manifold geometry, the point itself on a corewise one."""
    return model.frame if fitting._is_manifold(model.geometry) else model.base_point


def _randn(geometry, model, stack_shape=(), **kw):
    """A random tangent at the model's frame (on a shared manifold, at its base point)."""
    if isinstance(geometry, t3m.SharedManifoldGeometry):
        return geometry.randn(model.base_point, stack_shape)
    return geometry.randn(_at(model), tangent_stack_shape=stack_shape, **kw)


def _retract(geometry, model, p):
    """The geometry's retraction of ``p`` from the model's point (the companion computed afresh; on a corewise
    geometry the model's base point is the point)."""
    return geometry.retract(model.base_point, p)


def _frames_bitwise(a, b):
    """Bitwise equal frames of either layer (the uniform ones: supercores, padding included, and masks); on a corewise
    geometry the frames are points."""
    if isinstance(a, (ubv.UT3Frame, ut3.UniformTuckerTensorTrain)):
        return a.masks == b.masks and cw.corewise_equal(a.supercores, b.supercores)
    return cw.corewise_equal(a.data, b.data)


def _frame(geometry, x):
    """The frame a geometry puts at ``x``: the manifold's orthonormal frame; on a corewise geometry the point."""
    if isinstance(geometry, (t3m.ManifoldGeometry, t3m.SharedManifoldGeometry)):
        return geometry.base_point(x).frame
    return geometry.base_point(x)


def _project(geometry, p, model=None):
    """The vector the model reads for the tangent ``p``: on a manifold geometry ``p`` itself, in gauged coordinates;
    on a corewise one ``p`` through the backend's Riesz map (the per-group mean when shared, the identity otherwise)."""
    if isinstance(geometry, (t3m.ManifoldGeometry, t3m.SharedManifoldGeometry)):
        return p.gauged()
    raw = model.backend.riesz(p.coordinates)
    if isinstance(p, cv.UT3CorewiseTangent):
        return cv.UT3CorewiseTangent(tuple(raw[:2]), p.shape, p.masks)
    return cv.T3CorewiseTangent(raw)


def _dense(geometry, p, model):
    """The dense tensor of the vector ``p`` at the model's point: the manifold tangent's, or on a corewise geometry
    the pushforward at the point."""
    if isinstance(geometry, (t3m.ManifoldGeometry, t3m.SharedManifoldGeometry)):
        return p.to_dense()
    return _at(model).pushforward(p).to_dense()


def _backend_geometry(geometry, x):
    '''The backend geometry of a frontend one at ``x``, built here, independently of ``fitting.backend_geometry``
    (uniform: ``from_point``, so ``x`` must be minimal).'''
    sharing = geometry.sharing if isinstance(geometry, (t3m.CorewiseGeometry, t3m.SharedManifoldGeometry)) else None
    base = (t3m.COREWISE if isinstance(geometry, t3m.CorewiseGeometry)
            else t3m.MANIFOLD if isinstance(geometry, t3m.SharedManifoldGeometry) else geometry)
    if isinstance(x, ut3.UniformTuckerTensorTrain):
        cls = bgeo.UniformCorewiseGeometryOps if base is t3m.COREWISE else bgeo.UniformManifoldGeometryOps
        return cls.from_point(x.data, sharing)
    geom = bgeo.ManifoldGeometryOps() if isinstance(base, t3m.ManifoldGeometry) else bgeo.CorewiseGeometryOps()
    return geom if sharing is None else geom.with_sharing(sharing, x.shape)


def _backend_model(geometry, oracle, batch, x, **kw):
    '''The backend twin of ``fitting.local_model(geometry, oracle, batch, x, **kw)``, built here from the backend pieces
    (the batch packed for a uniform ``x`` when its sample is ragged; an entries index given as one array is packed
    already).'''
    if isinstance(x, ut3.UniformTuckerTensorTrain) and isinstance(batch.sample, (tuple, list)):
        batch = ufit.pack_batch(batch, x.N)
    return bfit.local_model(_backend_geometry(geometry, x), oracle, batch, (x.data[0], x.data[1]), **kw)


def _model(geometry, x, kind, sample, data, order=None, weight=None, **kw):
    '''The frontend model of a fit stated in the 2026.5.0 vocabulary (``F.old_vocabulary``: derivative data along lines,
    a derivative-convention weight).'''
    oracle, batch = F.old_vocabulary(kind, sample, data, tuple(x.shape), order, weight)
    return fitting.local_model(geometry, oracle, F.frontend_batch(batch, x), x, **kw)


def _pair(geometry, x, kind, sample, data, order=None, weight=None, **kw):
    '''(the frontend model, its backend twin) on the same oracle and batch.'''
    oracle, batch = F.old_vocabulary(kind, sample, data, tuple(x.shape), order, weight)
    return (fitting.local_model(geometry, oracle, F.frontend_batch(batch, x), x, **kw),
            _backend_model(geometry, oracle, batch, x, **kw))


def apply_dense(T, ww, n_c):
    '''Sample-space all-modes apply of a dense (possibly C-stacked) tensor: ``T(w_1,...,w_d)`` per sample.
    ``T`` is ``C + (N_1,...,N_d)``, each ``ww[i]`` is ``(W,) + (N_i,)``; returns ``W + C``.'''
    d = len(ww)
    c_axes, mode_axes, w_axis = list(range(n_c)), [n_c + i for i in range(d)], n_c + d
    ops = [T, c_axes + mode_axes]
    for i in range(d):
        ops += [ww[i], [w_axis, mode_axes[i]]]
    ops += [[w_axis] + c_axes]
    return np.einsum(*ops)


def entries_dense(T, index, n_c):
    '''Entries of a dense tensor at integer ``index`` (``d`` arrays of one shape ``W``): ``T[index]``, returned
    ``W + C``.'''
    n_w = np.ndim(index[0])
    sel = (slice(None),) * n_c + tuple(index)
    return np.moveaxis(T[sel], tuple(range(n_c, n_c + n_w)), tuple(range(n_w)))


def dense_probe(T, ww, n_c):
    '''Probes of a dense tensor: leave mode ``i`` free, contract the rest. Returns ``d`` arrays ``W+C+(Ni,)``.'''
    d = len(ww)
    c_axes, mode_axes, w_axis = list(range(n_c)), [n_c + i for i in range(d)], n_c + d
    out = []
    for free in range(d):
        ops = [T, c_axes + mode_axes]
        for j in range(d):
            if j != free:
                ops += [ww[j], [w_axis, mode_axes[j]]]
        ops += [[w_axis] + c_axes + [mode_axes[free]]]
        out.append(np.einsum(*ops))
    return out


_TRANSPOSE = {'apply': bvf.T3Frame.apply_transpose, 'entries': bvf.T3Frame.entries_transpose,
              'probe': bvf.T3Frame.probe_transpose}


def _transpose(s, c):
    '''𝒥ᵀ c at the model of ``s``: the frame's transpose on a manifold geometry, the point's corewise transpose on a
    corewise one (the model's frame is the point); a covector.'''
    if fitting._is_manifold(s['geometry']):
        return _TRANSPOSE[s['kind']](s['frame'], s['sample'], c=c)
    return getattr(s['frame'], s['kind'] + '_corewise_transpose')(s['sample'], c=c)


def _setup(kind, geom_name, C):
    '''Build a model of one (kind, geometry, frame-stack C), plus the dense forward oracle and the kind-aware
    sample-space reducers (samp_add / samp_dot / rand_like). The data ``y`` are one dataset shared by the stack
    (size-1 ``C`` axes, of the type of ``z``); each element's residual is ``r_c = z(x_c) - y``, from the dense
    forward. One dict per call.'''
    np.random.seed(0)
    x = t3.TuckerTensorTrain.randn(SHAPE, TUCKER_RANKS, TT_RANKS, stack_shape=C)
    geometry = GEOMS[geom_name]
    m, n_c, n_w = N_SAMPLES, len(C), 1
    if kind == 'apply':
        sample = [np.random.randn(m, N) for N in SHAPE]
        dense_fwd = lambda T: apply_dense(T, sample, n_c)
    elif kind == 'entries':
        sample = tuple(np.random.randint(0, N, size=m) for N in SHAPE)          # d members, W = (m,)
        dense_fwd = lambda T: entries_dense(T, sample, n_c)
    else:  # probe -- vector-valued (one free mode each)
        sample = [np.random.randn(m, N) for N in SHAPE]
        dense_fwd = lambda T: dense_probe(T, sample, n_c)
    z = dense_fwd(x.to_dense())
    if kind == 'probe':
        y = [np.random.randn(m, N).reshape((m,) + (1,) * n_c + (N,)) for N in SHAPE]   # shared by C: size-1 axes
        r = [zi - yi for zi, yi in zip(z, y)]
        samp_dot = lambda a, b: sum(np.sum(ai * bi, axis=tuple(range(n_w)) + (ai.ndim - 1,))
                                    for ai, bi in zip(a, b))
        samp_add = lambda a, b: [ai + bi for ai, bi in zip(a, b)]
        rand_like = lambda v: [np.random.randn(*vi.shape) for vi in v]
    else:
        y = np.random.randn(m).reshape((m,) + (1,) * n_c)                          # shared by C: size-1 axes
        r = z - y
        samp_dot = lambda a, b: np.sum(a * b, axis=tuple(range(n_w)))
        samp_add = lambda a, b: a + b
        rand_like = lambda v: np.random.randn(*v.shape)
    oracle, batch = LeastSquaresOracle(), LeastSquaresBatch(kind, (), sample, y)
    model = fitting.local_model(geometry, oracle, batch, x)
    return dict(x=x, geometry=geometry, geom_name=geom_name, model=model, frame=_at(model), oracle=oracle,
                batch=batch, kind=kind, sample=sample, y=y, r=r, c=0.5 * samp_dot(r, r), n_c=n_c, n_w=n_w,
                dense_fwd=dense_fwd, samp_dot=samp_dot, samp_add=samp_add, rand_like=rand_like)


def _raw_step(s):
    '''A raw (any-gauge) trial tangent at the model's frame -- ungauged coordinates on the manifold (the model must
    read the vector), a Gaussian core-space vector at the point on a corewise geometry.'''
    if fitting._is_manifold(s['geometry']):
        return t3m.MANIFOLD.randn(s['frame'], entrywise=True)
    return t3m.COREWISE.randn(s['frame'])


class TestLocalModel(unittest.TestCase):
    '''The generic GN model, parameterized over the sampling kind, the geometry, and the frame stack C.'''

    def test_dense_truth(self):
        '''HEADLINE: model.evaluate(p) == ½‖r + 𝒥(dense p)‖² from the tangent's dense tensor (both geometries), and
        the objective is ½‖r‖² with r from the dense forward, per element of a frame stack C (one y for all).'''
        for kind in KINDS:
            for geom_name in GEOMS:
                for C in [(), (2,)]:
                    with self.subTest(kind=kind, geom=geom_name, C=C):
                        s = _setup(kind, geom_name, C)
                        p = _raw_step(s)
                        Pp_dense = _dense(s['geometry'], _project(s['geometry'], p, s['model']), s['model'])
                        res = s['samp_add'](s['r'], s['dense_fwd'](Pp_dense))
                        oracle = 0.5 * s['samp_dot'](res, res)
                        self.assertTrue(np.allclose(s['model'].evaluate(p), oracle, rtol=RTOL, atol=ATOL))
                        self.assertTrue(np.allclose(s['model'].objective_value, s['c'], rtol=RTOL, atol=ATOL))
                        self.assertEqual(np.shape(s['model'].objective_value), C)

    def test_two_form_consistency(self):
        '''m(p) == c + ⟨g, p⟩ + ½⟨H p, p⟩ (the gn_hessian-based quadratic term), both geometries.'''
        for kind in KINDS:
            for geom_name in GEOMS:
                for C in [(), (2,)]:
                    with self.subTest(kind=kind, geom=geom_name, C=C):
                        s = _setup(kind, geom_name, C)
                        model, p = s['model'], _raw_step(s)
                        two_form = (model.objective_value + _act(model.gradient, p)
                                    + 0.5 * _act(model.gn_hessian(p), p))
                        self.assertTrue(np.allclose(model.evaluate(p), two_form, rtol=RTOL, atol=ATOL))

    def test_regularizer(self):
        '''An IdentityRegularizer folds ρ=½λ‖X‖² into the frontend LocalModel on all kinds/geometries:
        the two-form identity `m(p)=c+⟨g,p⟩+½⟨Hp,p⟩` and `gn_quadratic==⟨Hp,p⟩` still hold (reg folded
        consistently across all five methods) and the objective gains ρ.'''
        lam = 0.4
        BOPS = {'manifold': bgeo.ManifoldGeometryOps(), 'corewise': bgeo.CorewiseGeometryOps()}
        for kind in KINDS:
            for geom_name in GEOMS:
                with self.subTest(kind=kind, geom=geom_name):
                    s = _setup(kind, geom_name, ())
                    R = bopt.IdentityRegularizer(lam)
                    model = fitting.local_model(s['geometry'], s['oracle'], s['batch'], s['x'], regularizer=R)
                    p = _raw_step(s)
                    two_form = (model.objective_value + _act(model.gradient, p)
                                + 0.5 * _act(model.gn_hessian(p), p))
                    self.assertTrue(np.allclose(model.evaluate(p), two_form, rtol=RTOL, atol=ATOL))
                    self.assertTrue(np.allclose(model.gn_quadratic(p),
                                                _act(model.gn_hessian(p), p), rtol=RTOL, atol=ATOL))
                    rho = float(R.value(BOPS[geom_name], s['x'].data))                   # at the point
                    self.assertTrue(np.allclose(model.objective_value, s['c'] + rho, rtol=RTOL, atol=ATOL))

    def test_uniform_regularizer(self):
        '''S3b: the uniform-layer model supports the same regularizer (roll-your-own uniform reg): the
        two-form / `gn_quadratic==pᵀHp` identities hold with reg, and the uniform objective matches the
        ragged model's exactly (the equivalence contract).'''
        np.random.seed(0)
        R = bopt.IdentityRegularizer(0.4)
        Xr = t3.TuckerTensorTrain.randn((6, 7, 8), (2, 3, 2), (1, 2, 2, 1))   # minimal / realizable ranks
        Xu = ut3.UniformTuckerTensorTrain.from_t3(Xr)
        ww = [np.random.randn(20, N) for N in (6, 7, 8)]
        y = [np.random.randn(20, N) for N in (6, 7, 8)]
        oracle, batch = LeastSquaresOracle(), LeastSquaresBatch('probe', (), ww, y)
        for ug, rg in [(t3m.MANIFOLD, t3m.MANIFOLD), (t3m.COREWISE, t3m.COREWISE)]:
            with self.subTest(geom=type(ug).__name__):
                um = fitting.local_model(ug, oracle, batch.pack(N=Xu.N), Xu, regularizer=R)
                rm = fitting.local_model(rg, oracle, batch, Xr, regularizer=R)
                p = ug.randn(_at(um))
                two_form = (um.objective_value + _act(um.gradient, p)
                            + 0.5 * _act(um.gn_hessian(p), p))
                self.assertTrue(np.allclose(um.evaluate(p), two_form, rtol=RTOL, atol=1e-7))
                self.assertTrue(np.allclose(um.gn_quadratic(p),
                                            _act(um.gn_hessian(p), p), rtol=RTOL, atol=1e-7))
                self.assertTrue(np.allclose(um.objective_value, rm.objective_value, rtol=RTOL, atol=1e-7))

    def test_razor_self_containment(self):
        '''The model reads the vector: a representative p gives the result of its gauged form (manifold), of its
        projection (corewise: the identity).'''
        for kind in KINDS:
            for geom_name in GEOMS:
                for C in [(), (2,)]:
                    with self.subTest(kind=kind, geom=geom_name, C=C):
                        s = _setup(kind, geom_name, C)
                        model, p = s['model'], _raw_step(s)
                        Pp = _project(s['geometry'], p, s['model'])
                        self.assertTrue(np.allclose(model.evaluate(p), model.evaluate(Pp), rtol=RTOL, atol=ATOL))
                        self.assertTrue(_coordinates_close(model.gn_hessian(p), model.gn_hessian(Pp), RTOL,
                                                           ATOL).all())

    def test_matched_pair(self):
        '''The structural matched pair: on MANIFOLD the gradient and the Hessian products are covectors whose
        coordinates annihilate the gauge directions (they come from the transposes); on COREWISE g is the bare 𝒥ᵀr
        (the point's corewise transpose, with r from the dense forward).'''
        for kind in KINDS:
            for C in [(), (2,)]:
                with self.subTest(kind=kind, C=C):
                    sm = _setup(kind, 'manifold', C)
                    q = _raw_step(sm)
                    n = q - q.gauged()                                           # a gauge direction
                    for c in (sm['model'].gradient, sm['model'].gn_hessian(q)):
                        self.assertIsInstance(c, bvf.T3Cotangent)
                        self.assertTrue(np.all(np.abs(c.coordinate_dot(n)) <= 1e-10 * _cnorm(c) * _cnorm(n)))

                    sc = _setup(kind, 'corewise', C)
                    bare = _raw(_transpose(sc, sc['r']))
                    gd = _raw(sc['model'].gradient)
                    for a, b in zip(gd[0] + gd[1], bare[0] + bare[1]):   # corewise gradient == bare 𝒥ᵀr, no Π
                        self.assertTrue(np.allclose(a, b, rtol=1e-10, atol=1e-10))

    def test_gn_hessian_symmetric(self):
        '''The GN normal operator is symmetric: ⟨H p, q⟩ == ⟨H q, p⟩ (both geometries).'''
        for kind in KINDS:
            for geom_name in GEOMS:
                with self.subTest(kind=kind, geom=geom_name):
                    s = _setup(kind, geom_name, ())
                    model, p, q = s['model'], _raw_step(s), _raw_step(s)
                    lhs = float(_act(model.gn_hessian(p), q))
                    rhs = float(_act(model.gn_hessian(q), p))
                    self.assertTrue(np.allclose(lhs, rhs, rtol=RTOL, atol=ATOL))

    def test_jacobian_gradient_adjoint(self):
        '''Adjoint ⟨z, J p⟩_samples == ⟨𝒥ᵀ z, p⟩ (𝒥ᵀ the frame's transpose, a covector whose coordinates annihilate
        the gauge directions, so the bare dot with any representative of p is the pairing), both geometries, a frame
        stack C included.'''
        for kind in KINDS:
            for geom_name in GEOMS:
                for C in [(), (2,)]:
                    with self.subTest(kind=kind, geom=geom_name, C=C):
                        s = _setup(kind, geom_name, C)
                        model, geometry, p = s['model'], s['geometry'], _raw_step(s)
                        Jp = model.jacobian(p)                                    # J p
                        z = s['rand_like'](Jp)
                        gz = _transpose(s, z)                                     # 𝒥ᵀ z, a covector
                        lhs = s['samp_dot'](z, Jp)
                        rhs = gz.coordinate_dot(p) if fitting._is_manifold(geometry) else gz.pair(p)
                        self.assertTrue(np.allclose(lhs, rhs, rtol=RTOL, atol=ATOL))

    def test_jacobian_and_gn_quadratic(self):
        '''jacobian(p) == the dense forward 𝒥(dense p); gn_quadratic(p) == ⟨Hp, p⟩ == ‖Jp‖² (one forward, both
        geoms).'''
        for kind in KINDS:
            for geom_name in GEOMS:
                for C in [(), (2,)]:
                    with self.subTest(kind=kind, geom=geom_name, C=C):
                        s = _setup(kind, geom_name, C)
                        model, p = s['model'], _raw_step(s)
                        # gn_quadratic == ⟨H p, p⟩ (the cheap Cauchy / line-search denominator)
                        self.assertTrue(np.allclose(model.gn_quadratic(p),
                                                    _act(model.gn_hessian(p), p), rtol=RTOL, atol=ATOL))
                        # jacobian == the dense forward of the tangent (a sequence for probe)
                        Jp = model.jacobian(p)
                        Jp_oracle = s['dense_fwd'](_dense(s['geometry'], _project(s['geometry'], p, s['model']), s['model']))
                        seq = lambda v: list(v) if isinstance(v, (list, tuple)) else [v]
                        for a, b in zip(seq(Jp), seq(Jp_oracle)):
                            self.assertTrue(np.allclose(a, b, rtol=RTOL, atol=ATOL))

    def test_residual(self):
        '''``residual`` is ``z(x) - y`` against the dense forward, per element of a frame stack C.'''
        for kind in KINDS:
            for C in [(), (2,)]:
                with self.subTest(kind=kind, C=C):
                    s = _setup(kind, 'manifold', C)
                    seq = lambda v: list(v) if isinstance(v, (list, tuple)) else [v]
                    for a, b in zip(seq(s['model'].residual), seq(s['r'])):
                        self.assertTrue(np.allclose(a, b, rtol=RTOL, atol=ATOL))

    def test_same_frame_guard(self):
        '''A trial tangent at a different frame is refused (a ValueError), both geometries. A core-space vector has no
        frame: on the corewise geometry a vector of other core shapes is refused.'''
        for kind in KINDS:
            for geom_name in GEOMS:
                with self.subTest(kind=kind, geom=geom_name):
                    s = _setup(kind, geom_name, ())
                    ranks = TT_RANKS if geom_name == 'manifold' else (1, 3, 3, 1)
                    other_x = t3.TuckerTensorTrain.randn(SHAPE, TUCKER_RANKS, ranks)
                    p_other = s['geometry'].randn(_frame(s['geometry'], other_x))
                    with self.assertRaises(ValueError):
                        s['model'].gn_hessian(p_other)
                    with self.assertRaises(ValueError):
                        s['model'].evaluate(p_other)

    def test_caching(self):
        '''The frame, the gradient and the objective are cached (computed once); the build's query is held.'''
        model = _setup('apply', 'manifold', ())['model']
        self.assertIs(model.frame, model.frame)
        self.assertIs(model.gradient, model.gradient)
        self.assertIs(model.objective_value, model.objective_value)
        self.assertIs(model.held, model.backend.held)

    def test_matches_established_manifold(self):
        '''Manifold gradient/Hessian == the frame's apply transpose, a covector (the Hessian at a gauged V).'''
        s = _setup('apply', 'manifold', ())
        frame, ww, r, model = s['frame'], s['sample'], s['r'], s['model']
        ref_g = frame.apply_transpose(ww, c=r)
        gd = _raw(model.gradient)
        for a, b in zip(gd[0] + gd[1], _raw(ref_g)[0] + _raw(ref_g)[1]):
            self.assertTrue(np.allclose(a, b, rtol=0, atol=1e-11))
        V = t3m.MANIFOLD.randn(frame)
        ref_HV = frame.apply_transpose(ww, c=V.apply(ww))
        Hv = model.gn_hessian(V)
        for a, b in zip(_raw(Hv)[0] + _raw(Hv)[1],
                        _raw(ref_HV)[0] + _raw(ref_HV)[1]):
            self.assertTrue(np.allclose(a, b, rtol=0, atol=1e-12))

    def test_matches_established_corewise(self):
        '''Corewise gradient == the established (jax.grad-verified) TuckerTensorTrain corewise transpose
        (all kinds) -- confirming the §6.3 substitution per kind and that NO projection sneaks in.'''
        ref_method = {'apply': 'apply_corewise_transpose',
                      'entries': 'entries_corewise_transpose',
                      'probe': 'probe_corewise_transpose'}
        for kind in KINDS:
            for C in [(), (2,)]:
                with self.subTest(kind=kind, C=C):
                    s = _setup(kind, 'corewise', C)
                    g_ref = getattr(s['x'], ref_method[kind])(s['sample'], c=s['r']).coordinates
                    gd = _raw(s['model'].gradient)
                    for a, b in zip(gd[0] + gd[1], g_ref[0] + g_ref[1]):
                        self.assertTrue(np.allclose(a, b, rtol=1e-10, atol=1e-10))

    def test_derivative_models(self):
        '''Fits of derivative data along lines (apply / entries / probe at order 2, a per-order weight ω in the
        derivatives' convention, through ``prepare_*_derivative_data``): the objective is the dense oracle's
        ``½ Σ_t ω_t² ‖D_t(x) - y_t‖²`` (no library jet code), and ``evaluate(t p)`` is the dense objective at
        ``x + t dense(p)`` for ``t = 1, 2`` (the gradient and the Gauss-Newton term against ground truth), both
        geometries; and the frontend model is its backend twin.'''
        rng = np.random.default_rng(0)
        shape, order, NW = (5, 6, 7), 2, 15
        omega = np.array([1.0, 0.5, 0.3])
        X = t3.TuckerTensorTrain.randn(shape, (2, 3, 2), (1, 2, 2, 1))
        other = t3.TuckerTensorTrain.randn(shape, (2, 3, 2), (1, 2, 2, 1)).to_dense()
        ww = [rng.standard_normal((NW, N)) for N in shape]
        pp = [rng.standard_normal((NW, N)) for N in shape]
        index = tuple(rng.integers(0, N, size=NW) for N in shape)
        cases = [('apply_derivatives', (ww, pp)), ('entries_derivatives', (index, pp)),
                 ('probe_derivatives', (ww, pp))]
        Xd = X.to_dense()
        for geom in (t3m.MANIFOLD, t3m.COREWISE):
            for kind, sample in cases:
                with self.subTest(geom=type(geom).__name__, kind=kind):
                    clean = dense_oracle.S(kind, other, sample, order)
                    data = ([z + 0.1 * rng.standard_normal(z.shape) for z in clean] if kind.startswith('probe')
                            else clean + 0.1 * rng.standard_normal(clean.shape))
                    fmodel, lm = _pair(geom, X, kind, sample, data, order, omega)
                    truth = dense_oracle.misfit(kind, Xd, sample, data, omega, order)
                    self.assertTrue(np.allclose(float(fmodel.objective_value), truth, rtol=1e-10))
                    pt = geom.randn(_at(fmodel))
                    Pp = _dense(geom, _project(geom, pt, fmodel), fmodel)
                    for t in (1.0, 2.0):
                        self.assertTrue(np.allclose(float(fmodel.evaluate(pt * t)),
                                                    dense_oracle.misfit(kind, Xd + t * Pp, sample, data, omega, order),
                                                    rtol=1e-9))
                    self.assertTrue(_bitwise(_raw(fmodel.gradient), _view_of(geom, lm, lm.gradient)))
                    p = _vector_of(geom, lm, pt)
                    self.assertEqual(float(fmodel.gn_quadratic(pt)), float(lm.gn_quadratic(p)))
                    self.assertTrue(_bitwise(_raw(fmodel.gn_hessian(pt)), _view_of(geom, lm, lm.hvp(p))))


class TestResidualWeighting(unittest.TestCase):
    '''The residual weight (``½‖ω⊙r‖²``), in the new form: exactly the shape ``(d,)+F`` (probe), ``F`` (apply), ``()``
    (entries); the derivatives' weight through ``prepare_*_derivative_data``. Oracles place ``ω[i, t]`` by **explicit
    numpy indexing**: the objective is the dense oracle's (``tests/oracle_sweeps/oracle.py``), and the weighted
    gradient ``𝒥ᵀ(ω²r)`` equals the *unweighted* gradient of data whose residual is the explicitly-scaled ``ω²⊙r``.
    (The 2026.5.0 broadcasting forms -- a bare row, a column, extra rows -- are the translation's, tested in
    ``tests/test_optimizers_frontend.py``.)'''

    def _setup(self, order=2, NW=15):
        rng = np.random.default_rng(0)
        np.random.seed(0)
        x = t3.TuckerTensorTrain.randn(SHAPE, TUCKER_RANKS, TT_RANKS)
        other = t3.TuckerTensorTrain.randn(SHAPE, TUCKER_RANKS, TT_RANKS).to_dense()
        ww = [rng.standard_normal((NW, N)) for N in SHAPE]
        pp = [rng.standard_normal((NW, N)) for N in SHAPE]
        index = tuple(rng.integers(0, N, size=NW) for N in SHAPE)
        data = {kind: dense_oracle.S(kind, other, sample, order) for kind, sample in
                (('probe_derivatives', (ww, pp)), ('apply_derivatives', (ww, pp)),
                 ('entries_derivatives', (index, pp)))}
        return dict(x=x, xd=x.to_dense(), ww=ww, pp=pp, index=index, d=len(SHAPE), order=order, data=data)

    def test_probe_derivatives_full_matrix(self):
        '''probe derivatives with a full ω[mode, order] matrix: the dense objective, and the ω²r-scaled gradient
        identity, both geometries; the Hessian consistency ``pᵀHp == ‖ω⊙Jp‖²`` with ``Jp`` in the derivatives'
        convention (slot ``t`` times ``t!``).'''
        import math
        s = self._setup()
        d, order, kind, sample = s['d'], s['order'], 'probe_derivatives', (s['ww'], s['pp'])
        y = s['data'][kind]
        rng = np.random.default_rng(1)
        W = rng.uniform(0.2, 2.0, size=(d, order + 1))           # a genuine full matrix
        Dx = dense_oracle.S(kind, s['xd'], sample, order)         # the derivatives at x, dense
        r = [a - b for a, b in zip(Dx, y)]
        y2 = [Dx[i] - W[i].reshape((order + 1, 1, 1)) ** 2 * r[i] for i in range(d)]   # residual ω²⊙r, unweighted
        fact = np.array([math.factorial(t) for t in range(order + 1)], dtype=float).reshape((order + 1, 1, 1))
        for geom in (t3m.MANIFOLD, t3m.COREWISE):
            with self.subTest(geom=type(geom).__name__):   # name, not the object -- xdist reports must serialize (execnet)
                w = _model(geom, s['x'], kind, sample, y, order, W)
                self.assertTrue(np.allclose(float(w.objective_value),
                                            dense_oracle.misfit(kind, s['xd'], sample, y, W, order)))
                u2 = _model(geom, s['x'], kind, sample, y2, order)
                self.assertTrue(_coordinates_close(w.gradient, u2.gradient, 1e-9, 1e-11).all())
                p = t3m.MANIFOLD.randn(_at(w), entrywise=True) if geom is t3m.MANIFOLD else geom.randn(_at(w))
                Jp = w.jacobian(p)                                # Taylor coefficients 𝒥p (a list of d arrays)
                q_oracle = sum(np.sum((W[i].reshape((order + 1, 1, 1)) * fact * Jp[i]) ** 2) for i in range(d))
                self.assertTrue(np.allclose(float(w.gn_quadratic(p)), q_oracle))
                self.assertTrue(np.allclose(float(w.gn_quadratic(p)), float(_act(w.gn_hessian(p), p))))

    def test_apply_entries_order_only(self):
        '''apply / entries derivatives take an ORDER-only weight (the dense ½Σ_t (ω_t r_t)²); a per-mode weight
        ``(d, order+1)`` is a structural error (no mode axis), raised by the batch check before any work.'''
        s = self._setup()
        order, geom = s['order'], t3m.MANIFOLD
        rng = np.random.default_rng(3)
        omega = rng.uniform(0.3, 1.5, size=order + 1)
        for kind, sample in (('apply_derivatives', (s['ww'], s['pp'])),
                             ('entries_derivatives', (s['index'], s['pp']))):
            with self.subTest(kind=kind):
                model = _model(geom, s['x'], kind, sample, s['data'][kind], order, omega)
                self.assertTrue(np.allclose(float(model.objective_value),
                                            dense_oracle.misfit(kind, s['xd'], sample, s['data'][kind], omega,
                                                                order)))
                with self.assertRaises(ValueError):
                    _model(geom, s['x'], kind, sample, s['data'][kind], order, np.ones((s['d'], order + 1)))

    def test_plain_probe_per_mode(self):
        '''Plain probe per-mode weight (d,): the dense ½Σ_i ω_i²‖r_i‖² + the ω²r-scaled gradient identity, both
        geometries.'''
        np.random.seed(0)
        x = t3.TuckerTensorTrain.randn(SHAPE, TUCKER_RANKS, TT_RANKS)
        ww = [np.random.randn(N_SAMPLES, N) for N in SHAPE]
        y = [np.random.randn(N_SAMPLES, N) for N in SHAPE]
        d = len(SHAPE)
        omega = np.array([0.5, 2.0, 1.3])
        z = dense_probe(x.to_dense(), ww, 0)
        r = [a - b for a, b in zip(z, y)]
        y2 = [z[i] - omega[i] ** 2 * r[i] for i in range(d)]      # residual ω²⊙r, unweighted
        oracle = LeastSquaresOracle()
        for geom in (t3m.MANIFOLD, t3m.COREWISE):
            with self.subTest(geom=type(geom).__name__):   # name, not the object -- xdist reports must serialize (execnet)
                w = fitting.local_model(geom, oracle, LeastSquaresBatch('probe', (), ww, y, block_weight=omega), x)
                obj_oracle = 0.5 * sum((omega[i] ** 2) * np.sum(r[i] ** 2) for i in range(d))
                self.assertTrue(np.allclose(float(w.objective_value), obj_oracle))
                u = fitting.local_model(geom, oracle, LeastSquaresBatch('probe', (), ww, y2), x)
                self.assertTrue(_coordinates_close(w.gradient, u.gradient, 1e-9, 1e-11).all())
                p = t3m.MANIFOLD.randn(_at(w), entrywise=True) if geom is t3m.MANIFOLD else geom.randn(_at(w))
                self.assertTrue(np.allclose(float(w.gn_quadratic(p)), float(_act(w.gn_hessian(p), p))))


class TestPerModeWeightRowCount(unittest.TestCase):
    """Review 2026-08-22 (S8), in the new form: a probe weight has exactly ``d`` rows, so fewer rows and more rows
    are structural errors of the batch, raised before any work. (2026.5.0's truncation of extra rows is the
    translation's: ``tests/test_optimizers_frontend.py``.)"""

    def setUp(self):
        np.random.seed(5)
        self.x = t3.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1))
        self.ww = tuple(np.random.randn(7, n) for n in (4, 5, 6))
        self.y = [np.random.randn(7, n) for n in (4, 5, 6)]                    # probe data, W=(7,)
        self.w5 = np.array([1.0, 2.0, 3.0, 4.0, 5.0])

    def test_over_long_is_rejected(self):
        oracle = LeastSquaresOracle()
        with self.assertRaisesRegex(ValueError, 'weight'):
            fitting.local_model(t3m.MANIFOLD, oracle,
                                LeastSquaresBatch('probe', (), self.ww, self.y, block_weight=self.w5),
                                self.x)
        fitting.local_model(t3m.MANIFOLD, oracle,
                            LeastSquaresBatch('probe', (), self.ww, self.y, block_weight=self.w5[:3]), self.x)

    def test_short_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'weight'):
            fitting.local_model(t3m.MANIFOLD, LeastSquaresOracle(),
                                LeastSquaresBatch('probe', (), self.ww, self.y, block_weight=self.w5[:2]), self.x)


class TestUniformLayerLocalModel(unittest.TestCase):
    '''U7b: the uniform roll-your-own surface. ``fitting.local_model`` at a ``UniformTuckerTensorTrain`` x gives a
    ``fitting.LocalModel`` on a UT3Frame (UT3Cotangent-valued gradient / Hessian on the manifold) -- one model class serves both
    representations. Oracle: the backend ``LocalModel`` built here on the same oracle and packed batch (its
    correctness is the backend's tests'), and the ragged model at the same point (the equivalence contract).'''

    def _relerr(self, a, b):
        return float(cw.corewise_norm(cw.corewise_sub(a, b)) / cw.corewise_norm(b))

    def _cases(self):
        rng = np.random.default_rng(0)
        shape, order, NW = (5, 6, 7), 2, 15
        d = len(shape)
        omega = np.array([1.0, 0.5, 0.3])                              # per-order (order+1,)
        omega_mode = rng.uniform(0.3, 2.0, size=d)                      # per-mode (d,), for plain probe
        wmat = rng.uniform(0.3, 2.0, size=(d, order + 1))               # full ω[mode,order], for probe-derivs
        x = ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain.randn(shape, (2, 3, 2), (1, 2, 2, 1)))
        ww = [rng.standard_normal((NW, N)) for N in shape]
        pp = [rng.standard_normal((NW, N)) for N in shape]
        index = np.stack([rng.integers(0, N, size=NW) for N in shape], axis=0)
        scal = rng.standard_normal(NW)                                 # apply/entries observed data
        vecs = [rng.standard_normal((NW, N)) for N in shape]           # probe observed data (ragged)
        jet_s = rng.standard_normal((order + 1, NW))                   # apply/entries-deriv observed
        jet_v = [rng.standard_normal((order + 1, NW, N)) for N in shape]  # probe-deriv observed
        # (kind, sample, data, order, weight), in the 2026.5.0 vocabulary
        return x, [
            ('apply', ww, scal, None, None),
            ('entries', index, scal, None, None),
            ('probe', ww, vecs, None, None),
            ('probe', ww, vecs, None, omega_mode),                      # per-mode
            ('apply_derivatives', (ww, pp), jet_s, order, omega),
            ('entries_derivatives', (tuple(index), pp), jet_s, order, omega),
            ('probe_derivatives', (ww, pp), jet_v, order, omega),
            ('probe_derivatives', (ww, pp), jet_v, order, wmat),         # matrix
        ]

    def test_matches_backend_local_model(self):
        x, cases = self._cases()
        geoms = [('manifold', t3m.MANIFOLD, t3m.MANIFOLD), ('corewise', t3m.COREWISE, t3m.COREWISE)]
        for gname, geom, rgeom in geoms:
            for kind, sample, data, o, w in cases:
                with self.subTest(geom=gname, kind=kind, wshape=None if w is None else np.shape(w)):
                    fmodel, lm = _pair(geom, x, kind, sample, data, o, w)
                    self.assertIsInstance(fmodel, fitting.LocalModel)
                    self.assertIsInstance(_at(fmodel), ubv.UT3Frame if gname == 'manifold'   # the uniform layer
                                          else ut3.UniformTuckerTensorTrain)
                    self.assertEqual(float(fmodel.objective_value), float(lm.objective))
                    self.assertTrue(_bitwise(fmodel.gradient.coordinates, _view_of(geom, lm, lm.gradient)))
                    pt = geom.randn(_at(fmodel), zero_padding=False)     # the raw draw in the padding
                    p = _vector_of(geom, lm, pt)
                    self.assertEqual(float(fmodel.gn_quadratic(pt)), float(lm.gn_quadratic(p)))
                    self.assertTrue(_bitwise(fmodel.gn_hessian(pt).coordinates, _view_of(geom, lm, lm.hvp(p))))
                    rsample = tuple(sample) if kind == 'entries' else sample           # ragged: d members
                    rmodel = _model(rgeom, x.to_t3(), kind, rsample, data, o, w)       # the ragged twin
                    self.assertTrue(np.allclose(float(fmodel.objective_value), float(rmodel.objective_value),
                                                rtol=1e-10))

    def test_gauged_gradient_and_self_consistency(self):
        '''On the manifold the gradient is a covector whose Riesz image is gauged, and ``⟨Hp, p⟩ == ‖J p‖²`` (the
        GN quadratic form matches the Hessian action); the corewise gradient is a covector of the core space.'''
        x, cases = self._cases()
        for kind, sample, data, o, w in cases:
            for gname, geom in [('manifold', t3m.MANIFOLD), ('corewise', t3m.COREWISE)]:
                with self.subTest(kind=kind, geom=gname, wshape=None if w is None else np.shape(w)):
                    m = _model(geom, x, kind, sample, data, o, w)
                    if gname == 'manifold':
                        self.assertIsInstance(m.gradient, ubv.UT3Cotangent)
                        self.assertTrue(bool(t3m.MANIFOLD.riesz(m.gradient).is_gauged().all()))
                    else:
                        self.assertIsInstance(m.gradient, cv.UT3CorewiseCotangent)
                    p = geom.randn(_at(m))
                    self.assertTrue(np.allclose(float(m.gn_quadratic(p)),
                                                float(_act(m.gn_hessian(p), p)), rtol=1e-9))

    def test_every_geometry_serves_both_layers(self):
        '''MANIFOLD and COREWISE each serve both layers: the model's frame is of the point's layer (on COREWISE the
        point itself).'''
        rng = np.random.default_rng(0)
        shape = (5, 6, 7)
        ux = ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain.randn(shape, (2, 3, 2), (1, 2, 2, 1)))
        rx = t3.TuckerTensorTrain.randn(shape, (2, 3, 2), (1, 2, 2, 1))
        oracle = LeastSquaresOracle()
        batch = LeastSquaresBatch('apply', (), [rng.standard_normal((10, N)) for N in shape], rng.standard_normal(10))
        self.assertIs(fitting.local_model(t3m.COREWISE, oracle, batch.pack(N=ux.N), ux).base_point, ux)
        self.assertIs(fitting.local_model(t3m.COREWISE, oracle, batch, rx).base_point, rx)
        self.assertIsInstance(fitting.local_model(t3m.MANIFOLD, oracle, batch.pack(N=ux.N), ux).frame, ubv.UT3Frame)
        self.assertIsInstance(fitting.local_model(t3m.MANIFOLD, oracle, batch, rx).frame, bvf.T3Frame)

    def test_same_frame_guard(self):
        '''A trial tangent at a different frame is rejected (the numerical same-frame guard).'''
        rng = np.random.default_rng(0)
        shape = (5, 6, 7)
        x = ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain.randn(shape, (2, 3, 2), (1, 2, 2, 1)))
        other = ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain.randn(shape, (2, 3, 2), (1, 2, 2, 1)))
        batch = LeastSquaresBatch('apply', (), [rng.standard_normal((10, N)) for N in shape], rng.standard_normal(10))
        m = fitting.local_model(t3m.MANIFOLD, LeastSquaresOracle(), batch.pack(N=x.N), x)
        p_other = t3m.MANIFOLD.randn(t3m.MANIFOLD.base_point(other).frame)
        with self.assertRaises(ValueError):
            m.gn_hessian(p_other)


class TestTheUniformSameFrameGuard(unittest.TestCase):
    '''K7 (G-1): the frontend model's same-frame guard on a uniform frame, both halves of the bug shipped since
    2026.2.0. A trial tangent whose frame equals the model's on its real slots and differs in its padding (finite
    junk, the users' contract for cores) is the same tangent space: accepted in safe mode, in unsafe mode and under
    ``jax.jit``, its values bitwise those of the same coordinates at the model's own frame object (it was refused in
    safe mode). A tangent at a frame of other rank masks is another tangent space: refused structurally in all three
    modes, with the words "other rank masks" (it was accepted in unsafe mode and under ``jit``); the tangent is built
    under ``unsafe()``, so that the guard, not ``randn``'s orthogonality check, refuses it. A frame moved on one real
    slot stays the numerical guard's: refused in safe mode, skipped in unsafe mode. A frame padded to other widths
    (the same real slots, larger supercores) is refused in every mode with the words of a difference of core shapes,
    as before K7. The real slots of each supercore are read off the frame's masks and mode sizes, here.'''

    SHAPE = (4, 5, 3)

    def setUp(self):
        np.random.seed(0)
        rng = np.random.default_rng(0)
        x = t3.TuckerTensorTrain.randn(self.SHAPE, (2, 3, 2), (1, 2, 2, 1))
        ux = ut3.UniformTuckerTensorTrain.from_t3(x, N=7, n=4, r=4)                # every width padded
        ww = [rng.standard_normal((6, n)) for n in self.SHAPE]
        y = [rng.standard_normal((6, n)) for n in self.SHAPE]
        batch = LeastSquaresBatch('probe', (), ut3.PackedVectors.pack(ww, N=7), ut3.PackedVectors.pack(y, N=7))
        self.model = fitting.local_model(t3m.MANIFOLD, LeastSquaresOracle(), batch, ux)
        self.frame = self.model.frame
        self.coordinates = t3m.MANIFOLD.randn(self.frame).coordinates
        self.rng = rng

    def real_slots(self):
        '''The real slots of D, U, L, R: (d,)+(nD, N), (rL, nU, rR), (rL, nD, rL), (rR, nD, rR), from the masks.'''
        down, up, left, right = (np.asarray(m, dtype=bool) for m in self.frame.masks.data)
        N = self.frame.data[0].shape[-1]
        edge = np.arange(N)[None, :] < np.asarray(self.SHAPE)[:, None]                    # (d, N)
        D = down[:, :, None] & edge[:, None, :]
        U = left[:-1, :, None, None] & up[:, None, :, None] & right[1:, None, None, :]
        L = left[:-1, :, None, None] & down[:, None, :, None] & left[1:, None, None, :]
        R = right[:-1, :, None, None] & down[:, None, :, None] & right[1:, None, None, :]
        return D, U, L, R

    def frame_with(self, supercores):
        return dc.replace(self.frame, down_tucker_supercore=supercores[0], up_tt_supercore=supercores[1],
                          left_tt_supercore=supercores[2], right_tt_supercore=supercores[3])

    def junk_frame(self):
        '''The model's frame, a copy, with finite junk in every padded slot of its four supercores.'''
        out = []
        for a, real in zip(self.frame.data[:4], self.real_slots()):
            self.assertTrue(np.any(~real))                                            # each supercore is padded
            out.append(np.where(real, a, 1e3 * (1.0 + self.rng.random(a.shape))))
        junk = self.frame_with(out)
        for a, b, real in zip(junk.data[:4], self.frame.data[:4], self.real_slots()):  # the junk landed, alone
            self.assertTrue(np.array_equal(a[real], b[real]))
            self.assertTrue(np.all(a[~real] >= 1e3))
        return junk

    def other_masks_frame(self):
        '''The frame with mode 1's down rank one less: its mask's last real entry dropped, and the row of D and the
        slice of L and R that it held set to zero, so that the frame is valid at the smaller rank.'''
        down = np.array(self.frame.masks.data[0], copy=True)
        k = int(down[1].sum()) - 1
        down[1, k] = False
        masks = ubv.UT3FrameMasks(down, *self.frame.masks.data[1:])
        D, U, L, R = (np.array(a, copy=True) for a in self.frame.data[:4])
        D[1, k, :] = 0.0
        L[1, :, k, :] = 0.0
        R[1, :, k, :] = 0.0
        return dc.replace(self.frame_with((D, U, L, R)), masks=masks)

    def at(self, frame):
        '''The coordinates at ``frame``: the model's own coordinates where the masks agree; at other masks, a tangent
        there, built under unsafe() (its frame is a valid frame of that rank, not the model's).'''
        if frame.masks != self.frame.masks:
            with safety.unsafe():
                return ubv.UT3Tangent(frame, t3m.MANIFOLD.randn(frame).coordinates)
        return ubv.UT3Tangent(frame, self.coordinates)

    def assert_same_values(self, got, want):
        for a, b in zip(_raw(got)[:2], _raw(want)[:2]):
            self.assertTrue(np.array_equal(np.asarray(a), np.asarray(b)))

    def test_a_frame_differing_only_in_its_padding_is_the_model_s_frame(self):
        want = self.model.gn_hessian(self.at(self.frame))
        p = self.at(self.junk_frame())
        for mode, context in (('safe', contextlib.nullcontext), ('unsafe', safety.unsafe)):
            with self.subTest(mode=mode):
                with context():
                    self.assert_same_values(self.model.gn_hessian(p), want)
                    self.assertTrue(np.array_equal(np.asarray(self.model.evaluate(p)),
                                                   np.asarray(self.model.evaluate(self.at(self.frame)))))

    @unittest.skipUnless(jax_available, 'jax is not installed')
    def test_a_frame_differing_only_in_its_padding_under_jit(self):
        import jax
        f = jax.jit(lambda m, q: _raw(m.gn_hessian(q))[:2])
        want = f(self.model, self.at(self.frame))
        got = f(self.model, self.at(self.junk_frame()))
        for a, b in zip(got, want):
            self.assertTrue(np.array_equal(np.asarray(a), np.asarray(b)))

    def test_a_frame_moved_on_a_real_slot_is_refused_in_safe_mode_only(self):
        D = np.array(self.frame.data[0], copy=True)
        real = self.real_slots()[0]
        D[(0,) + tuple(np.argwhere(real[0])[0])] += 1.0
        p = self.at(self.frame_with((D,) + tuple(self.frame.data[1:4])))
        with self.assertRaises(ValueError) as caught:
            self.model.gn_hessian(p)
        self.assertEqual(str(caught.exception), "trial tangent must live at the model's frame (it is at a different "
                                                'frame); run inside safety.unsafe() to skip this numerical check')
        with safety.unsafe():
            self.model.gn_hessian(p)                                                     # the numerical check skipped

    def refused(self, call, words):
        with self.assertRaises(ValueError) as caught:
            call()
        self.assertEqual(str(caught.exception), words)

    def test_a_frame_of_other_rank_masks_is_refused_in_every_mode(self):
        words = ("trial tangent must live at the model's frame: its frame has other rank masks, a different tangent "
                 'space')
        p = self.at(self.other_masks_frame())
        self.assertEqual(tuple(p.frame.shape), tuple(self.frame.shape))                  # only the masks differ
        for name in ('gn_hessian', 'evaluate', 'retract'):
            with self.subTest(mode='safe', operation=name):
                self.refused(lambda: getattr(self.model, name)(p), words)
            with self.subTest(mode='unsafe', operation=name):
                with safety.unsafe():
                    self.refused(lambda: getattr(self.model, name)(p), words)

    @unittest.skipUnless(jax_available, 'jax is not installed')
    def test_a_frame_of_other_rank_masks_is_refused_under_jit(self):
        import jax
        p = self.at(self.other_masks_frame())
        self.refused(lambda: jax.jit(lambda m, q: _raw(m.gn_hessian(q))[0])(self.model, p),
                     "trial tangent must live at the model's frame: its frame has other rank masks, a different "
                     'tangent space')

    def test_a_frame_padded_wider_keeps_the_words_of_core_shapes(self):
        wide = ubv.UT3Frame.from_t3frame(self.frame.to_t3frame(), N=7, nD=5, nU=5, rL=5, rR=5)
        p = t3m.MANIFOLD.randn(wide)
        words = ("trial tangent must live at the model's frame: its frame has different core shapes (((3, 5, 7), "
                 '(3, 5, 5, 5), (3, 5, 5, 5), (3, 5, 5, 5)) vs ((3, 4, 7), (3, 4, 4, 4), (3, 4, 4, 4), (3, 4, 4, 4)))')
        with self.subTest(mode='safe'):
            self.refused(lambda: self.model.gn_hessian(p), words)
        with self.subTest(mode='unsafe'):
            with safety.unsafe():
                self.refused(lambda: self.model.gn_hessian(p), words)
        if jax_available:
            import jax
            with self.subTest(mode='jit'):
                self.refused(lambda: jax.jit(lambda m, q: _raw(m.gn_hessian(q))[0])(self.model, p), words)

    def test_a_frame_of_other_mode_sizes_is_refused_in_every_mode(self):
        rng = np.random.default_rng(1)
        other = ut3.UniformTuckerTensorTrain.from_t3(
            t3.TuckerTensorTrain.randn((4, 5, 4), (2, 3, 2), (1, 2, 2, 1)), N=7, n=4, r=4)
        p = t3m.MANIFOLD.randn(t3m.MANIFOLD.base_point(other).frame)
        words = ("trial tangent must live at the model's frame: its frame has other mode sizes ((4, 5, 4) vs "
                 '(4, 5, 3)), a different tangent space')
        self.refused(lambda: self.model.gn_hessian(p), words)
        with safety.unsafe():
            self.refused(lambda: self.model.gn_hessian(p), words)


class TestTheCallersFrameIsCarried(unittest.TestCase):
    '''``local_model(base_point=P)`` keeps the caller's base point and its frame ``F``: ``model.base_point is P``,
    ``model.frame is F``, and the tangents the model returns are at ``F`` (before, a new frame object over the same
    arrays). The values are bitwise those of a model whose frame is
    derived; with no frame given the frame is derived as before; a model rebuilt from its pytree (and one under
    ``jit``) has a derived frame, equal to ``F``, and a tangent at ``F`` still passes its guard. Ragged and uniform.'''

    SHAPE = (4, 5, 3)

    def cases(self):
        np.random.seed(0)
        x = t3.TuckerTensorTrain.randn(self.SHAPE, (2, 3, 2), (1, 2, 2, 1))
        ww = [np.random.randn(9, n) for n in self.SHAPE]
        batch = LeastSquaresBatch('apply', (), ww, x.apply(ww) - np.random.randn(9))
        ux = ut3.UniformTuckerTensorTrain.from_t3(x)
        return [('ragged', t3m.MANIFOLD, x, batch), ('uniform', t3m.MANIFOLD, ux, batch.pack(N=ux.N))]

    def models(self, geometry, x, batch):
        start = geometry.base_point(x)
        F_ = start.frame                                      # a base point is given, of either layer
        given = fitting.local_model(geometry, LeastSquaresOracle(), batch, x, base_point=start)
        derived = fitting.local_model(geometry, LeastSquaresOracle(), batch, x, base_point=start)
        derived.__dict__.pop('_frame', None)                  # the same backend model, its frame derived
        derived.__dict__.pop('base_point', None)
        return F_, given, derived

    @staticmethod
    def raw(tangent):
        return _raw(tangent)

    def test_the_model_and_its_tangents_are_at_the_callers_frame(self):
        for name, geometry, x, batch in self.cases():
            with self.subTest(layer=name):
                F_, model, _ = self.models(geometry, x, batch)
                p = geometry.randn(F_)
                self.assertIs(model.frame, F_)
                self.assertIs(model.base_point.frame, F_)
                self.assertIs(model.gradient.frame, F_)
                self.assertIs(model.gn_hessian(p).frame, F_)

    def test_values_bitwise_those_of_a_derived_frame(self):
        for name, geometry, x, batch in self.cases():
            with self.subTest(layer=name):
                F_, given, derived = self.models(geometry, x, batch)
                self.assertIsNot(derived.frame, F_)
                p = geometry.randn(F_)
                q = (ubv.UT3Tangent(derived.frame, p.coordinates) if name == 'uniform'
                     else bvf.T3Tangent(derived.frame, p.coordinates))
                self.assertTrue(np.array_equal(given.objective_value, derived.objective_value))
                self.assertTrue(cw.corewise_equal(self.raw(given.gradient), self.raw(derived.gradient)))
                self.assertTrue(cw.corewise_equal(self.raw(given.gn_hessian(p)), self.raw(derived.gn_hessian(q))))

    def test_no_frame_given_the_frame_is_derived(self):
        for name, geometry, x, batch in self.cases():
            with self.subTest(layer=name):
                model = fitting.local_model(geometry, LeastSquaresOracle(), batch, x)
                self.assertIsInstance(model.frame, ubv.UT3Frame if name == 'uniform' else bvf.T3Frame)
                self.assertIs(model.gradient.frame, model.frame)
                self.assertTrue(_frames_bitwise(model.frame, _frame(geometry, x)))

    @unittest.skipUnless(jax_available, 'jax is not installed')
    def test_rebuilt_from_its_pytree_the_frame_is_derived(self):
        import jax
        for name, geometry, x, batch in self.cases():
            with self.subTest(layer=name):
                F_, model, _ = self.models(geometry, x, batch)
                p = geometry.randn(F_)
                leaves, treedef = jax.tree_util.tree_flatten(model)
                rebuilt = jax.tree_util.tree_unflatten(treedef, leaves)
                self.assertIsNot(rebuilt.frame, F_)
                self.assertTrue(_frames_bitwise(rebuilt.frame, F_))
                self.assertTrue(cw.corewise_equal(self.raw(rebuilt.gn_hessian(p)), self.raw(model.gn_hessian(p))))
                value = jax.jit(lambda m, t: m.gn_quadratic(t))(model, p)          # the guard under a trace
                self.assertTrue(np.allclose(np.asarray(value), model.gn_quadratic(p), rtol=1e-4))


class TestFactoryValidation(unittest.TestCase):
    """Review 2026-08-22 (C13), in the new form: ``local_model`` checks the batch against the point up front
    (``batch.check``), each mismatch a ``ValueError``."""

    def test_mismatches_are_named_value_errors(self):
        np.random.seed(6)
        x = t3.TuckerTensorTrain.randn((4, 5, 6), (2, 2, 2), (1, 2, 2, 1))
        ww = tuple(np.random.randn(7, n) for n in x.shape)
        model = lambda kind, sample, y, order=(): fitting.local_model(
            t3m.MANIFOLD, LeastSquaresOracle(), LeastSquaresBatch(kind, order, sample, y), x)
        y = x.apply(ww)
        model('apply', ww, y)                                                          # the good case
        with self.assertRaises(ValueError):
            model('apply', ww, y[:5])                                                  # data shape
        with self.assertRaises(ValueError):
            model('apply', ww[:2], y)                                                  # len(ww)
        with self.assertRaises(ValueError):
            model('apply', (ww[0], np.random.randn(7, 9), ww[2]), y)                   # N_i
        with self.assertRaises(ValueError):
            model('probe', ww, x.probe(ww)[:2])                                        # probe data len
        idx = np.random.randint(0, 4, size=(3, 7)) % np.array(x.shape)[:, None]
        with self.assertRaises(ValueError):
            model('entries', tuple(idx[:2]), x.entries(tuple(idx)))                    # index rows
        pp = tuple(np.random.randn(7, n) for n in x.shape)
        line = fitting.affine_jet(ww, pp)
        jets = x.apply(line, (2,))
        model('apply', line, jets, (2,))
        with self.assertRaises(ValueError):
            model('apply', line, jets[:2], (2,))                                       # the jet axis


# ---------------------------------------------------------------------------------------------------
# 2026.3.0 (S6a / S6): the uniform backend geometry from the frame, and the frontend exact mode (T18)
# ---------------------------------------------------------------------------------------------------
_EX_MINIMAL = ((5, 6, 7), (2, 3, 2), (1, 2, 2, 1))
_EX_TUCKER_SLACK = ((6, 6, 6), (4, 4, 4), (1, 2, 2, 1))     # frame up ranks (2, 4, 2) < down (4, 4, 4)
_EX_TT_SLACK = ((6, 6, 6), (4, 4, 4), (1, 9, 9, 1))         # frame left ranks != right ranks
_EX_D4 = ((4, 5, 4, 5), (2, 3, 3, 2), (1, 2, 3, 2, 1))
_EX_SHAREABLE = ((5, 5, 7), (2, 2, 2), (1, 2, 2, 1))        # modes 0 and 1 can share a factor


def _ex_unit_point(struct):
    '''A random T3 with ``||X||_HS = 1`` (so finite differences are well scaled).'''
    x = t3.TuckerTensorTrain.randn(*struct)
    tk, tt = x.data
    return t3.TuckerTensorTrain(tuple(tk), tuple(tt[:-1]) + (tt[-1] / float(np.linalg.norm(x.to_dense())),))


def _ex_problem(struct, order, W, rng, sharing=None):
    '''A probe-derivative fit whose data come from ANOTHER unit point plus 10 % noise (an O(1) residual, so the
    curvature term is O(1)): the point x, the sample ``(ww, pp)``, the derivative data.'''
    x, other = _ex_unit_point(struct), _ex_unit_point(struct)
    if sharing is not None:                                   # a tied point (the shared geometries' set)
        x = t3.TuckerTensorTrain(bsharing.tucker_tie_factors(x.tucker_cores, sharing), x.tt_cores)
    ww = [rng.standard_normal((W, N)) for N in struct[0]]
    pp = [rng.standard_normal((W, N)) for N in struct[0]]
    data = [z + 0.1 * rng.standard_normal(z.shape) for z in dd.forward(other, 'probe', ww, pp, order)]
    return x, (ww, pp), data


import contextlib as _contextlib


@_contextlib.contextmanager
def _no_spy():
    yield None


def _flat(tree):
    '''Every array of a (nested tuple of) core tuple(s), in order.'''
    if isinstance(tree, (tuple, list)):
        return [a for t in tree for a in _flat(t)]
    return [np.asarray(tree)]


def _bitwise(a, b):
    fa, fb_ = _flat(a), _flat(b)
    return len(fa) == len(fb_) and all(u.shape == v.shape and np.array_equal(u, v) for u, v in zip(fa, fb_))


def _relerr_trees(a, b):
    fa, fb_ = _flat(a), _flat(b)
    num = np.sqrt(sum(float(np.sum((u - v) ** 2)) for u, v in zip(fa, fb_)))
    return num / np.sqrt(sum(float(np.sum(v ** 2)) for v in fb_))


class TestUniformBackendGeometryFromFrame(unittest.TestCase):
    '''S6a (X13) and D5: the frontend uniform manifold model builds its backend geometry from the frame it computes
    (``UniformManifoldGeometryOps.from_frame``), one orthogonalization in all: the SAME geometry as ``from_point``
    (value equality over every field, the coordinate masks included) on a minimal point, a C-stacked one and a shared
    one; and a NON-minimal point (Tucker slack, TT slack), which ``from_point`` refuses, still gets a working model
    whose numbers are the ragged model's at the same point.'''

    def setUp(self):
        np.random.seed(61)

    def test_from_frame_is_from_point_without_the_orthogonalization(self):
        from unittest import mock
        import t3toolbox.backend.algebra.ufv_conversions as ufc
        rng = np.random.default_rng(61)
        cases = [('minimal', _EX_MINIMAL, (), None), ('stacked', _EX_MINIMAL, (2,), None),
                 ('shared', _EX_SHAREABLE, (), (0, 0, 1)),
                 ('tucker_slack', _EX_TUCKER_SLACK, (), None), ('tt_slack', _EX_TT_SLACK, (), None)]
        for name, struct, C, sharing in cases:
            with self.subTest(case=name):
                rx = t3.TuckerTensorTrain.randn(*struct, stack_shape=C)
                if sharing is not None:
                    rx = t3.TuckerTensorTrain(bsharing.tucker_tie_factors(rx.tucker_cores, sharing), rx.tt_cores)
                x = ut3.UniformTuckerTensorTrain.from_t3(rx)
                geom = t3m.MANIFOLD if sharing is None else t3m.shared(t3m.MANIFOLD, sharing)
                ww = [rng.standard_normal((6, N)) for N in struct[0]]
                y = [rng.standard_normal((6,) + (1,) * len(C) + (N,)) for N in struct[0]]   # shared by C: size 1
                oracle, batch = LeastSquaresOracle(), LeastSquaresBatch('probe', (), ww, y)
                real = ufc.ut3_orthogonal_representations
                spy = mock.MagicMock(wraps=real)

                @functools.wraps(real)   # the function reads its annotations through its own name, now this function's
                def counted(*args, **kwargs):
                    return spy(*args, **kwargs)
                with mock.patch.object(ufc, 'ut3_orthogonal_representations', counted):
                    m = fitting.local_model(geom, oracle, batch.pack(N=x.N), x)
                self.assertEqual(spy.call_count, 1)                           # the frame's, and no other
                built = m.backend.geom
                self.assertIsInstance(built, bgeo.UniformManifoldGeometryOps)
                direct = bgeo.UniformManifoldGeometryOps.from_frame(m.backend.frame, x.masks.data, sharing)
                self.assertEqual(built, direct)
                if name in ('tucker_slack', 'tt_slack'):                       # D5: non-minimal works
                    self.assertFalse(rx.has_minimal_ranks())
                    with self.assertRaises(ValueError):
                        bgeo.UniformManifoldGeometryOps.from_point(x.data, sharing)
                    rm = fitting.local_model(t3m.MANIFOLD, oracle, batch, rx)
                    p = t3m.MANIFOLD.randn(m.frame)
                    self.assertTrue(np.allclose(float(m.objective_value), float(rm.objective_value), rtol=1e-10))
                    gnorm = lambda g: float(t3m.MANIFOLD.norm(t3m.MANIFOLD.riesz(g)))   # the gradient's norm
                    self.assertTrue(np.allclose(gnorm(m.gradient), gnorm(rm.gradient), rtol=1e-9))
                    self.assertTrue(np.allclose(float(m.gn_quadratic(p)), float(_act(m.gn_hessian(p), p)),
                                                rtol=1e-9))
                    continue
                reference = bgeo.UniformManifoldGeometryOps.from_point(x.data, sharing)
                self.assertEqual(built, reference)                             # value equality: every field
                self.assertEqual(hash(built), hash(reference))
                for a, b in zip(built.coordinate_masks + built.masks, reference.coordinate_masks + reference.masks):
                    self.assertEqual(a.shape, b.shape)
                    self.assertTrue(np.array_equal(a, b))
                self.assertEqual(built.groups, reference.groups)

    def test_gauss_newton_regularized_numbers_unchanged(self):
        '''The geometry feeds the regularizer: the uniform regularized model's objective, gradient and
        quadratic are those of the backend model built with the ``from_point`` geometry, bit for bit.'''
        rng = np.random.default_rng(62)
        R = bopt.IdentityRegularizer(0.4)
        x = ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain.randn(*_EX_MINIMAL))
        ww = [rng.standard_normal((9, N)) for N in _EX_MINIMAL[0]]
        y = [rng.standard_normal((9, N)) for N in _EX_MINIMAL[0]]
        m, ref = _pair(t3m.MANIFOLD, x, 'probe', ww, y, regularizer=R)
        p = t3m.MANIFOLD.randn(m.frame)
        self.assertEqual(float(m.objective_value), float(ref.objective))
        self.assertEqual(float(m.gn_quadratic(p)), float(ref.gn_quadratic(p.gauged().coordinates)))
        self.assertTrue(_bitwise(m.gradient.coordinates, ref.gradient))
        self.assertGreater(float(ref.regularization), 0.0)


class TestExactLocalModel(unittest.TestCase):
    '''T18: the frontend exact mode. ``fitting.local_model(..., hessian='exact')`` equals its backend twin
    (``bfit.local_model(..., hessian='exact')`` on the same oracle and batch, built here); ``is_exact`` is derived
    (no ``hessian`` field); the exact gradient is the Gauss-Newton one bit for bit; ``hessian`` / ``quadratic`` /
    ``evaluate`` are mode-dependent and the ``curvature_*`` actions exist only in exact mode; ``retract`` is the
    geometry's (a shared model's with its companion) and the backend model's; ``curvature_damping`` reaches the lift
    and raises where it does nothing; and the exact Hessian against a finite difference of the Riemannian gradient
    along the retraction (the T3Polynomial ``x07`` cross-check).'''

    def setUp(self):
        np.random.seed(71)

    def test_mode_is_derived(self):
        '''``is_exact`` is the backend model's (``curvature is not None``) -- False for a Gauss-Newton model, True for
        ``hessian='exact'`` (case-insensitive); the frontend model's fields are the geometry and the backend model
        only; an unknown mode raises.'''
        import dataclasses
        rng = np.random.default_rng(71)
        x, sample, data = _ex_problem(_EX_MINIMAL, 1, 8, rng)
        gn = _model(t3m.MANIFOLD, x, 'probe_derivatives', sample, data, 1)
        ex = _model(t3m.MANIFOLD, x, 'probe_derivatives', sample, data, 1, hessian='EXACT')
        self.assertFalse(gn.is_exact)
        self.assertIsNone(gn.backend.curvature)
        self.assertTrue(ex.is_exact)
        self.assertIsInstance(ex.backend.curvature, bfit.CurvatureState)
        names = [f.name for f in dataclasses.fields(fitting.LocalModel)]
        self.assertEqual(names, ['geometry', 'backend'])
        self.assertNotIn('hessian', vars(ex))                                  # no instance attribute
        self.assertTrue(callable(ex.hessian) and callable(gn.hessian))         # the method, in both modes
        self.assertIsInstance(vars(fitting.LocalModel)['is_exact'], property)  # read-only, derived
        with self.assertRaises(AttributeError):
            ex.is_exact = False
        self.assertFalse(_model(t3m.MANIFOLD, x, 'probe_derivatives', sample, data, 1,
                                hessian='Gauss_Newton').is_exact)
        for bad in (True, None, 'newton', 'Gauss-Newton', ''):
            with self.subTest(hessian=repr(bad)):
                with self.assertRaisesRegex(ValueError, "hessian must be 'gauss_newton' or 'exact'"):
                    _model(t3m.MANIFOLD, x, 'probe_derivatives', sample, data, 1, hessian=bad)
        p = t3m.MANIFOLD.randn(gn.frame)
        for method in ('curvature_hessian', 'curvature_quadratic'):
            with self.subTest(method=method):
                with self.assertRaisesRegex(ValueError, 'needs an exact-mode model'):
                    getattr(gn, method)(p)

    def _check_actions(self, m, blm, geom, coords, Ks=((), (2,)), companion=None):
        '''Every action of the frontend exact model against its backend twin's at the vector the frontend hands it
        (``_vector_of``; the outputs as the frontend views them, ``_view_of``), bit for bit, a tangent stack K
        included. ``companion``: the name of the ``backend.algebra.sharing`` function that builds a shared companion,
        which the model's actions must not call (they run on the stored one).'''
        from unittest import mock
        view = lambda c: _view_of(geom, blm, c)
        self.assertTrue(_bitwise(m.backend.frame, blm.frame))
        self.assertEqual(float(m.objective_value), float(blm.objective))
        self.assertTrue(_bitwise(coords(m.gradient), view(blm.gradient)))
        self.assertTrue(_bitwise(m.backend.curvature.misfit_gradient, blm.curvature.misfit_gradient))
        junk = {'zero_padding': False} if isinstance(_at(m), ubv.UT3Frame) else {}   # uniform: raw draw in the padding
        for K in Ks:
            p = _randn(geom, m, K, **junk)
            raw = _vector_of(geom, blm, p)
            spy = mock.patch.object(bsharing, companion, wraps=getattr(bsharing, companion)) if companion else None
            with (spy if spy is not None else _no_spy()) as called:
                Hc, qc, q, H, gq = (m.curvature_hessian(p), m.curvature_quadratic(p), m.quadratic(p), m.hessian(p),
                                    m.gn_quadratic(p))
            if spy is not None:
                self.assertEqual(called.call_count, 0)                             # the stored companion
            self.assertTrue(_bitwise(coords(Hc), view(blm.curvature_hvp(raw))))
            self.assertTrue(np.array_equal(np.asarray(qc), np.asarray(blm.curvature_quadratic(raw))))
            self.assertTrue(np.array_equal(np.asarray(q), np.asarray(blm.quadratic(raw))))
            self.assertTrue(_bitwise(coords(H), view(blm.hvp(raw))))
            self.assertTrue(np.array_equal(np.asarray(gq), np.asarray(blm.gn_quadratic(raw))))
            self.assertEqual(np.shape(q), K)
            self.assertGreater(float(np.max(np.abs(np.asarray(qc)))), 0.0)

    def test_matches_the_backend_exact_local_model(self):
        '''Every action of the exact frontend model equals its backend twin's, bit for bit. Ragged manifold (minimal,
        Tucker slack, TT slack, d = 4, a full ω matrix, a regularizer) and corewise, a tangent stack K included.'''
        rng = np.random.default_rng(72)
        cases = [('minimal', _EX_MINIMAL, 1, None, None, t3m.MANIFOLD),
                 ('tucker_slack', _EX_TUCKER_SLACK, 1, None, None, t3m.MANIFOLD),
                 ('tt_slack', _EX_TT_SLACK, 0, None, None, t3m.MANIFOLD),
                 ('d4_omega', _EX_D4, 2, 'matrix', None, t3m.MANIFOLD),
                 ('regularized', _EX_MINIMAL, 2, 'row', bopt.IdentityRegularizer(0.3), t3m.MANIFOLD),
                 ('corewise', _EX_MINIMAL, 1, 'row', None, t3m.COREWISE)]
        for name, struct, order, wkind, reg, geom in cases:
            with self.subTest(case=name):
                x, sample, data = _ex_problem(struct, order, 7, rng)
                d = len(struct[0])
                w = {None: None, 'row': rng.uniform(0.3, 2.0, order + 1),
                     'matrix': rng.uniform(0.3, 2.0, (d, order + 1))}[wkind]
                m, blm = _pair(geom, x, 'probe_derivatives', sample, data, order, w, regularizer=reg,
                               hessian='exact')
                self._check_actions(m, blm, geom, lambda t: _raw(t))

    def test_uniform_matches_the_backend_exact_local_model(self):
        '''S8: the exact frontend model on the UNIFORM layer is its backend twin on the same supercores -- every action
        bit for bit, on both uniform geometries, a tangent stack K included; and the uniform m27 -- the exact gradient
        IS the Gauss-Newton gradient, bit for bit, masks included.'''
        rng = np.random.default_rng(74)
        for struct, order in ((_EX_MINIMAL, 1), (_EX_D4, 2)):
            x, sample, data = _ex_problem(struct, order, 7, rng)
            ux = ut3.UniformTuckerTensorTrain.from_t3(x)
            w = rng.uniform(0.3, 2.0, (len(struct[0]), order + 1))
            for geom, name in ((t3m.MANIFOLD, 'manifold'), (t3m.COREWISE, 'corewise')):
                with self.subTest(struct=struct, geometry=name):
                    m, blm = _pair(geom, ux, 'probe_derivatives', sample, data, order, w, hessian='exact')
                    gn = _model(geom, ux, 'probe_derivatives', sample, data, order, w)
                    self.assertTrue(m.is_exact)
                    self._check_actions(m, blm, geom, lambda t: t.coordinates)
                    self.assertTrue(_bitwise(m.gradient.coordinates, gn.gradient.coordinates))
                    masks = lambda g: (g.frame.masks if name == 'manifold' else g.masks).data   # a corewise one has no frame
                    self.assertTrue(all(np.array_equal(a, b) for a, b in zip(masks(m.gradient), masks(gn.gradient))))

    def test_shared_uniform_matches_the_backend_exact_local_model(self):
        '''S9: the exact frontend model on a SHARED uniform geometry is its backend twin -- every action bit for bit, a
        tangent stack K included -- and on the manifold the curvature runs on the model's ONE uniform companion (the
        tied lift factors carry ``backend.geom_aux``; no curvature action rebuilds it). On the group-ceiling structure
        the tied lift is load-bearing: the per-mode lift would differ.'''
        import dataclasses
        from unittest import mock
        import t3toolbox.backend.algebra.ufv_operations as ufo
        rng = np.random.default_rng(82)
        cases = [('ceiling', ((6, 6, 4), (4, 4, 2), (1, 2, 2, 1)), (0, 0, 1), 2, 'row'),
                 ('all_modes', ((5, 5, 5), (3, 3, 3), (1, 2, 2, 1)), (0, 0, 0), 1, None)]
        for name, struct, labels, order, wkind in cases:
            x, sample, data = _ex_problem(struct, order, 7, rng, sharing=labels)
            ux = ut3.UniformTuckerTensorTrain.from_t3(x)
            w = None if wkind is None else rng.uniform(0.3, 2.0, order + 1)
            for base, gname in ((t3m.MANIFOLD, 'manifold'), (t3m.COREWISE, 'corewise')):
                with self.subTest(case=name, geometry=gname):
                    geom = t3m.shared(base, labels)
                    m, blm = _pair(geom, ux, 'probe_derivatives', sample, data, order, w, hessian='exact')
                    self.assertTrue(m.is_exact)
                    if gname == 'manifold':
                        self.assertIs(m.backend.curvature.geometry_data.lift_factors.shared_data, m.backend.geom_aux)
                    self._check_actions(m, blm, geom, lambda t: t.coordinates,
                                        companion='ufv_shared_frame_data')
                    if name == 'ceiling' and gname == 'manifold':                     # the tied lift matters
                        gd = blm.curvature.geometry_data
                        untied = dataclasses.replace(blm, curvature=bfit.CurvatureState(
                            blm.curvature.misfit_gradient,
                            dataclasses.replace(gd, lift_factors=ufo.ufv_lift_factors(
                                blm.frame, blm.centers, 1e-6))))
                        p = _randn(geom, m)
                        self.assertGreater(_relerr_trees(m.curvature_hessian(p).coordinates,
                                                         untied.curvature_hvp(p.coordinates)), 1e-3)

    def test_gradient_is_the_gauss_newton_gradient_bitwise(self):
        '''m27: the exact model's gradient is the Gauss-Newton model's, bit for bit (with and without a regularizer),
        because it IS the same misfit transpose -- queried once, at the build (``('f', 'g')``), and read.'''
        from unittest import mock
        rng = np.random.default_rng(73)
        x, sample, data = _ex_problem(_EX_MINIMAL, 2, 8, rng)
        for reg in (None, bopt.IdentityRegularizer(0.3)):
            for geom in (t3m.MANIFOLD, t3m.COREWISE):
                with self.subTest(regularizer=reg is not None, geometry=type(geom).__name__):
                    gn = _model(geom, x, 'probe_derivatives', sample, data, 2, [1.0, 0.5, 0.25], regularizer=reg)
                    with mock.patch.object(LeastSquaresOracle, 'query', autospec=True,
                                           side_effect=LeastSquaresOracle.query) as spy:
                        ex = _model(geom, x, 'probe_derivatives', sample, data, 2, [1.0, 0.5, 0.25],
                                    regularizer=reg, hessian='exact')
                        self.assertEqual(spy.call_count, 1)                    # the one build query
                        self.assertIn('g', spy.call_args.args[3])               # it wants g
                        g_ex = ex.gradient
                        self.assertEqual(spy.call_count, 1)                    # read, not recomputed
                    self.assertTrue(_bitwise(_raw(g_ex), _raw(gn.gradient)))

    def test_hessian_quadratic_and_evaluate_are_mode_dependent(self):
        '''Gauss-Newton: ``hessian`` / ``quadratic`` ARE ``gn_hessian`` / ``gn_quadratic`` and ``evaluate`` is
        ``c + ⟨g, p⟩ + ½(‖𝒥p‖² + ⟨H_R p, p⟩)``. Exact: ``hessian = gn_hessian + curvature_hessian``, ``quadratic =
        gn_quadratic + curvature_quadratic = ⟨hessian(p), p⟩``, ``evaluate(p) = c + ⟨g, p⟩ + ½ quadratic(p)``; the
        Gauss-Newton members mean the same in both modes.'''
        rng = np.random.default_rng(74)
        x, sample, data = _ex_problem(_EX_MINIMAL, 1, 8, rng)
        R = bopt.IdentityRegularizer(0.2)
        gn = _model(t3m.MANIFOLD, x, 'probe_derivatives', sample, data, 1, regularizer=R)
        ex = _model(t3m.MANIFOLD, x, 'probe_derivatives', sample, data, 1, regularizer=R, hessian='exact')
        p = t3m.MANIFOLD.randn(gn.frame)
        self.assertTrue(_bitwise(_raw(gn.hessian(p)), _raw(gn.gn_hessian(p))))
        self.assertEqual(float(gn.quadratic(p)), float(gn.gn_quadratic(p)))
        Jp_sq = sum(float(np.sum(np.asarray(z) ** 2)) for z in gn.jacobian(p))   # unweighted: ‖𝒥p‖²
        reg_q = float(R.quadratic(gn.backend.geom, gn.backend.frame, _raw(p)))     # p gauged (randn)
        self.assertAlmostEqual(float(gn.evaluate(p)), float(gn.objective_value + _act(gn.gradient, p))
                               + 0.5 * (Jp_sq + reg_q), delta=1e-12 * abs(float(gn.evaluate(p))))
        for member in ('gn_hessian', 'jacobian'):
            self.assertTrue(_bitwise(getattr(ex, member)(p) if member == 'jacobian'
                                     else _raw(getattr(ex, member)(p)),
                                     getattr(gn, member)(p) if member == 'jacobian'
                                     else _raw(getattr(gn, member)(p))))
        self.assertEqual(float(ex.gn_quadratic(p)), float(gn.gn_quadratic(p)))
        self.assertEqual(float(ex.objective_value), float(gn.objective_value))
        Hp = ex.hessian(p)
        self.assertLess(_relerr_trees(_raw(Hp), _raw(ex.gn_hessian(p) + ex.curvature_hessian(p))),
                        1e-13)
        q = float(ex.quadratic(p))
        self.assertAlmostEqual(q, float(ex.gn_quadratic(p) + ex.curvature_quadratic(p)), delta=1e-13 * abs(q))
        self.assertAlmostEqual(q, float(_act(Hp, p)), delta=1e-12 * abs(q))
        self.assertGreater(abs(q - float(gn.quadratic(p))), 1e-3 * abs(q))     # the curvature term is there
        self.assertAlmostEqual(float(ex.evaluate(p)),
                               float(ex.objective_value + _act(ex.gradient, p)) + 0.5 * q,
                               delta=1e-12 * abs(float(ex.evaluate(p))))

    def test_hessian_against_a_finite_difference_of_the_riemannian_gradient(self):
        '''The ``x07`` cross-check, numpy: ``hessian(p)`` is ``d/dt P_x grad f(R_x(t p))`` at ``t = 0`` -- the
        Riemannian gradient at the retracted point, as an ambient T3 projected onto the tangent space at ``x``,
        differenced centrally along the retraction (exact for any retraction: the Riemannian Hessian of an
        embedded submanifold is ``P_x D(grad f)(x)[p]``). The Gauss-Newton Hessian misses it.'''
        rng = np.random.default_rng(75)
        for name, struct, order, reg in (('minimal', _EX_MINIMAL, 1, None), ('d4', _EX_D4, 2, None),
                                         ('regularized', _EX_MINIMAL, 1, bopt.IdentityRegularizer(0.5))):
            with self.subTest(case=name):
                x, sample, data = _ex_problem(struct, order, 8, rng)

                def model_at(y, hessian='gauss_newton'):
                    return _model(t3m.MANIFOLD, y, 'probe_derivatives', sample, data, order, regularizer=reg,
                                  hessian=hessian)

                m = model_at(x, 'exact')
                p = t3m.MANIFOLD.randn(m.frame)
                p = p * (1.0 / float(t3m.MANIFOLD.norm(p)))
                h = 0.05 * min(float(np.min(m.backend.curvature.geometry_data.sigma_min)), 1.0) * 1e-2

                def grad_at(t):                     # P_x grad f(R_x(t p)), as gauged coordinates at x's frame
                    g = t3m.MANIFOLD.riesz(model_at(m.retract(p * t)).gradient)      # the Riemannian gradient
                    return t3m.MANIFOLD.project_ambient(m.frame, g.to_t3())

                fd = (grad_at(h) - grad_at(-h)) * (1.0 / (2.0 * h))
                exact_err = _relerr_trees(_raw(t3m.MANIFOLD.riesz(m.hessian(p))), _raw(fd))   # covectors, by
                gn_err = _relerr_trees(_raw(t3m.MANIFOLD.riesz(m.gn_hessian(p))), _raw(fd))   # their Riesz images
                self.assertLess(exact_err, 1e-5)
                self.assertGreater(gn_err, 1e3 * exact_err)

    def test_retract_is_the_geometrys_and_the_backend_models(self):
        '''m38: ``retract(p)`` is ``geometry.retract(p)`` at this frame -- a shared manifold model's with its
        companion (no rebuild) -- and equals the backend ``LocalModel.retract`` bit for bit; the same in both modes;
        ragged and uniform; a trial step at another frame is rejected.'''
        from unittest import mock
        rng = np.random.default_rng(76)
        cases = [('manifold', t3m.MANIFOLD), ('corewise', t3m.COREWISE),
                 ('shared_manifold', t3m.shared(t3m.MANIFOLD, (0, 0, 1))),
                 ('shared_corewise', t3m.shared(t3m.COREWISE, (0, 0, 1)))]
        for name, geom in cases:
            with self.subTest(case=name):
                x, sample, data = _ex_problem(_EX_SHAREABLE, 1, 7, rng, sharing=(0, 0, 1))
                m, blm = _pair(geom, x, 'probe_derivatives', sample, data, 1)
                p = _randn(geom, m) * 0.1
                with mock.patch.object(bsharing, 'fv_shared_frame_data', wraps=bsharing.fv_shared_frame_data) as spy:
                    y = m.retract(p)
                self.assertEqual(spy.call_count, 0)                                   # the stored companion
                self.assertIsInstance(y, t3.TuckerTensorTrain)
                dense = lambda cores: np.asarray(t3.TuckerTensorTrain(*cores).to_dense())
                self.assertLess(_relerr_trees(dense(y.data), dense(_retract(geom, m, p).data)), 1e-12)
                self.assertLess(_relerr_trees(dense(y.data), dense(blm.retract(_raw(p)))), 1e-12)
                ex = _model(geom, x, 'probe_derivatives', sample, data, 1, hessian='exact')
                with mock.patch.object(bsharing, 'fv_shared_frame_data', wraps=bsharing.fv_shared_frame_data) as spy:
                    y_ex = ex.retract(p)
                self.assertEqual(spy.call_count, 0)
                self.assertTrue(_bitwise(y_ex.data, y.data))
                self.assertLess(_relerr_trees(dense(y_ex.data), dense(ex.backend.retract(_raw(p)))), 1e-12)
        other = t3m.MANIFOLD.randn(t3m.MANIFOLD.base_point(t3.TuckerTensorTrain.randn(*_EX_SHAREABLE)).frame)
        with self.assertRaises(TypeError):                         # m is the shared corewise model: a manifold tangent
            m.retract(other)
        mm, _ = _pair(t3m.MANIFOLD, x, 'probe_derivatives', sample, data, 1)
        with self.assertRaises(ValueError):                        # at another frame
            mm.retract(other)
        # uniform: the uniform geometry's retract, and the backend uniform model's
        x, sample, data = _ex_problem(_EX_MINIMAL, 1, 7, rng)
        ux = ut3.UniformTuckerTensorTrain.from_t3(x)
        um, ulm = _pair(t3m.MANIFOLD, ux, 'probe_derivatives', sample, data, 1)
        up = t3m.MANIFOLD.randn(um.frame) * 0.1
        uy = um.retract(up)
        self.assertIsInstance(uy, ut3.UniformTuckerTensorTrain)
        self.assertTrue(_bitwise(uy.data[:2], _retract(t3m.MANIFOLD, um, up).data[:2]))
        self.assertTrue(_bitwise(uy.data[:2], ulm.retract(up.coordinates)))

    def test_curvature_damping_reaches_the_lift_and_is_rejected_where_it_does_nothing(self):
        '''The damping is handed to the backend geometry unread: the exact model's lift factors are a direct
        ``fv_lift_factors(frame, value)`` call's, bit for bit (``None`` -> ``DEFAULT_CURVATURE_DAMPING``); a value
        with ``hessian='gauss_newton'`` raises with the backend's message, as does one on a corewise geometry
        (shared included) and a negative one.'''
        import t3toolbox.backend.algebra.fv_operations as fvo
        rng = np.random.default_rng(77)
        x, sample, data = _ex_problem(_EX_MINIMAL, 1, 8, rng)
        for cd, ref in ((0.0, 0.0), (1e-3, 1e-3), (None, bgeo.DEFAULT_CURVATURE_DAMPING)):
            with self.subTest(curvature_damping=cd):
                m = _model(t3m.MANIFOLD, x, 'probe_derivatives', sample, data, 1, hessian='exact',
                           curvature_damping=cd)
                lf = m.backend.curvature.geometry_data.lift_factors
                direct = fvo.fv_lift_factors(m.backend.frame, m.backend.centers, ref)
                self.assertTrue(_bitwise(lf.tucker_pinvs + lf.bond_pinvs + (lf.eps,),
                                         direct.tucker_pinvs + direct.bond_pinvs + (direct.eps,)))
        for geom in (t3m.MANIFOLD, t3m.COREWISE):
            with self.subTest(gauss_newton=type(geom).__name__):
                with self.assertRaisesRegex(ValueError, "local_model: curvature_damping is only "
                                                        "meaningful with hessian='exact'"):
                    _model(geom, x, 'probe_derivatives', sample, data, 1, curvature_damping=1e-6)
        with self.assertRaisesRegex(ValueError, 'curvature_damping must be >= 0'):
            _model(t3m.MANIFOLD, x, 'probe_derivatives', sample, data, 1, hessian='exact', curvature_damping=-1.0)
        xs, ssample, sdata = _ex_problem(_EX_SHAREABLE, 1, 8, rng, sharing=(0, 0, 1))
        for name, geom, xx, ss, dd_ in (('corewise', t3m.COREWISE, x, sample, data),
                                        ('shared_corewise', t3m.shared(t3m.COREWISE, (0, 0, 1)), xs, ssample, sdata)):
            with self.subTest(exact=name):
                self.assertTrue(_model(geom, xx, 'probe_derivatives', ss, dd_, 1, hessian='exact').is_exact)
                for cd in (0.0, 1e-6):
                    with self.assertRaisesRegex(ValueError, 'no effect on a corewise geometry'):
                        _model(geom, xx, 'probe_derivatives', ss, dd_, 1, hessian='exact', curvature_damping=cd)

    def test_shared_corewise_matches_the_backend(self):
        '''Shared COREWISE exact mode is live (the tied Hessian): the frontend model is its backend twin.'''
        rng = np.random.default_rng(78)
        x, sample, data = _ex_problem(_EX_SHAREABLE, 1, 8, rng, sharing=(0, 0, 1))
        geom = t3m.shared(t3m.COREWISE, (0, 0, 1))
        m, blm = _pair(geom, x, 'probe_derivatives', sample, data, 1, hessian='exact')
        self._check_actions(m, blm, geom, lambda t: _raw(t))

    def test_plain_kinds_match_the_backend_exact_local_model(self):
        '''S10 / S11: the exact frontend model of the plain probe / apply / entries fits is its backend twin -- every
        action bit for bit, a tangent stack K included -- on the ragged manifold and corewise geometries, the uniform
        twins and a shared uniform manifold. Probe with a per-mode weight.'''
        rng = np.random.default_rng(84)
        for kind in ('apply', 'entries', 'probe'):
            for struct, labels in ((_EX_MINIMAL, None), (_EX_SHAREABLE, (0, 0, 1))):
                x, other = _ex_unit_point(struct), _ex_unit_point(struct)
                if labels is not None:
                    x = t3.TuckerTensorTrain(bsharing.tucker_tie_factors(x.tucker_cores, labels), x.tt_cores)
                d = len(struct[0])
                if kind == 'entries':
                    sample = np.stack([rng.integers(0, N, size=9) for N in struct[0]])
                    data = other.entries(tuple(sample)) + 0.1 * rng.standard_normal(9)
                else:
                    sample = [rng.standard_normal((9, N)) for N in struct[0]]
                    data = (other.apply(sample) + 0.1 * rng.standard_normal(9) if kind == 'apply'
                            else [z + 0.1 * rng.standard_normal(z.shape) for z in other.probe(sample)])
                w = np.linspace(0.5, 2.0, d) if kind == 'probe' else None
                ux = ut3.UniformTuckerTensorTrain.from_t3(x)
                if labels is None:
                    setups = [('ragged manifold', t3m.MANIFOLD, x), ('ragged corewise', t3m.COREWISE, x),
                              ('uniform manifold', t3m.MANIFOLD, ux),
                              ('uniform corewise', t3m.COREWISE, ux)]
                else:
                    setups = [('shared uniform manifold', t3m.shared(t3m.MANIFOLD, labels), ux)]
                for name, geom, xx in setups:
                    with self.subTest(kind=kind, setup=name):
                        coords = ((lambda t: t.coordinates) if xx is ux else (lambda t: _raw(t)))
                        s = tuple(sample) if kind == 'entries' and xx is x else sample   # ragged: d members
                        m, blm = _pair(geom, xx, kind, s, data, None, w, hessian='exact')
                        self.assertTrue(m.is_exact)
                        self._check_actions(m, blm, geom, coords)

    def test_derivative_kinds_match_the_backend_exact_local_model(self):
        '''S12: the exact frontend model of an apply / entries derivative fit (the entries one is the apply kind at
        the one-hot jet) is its backend twin -- every action bit for bit, a tangent stack K included -- on the ragged
        manifold and corewise geometries, the uniform twins and a shared uniform manifold, with a per-order weight.'''
        rng = np.random.default_rng(86)
        order, w = 2, np.array([1.0, 0.5, 0.25])
        for kind in ('apply_derivatives', 'entries_derivatives'):
            for struct, labels in ((_EX_MINIMAL, None), (_EX_SHAREABLE, (0, 0, 1))):
                x, other = _ex_unit_point(struct), _ex_unit_point(struct)
                if labels is not None:
                    x = t3.TuckerTensorTrain(bsharing.tucker_tie_factors(x.tucker_cores, labels), x.tt_cores)
                pp = [rng.standard_normal((9, N)) for N in struct[0]]
                if kind == 'entries_derivatives':
                    first = tuple(rng.integers(0, N, size=9) for N in struct[0])
                    clean = dd.forward(other, 'entries', first, pp, order)
                else:
                    first = [rng.standard_normal((9, N)) for N in struct[0]]
                    clean = dd.forward(other, 'apply', first, pp, order)
                data = clean + 0.1 * rng.standard_normal(clean.shape)
                ux = ut3.UniformTuckerTensorTrain.from_t3(x)
                if labels is None:
                    setups = [('ragged manifold', t3m.MANIFOLD, x), ('ragged corewise', t3m.COREWISE, x),
                              ('uniform manifold', t3m.MANIFOLD, ux),
                              ('uniform corewise', t3m.COREWISE, ux)]
                else:
                    setups = [('shared uniform manifold', t3m.shared(t3m.MANIFOLD, labels), ux)]
                for name, geom, xx in setups:
                    with self.subTest(kind=kind, setup=name):
                        coords = ((lambda t: t.coordinates) if xx is ux else (lambda t: _raw(t)))
                        m, blm = _pair(geom, xx, kind, (first, pp), data, order, w, hessian='exact')
                        self.assertTrue(m.is_exact)
                        self._check_actions(m, blm, geom, coords)

    def test_every_kind_builds_exact(self):
        '''Every sampling kind of the least-squares oracle supplies ``Kp``: each of the six fits of 2026.5.0 builds an
        exact model (``is_exact``) on the ragged manifold and on both uniform geometries, and the Gauss-Newton model is
        unaffected; and the shared manifold geometries, ragged and uniform, build exact too (S7 / S9).'''
        rng = np.random.default_rng(79)
        x = t3.TuckerTensorTrain.randn(*_EX_MINIMAL)
        ww = [rng.standard_normal((6, N)) for N in x.shape]
        pp = [rng.standard_normal((6, N)) for N in x.shape]
        idx = np.stack([rng.integers(0, N, size=6) for N in x.shape])
        builds = {'apply': (ww, x.apply(ww), None), 'entries': (tuple(idx), x.entries(tuple(idx)), None),
                  'probe': (ww, x.probe(ww), None),
                  'apply_derivatives': ((ww, pp), dd.forward(x, 'apply', ww, pp, 1), 1),
                  'entries_derivatives': ((tuple(idx), pp), dd.forward(x, 'entries', tuple(idx), pp, 1), 1),
                  'probe_derivatives': ((ww, pp), dd.forward(x, 'probe', ww, pp, 1), 1)}
        ux = ut3.UniformTuckerTensorTrain.from_t3(x)
        for name, (sample, data, order) in builds.items():
            for geom, xx in ((t3m.MANIFOLD, x), (t3m.MANIFOLD, ux), (t3m.COREWISE, ux)):
                with self.subTest(kind=name, geometry=type(geom).__name__):
                    self.assertFalse(_model(geom, xx, name, sample, data, order).is_exact)
                    self.assertTrue(_model(geom, xx, name, sample, data, order, hessian='exact').is_exact)
        xt = t3.TuckerTensorTrain(*_tied(
            t3.TuckerTensorTrain.randn(*_EX_SHAREABLE).data, (0, 0, 1)))
        uxt = ut3.UniformTuckerTensorTrain.from_t3(xt)
        wws, pps = [rng.standard_normal((6, N)) for N in xt.shape], [rng.standard_normal((6, N)) for N in xt.shape]
        dt = dd.forward(xt, 'probe', wws, pps, 1)
        for base in (t3m.MANIFOLD, t3m.COREWISE):
            with self.subTest(shared_uniform=type(base).__name__):
                ugeom = t3m.shared(base, (0, 0, 1))
                self.assertFalse(_model(ugeom, uxt, 'probe_derivatives', (wws, pps), dt, 1).is_exact)
                self.assertTrue(_model(ugeom, uxt, 'probe_derivatives', (wws, pps), dt, 1, hessian='exact').is_exact)
        xs, ssample, sdata = _ex_problem(_EX_SHAREABLE, 1, 8, rng, sharing=(0, 0, 1))
        geom = t3m.shared(t3m.MANIFOLD, (0, 0, 1))
        self.assertFalse(_model(geom, xs, 'probe_derivatives', ssample, sdata, 1).is_exact)
        self.assertTrue(_model(geom, xs, 'probe_derivatives', ssample, sdata, 1, hessian='exact').is_exact)

    def test_shared_manifold_matches_the_backend(self):
        '''S7: the exact frontend model on a shared MANIFOLD geometry is its backend twin -- every action bit for bit,
        ``evaluate`` its two-form, ``retract`` the backend's -- and the curvature runs on the model's ONE companion
        (the tied lift factors carry ``backend.geom_aux``): no curvature action rebuilds it. On the group-ceiling
        structure (mode 0's own ``S_0^T`` wide) the tied lift is load-bearing, so a model whose curvature used the
        per-mode lift would differ.'''
        import dataclasses
        from unittest import mock
        import t3toolbox.backend.algebra.fv_operations as fvo
        rng = np.random.default_rng(81)
        cases = [('shareable', _EX_SHAREABLE, (0, 0, 1), 1, None),
                 ('ceiling', ((6, 6, 4), (4, 4, 2), (1, 2, 2, 1)), (0, 0, 1), 2, 'row'),
                 ('all_modes', ((5, 5, 5), (3, 3, 3), (1, 2, 2, 1)), (0, 0, 0), 1, None)]
        for name, struct, labels, order, wkind in cases:
            with self.subTest(case=name):
                x, sample, data = _ex_problem(struct, order, 7, rng, sharing=labels)
                w = None if wkind is None else rng.uniform(0.3, 2.0, order + 1)
                geom = t3m.shared(t3m.MANIFOLD, labels)
                m, blm = _pair(geom, x, 'probe_derivatives', sample, data, order, w, hessian='exact')
                self.assertTrue(m.is_exact)
                self.assertIs(m.backend.curvature.geometry_data.lift_factors.shared_data, m.backend.geom_aux)
                self._check_actions(m, blm, geom, lambda t: _raw(t), companion='fv_shared_frame_data')
                p = _randn(geom, m)
                with mock.patch.object(bsharing, 'fv_shared_frame_data', wraps=bsharing.fv_shared_frame_data) as spy:
                    ev, q = m.evaluate(p), m.quadratic(p)
                self.assertEqual(spy.call_count, 0)                                # the stored companion
                self.assertAlmostEqual(float(ev), float(m.objective_value + _act(m.gradient, p))
                                       + 0.5 * float(q), delta=1e-12 * abs(float(ev)))
                p = _randn(geom, m) * 0.1           # the shared retraction gauges p first: equal to rounding
                dense = lambda cores: np.asarray(t3.TuckerTensorTrain(*cores).to_dense())
                self.assertLess(_relerr_trees(dense(m.retract(p).data), dense(blm.retract(_raw(p)))), 1e-12)
                if name == 'ceiling':                                                   # the tied lift matters
                    gd = blm.curvature.geometry_data
                    untied = dataclasses.replace(blm, curvature=bfit.CurvatureState(blm.curvature.misfit_gradient,
                        dataclasses.replace(gd, lift_factors=fvo.fv_lift_factors(
                            blm.frame, blm.centers, 0.0))))
                    p = _randn(geom, m)
                    self.assertGreater(_relerr_trees(_raw(m.curvature_hessian(p)),
                                                     untied.curvature_hvp(_raw(p))), 1e-3)

    def test_d1_manifold_is_gauss_newton(self):
        '''At d = 1 the manifold's curvature term vanishes (every slot is at maximal rank): the exact model is
        exact, with no curvature data, and its hessian / quadratic are the Gauss-Newton ones.'''
        rng = np.random.default_rng(80)
        x, sample, data = _ex_problem(((5,), (3,), (1, 1)), 1, 8, rng)
        m = _model(t3m.MANIFOLD, x, 'probe_derivatives', sample, data, 1, hessian='exact')
        self.assertTrue(m.is_exact)
        self.assertIsNone(m.backend.curvature.geometry_data)
        p = t3m.MANIFOLD.randn(m.frame)
        self.assertTrue(_bitwise(_raw(m.hessian(p)), _raw(m.gn_hessian(p))))
        self.assertEqual(float(m.quadratic(p)), float(m.gn_quadratic(p)))
        self.assertEqual(float(m.curvature_quadratic(p)), 0.0)
        self.assertTrue(all(not np.any(a) for a in _flat(_raw(m.curvature_hessian(p)))))


class TestFiniteDifferenceHessianCheckInSafeMode(unittest.TestCase):
    """``MANIFOLD.norm(H_fd - hessian(p))`` -- the finite-difference verification of the exact Hessian along the
    retraction -- runs in safe mode at every step size: the near-cancelling difference, whose coordinates are gauged
    only to roundoff relative to the operands, is gauged by the metric itself."""

    def setUp(self):
        np.random.seed(0)

    def test_fd_minus_exact_hessian_passes_safe_mode(self):
        import t3toolbox.safety as safety
        import t3toolbox.backend.algebra.tv_operations as tvo
        M = t3m.MANIFOLD
        np.random.seed(0)
        shape, ranks = (4, 5, 6), ((2, 2, 2), (1, 2, 2, 1))
        ww, pp = [np.random.randn(20, N) for N in shape], [np.random.randn(20, N) for N in shape]
        y = dd.forward(t3.TuckerTensorTrain.randn(shape, *ranks), 'probe', ww, pp, 1)

        def model_at(x, hessian='gauss_newton'):
            return _model(M, x, 'probe_derivatives', (ww, pp), y, 1, hessian=hessian)

        mx = model_at(t3.TuckerTensorTrain.randn(shape, *ranks), 'exact')
        self.assertIsNotNone(safety.current_safety())                            # safe mode (the default)
        grad = lambda m: M.riesz(m.gradient)                                     # the Riemannian gradient
        for name, p in (('steepest', grad(mx) * -1.0), ('random', M.randn(mx.frame))):
            p = p * (1.0 / float(M.norm(p)))
            Hp = M.riesz(mx.hessian(p))                                          # the covector's Riesz image
            for h in (1e-4, 1e-6):
                with self.subTest(direction=name, h=h):
                    gp = M.project_ambient(mx.frame, grad(model_at(M.retract(mx.base_point, p * h))).to_t3())
                    gm = M.project_ambient(mx.frame, grad(model_at(M.retract(mx.base_point, p * (-h)))).to_t3())
                    D = (gp - gm) * (1.0 / (2 * h)) - Hp
                    self.assertLess(float(_norm(D) / _norm(Hp)), 1e-5)     # FD agrees
                    # discriminating: self-relative, the difference looks ungauged (what the gauge check used to read)
                    self.assertGreater(float(tvo.tv_gauge_residual(mx.frame.data, _raw(D))), 1e-9)
                    self.assertTrue(np.isclose(float(M.norm(D)), float(np.linalg.norm(D.to_dense())),
                                               rtol=1e-8, atol=0.0))                    # no raise: the tensor's norm


if __name__ == '__main__':
    unittest.main()
