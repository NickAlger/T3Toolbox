# K7 DESIGN PROTOTYPE (dev/ only): the coverage meta-test, as the build would write it in tests/test_junk_coverage.py.
# Run on a scratch copy: PYTHONPATH=<tree>:<tree>/tests python -B -m pytest -q -p no:cacheprovider <this file>
"""Junk-in coverage: every public name of the uniform sampling surface, and of what is downstream of it, is classified,
and every name that takes a uniform object is run with junk in the padding of every input.

The surface is enumerated from the modules' ``__all__`` and the classes' public names (``SOURCES``); a name that
appears there and in no bucket fails :py:meth:`TestTheRegistry.test_every_name_is_classified`, so a new public
function meets junk at birth. The buckets:

- ``CASES``: the name is run by a case, twice, on the same inputs but for their padding (zero, then ``+inf``, ``-inf``
  and ``nan`` in the data and in every input the sampling layer selects; finite junk in the cores where the user's
  contract asks for finite cores): every output equal (``array_equal``: equal values, a signed zero equal to zero)
  in dtype, shape and value, and every output's padding exactly zero.
- ``PRECONDITION``: a raw primitive whose docstring states "zero padding in": the phrase is checked, and a case runs it
  on zero padding and checks its output's padding is zero (canonical in, canonical out).
- ``CANONICAL``: a constructor of uniform data from ragged data (no padded input): a case checks its output's padding.
- ``RAGGED``, ``STRUCTURE``: takes no packed or uniform array (the ragged layer; a reader of shapes or a record);
  ``BACKLOG``: the rest of the uniform library, whose G2 audit is the backlog's (PACKING_PLAN §10).
"""
import dataclasses
import importlib
import inspect
import unittest
import unittest.mock
import warnings

import numpy as np

import t3toolbox.tucker_tensor_train as t3
import t3toolbox.uniform_tucker_tensor_train as ut3
import t3toolbox.manifold as t3m
import t3toolbox.uniform_manifold as um
import t3toolbox.uniform_frame_variations_format as ubv
import t3toolbox.fitting as fitting
import t3toolbox.backend.packing as packing
import t3toolbox.backend.sampling_variables as sv
import t3toolbox.backend.ut3_sampling as ut3s
import t3toolbox.backend.utv_sampling as utvs
import t3toolbox.backend.data_preparation as prep
import t3toolbox.backend.ufv_conversions as ufc
import t3toolbox.backend.ut3_conversions as u3c
import t3toolbox.backend.geometry as bgeo
import t3toolbox.backend.optimizers as bopt
from t3toolbox.backend.fitting import LeastSquaresOracle, LeastSquaresBatch

# ------------------------------------------------------------------ the surface
SOURCES = (('module', 't3toolbox.backend.ut3_sampling'), ('module', 't3toolbox.backend.utv_sampling'),
           ('module', 't3toolbox.backend.sampling_variables'), ('module', 't3toolbox.backend.data_preparation'),
           ('module', 't3toolbox.backend.packing'), ('module', 't3toolbox.backend.uniform_fitting'),
           ('module', 't3toolbox.backend.jets'),
           ('class', 't3toolbox.backend.fitting', 'LeastSquaresOracle'),
           ('class', 't3toolbox.backend.fitting', 'LeastSquaresBatch'))


def surface():
    names = set()
    for source in SOURCES:
        if source[0] == 'module':
            mod = importlib.import_module(source[1])
            names |= {'%s.%s' % (source[1].rsplit('.', 1)[1], n) for n in mod.__all__}
        else:
            cls = getattr(importlib.import_module(source[1]), source[2])
            fields = {f.name for f in dataclasses.fields(cls)} if dataclasses.is_dataclass(cls) else set()
            names |= {'%s.%s' % (source[2], n) for n, v in vars(cls).items()
                      if not n.startswith('_') and n not in fields
                      and (inspect.isfunction(v) or isinstance(v, (property, classmethod, staticmethod)))}
    return names


# ------------------------------------------------------------------ junk, by the object's own masks (this file's table)
SPEC = {'B': (('down', None), ('N', None)), 'U': (('left', 'lo'), ('up', None), ('right', 'hi')),
        'G': (('left', 'lo'), ('down', None), ('left', 'hi')), 'R': (('right', 'lo'), ('down', None), ('right', 'hi')),
        'V': (('up', None), ('N', None)), 'H': (('left', 'lo'), ('down', None), ('right', 'hi'))}


def families(obj):
    if len(obj) == 6:
        shape, (down, up, left, right) = obj[4], obj[5]
    else:
        shape, (down, left) = obj[2], obj[3]
        up, right = down, left
    N = int(np.shape(obj[0])[-1])
    return dict(down=np.asarray(down, bool), up=np.asarray(up, bool), left=np.asarray(left, bool),
                right=np.asarray(right, bool), N=np.arange(N) < np.asarray(shape).reshape(-1, 1))


def real(xshape, spec, fam):
    n_core, total = len(spec), np.ones((1,) * len(xshape), bool)
    n_stack = len(xshape) - 1 - n_core
    for j, (family, part) in enumerate(spec):
        m = fam[family]
        m = m[:-1] if part == 'lo' else (m[1:] if part == 'hi' else m)
        stack = m.shape[1:-1]
        total = total & m.reshape(m.shape[:1] + (1,) * (n_stack - len(stack)) + stack + (1,) * j + m.shape[-1:]
                                  + (1,) * (n_core - 1 - j))
    return np.broadcast_to(total, xshape)


def edge(xshape, sizes):
    m = np.arange(xshape[-1]) < np.asarray(sizes).reshape(-1, 1)
    return np.broadcast_to(m.reshape(m.shape[:1] + (1,) * (len(xshape) - 2) + m.shape[-1:]), xshape)


def junk_like(rng, shape, which):
    z = rng.standard_normal(shape)
    if which == 'finite':
        return 1e3 * z
    return np.where(z > 0.5, np.inf, np.where(z < -0.5, -np.inf, np.nan))


def dirty(x, mask, rng, which):
    """``x`` with junk where ``mask`` is False, written into a copy of ``x``'s own layout (bitwise comparisons)."""
    if which is None:
        return x
    out = np.array(x, copy=True)
    out[~mask] = junk_like(rng, out.shape, which)[~mask]
    return out


class Env:
    """One set of inputs: ragged objects drawn from ``seed``, converted at widths wider than tight (every core has
    padding), and, with ``junk``, junk in every padded slot: finite in the cores of the point, the frame and the
    directions (the user's contract), ``'hostile'`` in the data (the sample, ``y``, ``c``, the scales). The same seed
    gives the same real slots whatever the junk."""

    def __init__(self, seed=0, junk=None):
        rng = np.random.default_rng(seed)
        jr = np.random.default_rng(seed + 1000)
        core = None if junk is None else 'finite'
        np.random.seed(seed)
        self.shape = shape = (4, 5, 3)
        self.W, d = (6,), 3
        x = t3.TuckerTensorTrain.randn(shape, (2, 3, 2), (1, 2, 2, 1))
        direction = t3.TuckerTensorTrain.randn(shape, (2, 3, 2), (1, 2, 2, 1))
        self.N, n, r = 7, 4, 4
        ux = ut3.UniformTuckerTensorTrain.from_t3(x, N=self.N, n=n, r=r)
        fam = families(ux.data)
        self.u = (dirty(ux.data[0], real(ux.data[0].shape, SPEC['B'], fam), jr, core),
                  dirty(ux.data[1], real(ux.data[1].shape, SPEC['G'], fam), jr, core)) + tuple(ux.data[2:])
        ud = u3c.t3_to_ut3(direction.data, N=self.N, n=n, r=r)
        self.cd = (dirty(ud[0], real(ud[0].shape, SPEC['B'], fam), jr, core),
                   dirty(ud[1], real(ud[1].shape, SPEC['G'], fam), jr, core))
        frame = t3m.MANIFOLD.frame(x)
        uf = ufc.t3frame_to_ut3frame(frame.data, N=self.N, nD=n, nU=n, rL=r, rR=r)
        ffam = families(uf)
        self.uf = tuple(dirty(uf[k], real(uf[k].shape, SPEC[s], ffam), jr, core)
                        for k, s in enumerate('BUGR')) + tuple(uf[4:])
        tangent = t3m.MANIFOLD.randn(frame) if hasattr(t3m.MANIFOLD, 'randn') else None
        uv = ufc.t3variations_to_ut3variations(tangent.variations.data, N=self.N, nD=n, nU=n, rL=r, rR=r)
        self.uv = (dirty(uv[0], real(uv[0].shape, SPEC['V'], ffam), jr, core),
                   dirty(uv[1], real(uv[1].shape, SPEC['H'], ffam), jr, core)) + tuple(uv[2:])
        ww = [rng.standard_normal(self.W + (k,)) for k in shape]
        pww = packing.pack_vectors(ww, N=self.N)
        self.ww = dirty(pww, edge(pww.shape, shape), jr, junk)
        self.index = packing.pack_index(tuple(rng.integers(-k, k, size=self.W) for k in shape))
        c = [rng.standard_normal(self.W + (k,)) for k in shape]
        pc = packing.pack_vectors(c, N=self.N)
        self.c_probe = dirty(pc, edge(pc.shape, shape), jr, junk)
        self.c_one = rng.standard_normal(self.W)
        scales = [0.5 + rng.random(k) for k in shape]
        ps = packing.pack_vectors(scales, N=self.N)
        self.scales = dirty(ps, edge(ps.shape, shape), jr, junk)
        y = [rng.standard_normal(self.W + (k,)) for k in shape]
        py = packing.pack_vectors(y, N=self.N)
        self.y_probe = dirty(py, edge(py.shape, shape), jr, junk)
        self.y_one = rng.standard_normal(self.W)
        # the frontend's objects over the same arrays
        self.ux = dataclasses.replace(ux, tucker_supercore=self.u[0], tt_supercore=self.u[1])
        self.pww, self.pc, self.pscales = (ut3.PackedVectors(a, shape) for a in (self.ww, self.c_probe, self.scales))
        ufr = ubv.UT3Frame.from_t3frame(frame, N=self.N, nD=n, nU=n, rL=r, rR=r)
        self.ufr = dataclasses.replace(ufr, down_tucker_supercore=self.uf[0], up_tt_supercore=self.uf[1],
                                       left_tt_supercore=self.uf[2], right_tt_supercore=self.uf[3])
        uvar = ubv.UT3Variations.from_t3variations(tangent.variations, N=self.N, nD=n, nU=n, rL=r, rR=r)
        self.ut = um.UT3Tangent(self.ufr, dataclasses.replace(uvar, tucker_variations=self.uv[0],
                                                               tt_variations=self.uv[1]))
        self.y_ragged, self.ww_ragged, self.x0 = y, ww, x


# ------------------------------------------------------------------ what an output's padding is
def pad_edge(shape):
    return lambda a: [(a, edge(np.shape(a), shape))]


def pad_point(env):
    fam = families(env.u)
    return lambda pair: [(pair[0], real(np.shape(pair[0]), SPEC['B'], fam)),
                         (pair[1], real(np.shape(pair[1]), SPEC['G'], fam))]


def pad_variations(out):
    shape, (down, up, left, right) = out[2], out[3]
    N = int(np.shape(out[0])[-1])
    fam = dict(down=np.asarray(down, bool), up=np.asarray(up, bool), left=np.asarray(left, bool),
               right=np.asarray(right, bool), N=np.arange(N) < np.asarray(shape).reshape(-1, 1))
    return [(out[0], real(np.shape(out[0]), SPEC['V'], fam)),
            (out[1], real(np.shape(out[1]), (('left', None), ('down', None), ('right', None)), fam))]


NOPAD = lambda a: []                                               # noqa: E731


# ------------------------------------------------------------------ the cases: name -> (call(env), padding reader)
def _cases():
    s = (4, 5, 3)
    probe_pad, pair_pad = pad_edge(s), (lambda env: pad_point(env))
    return {
        'ut3_sampling.ut3_entries': (lambda e: ut3s.ut3_entries(e.u, e.index), None),
        'ut3_sampling.ut3_apply': (lambda e: ut3s.ut3_apply(e.u, e.ww), None),
        'ut3_sampling.ut3_probe': (lambda e: ut3s.ut3_probe(e.u, e.ww), 'edge'),
        'ut3_sampling.ut3_full_sum': (lambda e: ut3s.ut3_full_sum(e.u), None),
        'ut3_sampling.ut3_apply_corewise_tangent': (lambda e: ut3s.ut3_apply_corewise_tangent(e.u, e.ww, e.cd), None),
        'ut3_sampling.ut3_entries_corewise_tangent': (
            lambda e: ut3s.ut3_entries_corewise_tangent(e.u, e.index, e.cd), None),
        'ut3_sampling.ut3_probe_corewise_tangent': (
            lambda e: ut3s.ut3_probe_corewise_tangent(e.u, e.ww, e.cd), 'edge'),
        'ut3_sampling.ut3_apply_corewise_transpose': (
            lambda e: ut3s.ut3_apply_corewise_transpose(e.u, e.ww, e.c_one), 'point'),
        'ut3_sampling.ut3_entries_corewise_transpose': (
            lambda e: ut3s.ut3_entries_corewise_transpose(e.u, e.index, e.c_one), 'point'),
        'ut3_sampling.ut3_probe_corewise_transpose': (
            lambda e: ut3s.ut3_probe_corewise_transpose(e.u, e.ww, e.c_probe), 'point'),
        'ut3_sampling.ut3_probe_corewise_hessian': (
            lambda e: ut3s.ut3_probe_corewise_hessian(e.u, e.ww, e.c_probe, e.cd), 'point'),
        'ut3_sampling.ut3_apply_corewise_hessian': (
            lambda e: ut3s.ut3_apply_corewise_hessian(e.u, e.ww, e.c_one, e.cd), 'point'),
        'ut3_sampling.ut3_entries_corewise_hessian': (
            lambda e: ut3s.ut3_entries_corewise_hessian(e.u, e.index, e.c_one, e.cd), 'point'),
        'utv_sampling.utv_probe': (lambda e: utvs.utv_probe(e.uf, e.uv, e.ww), 'edge'),
        'utv_sampling.utv_apply': (lambda e: utvs.utv_apply(e.uf, e.uv, e.ww), None),
        'utv_sampling.utv_entries': (lambda e: utvs.utv_entries(e.uf, e.uv, e.index), None),
        'utv_sampling.utv_probe_transpose': (lambda e: utvs.utv_probe_transpose(e.uf, e.ww, e.c_probe), 'variations'),
        'utv_sampling.utv_apply_transpose': (lambda e: utvs.utv_apply_transpose(e.uf, e.ww, e.c_one), 'variations'),
        'utv_sampling.utv_entries_transpose': (
            lambda e: utvs.utv_entries_transpose(e.uf, e.index, e.c_one), 'variations'),
        'sampling_variables.sampling_variables': (
            lambda e: sv.sampling_variables('probe', e.uf, e.ww, ('z', 'f', 'g', 'JtJp', 'Kp', 'w'), y=e.y_probe,
                                            variations=e.uv[:2], core_directions=e.cd), None),
        'data_preparation.ut3_unscale_coordinates': (lambda e: prep.ut3_unscale_coordinates(e.u, e.scales)[:2],
                                                     'point'),
        'packing.unpack_vectors': (lambda e: packing.unpack_vectors(e.ww, e.shape), None),
        'packing.unpack_index': (lambda e: packing.unpack_index(e.index), None),
        'UniformTuckerTensorTrain.probe': (lambda e: e.ux.probe(e.pww), 'pv'),
        'UniformTuckerTensorTrain.apply': (lambda e: e.ux.apply(e.pww), None),
        'UniformTuckerTensorTrain.entries': (lambda e: e.ux.entries(e.index), None),
        'UniformTuckerTensorTrain.sum': (lambda e: e.ux.sum(), None),
        'UniformTuckerTensorTrain.probe_corewise_tangent': (lambda e: e.ux.probe_corewise_tangent(e.pww, e.cd), 'pv'),
        'UniformTuckerTensorTrain.apply_corewise_tangent': (lambda e: e.ux.apply_corewise_tangent(e.pww, e.cd), None),
        'UniformTuckerTensorTrain.entries_corewise_tangent': (
            lambda e: e.ux.entries_corewise_tangent(e.index, e.cd), None),
        'UniformTuckerTensorTrain.probe_corewise_transpose': (
            lambda e: e.ux.probe_corewise_transpose(e.pww, e.pc), 'point'),
        'UniformTuckerTensorTrain.apply_corewise_transpose': (
            lambda e: e.ux.apply_corewise_transpose(e.pww, e.c_one), 'point'),
        'UniformTuckerTensorTrain.entries_corewise_transpose': (
            lambda e: e.ux.entries_corewise_transpose(e.index, e.c_one), 'point'),
        'UniformTuckerTensorTrain.probe_corewise_hessian': (
            lambda e: e.ux.probe_corewise_hessian(e.pww, e.pc, e.cd), 'point'),
        'UniformTuckerTensorTrain.apply_corewise_hessian': (
            lambda e: e.ux.apply_corewise_hessian(e.pww, e.c_one, e.cd), 'point'),
        'UniformTuckerTensorTrain.entries_corewise_hessian': (
            lambda e: e.ux.entries_corewise_hessian(e.index, e.c_one, e.cd), 'point'),
        'UniformTuckerTensorTrain.unscale_coordinates': (
            lambda e: e.ux.unscale_coordinates(e.pscales).data[:2], 'point'),
        'UT3Tangent.probe': (lambda e: e.ut.probe(e.pww), 'pv'),
        'UT3Tangent.apply': (lambda e: e.ut.apply(e.pww), None),
        'UT3Tangent.entries': (lambda e: e.ut.entries(e.index), None),
        'UT3Tangent.probe_transpose': (lambda e: um.UT3Tangent.probe_transpose(e.ufr, e.pww, e.pc), 'tangent'),
        'UT3Tangent.apply_transpose': (lambda e: um.UT3Tangent.apply_transpose(e.ufr, e.pww, e.c_one), 'tangent'),
        'UT3Tangent.entries_transpose': (
            lambda e: um.UT3Tangent.entries_transpose(e.ufr, e.index, e.c_one), 'tangent'),
        'PackedVectors.unpack': (lambda e: e.pww.unpack(), None),
        'LocalModel.gradient': (lambda e: _model(e).gradient, 'tangent'),
        'LocalModel.objective_value': (lambda e: _model(e).objective_value, None),
        'LocalModel.gn_hessian': (lambda e: _model(e).gn_hessian(_model(e).gradient), 'tangent'),
        'optimizers.newton_cg(manifold)': (lambda e: _newton(e, bgeo.UniformManifoldGeometryOps), 'point'),
        'optimizers.newton_cg(corewise)': (lambda e: _newton(e, bgeo.UniformCorewiseGeometryOps), 'point'),
        'LeastSquaresOracle.query': (
            lambda e: LeastSquaresOracle().query(e.u, LeastSquaresBatch('probe', (), e.ww, e.y_probe),
                                                 ('f', 'g', 'y_block_sumsq', 'f_resolution', 'r'))[0], None),
    }


_MODELS = {}


def _model(e):
    """The frontend local model on the uniform point (cached per Env: one model per input set)."""
    if id(e) not in _MODELS:
        batch = fitting.LeastSquaresBatch('probe', (), e.pww, ut3.PackedVectors(e.y_probe, e.shape))
        _MODELS[id(e)] = fitting.local_model(um.UNIFORM_MANIFOLD, LeastSquaresOracle(), batch, e.ux)
    return _MODELS[id(e)]


def _newton(e, cls):
    """Three Newton steps of the backend optimizer from the uniform point, on the packed probe batch."""
    geom = cls.from_point(e.u)
    batch = LeastSquaresBatch('probe', (), e.ww, e.y_probe)
    x, stats = bopt.newton_cg(geom, LeastSquaresOracle(), batch, (e.u[0], e.u[1]), max_newton=3)
    return x


CASES = _cases()
STRUCTURE = {'sampling_variables.HeldVariables', 'sampling_variables.frame_form', 'sampling_variables.frame_shape',
             'sampling_variables.frame_stack_shape', 'sampling_variables.frame_padded_width',
             'sampling_variables.computed_names', 'packing.form_of'}
CANONICAL = {'packing.pack_vectors', 'packing.pack_index', 'uniform_fitting.pack_batch',
             'uniform_fitting.uniform_minimal'}
PRECONDITION = {'jets.probe_data_metric': 'zero padding', 'jets.affine_jet': 'zero padding',
                'LeastSquaresBatch.data_metric': 'zero padding'}
RAGGED = {'packing.check_vectors', 'packing.check_index', 'packing.check_probe_data', 'packing.check_apply_data',
          'packing.check_entries_data', 'packing.check_probe_full_weight', 'packing.check_apply_full_weight',
          'packing.check_entries_full_weight',
          'data_preparation.probe_data_block_norms', 'data_preparation.apply_data_block_norms',
          'data_preparation.entries_data_block_norms', 'data_preparation.equalizing_weight',
          'data_preparation.probe_rescale_direction', 'data_preparation.apply_rescale_direction',
          'data_preparation.probe_rescale_coordinates', 'data_preparation.apply_rescale_coordinates',
          'data_preparation.t3_unscale_coordinates', 'data_preparation.check_coordinate_scales',
          'jets.apply_data_metric', 'jets.entries_data_metric', 'jets.probe_jet_to_dual_jet',
          'jets.apply_jet_to_dual_jet', 'jets.probe_dual_jet_to_jet', 'jets.apply_dual_jet_to_jet',
          'jets.probe_derivatives_to_taylor', 'jets.apply_derivatives_to_taylor', 'jets.probe_taylor_to_derivatives',
          'jets.apply_taylor_to_derivatives', 'jets.derivative_block_weight_to_taylor',
          'jets.prepare_probe_derivative_data', 'jets.prepare_apply_derivative_data', 'jets.index_to_one_hot',
          'LeastSquaresBatch.check', 'LeastSquaresBatch.n_measurements', 'LeastSquaresBatch.take'}
BACKLOG = set()
BUCKETS = {'CASES': set(CASES), 'STRUCTURE': STRUCTURE, 'CANONICAL': CANONICAL, 'PRECONDITION': set(PRECONDITION),
           'RAGGED': RAGGED, 'BACKLOG': BACKLOG}


def unregistered():
    names = surface()
    prefixes = {n.split('.', 1)[0] for n in names}           # the prototype enumerates the plan's sources only:
    classified = {n for n in set().union(*BUCKETS.values()) if n.split('.', 1)[0] in prefixes}   # (the frontend's
    return names - classified, classified - names            # cases are run, not yet enumerated)


def leaves(v):
    if isinstance(v, ut3.PackedVectors):
        return [v.array]
    if isinstance(v, um.UT3Tangent):
        return [v.variations.data[0], v.variations.data[1]]
    if isinstance(v, (tuple, list)):
        return [l for x in v for l in leaves(x)]
    return [v] if hasattr(v, 'shape') else []


class TestTheRegistry(unittest.TestCase):

    def test_every_name_is_classified_once(self):
        missing, stale = unregistered()
        self.assertEqual(missing, set(), 'public names with no junk case and no stated reason')
        self.assertEqual(stale, set(), 'registered names that are no longer public')
        seen = {}
        for bucket, names in BUCKETS.items():
            for name in names:
                self.assertNotIn(name, seen, '%s is in %s and %s' % (name, seen.get(name), bucket))
                seen[name] = bucket

    def test_a_new_public_function_is_caught(self):
        """The meta-test's own control: a name added to a module's __all__ is reported until it is registered."""
        with unittest.mock.patch.object(ut3s, '__all__', ut3s.__all__ + ['ut3_new_function']):
            missing, _ = unregistered()
        self.assertEqual(missing, {'ut3_sampling.ut3_new_function'})

    def test_preconditions_are_stated(self):
        import t3toolbox.backend.jets as jets
        where = {'jets.probe_data_metric': jets.probe_data_metric, 'jets.affine_jet': jets.affine_jet,
                 'LeastSquaresBatch.data_metric': LeastSquaresBatch.data_metric}
        for name, phrase in PRECONDITION.items():
            with self.subTest(name=name):
                self.assertIn(phrase, ' '.join(inspect.getdoc(where[name]).split()))


class TestJunkCases(unittest.TestCase):

    def test_each_case(self):
        clean, hostile = Env(0, None), Env(0, 'hostile')
        for name, (call, pad) in sorted(CASES.items()):
            with self.subTest(name=name):
                with warnings.catch_warnings(), np.errstate(all='ignore'):
                    warnings.simplefilter('ignore')
                    a, b = call(clean), call(hostile)
                la, lb = leaves(a), leaves(b)
                self.assertEqual(len(la), len(lb))
                for p, q in zip(la, lb):
                    self.assertEqual((np.shape(p), np.asarray(p).dtype), (np.shape(q), np.asarray(q).dtype))
                    self.assertTrue(np.array_equal(np.asarray(p), np.asarray(q)), name + ': a value differs')
                    self.assertTrue(np.all(np.isfinite(np.asarray(q))), name + ': not finite')
                if pad == 'edge':
                    pairs = pad_edge(clean.shape)(b)
                elif pad == 'point':
                    pairs = pad_point(hostile)(b)
                elif pad == 'variations':
                    pairs = pad_variations(b)
                elif pad == 'pv':
                    pairs = pad_edge(b.mode_sizes)(b.array)
                elif pad == 'tangent':
                    pairs = pad_variations(b.variations.data)
                else:
                    pairs = []
                for array, mask in pairs:
                    self.assertEqual(float(np.abs(np.where(mask, 0.0, np.asarray(array))).max(initial=0.0)), 0.0,
                                     name + ': the padding is not zero')


if __name__ == '__main__':
    unittest.main()
