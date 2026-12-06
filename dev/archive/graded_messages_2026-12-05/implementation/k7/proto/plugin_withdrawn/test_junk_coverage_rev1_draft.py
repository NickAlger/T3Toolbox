# K7 DESIGN PROTOTYPE, revision 1 (dev/ only): the coverage meta-test, as the build would write it in
# tests/test_junk_coverage.py. Run on a scratch copy (with or without the plugin installed: it is independent of it):
#   PYTHONPATH=<tree>:<tree>/tests python -B -m pytest -q -p no:cacheprovider tests/test_junk_coverage.py
"""Junk-in coverage: every module of the library is classified, every public name of the sampling surface and of
what is downstream of it is registered, and every registered case runs with junk in the padding of every input.

**Modules** (``MODULES``): every module of ``t3toolbox`` (``pkgutil``), in exactly one class with its reason:
``enumerated`` (its public names are registered one by one), ``backlog`` (uniform code whose junk-in audit is not yet
done: the plan's §10), ``no padded data`` (the ragged layer, the dense references, shared machinery). A new module
in no class fails :py:meth:`TestTheRegistry.test_every_module_is_classified_once`.

**Names** of an enumerated module (its ``__all__``, and the public methods and properties of each public class it
defines, dataclass fields and dunders excepted), each in exactly one bucket: ``CASES`` (run below), ``PRECONDITION``
(a raw function that holds no masks: its docstring states the precondition, and a case on zero padding gives zero
padding), ``CANONICAL`` (writes padding from ragged data: a case checks it is zero), ``RAGGED`` and ``STRUCTURE``
(take no padded values: the ragged layer; readers of shapes and records), ``BACKLOG`` (each with its reason). A
class may be registered whole (``CLASSES``), with its reason. A name in no bucket, in two, or registered and no longer
public, fails.

**A case** is called twice under ``canonical_padding`` (the suite's hostile default off: this test makes its own
junk, so that its clean run is clean): on an ``Env`` of clean inputs and on the same inputs with junk in every padded
slot (``+inf``, ``-inf``, ``nan`` in the data; in the cores ``inf``/``nan`` too for the mask-holders, which select every
input, and finite junk for the cases that run the rest of the uniform library, whose users' contract is finite cores).
``Env`` asserts that the junk landed in every padded slot of every input it built. The outputs: the same structure,
shapes and dtypes, ``array_equal`` and finite; and every output's padding exactly zero, judged by real regions this
test derives from the RAGGED inputs (the library's converter applied to cores of ones), never by an output's own
masks nor by the engine's tables. A ``KNOWN`` row is a case that does not hold yet: its reason, its fix and its owner
are written; it runs, its real slots must agree, and it fails when its padding becomes zero (move it to a case).
"""
import collections
import dataclasses
import importlib
import inspect
import pkgutil
import unittest
import unittest.mock
import warnings

import numpy as np

import t3toolbox
import t3toolbox.tucker_tensor_train as t3
import t3toolbox.uniform_tucker_tensor_train as ut3
import t3toolbox.manifold as t3m
import t3toolbox.uniform_manifold as um
import t3toolbox.uniform_frame_variations_format as ubv
import t3toolbox.fitting as fitting
import t3toolbox.optimizers as fopt
import t3toolbox.backend.packing as packing
import t3toolbox.backend.sampling_variables as sv
import t3toolbox.backend.ut3_sampling as ut3s
import t3toolbox.backend.utv_sampling as utvs
import t3toolbox.backend.data_preparation as prep
import t3toolbox.backend.ufv_conversions as ufc
import t3toolbox.backend.ut3_conversions as u3c
import t3toolbox.backend.geometry as bgeo
import t3toolbox.backend.optimizers as bopt
import t3toolbox.backend.uniform_fitting as uf
import t3toolbox.backend.jets as jets
from t3toolbox.backend.fitting import LeastSquaresOracle, LeastSquaresBatch

from _hostile_padding import canonical_padding

OWN = canonical_padding('own junk: the meta-test writes its own junk and compares a clean run with a junk run')

# ------------------------------------------------------------------ modules
BACKLOG_REASON = 'uniform code outside sampling: masks by product (finite padding), its junk-in audit the backlog\'s'
MODULES = {
    'enumerated': {m: 'sampling, or downstream of it' for m in (
        'backend.data_preparation', 'backend.fitting', 'backend.geometry', 'backend.jets', 'backend.optimizers',
        'backend.packing', 'backend.sampling_variables', 'backend.uniform_fitting', 'backend.ut3_sampling',
        'backend.utv_sampling', 'fitting', 'optimizers', 'uniform_manifold', 'uniform_tucker_tensor_train')},
    'backlog': {m: BACKLOG_REASON for m in (
        'backend.ut3_constructors', 'backend.ut3_conversions', 'backend.ut3_linalg', 'backend.ut3_masking',
        'backend.ut3_operations', 'backend.ut3_orthogonalization', 'backend.ut3_svd', 'backend.ufv_conversions',
        'backend.ufv_masking', 'backend.ufv_operations', 'backend.utv_operations', 'backend.uniform_padded_frames',
        'backend.regularization', 'backend.sharing', 'uniform_frame_variations_format', 'shared_geometry')},
    'no padded data': dict(
        {m: 'the ragged layer' for m in (
            'backend.apply', 'backend.entries', 'backend.probing', 'backend.fv_conversions', 'backend.fv_operations',
            'backend.padded_frames', 'backend.t3_constructors', 'backend.t3_conversions', 'backend.t3_linalg',
            'backend.t3_operations', 'backend.t3_orthogonalization', 'backend.t3_svd', 'backend.tt_operations',
            'backend.tt_orthogonalization', 'backend.tv_operations', 'corewise', 'frame_variations_format',
            'manifold', 'tucker_tensor_train')},
        **{m: 'shared machinery: no padded value is read here' for m in (
            '', 'backend', 'backend.common', 'backend.contractions', 'backend.linalg', 'backend.ranks',
            'backend.stacking', 'backend.optimizer_display', 'safety')},
        **{'backend.sampling_definitions': 'the dense references (tests\' oracles)',
           'backend.sampling_steps': 'the engine\'s steps: reached only through sampling_variables, which selects '
                                     'every input first'}),
}


def library_modules():
    return {''} | {m.name[len('t3toolbox.'):] for m in pkgutil.walk_packages(t3toolbox.__path__, 't3toolbox.')}


# ------------------------------------------------------------------ names
def surface(modules=None):
    names = set()
    for m in sorted(MODULES['enumerated'] if modules is None else modules):
        mod = importlib.import_module('t3toolbox.' + m)
        for n in mod.__all__:
            if not inspect.isclass(getattr(mod, n, None)):
                names.add('%s.%s' % (m, n))
        for c, cls in vars(mod).items():
            if inspect.isclass(cls) and cls.__module__ == mod.__name__ and not c.startswith('_'):
                fields = {f.name for f in dataclasses.fields(cls)} if dataclasses.is_dataclass(cls) else set()
                for n, v in vars(cls).items():
                    if not n.startswith('_') and n not in fields and (
                            inspect.isfunction(v) or isinstance(v, (property, classmethod, staticmethod))
                            or type(v).__name__ == 'cached_property'):
                        names.add('%s.%s.%s' % (m, c, n))
    return names


CLASSES = {   # a class registered whole: (bucket, reason)
    'backend.geometry.ManifoldGeometryOps': ('RAGGED', 'the ragged manifold geometry'),
    'backend.geometry.CorewiseGeometryOps': ('RAGGED', 'the ragged corewise geometry'),
    'backend.geometry.ManifoldCurvatureData': ('STRUCTURE', 'a record'),
    'backend.optimizers.Geometry': ('STRUCTURE', 'a protocol: no code'),
    'backend.optimizers.Oracle': ('STRUCTURE', 'a protocol: no code'),
    'backend.sampling_variables.HeldVariables': ('STRUCTURE', 'a record of held arrays'),
    'uniform_tucker_tensor_train.UT3Masks': ('STRUCTURE', 'masks: structure, not values'),
    'uniform_tucker_tensor_train.UT3Weights': ('BACKLOG', 'the weighted layer: masks by product; the backlog\'s '
                                                          'audit'),
}
STRUCTURE = {
    'backend.sampling_variables.frame_form', 'backend.sampling_variables.frame_shape',
    'backend.sampling_variables.frame_stack_shape', 'backend.sampling_variables.frame_padded_width',
    'backend.sampling_variables.computed_names', 'backend.packing.form_of', 'backend.geometry.DEFAULT_CURVATURE_DAMPING',
    'backend.geometry.canonical_groups', 'backend.optimizers.flat_draw',
    'backend.fitting.LeastSquaresBatch.check', 'backend.fitting.LeastSquaresBatch.n_measurements',
    'fitting.LeastSquaresBatch.data', 'fitting.LeastSquaresBatch.check', 'fitting.LeastSquaresBatch.n_measurements',
    'fitting.LocalModel.oracle', 'fitting.LocalModel.batch', 'fitting.LocalModel.held', 'fitting.LocalModel.is_exact',
    'backend.optimizers.LocalModel.is_exact', 'uniform_manifold.UNIFORM_MANIFOLD', 'uniform_manifold.UNIFORM_COREWISE',
    'uniform_tucker_tensor_train.PackedVectors.validate', 'uniform_tucker_tensor_train.PackedVectors.d',
    'uniform_tucker_tensor_train.PackedVectors.N',
} | {'uniform_tucker_tensor_train.UniformTuckerTensorTrain.%s' % n for n in (
    'data', 'd', 'n', 'N', 'r', 'stack_shape', 'uniform_structure', 'tucker_ranks', 'tt_ranks', 'structure', 'validate',
    'contains_jax', 'to_jax', 'to_numpy', 'copy', 'save', 'load', 'supercores')} | {
    'uniform_manifold.UT3Tangent.%s' % n for n in (
        'validate', 'd', 'shape', 'frame_stack_shape', 'tangent_stack_shape', 'stack_shape', 'structure', 'data',
        'to_jax', 'to_numpy', 'copy', 'contains_jax')} | {
    'backend.geometry.%s.%s' % (c, n) for c in ('UniformManifoldGeometryOps', 'UniformCorewiseGeometryOps')
    for n in ('n_stack', 'stack_shape', 'with_sharing')} | {'backend.geometry.UniformCorewiseGeometryOps.var_masks',
                                                            'backend.geometry.UniformManifoldGeometryOps.'
                                                            'require_frame_structure'} | {
    'uniform_manifold.%s.frame' % c for c in ('UniformManifoldGeometry', 'UniformCorewiseGeometry')}
CANONICAL = {'backend.packing.pack_vectors', 'backend.packing.pack_index', 'backend.uniform_fitting.pack_batch',
             'backend.uniform_fitting.uniform_minimal', 'uniform_tucker_tensor_train.PackedVectors.pack',
             'fitting.LeastSquaresBatch.pack', 'uniform_tucker_tensor_train.UniformTuckerTensorTrain.from_t3',
             'uniform_tucker_tensor_train.UniformTuckerTensorTrain.zeros',
             'uniform_tucker_tensor_train.UniformTuckerTensorTrain.ones',
             'uniform_tucker_tensor_train.UniformTuckerTensorTrain.randn',
             'uniform_manifold.UT3Tangent.from_t3tangent', 'uniform_manifold.UT3Tangent.zeros',
             'uniform_manifold.UT3Tangent.unit'}
PRECONDITION = {'backend.jets.probe_data_metric': jets.probe_data_metric, 'backend.jets.affine_jet': jets.affine_jet,
                'backend.fitting.LeastSquaresBatch.data_metric': LeastSquaresBatch.data_metric}
RAGGED = {'backend.data_preparation.%s' % n for n in (
    'probe_data_block_norms', 'apply_data_block_norms', 'entries_data_block_norms', 'equalizing_weight',
    'probe_rescale_direction', 'apply_rescale_direction', 'probe_rescale_coordinates', 'apply_rescale_coordinates',
    't3_unscale_coordinates', 'check_coordinate_scales')} | {'backend.jets.%s' % n for n in (
    'apply_data_metric', 'entries_data_metric', 'probe_jet_to_dual_jet', 'apply_jet_to_dual_jet',
    'probe_dual_jet_to_jet', 'apply_dual_jet_to_jet', 'probe_derivatives_to_taylor', 'apply_derivatives_to_taylor',
    'probe_taylor_to_derivatives', 'apply_taylor_to_derivatives', 'derivative_block_weight_to_taylor',
    'prepare_probe_derivative_data', 'prepare_apply_derivative_data', 'index_to_one_hot')} | {
    'backend.packing.%s' % n for n in (
        'check_vectors', 'check_index', 'check_probe_data', 'check_apply_data', 'check_entries_data',
        'check_probe_full_weight', 'check_apply_full_weight', 'check_entries_full_weight')} | {
    'fitting.%s' % n for n in (
        'probe_derivatives_to_taylor', 'apply_derivatives_to_taylor', 'probe_taylor_to_derivatives',
        'apply_taylor_to_derivatives', 'derivative_block_weight_to_taylor', 'prepare_probe_derivative_data',
        'prepare_apply_derivative_data', 'apply_data_metric', 'entries_data_metric', 'index_to_one_hot',
        'probe_data_block_norms', 'apply_data_block_norms', 'entries_data_block_norms', 'equalizing_weight',
        'probe_rescale_direction', 'apply_rescale_direction', 'probe_rescale_coordinates', 'apply_rescale_coordinates',
        't3_unscale_coordinates')} | {'backend.fitting.LeastSquaresBatch.take',
                                       'backend.geometry.fv_base_point_tangent',
                                       'backend.geometry.t3_left_orthogonal_norm_sq'}
# (fitting.probe_data_metric and fitting.affine_jet are the backend's functions, reachable there: PRECONDITION's)
ALIASES = {'fitting.probe_data_metric': 'backend.jets.probe_data_metric', 'fitting.affine_jet': 'backend.jets.affine_jet'}
BACKLOG = dict(
    {'uniform_tucker_tensor_train.%s' % n: 'the weighted layer: masks by product; the backlog\'s audit' for n in (
        'ut3_absorb_weights', 'ut3_weighted_norm', 'ut3_weighted_inner')},
    **{'uniform_tucker_tensor_train.UniformTuckerTensorTrain.%s' % n:
       'the uniform tensor\'s algebra and orthogonalizations: masks by product; the backlog\'s audit' for n in (
           'apply_masks', 'to_dense', 'to_t3', 'reverse', 'squash_tails', 'allclose', 'corewise_equal', 'sum_stack',
           'inner', 'norm', 'down_orthogonalize_tucker_cores', 'up_orthogonalize_tt_cores',
           'left_orthogonalize_tt_cores', 'right_orthogonalize_tt_cores', 'is_left_orthogonal', 'is_right_orthogonal',
           'minimal_ranks', 'oversampled_ranks', 'has_minimal_ranks', 't3svd', 'has_shared_tucker_factors',
           'rank_adjustment_sweep', 'unstack', 'stack')},
    **{'uniform_manifold.UT3Tangent.%s' % n: 'the tangent\'s algebra: masks by product; the backlog\'s audit'
       for n in ('align_padded', 'corewise_equal', 'corewise_inner', 'corewise_norm', 'absorb_weights',
                 'weighted_norm', 'weighted_inner', 'normalized', 'allclose', 'minimal_ranks',
                 'tangent_space_dimension', 'has_minimal_ranks', 'has_numerically_minimal_ranks', 'is_orthogonal',
                 'gauge_residual', 'is_gauged', 'to_ut3', 'to_dense', 'to_t3tangent', 'reverse', 'sum_tangents',
                 'zeros_like', 'unstack_tangents', 'unstack_frame', 'stack_tangents', 'stack_frame')},
    **{'uniform_manifold.UniformManifoldGeometry.%s' % n: 'the uniform geometries\' operations: masks by product; '
       'the backlog\'s audit of the uniform retractions' for n in (
           'randn', 'random_orthogonal', 'randn_like', 'project_oblique', 'inner', 'norm', 'project_ambient',
           'transport')},
    **{'uniform_manifold.UniformCorewiseGeometry.%s' % n: 'the uniform geometries\' operations: masks by product; '
       'the backlog\'s audit of the uniform retractions' for n in ('randn', 'randn_like', 'inner', 'norm')},
    **{'backend.geometry.%s.%s' % (c, n): 'the uniform geometries\' operations: masks by product; the backlog\'s '
       'audit of the uniform retractions' for c in ('UniformManifoldGeometryOps', 'UniformCorewiseGeometryOps')
       for n in ('from_point', 'frame', 'base_point', 'precompute', 'inner', 'point_norm_sq', 'point_tangent',
                 'point_data', 'zero_point_frame', 'curvature_precompute', 'lift', 'lift_transpose',
                 'tangential_curvature')},
    **{'backend.geometry.UniformManifoldGeometryOps.%s' % n: 'the uniform geometries\' operations: masks by product; '
       'the backlog\'s audit of the uniform retractions' for n in ('from_frame', 'with_frame', 'aligned_padded_frame')},
    **{'backend.geometry.%s' % n: 'the uniform geometries\' operations: the backlog\'s audit' for n in (
        'ufv_base_point_tangent', 't3_alias_tied_tucker_factors')},
    **{'backend.optimizers.%s' % n: 'downstream of sampling; registered as a case in the build (the prototype runs '
       'newton_cg and gradient_descent)' for n in ('point_objective', 'padded_start')},
)


# ------------------------------------------------------------------ the inputs, clean and with junk
def junk_like(rng, shape, which):
    z = rng.standard_normal(shape)
    if which == 'finite':
        return 1e3 * np.where(np.abs(z) < 1e-3, 1.0, z)          # never zero
    return np.where(z > 0.5, np.inf, np.where(z < -0.5, -np.inf, np.nan))


def dirty(x, real, rng, which):
    """``x`` with junk where ``real`` is False, in a copy of its own layout (for the bitwise comparison)."""
    if which is None:
        return x
    out = np.array(x, copy=True)
    out[~real] = junk_like(rng, out.shape, which)[~real]
    return out


def edge(xshape, sizes):
    m = np.arange(xshape[-1]) < np.asarray(sizes).reshape(-1, 1)
    return np.broadcast_to(m.reshape(m.shape[:1] + (1,) * (len(xshape) - 2) + m.shape[-1:]), xshape)


def ones_like_cores(data):
    return tuple(tuple(np.ones_like(c) for c in cores) for cores in data)


class Env:
    """One set of inputs: ragged objects drawn from ``seed``, converted at widths wider than tight (every core has
    padding). With ``data``/``cores`` a junk kind, junk in every padded slot of the data (the sample, ``y``, ``c``, the
    scales) and of the cores (the point, the frame, the directions, the variations). The real slots of every input
    are read off the RAGGED objects (the library's converter applied to cores of ones): independent of any mask
    table, and of the output's masks. ``landed`` lists every junked input with its real region, for the check."""

    def __init__(self, seed=0, data=None, cores=None):
        rng, jr = np.random.default_rng(seed), np.random.default_rng(seed + 1000)
        np.random.seed(seed)
        self.shape = shape = (4, 5, 3)
        self.W = (6,)
        x = t3.TuckerTensorTrain.randn(shape, (2, 3, 2), (1, 2, 2, 1))
        direction = t3.TuckerTensorTrain.randn(shape, (2, 3, 2), (1, 2, 2, 1))
        self.N, n, r = 7, 4, 4
        frame = t3m.MANIFOLD.frame(x)
        tangent = t3m.MANIFOLD.randn(frame)
        widths = dict(N=self.N, nD=n, nU=n, rL=r, rR=r)
        ux = ut3.UniformTuckerTensorTrain.from_t3(x, N=self.N, n=n, r=r)
        point_real = [a != 0 for a in u3c.t3_to_ut3(ones_like_cores(x.data), N=self.N, n=n, r=r)[:2]]
        frame_real = [a != 0 for a in ufc.t3frame_to_ut3frame(ones_like_cores(frame.data), **widths)[:4]]
        var_real = [a != 0 for a in ufc.t3variations_to_ut3variations(ones_like_cores(tangent.variations.data),
                                                                       **widths)[:2]]
        self.real = dict(point=point_real, frame=frame_real, variations=var_real)
        self.landed = []

        def junked(name, a, real, which):
            out = dirty(a, real, jr, which)
            if which is not None:
                self.landed.append((name, out, real, which))
            return out
        self.u = tuple(junked('point.' + s, ux.data[k], point_real[k], cores) for k, s in enumerate('BG')) \
            + tuple(ux.data[2:])
        ud = u3c.t3_to_ut3(direction.data, N=self.N, n=n, r=r)
        self.cd = tuple(junked('direction.' + s, ud[k], point_real[k], cores) for k, s in enumerate('BG'))
        uframe = ufc.t3frame_to_ut3frame(frame.data, **widths)
        self.uf = tuple(junked('frame.' + s, uframe[k], frame_real[k], cores) for k, s in enumerate('DULR')) \
            + tuple(uframe[4:])
        uv = ufc.t3variations_to_ut3variations(tangent.variations.data, **widths)
        self.uv = tuple(junked('variations.' + s, uv[k], var_real[k], cores) for k, s in enumerate('VH')) \
            + tuple(uv[2:])

        def packed(name, vectors):
            p = packing.pack_vectors(vectors, N=self.N)
            return junked(name, p, edge(p.shape, shape), data)
        ww = [rng.standard_normal(self.W + (k,)) for k in shape]
        self.ww = packed('sample', ww)
        self.index = packing.pack_index(tuple(rng.integers(-k, k, size=self.W) for k in shape))
        self.c_probe = packed('c', [rng.standard_normal(self.W + (k,)) for k in shape])
        self.c_one = rng.standard_normal(self.W)
        self.scales = packed('scales', [0.5 + rng.random(k) for k in shape])
        y = [rng.standard_normal(self.W + (k,)) for k in shape]
        self.y_probe = packed('y', y)
        self.y_apply = rng.standard_normal(self.W)
        # the frontend's objects over the same arrays
        self.ux = dataclasses.replace(ux, tucker_supercore=self.u[0], tt_supercore=self.u[1])
        self.pww, self.pc, self.pscales, self.py = (ut3.PackedVectors(a, shape) for a in (
            self.ww, self.c_probe, self.scales, self.y_probe))
        ufr = ubv.UT3Frame.from_t3frame(frame, **widths)
        self.ufr = dataclasses.replace(ufr, down_tucker_supercore=self.uf[0], up_tt_supercore=self.uf[1],
                                       left_tt_supercore=self.uf[2], right_tt_supercore=self.uf[3])
        uvar = ubv.UT3Variations.from_t3variations(tangent.variations, **widths)
        self.ut = um.UT3Tangent(self.ufr, dataclasses.replace(uvar, tucker_variations=self.uv[0],
                                                               tt_variations=self.uv[1]))
        self.batch = LeastSquaresBatch('probe', (), self.ww, self.y_probe)
        self.apply_batch = LeastSquaresBatch('apply', (), self.ww, self.y_apply)
        self.fbatch = fitting.LeastSquaresBatch('probe', (), self.pww, self.py)


_ENVS = {}


def env(data, cores):
    if (data, cores) not in _ENVS:
        with OWN:
            _ENVS[data, cores] = Env(0, data, cores)
    return _ENVS[data, cores]


# ------------------------------------------------------------------ the cases
Case = collections.namedtuple('Case', 'call pad cores known')      # pad: how the output's padding is read
KNOWN_G2 = dict(reason='the corewise geometry passes its input\'s padding through: an identity projection, an additive '
                       'retraction (cores += variations), so the start\'s junk reaches the result (G-2)',
                fix='one selection of the result with the geometry\'s masks (host constants) in '
                    'UniformCorewiseGeometryOps.retract / project and utv_operations.utv_corewise_retract',
                owner='the backlog\'s audit of the uniform retractions (PACKING_PLAN.md §10)')


def case(call, pad=None, cores='hostile', known=None):
    return Case(call, pad, cores, known)


def _model(e):
    return fitting.local_model(um.UNIFORM_MANIFOLD, LeastSquaresOracle(), e.fbatch, e.ux)


def _backend_model(e, cls):
    return bopt.local_model(cls.from_point(e.u), LeastSquaresOracle(), e.batch, (e.u[0], e.u[1]))


def _run(e, fn, cls, **kw):
    return fn(cls.from_point(e.u), LeastSquaresOracle(), e.batch, (e.u[0], e.u[1]), **kw)[0]


UM, UC = bgeo.UniformManifoldGeometryOps, bgeo.UniformCorewiseGeometryOps
F = 'finite'
CASES = {
    'backend.ut3_sampling.ut3_entries': [case(lambda e: ut3s.ut3_entries(e.u, e.index))],
    'backend.ut3_sampling.ut3_apply': [case(lambda e: ut3s.ut3_apply(e.u, e.ww))],
    'backend.ut3_sampling.ut3_probe': [case(lambda e: ut3s.ut3_probe(e.u, e.ww), 'edge')],
    'backend.ut3_sampling.ut3_full_sum': [case(lambda e: ut3s.ut3_full_sum(e.u))],
    'backend.ut3_sampling.ut3_apply_corewise_tangent': [case(lambda e: ut3s.ut3_apply_corewise_tangent(e.u, e.ww,
                                                                                                         e.cd))],
    'backend.ut3_sampling.ut3_entries_corewise_tangent': [
        case(lambda e: ut3s.ut3_entries_corewise_tangent(e.u, e.index, e.cd))],
    'backend.ut3_sampling.ut3_probe_corewise_tangent': [
        case(lambda e: ut3s.ut3_probe_corewise_tangent(e.u, e.ww, e.cd), 'edge')],
    'backend.ut3_sampling.ut3_apply_corewise_transpose': [
        case(lambda e: ut3s.ut3_apply_corewise_transpose(e.u, e.ww, e.c_one), 'point')],
    'backend.ut3_sampling.ut3_entries_corewise_transpose': [
        case(lambda e: ut3s.ut3_entries_corewise_transpose(e.u, e.index, e.c_one), 'point')],
    'backend.ut3_sampling.ut3_probe_corewise_transpose': [
        case(lambda e: ut3s.ut3_probe_corewise_transpose(e.u, e.ww, e.c_probe), 'point')],
    'backend.ut3_sampling.ut3_probe_corewise_hessian': [
        case(lambda e: ut3s.ut3_probe_corewise_hessian(e.u, e.ww, e.c_probe, e.cd), 'point')],
    'backend.ut3_sampling.ut3_apply_corewise_hessian': [
        case(lambda e: ut3s.ut3_apply_corewise_hessian(e.u, e.ww, e.c_one, e.cd), 'point')],
    'backend.ut3_sampling.ut3_entries_corewise_hessian': [
        case(lambda e: ut3s.ut3_entries_corewise_hessian(e.u, e.index, e.c_one, e.cd), 'point')],
    'backend.utv_sampling.utv_probe': [case(lambda e: utvs.utv_probe(e.uf, e.uv, e.ww), 'edge')],
    'backend.utv_sampling.utv_apply': [case(lambda e: utvs.utv_apply(e.uf, e.uv, e.ww))],
    'backend.utv_sampling.utv_entries': [case(lambda e: utvs.utv_entries(e.uf, e.uv, e.index))],
    'backend.utv_sampling.utv_probe_transpose': [case(lambda e: utvs.utv_probe_transpose(e.uf, e.ww, e.c_probe),
                                                      'variations')],
    'backend.utv_sampling.utv_apply_transpose': [case(lambda e: utvs.utv_apply_transpose(e.uf, e.ww, e.c_one),
                                                      'variations')],
    'backend.utv_sampling.utv_entries_transpose': [case(lambda e: utvs.utv_entries_transpose(e.uf, e.index, e.c_one),
                                                        'variations')],
    'backend.sampling_variables.sampling_variables': [
        case(lambda e: sv.sampling_variables('probe', e.uf, e.ww, ('z', 'f', 'g', 'JtJp', 'w'), y=e.y_probe,
                                             variations=e.uv[:2])),
        case(lambda e: sv.sampling_variables('probe', e.u, e.ww, ('z', 'f', 'g', 'Jp', 'w'), y=e.y_probe,
                                             core_directions=e.cd))],
    'backend.data_preparation.ut3_unscale_coordinates': [case(lambda e: prep.ut3_unscale_coordinates(e.u,
                                                                                                     e.scales)[:2],
                                                              'point')],
    'backend.packing.unpack_vectors': [case(lambda e: packing.unpack_vectors(e.ww, e.shape))],
    'backend.packing.unpack_index': [case(lambda e: packing.unpack_index(e.index))],
    'backend.fitting.LeastSquaresOracle.query': [
        case(lambda e: LeastSquaresOracle().query(e.u, e.batch, ('f', 'g', 'y_block_sumsq', 'f_resolution'))[0]),
        case(lambda e: LeastSquaresOracle().query(e.uf, e.batch, ('f', 'g', 'r'))[0]),
        case(lambda e: LeastSquaresOracle().query(e.u, e.apply_batch, ('f', 'g'))[0])],
    'uniform_tucker_tensor_train.PackedVectors.unpack': [case(lambda e: e.pww.unpack())],
    'uniform_tucker_tensor_train.PackedVectors.allclose': [case(lambda e: e.pww.allclose(e.pww))],
    'uniform_tucker_tensor_train.UniformTuckerTensorTrain.unscale_coordinates': [
        case(lambda e: e.ux.unscale_coordinates(e.pscales).data[:2], 'point')],
    'uniform_tucker_tensor_train.UniformTuckerTensorTrain.sum': [case(lambda e: e.ux.sum())],
    'fitting.LeastSquaresBatch.take': [case(lambda e: e.fbatch.take(np.array([0, 2, 3])).y.unpack())],
    'fitting.LeastSquaresBatch.unpack': [case(lambda e: e.fbatch.unpack().y)],
    'fitting.LeastSquaresBatch.data_metric': [case(lambda e: e.fbatch.data_metric(e.py), 'pv')],
    'fitting.LocalModel.frame': [case(lambda e: _model(e).frame.data[:4], cores=F)],
    'fitting.LocalModel.objective_value': [case(lambda e: _model(e).objective_value, cores=F)],
    'fitting.LocalModel.residual': [case(lambda e: _model(e).residual, 'pv', cores=F)],
    'fitting.LocalModel.gradient': [case(lambda e: _model(e).gradient, 'tangent', cores=F)],
    'fitting.LocalModel.gn_hessian': [case(lambda e: _model(e).gn_hessian(_model(e).gradient), 'tangent', cores=F)],
    'fitting.LocalModel.hessian': [case(lambda e: _model(e).hessian(_model(e).gradient), 'tangent', cores=F)],
    'fitting.LocalModel.quadratic': [case(lambda e: _model(e).quadratic(_model(e).gradient), cores=F)],
    'fitting.LocalModel.gn_quadratic': [case(lambda e: _model(e).gn_quadratic(_model(e).gradient), cores=F)],
    'fitting.LocalModel.evaluate': [case(lambda e: _model(e).evaluate(_model(e).gradient), cores=F)],
    'fitting.LocalModel.jacobian': [case(lambda e: _model(e).jacobian(_model(e).gradient), 'pv', cores=F)],
    'fitting.LocalModel.retract': [case(lambda e: _model(e).retract(_model(e).gradient).data[:2], 'point', cores=F)],
    'backend.optimizers.LocalModel.objective': [case(lambda e: _backend_model(e, UM).objective, cores=F)],
    'backend.optimizers.LocalModel.misfit': [case(lambda e: _backend_model(e, UM).misfit, cores=F)],
    'backend.optimizers.LocalModel.regularization': [case(lambda e: _backend_model(e, UM).regularization, cores=F)],
    'backend.optimizers.LocalModel.residual': [case(lambda e: _backend_model(e, UM).residual, 'edge', cores=F)],
    'backend.optimizers.LocalModel.gradient': [case(lambda e: _backend_model(e, UM).gradient, 'variations', cores=F),
                                               case(lambda e: _backend_model(e, UC).gradient, 'point', cores=F)],
    'backend.optimizers.LocalModel.hvp': [case(lambda e: _backend_model(e, UM).hvp(_backend_model(e, UM).gradient),
                                               'variations', cores=F)],
    'backend.optimizers.LocalModel.retract': [
        case(lambda e: _backend_model(e, UM).retract(_backend_model(e, UM).gradient), 'point', cores=F),
        case(lambda e: _backend_model(e, UC).retract(_backend_model(e, UC).gradient), 'point', cores=F,
             known=KNOWN_G2)],
    'backend.optimizers.newton_cg': [
        case(lambda e: _run(e, bopt.newton_cg, UM, max_newton=2), 'point', cores=F),
        case(lambda e: _run(e, bopt.newton_cg, UC, max_newton=2), 'point', cores=F, known=KNOWN_G2)],
    'backend.optimizers.gradient_descent': [
        case(lambda e: _run(e, bopt.gradient_descent, UM, n_iter=2), 'point', cores=F),
        case(lambda e: _run(e, bopt.gradient_descent, UC, n_iter=2), 'point', cores=F, known=KNOWN_G2)],
    'backend.geometry.UniformCorewiseGeometryOps.project': [
        case(lambda e: UC.from_point(e.u).project(e.u, e.cd), 'point', cores=F, known=KNOWN_G2)],
    'backend.geometry.UniformCorewiseGeometryOps.retract': [
        case(lambda e: UC.from_point(e.u).retract(e.u, e.cd), 'point', cores=F, known=KNOWN_G2)],
    'uniform_manifold.UniformCorewiseGeometry.project': [
        case(lambda e: um.UNIFORM_COREWISE.project(e.ut), 'tangent', cores=F, known=KNOWN_G2)],
}
for _name in ('entries', 'apply', 'probe', 'probe_corewise_tangent', 'apply_corewise_tangent', 'entries_corewise_tangent',
              'probe_corewise_transpose', 'apply_corewise_transpose', 'entries_corewise_transpose',
              'probe_corewise_hessian', 'apply_corewise_hessian', 'entries_corewise_hessian'):
    _args = {'entries': 'e.index', 'apply': 'e.pww', 'probe': 'e.pww'}[_name.split('_')[0]]
    _extra = {'tangent': ', e.cd', 'transpose': ', e.pc' if _name.startswith('probe') else ', e.c_one',
              'hessian': (', e.pc, e.cd' if _name.startswith('probe') else ', e.c_one, e.cd')}.get(
        _name.rsplit('_', 1)[-1], '')
    _pad = 'pv' if _name in ('probe', 'probe_corewise_tangent') else ('point' if _name.endswith(('transpose', 'hessian'))
                                                                      else None)
    CASES['uniform_tucker_tensor_train.UniformTuckerTensorTrain.' + _name] = [
        case(eval('lambda e: e.ux.%s(%s%s)' % (_name, _args, _extra)), _pad)]   # noqa: S307 (a fixed table)
for _name, _call, _pad in (
        ('probe', lambda e: e.ut.probe(e.pww), 'pv'), ('apply', lambda e: e.ut.apply(e.pww), None),
        ('entries', lambda e: e.ut.entries(e.index), None),
        ('probe_transpose', lambda e: um.UT3Tangent.probe_transpose(e.ufr, e.pww, e.pc), 'tangent'),
        ('apply_transpose', lambda e: um.UT3Tangent.apply_transpose(e.ufr, e.pww, e.c_one), 'tangent'),
        ('entries_transpose', lambda e: um.UT3Tangent.entries_transpose(e.ufr, e.index, e.c_one), 'tangent')):
    CASES['uniform_manifold.UT3Tangent.' + _name] = [case(_call, _pad)]
for _fn in ('newton_cg', 'gradient_descent', 'mc_sgd', 'adam'):          # the frontend optimizers: registered; the
    BACKLOG['optimizers.' + _fn] = ('downstream: registered as a case in the build (the frontend over the backend '
                                    'rows above)')                     # prototype runs the backend's
for _n in ('project', 'retract'):
    BACKLOG.setdefault('uniform_manifold.UniformManifoldGeometry.' + _n, 'the uniform geometries\' operations: the '
                       'backlog\'s audit of the uniform retractions')
    BACKLOG.setdefault('backend.geometry.UniformManifoldGeometryOps.' + _n, 'the uniform geometries\' operations: the '
                       'backlog\'s audit of the uniform retractions')
BACKLOG['uniform_manifold.UniformCorewiseGeometry.retract'] = KNOWN_G2['owner'] + ': as project (KNOWN) and the ' \
                                                                                  'backend retract'
BACKLOG['fitting.LocalModel.curvature_hessian'] = 'the exact mode: registered as a case in the build'
BACKLOG['fitting.LocalModel.curvature_quadratic'] = 'the exact mode: registered as a case in the build'
for _n in ('jacobian', 'gn_quadratic', 'quadratic', 'curvature_hvp', 'curvature_quadratic'):
    BACKLOG['backend.optimizers.LocalModel.' + _n] = 'registered as a case in the build'
BACKLOG['uniform_tucker_tensor_train.PackedVectors.corewise_equal'] = ('compares the stored arrays, padding '
                                                                        'included (its contract; decision 176)')
BACKLOG['fitting.local_model'] = 'a factory: its model\'s methods are the cases'
BACKLOG['backend.optimizers.local_model'] = 'a factory: its model\'s methods are the cases'
for _fn in ('mc_sgd', 'adam'):
    BACKLOG['backend.optimizers.' + _fn] = 'registered as a case in the build (a minibatch draw on the packed batch)'


def buckets():
    return {'CASES': set(CASES), 'STRUCTURE': STRUCTURE, 'CANONICAL': CANONICAL, 'PRECONDITION': set(PRECONDITION),
            'RAGGED': RAGGED, 'BACKLOG': set(BACKLOG), 'ALIASES': set(ALIASES)}


def unregistered():
    names = surface()
    in_class = {n for n in names if n.rsplit('.', 1)[0] in CLASSES}
    classified = set().union(*buckets().values())
    return names - classified - in_class, classified - names


# ------------------------------------------------------------------ outputs and their padding
def leaves(v):
    if isinstance(v, ut3.PackedVectors):
        return [v.array]
    if isinstance(v, um.UT3Tangent):
        return [v.variations.data[0], v.variations.data[1]]
    if isinstance(v, (tuple, list)):
        return [leaf for x in v for leaf in leaves(x)]
    if isinstance(v, (int, float, np.ndarray, np.generic)) or hasattr(v, 'shape'):
        return [v]
    return []


def padding(out, pad, e):
    """(array, real region) pairs of an output, the real region from the inputs (``Env.real``), never the output's."""
    if pad == 'edge':
        return [(out, edge(np.shape(out), e.shape))]
    if pad == 'pv':
        assert tuple(out.mode_sizes) == tuple(e.shape), 'mode sizes changed'
        return [(out.array, edge(np.shape(out.array), e.shape))]
    region = {'point': e.real['point'], 'variations': e.real['variations'], 'tangent': e.real['variations']}[pad]
    arrays = out.variations.data[:2] if pad == 'tangent' else out[:2]
    return [(np.asarray(a), np.broadcast_to(r, np.shape(a)[:1] + (1,) * (np.ndim(a) - np.ndim(r)) + r.shape[1:])
             if np.ndim(a) != np.ndim(r) else r) for a, r in zip(arrays, region)]


class TestTheRegistry(unittest.TestCase):

    def test_every_module_is_classified_once(self):
        seen = collections.Counter(m for cls in MODULES.values() for m in cls)
        self.assertEqual({m for m, k in seen.items() if k > 1}, set(), 'a module in two classes')
        self.assertEqual(library_modules() - set(seen), set(), 'a module of the library in no class')
        self.assertEqual(set(seen) - library_modules(), set(), 'a classified module that is gone')
        for cls, modules in MODULES.items():
            for m, reason in modules.items():
                self.assertTrue(reason.strip(), '%s: %s has no reason' % (cls, m))

    def test_a_new_module_is_caught(self):
        fake = [pkgutil.ModuleInfo(None, 't3toolbox.backend.ut3_something', False)]
        with unittest.mock.patch.object(pkgutil, 'walk_packages',
                                        side_effect=lambda *a, **k: list(_WALK(*a, **k)) + fake):
            self.assertEqual(library_modules() - {m for cls in MODULES.values() for m in cls},
                             {'backend.ut3_something'})

    def test_every_name_is_classified_once(self):
        missing, stale = unregistered()
        self.assertEqual(missing, set(), 'public names with no case and no stated reason')
        self.assertEqual(stale, set(), 'registered names that are no longer public')
        seen = {}
        for bucket, names in buckets().items():
            for name in names:
                self.assertNotIn(name, seen, '%s is in %s and %s' % (name, seen.get(name), bucket))
                seen[name] = bucket

    def test_every_backlog_and_known_entry_has_its_reason(self):
        for name, reason in list(BACKLOG.items()) + [(c, r) for c, (b, r) in CLASSES.items()]:
            self.assertTrue(isinstance(reason, str) and reason.strip(), name)
        for name, rows in CASES.items():
            for row in rows:
                if row.known is not None:
                    self.assertEqual(set(row.known), {'reason', 'fix', 'owner'}, name)
                    self.assertTrue(all(v.strip() for v in row.known.values()), name)

    def test_a_new_public_function_and_method_are_caught(self):
        with unittest.mock.patch.object(ut3s, '__all__', ut3s.__all__ + ['ut3_new_function']):
            self.assertEqual(unregistered()[0], {'backend.ut3_sampling.ut3_new_function'})
        with unittest.mock.patch.object(ut3.PackedVectors, 'new_method', lambda self: None, create=True):
            self.assertEqual(unregistered()[0], {'uniform_tucker_tensor_train.PackedVectors.new_method'})

    def test_the_preconditions_are_stated(self):
        for name, function in PRECONDITION.items():
            with self.subTest(name=name):
                doc = ' '.join(inspect.getdoc(function).split())
                self.assertIn('It holds no masks', doc)
                self.assertIn('zero padding', doc)


_WALK = pkgutil.walk_packages


class TestJunkCases(unittest.TestCase):

    def test_the_junk_landed(self):
        """S2: every input the cases read has junk in every padded slot (non-finite: inf, -inf and nan all present;
        finite: nonzero), its real slots the clean input's."""
        clean = env(None, None)
        for data, cores in (('hostile', 'hostile'), ('hostile', F)):
            e = env(data, cores)
            names = {name for name, *_ in e.landed}
            self.assertEqual(names, {'point.B', 'point.G', 'direction.B', 'direction.G', 'frame.D', 'frame.U',
                                     'frame.L', 'frame.R', 'variations.V', 'variations.H', 'sample', 'c', 'scales',
                                     'y'})
            for name, a, real, which in e.landed:
                with self.subTest(cores=cores, input=name):
                    pad = a[~real]
                    self.assertGreater(pad.size, 0, 'no padding to junk')
                    self.assertTrue(np.all(pad != 0))                 # nan != 0: every slot holds junk
                    if which == 'hostile':
                        self.assertTrue(np.isnan(pad).any() and np.isposinf(pad).any() and np.isneginf(pad).any())
                    else:
                        self.assertTrue(np.all(np.isfinite(pad)))
        self.assertEqual(clean.landed, [])

    def test_each_case(self):
        clean = env(None, None)
        for name, rows in sorted(CASES.items()):
            for k, row in enumerate(rows):
                with self.subTest(name=name, row=k):
                    junk = env('hostile', row.cores)
                    with OWN, warnings.catch_warnings(), np.errstate(all='ignore'):
                        warnings.simplefilter('ignore')
                        a, b = row.call(clean), row.call(junk)
                    la, lb = leaves(a), leaves(b)
                    self.assertEqual(len(la), len(lb))
                    pairs = padding(b, row.pad, junk) if row.pad else []
                    if row.known is not None:                       # it runs; the real slots agree; the junk is there
                        for (p, r), (q, _) in zip(padding(a, row.pad, clean), pairs):
                            self.assertTrue(np.array_equal(np.asarray(p)[r], np.asarray(q)[r]), name)
                        self.assertTrue(any(np.any(np.asarray(q)[~r] != 0) for q, r in pairs),
                                        '%s: the KNOWN row now holds: move it to the cases (%s)'
                                        % (name, row.known['owner']))
                        continue
                    for p, q in zip(la, lb):
                        self.assertEqual((np.shape(p), np.asarray(p).dtype), (np.shape(q), np.asarray(q).dtype))
                        self.assertTrue(np.array_equal(np.asarray(p), np.asarray(q)), name + ': a value differs')
                        self.assertTrue(np.all(np.isfinite(np.asarray(q))), name + ': not finite')
                    for array, real in pairs:
                        self.assertTrue(np.all(np.asarray(array)[~np.broadcast_to(real, np.shape(array))] == 0),
                                        name + ': the padding is not zero')


class TestCanonicalAndPrecondition(unittest.TestCase):

    def test_the_canonical_constructors_write_zeros(self):
        e = env(None, None)
        with OWN:
            for name, (a, real) in (('pack_vectors', (e.ww, edge(e.ww.shape, e.shape))),
                                    ('from_t3.B', (e.u[0], e.real['point'][0])),
                                    ('from_t3.G', (e.u[1], e.real['point'][1]))):
                with self.subTest(name=name):
                    self.assertTrue(np.all(a[~real] == 0))

    def test_a_precondition_function_on_zero_padding(self):
        e = env(None, None)
        with OWN:
            out = jets.probe_data_metric((), e.y_probe, None, None, None)
        self.assertTrue(np.all(out[~edge(out.shape, e.shape)] == 0))


def case_count():
    return sum(len(rows) for rows in CASES.values()), sum(row.known is not None for rows in CASES.values()
                                                          for row in rows)


if __name__ == '__main__':
    unittest.main()
