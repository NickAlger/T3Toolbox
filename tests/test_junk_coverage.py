# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""Junk-in coverage of the uniform sampling surface and of the frontend's entry points that take padded objects.

**The registry.** :func:`surface` is enumerated from the library: the ``__all__`` of ``ut3_sampling`` and
``utv_sampling``, and the three other doors (the engine, the oracle's ``query`` on a uniform frame,
``ut3_unscale_coordinates``). A public name there with no case fails
:py:meth:`TestTheRegistry.test_every_name_has_a_case`, so a new uniform sampling function meets junk at birth.
``FRONTEND`` is a short hand-written list of the frontend's entry points that take padded objects (the uniform
tensor's and tangent's sampling methods, the uniform local model's operations, the optimizers on a uniform point);
each has a case too.

**A case** runs one call twice, on an ``Env`` of clean inputs and on the same inputs with junk in every padded slot:
``+inf``, ``-inf`` and ``nan`` in the data, and in the cores where a mask is held (so a product mask is told from a
selection); finite junk in the cores of a call that runs the rest of the uniform library (the users' contract). The
real slots of every input and output are derived from the RAGGED inputs (the library's converter applied to cores of
ones), never from an output's own masks; the test asserts that its junk landed in every padded slot. Then: the same
outputs, bitwise (``array_equal``), finite, and, where the row names its output's padding, that padding exactly zero
(an engine or oracle row names none: its outputs are held equal to the clean run's). A **known** row is a case that
does not hold yet, with its reason, its fix and its owner: it runs, its real slots must agree, and it fails when its
padding becomes zero (move it to a case).
"""
import collections
import dataclasses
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
import t3toolbox.optimizers as fopt
import t3toolbox.backend.sampling.packing as packing
import t3toolbox.backend.sampling.sampling_variables as sv
import t3toolbox.backend.sampling.ut3_sampling as ut3s
import t3toolbox.backend.sampling.utv_sampling as utvs
import t3toolbox.backend.sampling.data_preparation as prep
import t3toolbox.backend.algebra.ufv_conversions as ufc
import t3toolbox.backend.algebra.ut3_conversions as u3c
from t3toolbox.backend.optimization.fitting import LeastSquaresOracle, LeastSquaresBatch

import _hostile
from _hostile import edge

# ------------------------------------------------------------------ the inputs, clean and with junk
def dirty(x, real, generator, which):
    """``x`` with junk where ``real`` is False (``_hostile.dirty``, with this test's own generator)."""
    return _hostile.dirty(x, real, which, generator)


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
        state = np.random.get_state()                        # randn draws from the global stream: put it back after
        np.random.seed(seed)
        self.shape = shape = (4, 5, 3)
        self.W = (6,)
        x = t3.TuckerTensorTrain.randn(shape, (2, 3, 2), (1, 2, 2, 1))
        direction = t3.TuckerTensorTrain.randn(shape, (2, 3, 2), (1, 2, 2, 1))
        self.N, n, r = 7, 4, 4
        frame = t3m.MANIFOLD.frame(x)
        tangent = t3m.MANIFOLD.randn(frame)
        np.random.set_state(state)
        widths = dict(N=self.N, nD=n, nU=n, rL=r, rR=r)
        ux = ut3.UniformTuckerTensorTrain.from_t3(x, N=self.N, n=n, r=r)
        point_real = [a != 0 for a in u3c.t3_to_ut3(ones_like_cores(x.data), N=self.N, n=n, r=r)[:2]]
        frame_real = [a != 0 for a in ufc.t3frame_to_ut3frame(ones_like_cores(frame.data), **widths)[:4]]
        var_real = [a != 0 for a in ufc.t3variations_to_ut3variations(ones_like_cores(tangent.variations.data),
                                                                       **widths)[:2]]
        self.real = dict(point=point_real, frame=frame_real, variations=var_real)
        self.landed, self.cores = [], cores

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
        self.fw = packed('full_weight', [1.0 + rng.random(self.W + (k,)) for k in shape])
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
        self.ww_ragged, self.y_ragged = ww, y


_ENVS = {}


def env(data, cores):
    if (data, cores) not in _ENVS:
        _ENVS[data, cores] = Env(0, data, cores)
    return _ENVS[data, cores]


# ------------------------------------------------------------------ the cases
Case = collections.namedtuple('Case', 'call pad cores known')      # pad: how the output's padding is read
F = 'finite'


def case(call, pad=None, cores='hostile', known=None):
    return Case(call, pad, cores, known)


def _model(e):
    return fitting.local_model(um.UNIFORM_MANIFOLD, LeastSquaresOracle(), e.fbatch, e.ux)


def _junked_frame(e, F_):
    """A frame as a user supplies it (a trial tangent's, ``local_model(frame=)``, ``newton_cg(start_frame=)``): a copy
    of ``F_`` with the env's junk kind written into its padding (clean: a copy of the same values)."""
    real = e.real['frame']
    stores = [np.array(a, copy=True) for a in F_.data[:4]]
    if e.cores is not None:
        stores = [dirty(a, r, np.random.default_rng(7), e.cores) for a, r in zip(stores, real)]
        e.trial_landed = [('trial.frame.' + k, a, r) for k, a, r in zip('DULR', stores, real)]
    return dataclasses.replace(F_, down_tucker_supercore=stores[0], up_tt_supercore=stores[1],
                               left_tt_supercore=stores[2], right_tt_supercore=stores[3])


def _trial(e):
    """A trial tangent at the model's frame, as a user builds it: the model's frame junked (``_junked_frame``), and
    the gradient's variations likewise."""
    m = _model(e)
    g = m.gradient
    frame = _junked_frame(e, m.frame)
    V, H = (np.array(a, copy=True) for a in g.variations.data[:2])
    if e.cores is not None:
        V, H = (dirty(a, r, np.random.default_rng(8), e.cores) for a, r in zip((V, H), e.real['variations']))
        e.trial_landed += [('trial.variations.V', V, e.real['variations'][0]),
                           ('trial.variations.H', H, e.real['variations'][1])]
    return m, um.UT3Tangent(frame, dataclasses.replace(g.variations, tucker_variations=V, tt_variations=H))


def _same_frame(out, given):
    """``out``, after checking that it carries ``given``'s frame: the same object (a projection is no new frame)."""
    assert out.frame is given.frame, 'a new frame was returned'
    return out


def _corewise_tangent(e):
    """A corewise tangent at the env's point: the frame ``UNIFORM_COREWISE.frame(e.ux)``, the direction ``e.cd`` as its
    variations (both junked)."""
    frame = um.UNIFORM_COREWISE.frame(e.ux)
    zero = um.UT3Tangent.zeros(frame).variations
    return um.UT3Tangent(frame, dataclasses.replace(zero, tucker_variations=e.cd[0], tt_variations=e.cd[1]))


def _frontend_opt(e, fn, geometry, **kw):
    return fn(geometry, LeastSquaresOracle(), e.fbatch, e.ux, **kw)[0].data[:2]


CASES = {   # the enumerated surface
    'ut3_sampling.ut3_entries': [case(lambda e: ut3s.ut3_entries(e.u, e.index))],
    'ut3_sampling.ut3_apply': [case(lambda e: ut3s.ut3_apply(e.u, e.ww))],
    'ut3_sampling.ut3_probe': [case(lambda e: ut3s.ut3_probe(e.u, e.ww), 'edge')],
    'ut3_sampling.ut3_full_sum': [case(lambda e: ut3s.ut3_full_sum(e.u))],
    'ut3_sampling.ut3_apply_corewise_tangent': [case(lambda e: ut3s.ut3_apply_corewise_tangent(e.u, e.ww, e.cd))],
    'ut3_sampling.ut3_entries_corewise_tangent': [case(lambda e: ut3s.ut3_entries_corewise_tangent(e.u, e.index,
                                                                                                 e.cd))],
    'ut3_sampling.ut3_probe_corewise_tangent': [case(lambda e: ut3s.ut3_probe_corewise_tangent(e.u, e.ww, e.cd),
                                                     'edge')],
    'ut3_sampling.ut3_apply_corewise_transpose': [case(lambda e: ut3s.ut3_apply_corewise_transpose(e.u, e.ww, e.c_one),
                                                       'point')],
    'ut3_sampling.ut3_entries_corewise_transpose': [
        case(lambda e: ut3s.ut3_entries_corewise_transpose(e.u, e.index, e.c_one), 'point')],
    'ut3_sampling.ut3_probe_corewise_transpose': [
        case(lambda e: ut3s.ut3_probe_corewise_transpose(e.u, e.ww, e.c_probe), 'point')],
    'ut3_sampling.ut3_probe_corewise_hessian': [
        case(lambda e: ut3s.ut3_probe_corewise_hessian(e.u, e.ww, e.c_probe, e.cd), 'point')],
    'ut3_sampling.ut3_apply_corewise_hessian': [
        case(lambda e: ut3s.ut3_apply_corewise_hessian(e.u, e.ww, e.c_one, e.cd), 'point')],
    'ut3_sampling.ut3_entries_corewise_hessian': [
        case(lambda e: ut3s.ut3_entries_corewise_hessian(e.u, e.index, e.c_one, e.cd), 'point')],
    'utv_sampling.utv_probe': [case(lambda e: utvs.utv_probe(e.uf, e.uv, e.ww), 'edge')],
    'utv_sampling.utv_apply': [case(lambda e: utvs.utv_apply(e.uf, e.uv, e.ww))],
    'utv_sampling.utv_entries': [case(lambda e: utvs.utv_entries(e.uf, e.uv, e.index))],
    'utv_sampling.utv_probe_transpose': [case(lambda e: utvs.utv_probe_transpose(e.uf, e.ww, e.c_probe),
                                              'variations')],
    'utv_sampling.utv_apply_transpose': [case(lambda e: utvs.utv_apply_transpose(e.uf, e.ww, e.c_one), 'variations')],
    'utv_sampling.utv_entries_transpose': [case(lambda e: utvs.utv_entries_transpose(e.uf, e.index, e.c_one),
                                                'variations')],
    'sampling_variables.sampling_variables': [
        case(lambda e: sv.sampling_variables('probe', e.uf, e.ww, ('z', 'f', 'g', 'JtJp', 'w'), y=e.y_probe,
                                             variations=e.uv[:2])),
        case(lambda e: sv.sampling_variables('probe', e.u, e.ww, ('z', 'f', 'g', 'Jp', 'w'), y=e.y_probe,
                                             core_directions=e.cd)),
        case(lambda e: sv.sampling_variables('probe', e.uf, e.ww, ('z', 'f', 'g'), y=e.y_probe, full_weight=e.fw,
                                             Vc=e.uv[0]))],
    'LeastSquaresOracle.query': [
        case(lambda e: LeastSquaresOracle().query(e.u, e.batch, ('f', 'g', 'y_block_sumsq', 'f_resolution'))[0]),
        case(lambda e: LeastSquaresOracle().query(e.uf, e.batch, ('f', 'g', 'r'))[0]),
        case(lambda e: LeastSquaresOracle().query(e.u, e.apply_batch, ('f', 'g'))[0]),
        case(lambda e: LeastSquaresOracle().query(e.uf, LeastSquaresBatch('probe', (), e.ww, e.y_probe,
                                                                          full_weight=e.fw), ('f', 'g'))[0])],
    'data_preparation.ut3_unscale_coordinates': [case(lambda e: prep.ut3_unscale_coordinates(e.u, e.scales)[:2],
                                                      'point')],
}
FRONTEND = {   # hand-written: the frontend's entry points that take padded objects
    'UniformTuckerTensorTrain.unscale_coordinates': [case(lambda e: e.ux.unscale_coordinates(e.pscales).data[:2],
                                                          'point')],
    'UniformTuckerTensorTrain.sum': [case(lambda e: e.ux.sum())],
    'UniformTuckerTensorTrain.__add__': [case(lambda e: (e.ux + e.ux).data[:2], cores=F)],
    'UniformTuckerTensorTrain.__sub__': [case(lambda e: (e.ux - e.ux).data[:2], cores=F)],
    'UniformTuckerTensorTrain.left_orthogonalize_tt_cores': [
        case(lambda e: e.ux.left_orthogonalize_tt_cores().data[:2], cores=F)],
    'UniformTuckerTensorTrain.right_orthogonalize_tt_cores': [
        case(lambda e: e.ux.right_orthogonalize_tt_cores().data[:2], cores=F)],
    'PackedVectors.unpack': [case(lambda e: e.pww.unpack())],
    'LeastSquaresBatch.data_metric': [case(lambda e: e.fbatch.data_metric(e.py), 'pv')],
    'LocalModel.objective_value': [case(lambda e: _model(e).objective_value, cores=F)],
    'fitting.local_model (a user\'s frame)': [case(lambda e: fitting.local_model(
        um.UNIFORM_MANIFOLD, LeastSquaresOracle(), e.fbatch, e.ux, frame=_junked_frame(e, _model(e).frame)).gradient,
        'tangent', cores=F)],
    'LocalModel.residual': [case(lambda e: _model(e).residual, 'pv', cores=F)],
    'LocalModel.gradient': [case(lambda e: _model(e).gradient, 'tangent', cores=F)],
    'LocalModel.hessian (exact)': [case(lambda e: (lambda m: m.hessian(m.gradient))(
        fitting.local_model(um.UNIFORM_MANIFOLD, LeastSquaresOracle(), e.fbatch, e.ux, hessian='exact')), 'tangent',
        cores=F)],
    'LocalModel.gn_hessian (a user\'s trial tangent)': [
        case(lambda e: (lambda m, p: m.gn_hessian(p))(*_trial(e)), 'tangent', cores=F)],
    'LocalModel.quadratic (a user\'s trial tangent)': [case(lambda e: (lambda m, p: m.quadratic(p))(*_trial(e)),
                                                            cores=F)],
    'LocalModel.jacobian (a user\'s trial tangent)': [case(lambda e: (lambda m, p: m.jacobian(p))(*_trial(e)), 'pv',
                                                           cores=F)],
    'LocalModel.retract (a user\'s trial tangent)': [
        case(lambda e: (lambda m, p: m.retract(p))(*_trial(e)).data[:2], 'point', cores=F)],
    'optimizers.newton_cg': [
        case(lambda e: _frontend_opt(e, fopt.newton_cg, um.UNIFORM_MANIFOLD, max_newton=2), 'point', cores=F),
        case(lambda e: _frontend_opt(e, fopt.newton_cg, um.UNIFORM_MANIFOLD, max_newton=2,
                                     start_frame=_junked_frame(e, _model(e).frame)), 'point', cores=F),
        case(lambda e: _frontend_opt(e, fopt.newton_cg, um.UNIFORM_COREWISE, max_newton=2), 'point', cores=F)],
    'optimizers.gradient_descent': [
        case(lambda e: _frontend_opt(e, fopt.gradient_descent, um.UNIFORM_MANIFOLD, n_iter=2), 'point', cores=F),
        case(lambda e: _frontend_opt(e, fopt.gradient_descent, um.UNIFORM_COREWISE, n_iter=2), 'point', cores=F)],
    'optimizers.mc_sgd': [
        case(lambda e: _frontend_opt(e, fopt.mc_sgd, um.UNIFORM_MANIFOLD, rng=np.random.default_rng(1), batch_size=3,
                                     max_iter=2), 'point', cores=F)],
    'optimizers.adam': [
        case(lambda e: _frontend_opt(e, fopt.adam, um.UNIFORM_COREWISE, rng=np.random.default_rng(1), batch_size=3,
                                     max_iter=2), 'point', cores=F)],
    'UNIFORM_COREWISE.project': [case(lambda e: _same_frame(um.UNIFORM_COREWISE.project(e.ut), e.ut),
                                      'tangent')],
    'UNIFORM_COREWISE.retract': [case(lambda e: um.UNIFORM_COREWISE.retract(_corewise_tangent(e)).data[:2],
                                      'point')],
    'UT3Tangent.to_ut3': [case(lambda e: e.ut.to_ut3().data[:2])],   # pad=None: held bitwise to the clean run's zeros
    'UT3Tangent.corewise_norm': [case(lambda e: e.ut.corewise_norm())],
    'UT3Tangent.allclose': [case(lambda e: e.ut.allclose(e.ut))],
}
_TENSOR_ROWS = {   # method: (its arguments from the Env, the output's padding)
    'entries': (lambda e: (e.index,), None), 'apply': (lambda e: (e.pww,), None), 'probe': (lambda e: (e.pww,), 'pv'),
    'probe_corewise_tangent': (lambda e: (e.pww, e.cd), 'pv'),
    'apply_corewise_tangent': (lambda e: (e.pww, e.cd), None),
    'entries_corewise_tangent': (lambda e: (e.index, e.cd), None),
    'probe_corewise_transpose': (lambda e: (e.pww, e.pc), 'point'),
    'apply_corewise_transpose': (lambda e: (e.pww, e.c_one), 'point'),
    'entries_corewise_transpose': (lambda e: (e.index, e.c_one), 'point'),
    'probe_corewise_hessian': (lambda e: (e.pww, e.pc, e.cd), 'point'),
    'apply_corewise_hessian': (lambda e: (e.pww, e.c_one, e.cd), 'point'),
    'entries_corewise_hessian': (lambda e: (e.index, e.c_one, e.cd), 'point'),
}
for _name, (_args, _pad) in _TENSOR_ROWS.items():
    FRONTEND['UniformTuckerTensorTrain.' + _name] = [
        case(lambda e, _name=_name, _args=_args: getattr(e.ux, _name)(*_args(e)), _pad)]
for _name, _call, _pad in (
        ('probe', lambda e: e.ut.probe(e.pww), 'pv'), ('apply', lambda e: e.ut.apply(e.pww), None),
        ('entries', lambda e: e.ut.entries(e.index), None),
        ('probe_transpose', lambda e: um.UT3Tangent.probe_transpose(e.ufr, e.pww, e.pc), 'tangent'),
        ('apply_transpose', lambda e: um.UT3Tangent.apply_transpose(e.ufr, e.pww, e.c_one), 'tangent'),
        ('entries_transpose', lambda e: um.UT3Tangent.entries_transpose(e.ufr, e.index, e.c_one), 'tangent')):
    FRONTEND['UT3Tangent.' + _name] = [case(_call, _pad)]


def surface():
    """The enumerated surface: the two sampling modules' ``__all__``, and the three other doors."""
    return ({'ut3_sampling.' + n for n in ut3s.__all__} | {'utv_sampling.' + n for n in utvs.__all__}
            | {'sampling_variables.sampling_variables', 'LeastSquaresOracle.query',
               'data_preparation.ut3_unscale_coordinates'})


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
    return [(np.asarray(a), r) for a, r in zip(arrays, region)]


def run_case(test, name, row):
    clean, junk = env(None, None), env('hostile', row.cores)
    with warnings.catch_warnings(), np.errstate(all='ignore'):
        warnings.simplefilter('ignore')
        a, b = row.call(clean), row.call(junk)
    la, lb = leaves(a), leaves(b)
    test.assertEqual(len(la), len(lb))
    test.assertGreater(len(la), 0, name + ': the row compares no array (an output type leaves() does not know)')
    pairs = padding(b, row.pad, junk) if row.pad else []
    if row.known is not None:                                   # it runs; the real slots agree; the junk is there
        for (p, r), (q, _) in zip(padding(a, row.pad, clean), pairs):
            test.assertTrue(np.array_equal(np.asarray(p)[r], np.asarray(q)[r]), name)
        test.assertTrue(any(np.any(np.asarray(q)[~r] != 0) for q, r in pairs),
                        '%s: the KNOWN row now holds: move it to the cases (%s)' % (name, row.known['owner']))
        return
    for p, q in zip(la, lb):
        test.assertEqual((np.shape(p), np.asarray(p).dtype), (np.shape(q), np.asarray(q).dtype))
        test.assertTrue(np.array_equal(np.asarray(p), np.asarray(q)), name + ': a value differs')
        test.assertTrue(np.all(np.isfinite(np.asarray(q))), name + ': not finite')
    for array, real in pairs:
        test.assertTrue(np.all(np.asarray(array)[~np.broadcast_to(real, np.shape(array))] == 0),
                        name + ': the padding is not zero')


class TestTheRegistry(unittest.TestCase):

    def test_every_name_has_a_case(self):
        self.assertEqual(surface() - set(CASES), set(), 'a public uniform sampling name with no junk case')
        self.assertEqual(set(CASES) - surface(), set(), 'a case of a name that is no longer public')

    def test_a_new_public_function_is_caught(self):
        with unittest.mock.patch.object(ut3s, '__all__', ut3s.__all__ + ['ut3_new_function']):
            self.assertEqual(surface() - set(CASES), {'ut3_sampling.ut3_new_function'})

    def test_every_known_row_has_its_reason_fix_and_owner(self):
        for name, rows in list(CASES.items()) + list(FRONTEND.items()):
            for row in rows:
                if row.known is not None:
                    self.assertEqual(set(row.known), {'reason', 'fix', 'owner'}, name)
                    self.assertTrue(all(v.strip() for v in row.known.values()), name)


class TestJunkCases(unittest.TestCase):

    def test_the_junk_landed(self):
        """Every input the cases read has junk in every padded slot (non-finite: inf, -inf and nan all present;
        finite: nonzero), and the clean inputs none."""
        clean = env(None, None)
        self.assertEqual(clean.landed, [])
        for name, (a, real) in {'point.B': (clean.u[0], clean.real['point'][0]),
                                'frame.D': (clean.uf[0], clean.real['frame'][0]), 'sample': (clean.ww, None),
                                'y': (clean.y_probe, None)}.items():
            with self.subTest(clean=name):
                real = edge(a.shape, clean.shape) if real is None else real
                self.assertTrue(np.all(a[~real] == 0))                 # the clean run's padding is the library's zeros
        for cores in ('hostile', F):
            e = env('hostile', cores)
            self.assertEqual({name for name, *_ in e.landed}, {
                'point.B', 'point.G', 'direction.B', 'direction.G', 'frame.D', 'frame.U', 'frame.L', 'frame.R',
                'variations.V', 'variations.H', 'sample', 'c', 'scales', 'y', 'full_weight'})
            landed = list(e.landed)
            if cores == F:                                            # the trial tangent's own junk (finite cores:
                _trial(e)                                             # the local model's rows)
                landed += [(name, a, real, e.cores) for name, a, real in e.trial_landed]
            for name, a, real, which in landed:
                with self.subTest(cores=cores, input=name):
                    pad = a[~real]
                    self.assertGreater(pad.size, 0, 'no padding to junk')
                    self.assertTrue(np.all(pad != 0))                 # nan != 0: every slot holds junk
                    if which == 'hostile':
                        self.assertTrue(np.isnan(pad).any() and np.isposinf(pad).any() and np.isneginf(pad).any())
                    else:
                        self.assertTrue(np.all(np.isfinite(pad)))

    def test_the_surface(self):
        for name, rows in sorted(CASES.items()):
            for k, row in enumerate(rows):
                with self.subTest(name=name, row=k):
                    run_case(self, name, row)

    def test_the_frontend(self):
        for name, rows in sorted(FRONTEND.items()):
            for k, row in enumerate(rows):
                with self.subTest(name=name, row=k):
                    run_case(self, name, row)


class TestTheHelpersJunk(unittest.TestCase):
    """Design B's guard: each shared helper puts junk in the padding of what it builds, by default (a helper whose
    junk defaults to off fails here)."""

    def test_each_helper_junks_its_padding(self):
        import _fits
        import _derivative_data
        from test_sampling_uniform import UniformCase
        e = env(None, None)
        ragged = _fits.fit(None, 'probe', e.ww_ragged, e.y_ragged)
        fit, start = _fits.uniform(ragged, e.ux)
        front = _fits.frontend_batch(ragged.batch, e.ux)
        rows = {'_fits.uniform (the batch)': (fit.batch.y, edge(np.shape(fit.batch.y), e.shape)),
                '_fits.uniform (the start, Tucker)': (start[0], e.real['point'][0]),
                '_fits.uniform (the start, TT)': (start[1], e.real['point'][1]),
                '_fits.frontend_batch': (front.y.array, edge(np.shape(front.y.array), e.shape)),
                '_derivative_data._packed': ((lambda p: (p.array, edge(p.array.shape, e.shape)))(
                    _derivative_data._packed(e.y_ragged, e.N)))}
        for name, (a, real) in rows.items():
            with self.subTest(helper=name):
                self.assertTrue(np.all(np.asarray(a)[~real] != 0))
        # UniformCase draws its own junk, from its seed: here, that its default kind is hostile
        self.assertEqual(inspect.signature(UniformCase).parameters['junk'].default, 'hostile')


def case_count():
    rows = [r for rs in list(CASES.values()) + list(FRONTEND.values()) for r in rs]
    return len(CASES), len(FRONTEND), len(rows), sum(r.known is not None for r in rows)


if __name__ == '__main__':
    unittest.main()
