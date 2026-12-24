# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""The types of the sampling surface (the data-metric arc, M5): the transformation laws (``tests/_typing_laws.py``) on
the functions no earlier slice tested, and on the type column of the engine's variable table.

- **The forwards and the tangents** (`TestTheForwardsAndTangents`), 36: ``t3_*``, ``ut3_*``, ``TuckerTensorTrain`` and
  ``UniformTuckerTensorTrain`` ``.probe/.apply/.entries`` (``z: Y*``); ``tv_*``, ``utv_*``, ``*_corewise_tangent``
  (backend, both layouts, and the two frontend classes), ``T3Tangent`` and ``UT3Tangent`` ``.probe/.apply/.entries``
  (``X -> Y*``). The input law on all 36 (the point and the directions as ``X``, the frame's down store by
  ``Delta^-1``, the output as a measurement); the jet law on the 24 with jets.
- **The dense functions** (`TestTheDenseFunctions`): ``E x inputs -> Y*``, ``T`` moved as ``E``.
- **The jets and data-preparation helpers** (`TestTheHelpers`): ``affine_jet`` is the jet law's own definition; the
  Taylor/derivative converters move ``P`` to ``P`` and pair contragrediently (a ``Y`` element converts the other way:
  the pairing is invariant, which tells ``k!`` from ``1/k!``); the weight converter keeps ``f``; the
  ``*_data_block_norms`` are ``P`` per block, ``equalizing_weight`` ``P`` to ``P*``, and the recipe's weight leaves
  ``f`` invariant.
  ``index_to_one_hot`` and the checkers move nothing (an index does not move), so they have no law to test.
- **The oracle's outputs** (`TestTheOracle`) on a drawn batch: ``r``, ``Jp`` in ``Y*``; ``g``,
  ``JtJp``, ``Kp`` in ``X*``; ``f``, ``Jp_norm_sq``, ``f_resolution`` and the block sums in ``R``, invariant.
- **The engine's type column** (`TestTheEngineTypeColumn`): read from the module docstring and checked name by name,
  under both laws, so that the column cannot drift from what the engine computes.
- **The legs** (`TestTheLegs`): the other factor of a type, declared in the engine module (``_CORE_LEGS``, ``_leg``,
  ``_block_legs``): which edge an array's axis is on, in which basis, and whether the arrow leaves it (``-``) or enters
  it (``+``). Checked three ways (orthonormality along the arrows; every edge of every complete network; the law of
  every engine variable under a change of basis of every internal edge), against the engine's shape table, and
  against the tables of ``docs/sampling_variables.md``.

Homogeneity tests: necessary, not sufficient; the dense oracles stay the primary tests. The moved frames are not
orthonormal, so the frontend calls run under ``safety.unsafe()``. numpy only (jax dispatch is ``test_dispatch``'s).
"""
import itertools
import os
import re
import unittest

import numpy as np

import t3toolbox.safety as safety
import t3toolbox.backend.optimization.fitting as bfit
import t3toolbox.tucker_tensor_train as t3
import t3toolbox.uniform_tucker_tensor_train as ut3
import t3toolbox.manifold as t3m
import t3toolbox.tangent_vectors as bvf
import t3toolbox.uniform_tangent_vectors as ubv
import t3toolbox.backend.sampling.apply as bapply
import t3toolbox.backend.sampling.entries as bentries
import t3toolbox.backend.sampling.probing as bprobing
import t3toolbox.backend.sampling.packing as packing
import t3toolbox.backend.sampling.ut3_sampling as ut3s
import t3toolbox.backend.sampling.utv_sampling as utvs
import t3toolbox.backend.sampling.jets as jets
import t3toolbox.backend.sampling.data_preparation as prep
import t3toolbox.backend.sampling.sampling_variables as sv
import t3toolbox.backend.algebra.t3_constructors as t3_constructors
import t3toolbox.backend.algebra.fv_conversions as fv_conversions
import t3toolbox.backend.algebra.tv_operations as tv_operations
from _fits import batch_of

from _typing_laws import JetLaw, InputLaw, assert_law, law_error
import _corewise as _cwd

SHAPE, TUCKER, TT = (4, 5, 3), (2, 3, 2), (1, 2, 2, 1)
W = (3,)
KINDS = ('probe', 'apply', 'entries')
BACKEND = {'probe': bprobing, 'apply': bapply, 'entries': bentries}
JET_ORDERS = {(2,): (0.7,), (1, 1): (0.7, 1.9)}
FACTORIAL_ORDERS = {(2,): (0.7,), (2, 1): (0.7, 1.9)}        # some k! != 1: the converters are not the identity
TO_TAYLOR = {'probe': jets.probe_derivatives_to_taylor, 'apply': jets.apply_derivatives_to_taylor}
TO_DERIVATIVES = {'probe': jets.probe_taylor_to_derivatives, 'apply': jets.apply_taylor_to_derivatives}
BLOCK_NORMS = {'probe': prep.probe_data_block_norms, 'apply': prep.apply_data_block_norms}


def box(order):
    return tuple(n + 1 for n in order)


def _uframe(frame):
    return ubv.UT3Frame.from_t3frame(bvf.T3Frame(*frame))


def _utangent(frame, coordinates):
    return ubv.UT3Tangent.from_t3tangent(bvf.T3Tangent(bvf.T3Frame(*frame), tuple(coordinates)))


def _upoint(x):
    return ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain(*x))


def _o(kind, order):
    return {} if kind == 'entries' else {'order': order}


def _pv(value, order=()):
    """A ragged sample or probe residual as the uniform frontend takes it (K4): a PackedVectors of ``max(SHAPE)``,
    the N of ``_uframe`` and ``_upoint``; one array (the entries index, an apply or entries ``c``) as given."""
    if isinstance(value, (tuple, list)):
        return ut3.PackedVectors.pack(value, N=max(SHAPE), order=order)
    return value


def _ragged(z):
    """A probe-type result of the uniform frontend read back ragged (``.unpack()``); anything else as it is."""
    return z.unpack() if isinstance(z, ut3.PackedVectors) else z


def _packed(value, order=()):
    """A ragged sample as the uniform backend takes it (K5): one array packed to ``max(SHAPE)``, the N of ``_uframe``
    and ``_upoint``; one array (the entries index) as given."""
    if isinstance(value, (tuple, list)):
        return packing.pack_vectors(value, N=max(SHAPE), len_P=len(order))
    return value


def _unpacked(kind, z):
    """A uniform backend function's probe-type result read back ragged (``packing.unpack_vectors`` with the mode
    sizes); an apply or entries result as it is."""
    return packing.unpack_vectors(z, SHAPE) if kind == 'probe' else z


def forwards_and_tangents(kind, order):
    """The 36 as ``(name, base, direction, f(base, sample, direction))``: ``base`` 'point' | 'frame', ``direction``
    None | 'core' | 'coordinates'; each returns plain arrays (``z`` or ``J x_dot``, ``Y*``)."""
    m, o = BACKEND[kind], _o(kind, order)
    T, UT = t3.TuckerTensorTrain, ut3.UniformTuckerTensorTrain
    return [
        ('t3_%s' % kind, 'point', None, lambda b, s, p: getattr(m, 't3_%s' % kind)(b, s, **o)),
        ('ut3_%s' % kind, 'point', None,
         lambda b, s, p: _unpacked(kind, getattr(ut3s, 'ut3_%s' % kind)(_upoint(b).data, _packed(s, order), **o))),
        ('TuckerTensorTrain.%s' % kind, 'point', None, lambda b, s, p: getattr(T(*b), kind)(s, **o)),
        ('UniformTuckerTensorTrain.%s' % kind, 'point', None,
         lambda b, s, p: _ragged(getattr(_upoint(b), kind)(_pv(s, order), **o))),
        ('tv_%s' % kind, 'frame', 'coordinates', lambda b, s, p: getattr(m, 'tv_%s' % kind)(b, p, s, **o)),
        ('utv_%s' % kind, 'frame', 'coordinates',
         lambda b, s, p: _unpacked(kind, getattr(utvs, 'utv_%s' % kind)(_uframe(b).data, _utangent(b, p).coordinates,
                                                                         _packed(s, order), **o))),
        ('t3_%s_corewise_tangent' % kind, 'point', 'core',
         lambda b, s, p: getattr(m, 't3_%s_corewise_tangent' % kind)(b, s, p, **o)),
        ('ut3_%s_corewise_tangent' % kind, 'point', 'core',
         lambda b, s, p: _unpacked(kind, getattr(ut3s, 'ut3_%s_corewise_tangent' % kind)(
             _upoint(b).data, _packed(s, order), _upoint(p).data[:2], **o))),
        ('T3Tangent.%s' % kind, 'frame', 'coordinates',
         lambda b, s, p: getattr(bvf.T3Tangent(bvf.T3Frame(*b), tuple(p)), kind)(s, **o)),
        ('UT3Tangent.%s' % kind, 'frame', 'coordinates',
         lambda b, s, p: _ragged(getattr(_utangent(b, p), kind)(_pv(s, order), **o))),
        ('TuckerTensorTrain.%s_corewise_tangent' % kind, 'point', 'core',
         lambda b, s, p: getattr(T(*b), '%s_corewise_tangent' % kind)(s, _cwd.direction(T(*b), p), **o)),
        ('UniformTuckerTensorTrain.%s_corewise_tangent' % kind, 'point', 'core',
         lambda b, s, p: _ragged(getattr(_upoint(b), '%s_corewise_tangent' % kind)(
             _pv(s, order), _cwd.direction(_upoint(b), _upoint(p).data[:2]), **o))),
    ]


class Fixture(unittest.TestCase):

    def setUp(self):
        self.rng = np.random.default_rng(31)
        np.random.seed(31)
        self.x = t3.TuckerTensorTrain.randn(SHAPE, TUCKER, TT)
        self.frame = t3m.MANIFOLD.base_point(self.x).frame.data
        self.centers = t3m.MANIFOLD.base_point(self.x).centers
        zero = bvf.T3Tangent.zeros(t3m.MANIFOLD.base_point(self.x).frame).coordinates
        self.coordinates = (tuple(self.rng.standard_normal(V.shape) for V in zero[0]),
                           tuple(self.rng.standard_normal(H.shape) for H in zero[1]))
        self.core = t3.TuckerTensorTrain.randn(SHAPE, TUCKER, TT).data
        self.law = InputLaw([0.5 + 1.5 * self.rng.random(n) for n in SHAPE])

    def sample(self, kind, order):
        if kind == 'entries':
            return tuple(self.rng.integers(0, n, size=W) for n in SHAPE)
        return [self.rng.standard_normal((2,) * len(order) + W + (n,)) for n in SHAPE]

    def measurement(self, kind, index=None):
        """The input law of ``Y*`` for the kind: probe ``Delta_i^-1`` on the edge, apply fixed, entries by the index."""
        if kind == 'probe':
            return self.law.V_star
        if kind == 'apply':
            return lambda z: z
        return lambda z: self.law.entries(z, index)


class TestTheForwardsAndTangents(Fixture):

    def test_the_input_law_on_all_36(self):
        law, n = self.law, 0
        for kind in KINDS:
            order = () if kind == 'entries' else (2,)
            for name, base, direction, f in forwards_and_tangents(kind, order):
                s = self.sample(kind, order)
                if kind == 'entries' and name.startswith(('u', 'U')):
                    s = np.stack(s)                     # the uniform layer takes the index as one (d,)+W array
                b = self.frame if base == 'frame' else self.x.data
                moved_b = law.frame(b) if base == 'frame' else law.tucker(b)
                p = {'coordinates': self.coordinates, 'core': self.core, None: None}[direction]
                moved_p = {'coordinates': law.coordinates, 'core': law.tucker, None: lambda v: None}[direction](p)
                moved_s = s if kind == 'entries' else law.inputs(s)
                with self.subTest(kind=kind, function=name):
                    with safety.unsafe():
                        assert_law(self, f, (b, s, p), (moved_b, moved_s, moved_p), self.measurement(kind, s),
                                   rtol=1e-11)
                n += 1
        self.assertEqual(n, 36)

    def test_the_jet_law_on_the_24_with_jets(self):
        n = 0
        for order, ell in JET_ORDERS.items():
            law = JetLaw(order, ell)
            for kind in ('probe', 'apply'):
                for name, base, direction, f in forwards_and_tangents(kind, order):
                    s = self.sample(kind, order)
                    b = self.frame if base == 'frame' else self.x.data
                    p = {'coordinates': self.coordinates, 'core': self.core, None: None}[direction]
                    with self.subTest(order=order, kind=kind, function=name):
                        with safety.unsafe():
                            assert_law(self, f, (b, s, p), (b, law.inputs(s), p), law.P, rtol=1e-11)
                    n += 1
        self.assertEqual(n, 2 * 24)


class TestTheDenseFunctions(Fixture):
    """``dense_*``: ``E x inputs -> Y*``, linear in ``E``."""

    def test_the_input_law(self):
        T = self.x.to_dense()
        for kind in KINDS:
            order = () if kind == 'entries' else (1,)
            s = self.sample(kind, order)
            f = (lambda T, s: bentries.dense_entries(T, s)) if kind == 'entries' else \
                (lambda T, s, kind=kind: getattr(BACKEND[kind], 'dense_%s' % kind)(T, s, order))
            moved_s = s if kind == 'entries' else self.law.inputs(s)
            with self.subTest(kind=kind):
                assert_law(self, f, (T, s), (self.law.dense(T), moved_s), self.measurement(kind, s), rtol=1e-12)

    def test_the_jet_law(self):
        T = self.x.to_dense()
        for (order, ell), kind in itertools.product(JET_ORDERS.items(), ('probe', 'apply')):
            law = JetLaw(order, ell)
            s = self.sample(kind, order)
            f = lambda s, kind=kind, order=order: getattr(BACKEND[kind], 'dense_%s' % kind)(T, s, order)
            with self.subTest(kind=kind, order=order):
                assert_law(self, f, (s,), (law.inputs(s),), law.P, rtol=1e-12)


def misfit_by_the_metric(kind, order, block, r):
    """``<r, M r>`` with ``M`` the kind's metric of the block weight (no full weight)."""
    metric = jets.probe_data_metric if kind == 'probe' else jets.apply_data_metric
    c = metric(order, r, block, None)
    return sum(float(np.sum(np.asarray(u) * np.asarray(v))) for u, v in (zip(r, c) if kind == 'probe' else [(r, c)]))


def misfit_by_hand(kind, block, r):
    """``sum_k block[k]**2 * sum(r[k]**2)`` by a loop over the blocks (probe: mode ``i``, slot ``k``; apply: slot
    ``k``): no library code."""
    total = 0.0
    for i, r_i in enumerate(list(r) if kind == 'probe' else [r]):
        b_i = np.asarray(block)[i] if kind == 'probe' else np.asarray(block)
        for k in np.ndindex(*b_i.shape):
            total += float(b_i[k]) ** 2 * float(np.sum(np.asarray(r_i)[k] ** 2))
    return total


class TestTheHelpers(Fixture):

    def test_affine_jet_is_the_jet_law(self):
        """``s_j -> ell_j s_j`` scales direction ``j`` by ``ell_j``: the line's jet moves by ``P``; and ``V_i`` in,
        ``P_in_i (x) V_i`` out under the input law."""
        law = JetLaw((1, 1), (0.7, 1.9))
        ww, pp, qq = ([self.rng.standard_normal(W + (n,)) for n in SHAPE] for _ in range(3))
        assert_law(self, lambda p, q: jets.affine_jet(ww, p, q), (pp, qq),
                   ([0.7 * v for v in pp], [1.9 * v for v in qq]), law.inputs, rtol=0.0)
        assert_law(self, lambda w, p: jets.affine_jet(w, p), (ww, pp), (self.law.inputs(ww), self.law.inputs(pp)),
                   self.law.inputs, rtol=1e-15)

    def test_the_taylor_converters(self):
        """Each moves ``P`` to ``P`` (and ``P*`` to ``P*``) under the jet law and ``V_i*`` to ``V_i*`` under the input
        law; and the pairing of ``Y`` with ``Y*`` is kept when a ``Y*`` element converts one way and a ``Y`` element
        the other (the contragredient of the signature comments)."""
        for kind, (order, ell) in itertools.product(('probe', 'apply'), FACTORIAL_ORDERS.items()):
            law, F = JetLaw(order, ell), box(order)
            shapes = [F + W + (n,) for n in SHAPE] if kind == 'probe' else [F + W]
            pick = (lambda a: a) if kind == 'probe' else (lambda a: a[0])
            r, c = pick([self.rng.standard_normal(s) for s in shapes]), pick([self.rng.standard_normal(s) for s in shapes])
            to_t = lambda v: TO_TAYLOR[kind](order, v)
            to_d = lambda v: TO_DERIVATIVES[kind](order, v)
            with self.subTest(kind=kind, order=order):
                for convert in (to_t, to_d):
                    assert_law(self, convert, (r,), (law.P(r),), law.P, rtol=1e-14)
                    assert_law(self, convert, (r,), (law.P_star(r),), law.P_star, rtol=1e-14)
                    if kind == 'probe':
                        assert_law(self, convert, (r,), (self.law.V_star(r),), self.law.V_star, rtol=1e-14)
                pair = lambda a, b: sum(float(np.sum(np.asarray(u) * np.asarray(v)))
                                        for u, v in zip(*(([a], [b]) if kind == 'apply' else (a, b))))
                # r Taylor -> derivative (Y*); c derivative -> Taylor (Y): <c_t, r_t> = <c_d, r_d>
                self.assertAlmostEqual(pair(to_d(c), r), pair(c, to_d(r)), places=12)
                # c Taylor -> derivative by the *_derivatives_to_taylor (Y): <c_d, r_d> = <c_t, r_t>
                self.assertAlmostEqual(pair(to_t(c), to_d(r)), pair(c, r), places=12)
                self.assertGreater(abs(pair(to_t(c), r) - pair(c, r)), 1e-3)          # the wrong way is not

    def test_the_block_weight_converter_and_the_prepare_functions(self):
        """The block weight chosen for derivatives moves by ``P*`` under ``derivative_block_weight_to_taylor`` (its jet
        axes after the mode axis for probe); the misfit of the Taylor block weight on Taylor residuals, through the
        kind's metric, is the derivative block weight's on derivative residuals, summed by hand; and
        ``prepare_{probe,apply}_derivative_data`` moves ``y`` and the validation data by ``P``, the block weight by
        ``P*``."""
        for kind, (order, ell) in itertools.product(('probe', 'apply'), FACTORIAL_ORDERS.items()):
            law, F = JetLaw(order, ell), box(order)
            lead = 1 if kind == 'probe' else 0
            shapes = [F + W + (n,) for n in SHAPE] if kind == 'probe' else [F + W]
            pick = (lambda a: a) if kind == 'probe' else (lambda a: a[0])
            y, y_val, r = (pick([self.rng.standard_normal(s) for s in shapes]) for _ in range(3))
            block = 0.5 + self.rng.random(((len(SHAPE),) if kind == 'probe' else ()) + F)
            convert = lambda b: jets.derivative_block_weight_to_taylor(order, b)
            with self.subTest(kind=kind, order=order):
                assert_law(self, convert, (block,), (law.P_star(block, lead=lead),), lambda b: law.P_star(b, lead=lead),
                           rtol=1e-14)
                r_d = TO_DERIVATIVES[kind](order, r)
                self.assertAlmostEqual(misfit_by_the_metric(kind, order, convert(block), r),
                                       misfit_by_hand(kind, block, r_d), places=10)
                prepare = jets.prepare_probe_derivative_data if kind == 'probe' else jets.prepare_apply_derivative_data
                f = lambda y, b, v: prepare(order, y, b, v)
                assert_law(self, f, (y, block, y_val), (law.P(y), law.P_star(block, lead=lead), law.P(y_val)),
                           lambda out: (law.P(out[0]), law.P_star(out[1], lead=lead), law.P(out[2])), rtol=1e-14)

    def test_block_norms_equalizing_and_the_recipe(self):
        """``probe_`` and ``apply_data_block_norms``: ``P`` per block; ``equalizing_weight``: ``P`` per block to ``P*``
        per block (no block at the floor); so the recipe's block weight moves by ``P*`` and the misfit ``<r, M r>``
        (through the kind's metric, and equal to its sum by hand) is invariant."""
        for kind, (order, ell) in itertools.product(('probe', 'apply'), JET_ORDERS.items()):
            law, F = JetLaw(order, ell), box(order)
            lead = 1 if kind == 'probe' else 0
            shapes = [F + W + (n,) for n in SHAPE] if kind == 'probe' else [F + W]
            pick = (lambda a: a) if kind == 'probe' else (lambda a: a[0])
            y, r = (pick([self.rng.standard_normal(s) for s in shapes]) for _ in range(2))
            norms = lambda y: BLOCK_NORMS[kind](order, y)
            equalize = lambda b: prep.equalizing_weight(b, floor=1e-12)
            recipe = lambda y: equalize(norms(y))                       # a block weight, passed as it is
            with self.subTest(kind=kind, order=order):
                assert_law(self, norms, (y,), (law.P(y),), lambda b: law.P(b, lead=lead), rtol=1e-14)
                b = norms(y)
                assert_law(self, equalize, (b,), (law.P(b, lead=lead),), lambda w: law.P_star(w, lead=lead),
                           rtol=1e-14)
                assert_law(self, recipe, (y,), (law.P(y),), lambda w: law.P_star(w, lead=lead), rtol=1e-14)
                misfit = lambda y, r: misfit_by_the_metric(kind, order, recipe(y), r)
                self.assertAlmostEqual(misfit(y, r), misfit_by_hand(kind, recipe(y), r), places=10)
                self.assertLessEqual(law_error(misfit, (y, r), (law.P(y), law.P(r)), lambda f: f), 1e-13)


class TestTheOracle(Fixture):
    """The oracle's outputs on a drawn batch, each by its type: ``r``, ``Jp`` in ``Y*``; ``g``,
    ``JtJp``, ``Kp`` in ``X*`` (the ``V`` / ``D`` / ``B`` blocks by ``Delta_i``, the TT blocks fixed); ``f``,
    ``Jp_norm_sq``, ``f_resolution``, ``r_block_norm_sq``, ``y_block_norm_sq`` in ``R`` (invariant)."""

    WANT = ('f', 'g', 'JtJp', 'Jp_norm_sq', 'Kp', 'Jp', 'r', 'r_block_norm_sq', 'y_block_norm_sq', 'f_resolution')
    INDICES = np.array([0, 2, 3])

    def data(self, kind, order, Wn):
        F = box(order)
        shapes = [F + Wn + (n,) for n in SHAPE] if kind == 'probe' else [(F + Wn) if kind == 'apply' else Wn]
        y = [self.rng.standard_normal(s) for s in shapes]
        weight = [0.5 + self.rng.random(s) for s in shapes]          # per entry: a full edge for probe
        return (y, weight) if kind == 'probe' else (y[0], weight[0])

    def query(self, kind, order, base, centers, sample, y, weight, directions):
        drawn = batch_of(bfit, kind, order, sample, y, full_weight=weight).take(self.INDICES)
        values, _ = bfit.fit_variables(base, drawn, self.WANT, bfit.Plan(), **directions, centers=centers)
        return values

    def full_sample(self, kind, order):
        """The batch's sample before the draw, ``W = (6,)``."""
        if kind == 'entries':
            return tuple(self.rng.integers(0, n, size=(6,)) for n in SHAPE)
        return [self.rng.standard_normal((2,) * len(order) + (6,) + (n,)) for n in SHAPE]

    def directions(self, base_name):
        dot = (tuple(self.rng.standard_normal(D.shape) for D in self.frame[0]),
               tuple(self.rng.standard_normal(L.shape) for L in self.frame[2])) if base_name == 'frame' else self.core
        if base_name == 'frame':
            return dict(coordinates=self.coordinates, core_directions=dot)
        return dict(core_directions=dot)

    @staticmethod
    def moved_directions(law, directions):
        out = {}
        for key, value in directions.items():
            out[key] = law.coordinates(value) if key == 'coordinates' else law.tucker(value)
        return out

    def test_the_input_law(self):
        law, blocks = self.law, lambda pair: (self.law.tucker_dual(pair[0]), tuple(pair[1]))
        for kind, base_name in itertools.product(KINDS, ('frame', 'point')):
            order = () if kind == 'entries' else (2,)
            sample = self.full_sample(kind, order)
            y, weight = self.data(kind, order, (6,))
            base = self.frame if base_name == 'frame' else self.x.data
            moved_base = law.frame(base) if base_name == 'frame' else law.tucker(base)
            centers = self.centers if base_name == 'frame' else None
            moved_centers = law.coordinates(centers) if base_name == 'frame' else None
            directions = self.directions(base_name)
            drawn_index = None if kind != 'entries' else tuple(m[self.INDICES] for m in sample)
            meas = self.measurement(kind, drawn_index)
            dual = law.V if kind == 'probe' else ((lambda c: c) if kind == 'apply' else
                                                   (lambda c: law.entries_dual(c, sample)))
            moved_y = law.V_star(y) if kind == 'probe' else (y if kind == 'apply' else law.entries(y, sample))
            moved_weight = dual(weight)

            def move_out(out):
                f, g, JtJp, Jp_norm_sq, Kp, Jp, r, rb, yb, fres = out
                return f, blocks(g), blocks(JtJp), Jp_norm_sq, blocks(Kp), meas(Jp), meas(r), rb, yb, fres
            with self.subTest(kind=kind, base=base_name):
                with safety.unsafe():
                    assert_law(self, lambda b, c, s, y, w, dd: self.query(kind, order, b, c, s, y, w, dd),
                               (base, centers, sample, y, weight, directions),
                               (moved_base, moved_centers, sample if kind == 'entries' else law.inputs(sample), moved_y, moved_weight,
                                self.moved_directions(law, directions)), move_out, rtol=1e-11)

    def test_the_jet_law(self):
        for (order, ell), kind, base_name in itertools.product(JET_ORDERS.items(), ('probe', 'apply'),
                                                               ('frame', 'point')):
            law = JetLaw(order, ell)
            sample = self.full_sample(kind, order)
            y, weight = self.data(kind, order, (6,))
            base = self.frame if base_name == 'frame' else self.x.data
            centers = self.centers if base_name == 'frame' else None
            directions = self.directions(base_name)

            def move_out(out):
                f, g, JtJp, Jp_norm_sq, Kp, Jp, r, rb, yb, fres = out
                return f, g, JtJp, Jp_norm_sq, Kp, law.P(Jp), law.P(r), rb, yb, fres
            with self.subTest(kind=kind, order=order, base=base_name):
                assert_law(self, lambda s, y, w: self.query(kind, order, base, centers, s, y, w, directions),
                           (sample, y, weight), (law.inputs(sample), law.P(y), law.P_star(weight)), move_out,
                           rtol=1e-11)


def type_column():
    """The engine's variable table, read from the module docstring: ``{name: (index, size, type)}``."""
    lines = sv.__doc__.splitlines()
    start = next(n for n, line in enumerate(lines) if line.startswith('| Variable | Index | Jet sizes | Size | Type |'))
    out = {}
    for line in lines[start + 2:]:
        if not line.startswith('|'):
            break
        name, index, _, size, kind = [cell.strip() for cell in line.strip().strip('|').split('|')]
        variable = re.findall(r'`([^`]+)`', name)[0]
        if variable in out:
            raise AssertionError('the engine\'s variable table has two rows for %s' % variable)
        out[variable] = (index, size, kind)
    return out


class TestTheEngineTypeColumn(Fixture):
    """The last column of the engine's variable table, name by name: under the jet law a ``P`` slot ``k`` scales as
    ``ell^k``, a flipped one (``Y flipped``, ``P* flipped``) as ``ell^-(n-k)``, a block (``X*``) not at all; under the
    input law the edge variables (``P``, ``P* flipped``) are fixed, ``Y*`` moves as a measurement, ``Y flipped`` as an
    element of ``Y`` and an ``X*`` block on the mode axis (size ``(., N_i)``) by ``Delta_i``. On probe and apply (an
    entries index does not move with the input law, so its edge variables do: the column's types are kind-free, its
    input law is not), on a manifold frame and on a corewise point."""

    VOCABULARY = {'P', 'Y*', 'Y flipped', 'P* flipped', 'X*'}

    def test_the_column_is_complete_and_its_vocabulary(self):
        column = type_column()
        self.assertEqual(set(column), set(sv._SHAPES))
        for name, (index, size, kind) in column.items():
            with self.subTest(name=name):
                self.assertIn(kind, self.VOCABULARY)
                self.assertEqual(index == 'mode', kind in ('Y*', 'Y flipped'))      # the data space is on the modes
                self.assertEqual(size.startswith('('), kind == 'X*')                  # a block has a core's shape
                flipped = ('tilde' in name or name == 'JtJp_seed') and kind != 'X*'        # a tilde, or the seed
                self.assertEqual(flipped, kind.endswith('flipped'))

    def engine(self, kind, base_name, order, names):
        directions = dict(coordinates=self.coordinates,
                          core_directions=(tuple(self.rng.standard_normal(D.shape) for D in self.frame[0]),
                                           tuple(self.rng.standard_normal(L.shape) for L in self.frame[2]))) \
            if base_name == 'frame' else dict(core_directions=self.core)

        def run(base, centers, sample, y, weight, dd):
            return sv.sampling_variables(kind, base, sample, names, order=order, y=y, full_weight=weight, **dd,
                                         centers=centers)
        return run, directions

    def public(self, kind, base_name):
        graph = sv._GRAPHS[kind, '_manifold' if base_name == 'frame' else '_corewise']
        column = type_column()
        return tuple(n for n in sv._public(graph) if n in column)

    def test_the_jet_law(self):
        column = type_column()
        for (order, ell), kind, base_name in itertools.product(JET_ORDERS.items(), ('probe', 'apply'),
                                                               ('frame', 'point')):
            law, F = JetLaw(order, ell), box(order)
            names = self.public(kind, base_name)
            run, dd = self.engine(kind, base_name, order, names)
            sample = self.sample(kind, order)
            y = [self.rng.standard_normal(F + W + (n,)) for n in SHAPE] if kind == 'probe' else \
                self.rng.standard_normal(F + W)
            weight = jax_free_like(self.rng, y)
            base = self.frame if base_name == 'frame' else self.x.data
            centers = self.centers if base_name == 'frame' else None
            out = run(base, centers, sample, y, weight, dd)
            moved = run(base, centers, law.inputs(sample), law.P(y), law.P_star(weight), dd)
            mover = {'P': law.P, 'Y*': law.P, 'Y flipped': law.P_star_flipped, 'P* flipped': law.P_star_flipped,
                     'X*': lambda v: v}
            for name, a, b in zip(names, out, moved):
                with self.subTest(kind=kind, order=order, base=base_name, name=name, type=column[name][2]):
                    self.assertLessEqual(law_error(lambda v: v, (a,), (b,), mover[column[name][2]]), 1e-11)

    def test_the_input_law(self):
        column, law = type_column(), self.law
        for order, kind, base_name in itertools.product(((), (2,)), ('probe', 'apply'), ('frame', 'point')):
            F = box(order)
            names = self.public(kind, base_name)
            run, dd = self.engine(kind, base_name, order, names)
            sample = self.sample(kind, order)
            y = [self.rng.standard_normal(F + W + (n,)) for n in SHAPE] if kind == 'probe' else \
                self.rng.standard_normal(F + W)
            weight = jax_free_like(self.rng, y)
            meas = law.V_star if kind == 'probe' else (lambda v: v)
            dual = law.V if kind == 'probe' else (lambda v: v)
            base = self.frame if base_name == 'frame' else self.x.data
            moved_base = law.frame(base) if base_name == 'frame' else law.tucker(base)
            moved_dd = TestTheOracle.moved_directions(law, dd)
            centers = self.centers if base_name == 'frame' else None
            moved_centers = law.coordinates(centers) if base_name == 'frame' else None
            out = run(base, centers, sample, y, weight, dd)
            moved = run(moved_base, moved_centers, law.inputs(sample), meas(y), dual(weight), moved_dd)
            for name, a, b in zip(names, out, moved):
                index, size, kind_of = column[name]
                mover = {'P': lambda v: v, 'P* flipped': lambda v: v, 'Y*': meas, 'Y flipped': dual,
                         'X*': law.tucker_dual if size.endswith('N_i)') else (lambda v: v)}[kind_of]
                with self.subTest(kind=kind, order=order, base=base_name, name=name, type=kind_of):
                    self.assertLessEqual(law_error(lambda v: v, (a,), (b,), mover), 1e-11)

    def test_the_outputs_named_in_the_prose(self):
        """``f``, ``Jp_norm_sq``, ``r_block_norm_sq`` (``R``) and ``g``, ``JtJp``, ``Kp`` (pairs of ``X*`` blocks),
        typed in the prose after the table, under the jet law."""
        names = ('f', 'Jp_norm_sq', 'r_block_norm_sq', 'g', 'JtJp', 'Kp')
        for (order, ell), kind in itertools.product(JET_ORDERS.items(), ('probe', 'apply')):
            law, F = JetLaw(order, ell), box(order)
            run, dd = self.engine(kind, 'point', order, names)
            sample = self.sample(kind, order)
            y = [self.rng.standard_normal(F + W + (n,)) for n in SHAPE] if kind == 'probe' else \
                self.rng.standard_normal(F + W)
            weight = jax_free_like(self.rng, y)
            with self.subTest(kind=kind, order=order):
                assert_law(self, lambda s, y, w: run(self.x.data, None, s, y, w, dd), (sample, y, weight),
                           (law.inputs(sample), law.P(y), law.P_star(weight)), lambda v: v, rtol=1e-11)


class TestTheLegs(unittest.TestCase):
    """The legs declared in the engine module: ``(edge, offset, basis, sign)`` per axis of a core, and the rule that
    gives a variable's leg from its name. A wrong sign fails each of the first three tests: they are independent."""

    D_SITES = 4
    DOCS_PAGE = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, 'docs', 'sampling_variables.md')

    def setUp(self):
        np.random.seed(0)
        self.rng = np.random.default_rng(0)

    # ---- 1. the hole: a frame core is orthonormal from its '+' legs to its '-' leg --------------------------------

    def test_a_frame_core_is_orthonormal_from_its_plus_legs_to_its_minus_leg(self):
        """On the library's own frame, with the declared ``-`` axis as the output ``M M^T = I``, and with any other
        axis as the output it is not. Every site, the end cores included."""
        x = t3_constructors.t3_corewise_randn((7, 8, 9, 6, 7), (3, 4, 3, 4, 3), (2, 3, 5, 4, 3, 2))
        (D, U, L, R), _ = fv_conversions.t3_orthogonal_representations(x)
        d = len(D)

        def error(core, out_axis):
            M = np.moveaxis(core, out_axis, 0).reshape(core.shape[out_axis], -1)
            return np.abs(M @ M.T - np.eye(M.shape[0])).max()

        for name, store in (('D', D), ('U', U), ('L', L), ('R', R)):
            (minus,) = [axis for axis, leg in enumerate(sv._CORE_LEGS[name]) if leg[3] == '-']
            for i in range(d):
                with self.subTest(core=name, site=i):
                    self.assertLess(error(store[i], minus), 1e-12)
                    if min(store[i].shape) > 1:                     # a leg of size 1 makes the question empty
                        for other in set(range(store[i].ndim)) - {minus}:
                            self.assertGreater(error(store[i], other), 1e-2)

    # ---- 2. the holes: every edge of every complete network joins a '-' with a '+' in one basis -------------------

    def networks(self):
        """The base point, and the ``2d`` terms of a tangent: ``(the TT core at each site, the Tucker core at each)``."""
        d = self.D_SITES
        yield ['L'] * d, ['D'] * d
        for j in range(d):
            yield ['L'] * j + ['H'] + ['R'] * (d - j - 1), ['D'] * d                              # H[j] in the TT hole
            yield ['L'] * j + ['U'] + ['R'] * (d - j - 1), ['D'] * j + ['V'] + ['D'] * (d - j - 1)  # V[j] under U[j]

    def mismatched_edges(self, legs):
        """The internal edges, over every network, whose two ends are not one basis with opposite signs."""
        d, bad = self.D_SITES, []
        for tt_cores, tucker_cores in self.networks():
            ends = {}
            for i in range(d):
                for edge, offset, basis, sign in legs[tt_cores[i]] + legs[tucker_cores[i]]:
                    ends.setdefault((edge, i + offset), []).append((basis, sign))
            for edge, pair in ends.items():
                if edge[0] == 'mode' or edge in (('bond', 0), ('bond', d)):     # the exterior: closed by w, by ones
                    continue
                if len(pair) != 2 or pair[0][0] != pair[1][0] or pair[0][1] == pair[1][1]:
                    bad.append((tt_cores, tucker_cores, edge, pair))
        return bad

    def test_every_edge_of_every_network_joins_a_minus_with_a_plus(self):
        self.assertEqual(self.mismatched_edges(sv._CORE_LEGS), [])
        for core in ('D', 'U', 'L', 'R', 'V', 'H'):                 # and one flipped sign anywhere is seen
            for axis, (edge, offset, basis, sign) in enumerate(sv._CORE_LEGS[core]):
                if edge == 'mode':
                    continue
                legs = dict(sv._CORE_LEGS)
                legs[core] = tuple((edge, offset, basis, '+' if sign == '-' else '-') if k == axis else leg
                                   for k, leg in enumerate(legs[core]))
                with self.subTest(flipped=(core, axis)):
                    self.assertNotEqual(self.mismatched_edges(legs), [])

    # ---- 3. the law: change the basis of every internal edge; each leg moves as its sign says ----------------------

    N, nD, nU = (5, 6, 7, 4), (2, 3, 2, 3), (3, 2, 4, 2)            # every size different, tails included
    rL, rR = (2, 3, 4, 3, 2), (3, 2, 5, 2, 3)

    def bases(self):
        """An invertible matrix for every internal edge and basis; the end bonds (closed by ones) and the mode edges
        (the input law's, tested above) are left alone."""
        d = self.D_SITES
        invertible = lambda n: np.eye(n) + 0.4 * self.rng.standard_normal((n, n))
        G = {}
        for i in range(d + 1):
            G['bond', i, 'L'] = invertible(self.rL[i]) if 0 < i < d else np.eye(self.rL[i])
            G['bond', i, 'R'] = invertible(self.rR[i]) if 0 < i < d else np.eye(self.rR[i])
        for i in range(d):
            G['tucker', i, 'D'], G['tucker', i, 'U'] = invertible(self.nD[i]), invertible(self.nU[i])
            G['mode', i, 'N'] = np.eye(self.N[i])
        return G

    @staticmethod
    def moved(array, legs, i, G):
        """``array`` at site ``i`` with ``legs`` on its last axes: a plain leg (``-``) by ``G``, a dual one by ``G^-T``.
        The end bonds are not moved (`bases`), so their basis is not read: the base point's chains end on bond ``d``
        in ``R`` where their declared leg says ``L``."""
        first = array.ndim - len(legs)
        d = max(index for edge, index, _ in G if edge == 'bond')
        for k, (edge, offset, basis, sign) in enumerate(legs):
            if edge == 'bond' and i + offset in (0, d):
                continue
            g = G[edge, i + offset if edge == 'bond' else i, basis]
            g = g if sign == '-' else np.linalg.inv(g).T
            array = np.moveaxis(np.tensordot(g, array, axes=(1, first + k)), 0, first + k)
        return array

    def moved_store(self, store, core, G):
        return tuple(self.moved(a, sv._CORE_LEGS[core], i, G) for i, a in enumerate(store))

    def assert_moves_as_declared(self, name, before, after, G, corewise):
        """An engine variable ``name``, computed before and after the change of basis."""
        blocks = {'g': ('V_tilde', 'H_tilde'), 'JtJp': ('V_tilde', 'H_tilde'), 'Kp': ('V_tilde_dot', 'H_tilde_dot')}
        if name in blocks:
            for block, b, a in zip(blocks[name], before, after):
                self.assert_moves_as_declared(block, b, a, G, corewise)
            return
        for i in range(len(before)):
            if sv._base(name) in sv._BLOCK_CORES:
                predicted = self.moved(before[i], sv._block_legs(name, corewise), i, G)
            else:
                edge, basis, sign = sv._leg(name, corewise)
                at = sv._BOND_OFFSET.get(sv._letter(name), 0)        # nu[i] is on bond i + 1
                predicted = self.moved(before[i], ((edge, at, basis, sign),), i, G)
            self.assertLess(_rel(predicted, after[i]), 1e-11, (name, i))

    def test_every_variable_moves_as_its_leg_says(self):
        """Every variable the engine computes, on a manifold frame (with the direction in each of its two forms) and
        on a corewise point, for probe and apply. The outputs ``z``, ``r`` and ``Jp`` have only mode legs, which are
        not moved, so they must not change; nor does the dense tangent."""
        d, r = self.D_SITES, self.rng.standard_normal
        frame = (tuple(r((self.nD[i], self.N[i])) for i in range(d)),
                 tuple(r((self.rL[i], self.nU[i], self.rR[i + 1])) for i in range(d)),
                 tuple(r((self.rL[i], self.nD[i], self.rL[i + 1])) for i in range(d)),
                 tuple(r((self.rR[i], self.nD[i], self.rR[i + 1])) for i in range(d)))
        V = tuple(r((self.nU[i], self.N[i])) for i in range(d))
        H = tuple(r((self.rL[i], self.nD[i], self.rR[i + 1])) for i in range(d))
        D_dot, L_dot = tuple(r(a.shape) for a in frame[0]), tuple(r(a.shape) for a in frame[2])
        Vc, Hc = tuple(r(a.shape) for a in V), tuple(r(a.shape) for a in H)              # the centers: in the holes
        G_dot = L_dot[:-1] + (r(Hc[-1].shape),)                     # a direction of the point's cores G
        ww = [r((6, n)) for n in self.N]
        G = self.bases()
        frame2 = tuple(self.moved_store(store, core, G) for store, core in zip(frame, 'DULR'))
        V2, H2 = self.moved_store(V, 'V', G), self.moved_store(H, 'H', G)
        centers, centers2 = (Vc, Hc), (self.moved_store(Vc, 'Vc', G), self.moved_store(Hc, 'Hc', G))
        D_dot2, L_dot2 = self.moved_store(D_dot, 'D', G), self.moved_store(L_dot, 'L', G)
        G_dot2 = tuple(self.moved(a, sv._CORE_LEGS['G_dot' if i < d - 1 else 'Hc'], i, G) for i, a in enumerate(G_dot))
        self.assertLess(_rel(tv_operations.tv_to_dense(frame2, (V2, H2)), tv_operations.tv_to_dense(frame, (V, H))), 1e-11)

        scalars = {'f', 'r_block_norm_sq', 'Jp_norm_sq', 'y_norm_sq', 'y_block_norm_sq'}
        cases = (('_manifold', frame, frame2, dict(coordinates=(V, H), centers=centers),
                  dict(coordinates=(V2, H2), centers=centers2)),
                 ('_manifold', frame, frame2, dict(core_directions=(D_dot, G_dot), centers=centers),
                  dict(core_directions=(D_dot2, G_dot2), centers=centers2)),
                 ('_corewise', (frame[0], frame[2]), (frame2[0], frame2[2]),
                  dict(core_directions=(D_dot, L_dot)), dict(core_directions=(D_dot2, L_dot2))))
        seen = set()
        for kind in ('probe', 'apply'):
            y = [r((6, n)) for n in self.N] if kind == 'probe' else r((6,))
            for call, point, point2, direction, direction2 in cases:
                graph = sv._GRAPHS[kind, call]
                given = {'y', call} | set(direction)
                names = tuple(rule.name for rule in graph
                              if not rule.name.startswith('_') and rule.name not in scalars and rule.needs <= given)
                names = tuple(dict.fromkeys(names))
                before = sv.sampling_variables(kind, point, ww, names, y=y, **direction)
                after = sv.sampling_variables(kind, point2, ww, names, y=y, **direction2)
                for name, b, a in zip(names, before, after):
                    with self.subTest(kind=kind, call=call, direction=tuple(direction), name=name):
                        if kind == 'apply' and name in sv._MODE_SIGNS:              # no mode edge: one array, unmoved
                            self.assertLess(_rel(a, b), 1e-11)
                        else:
                            self.assert_moves_as_declared(name, b, a, G, corewise=(call == '_corewise'))
                        seen.add((call, name))
        every = {(call, name) for (kind, call), graph in sv._GRAPHS.items() if kind != 'entries'
                 for name in sv._public(graph) if name not in scalars}
        self.assertEqual(seen, every)                               # no public variable of probe or apply was skipped

    # ---- 4. the two tables of the engine agree ---------------------------------------------------------------------

    def test_the_legs_agree_with_the_shape_table(self):
        """The basis of a variable's leg is the basis its size is declared in: ``rL`` on a bond in ``L``, and so on."""
        size_of = {('bond', 'L'): 'rL', ('bond', 'R'): 'rR', ('tucker', 'D'): 'nD', ('tucker', 'U'): 'nU', ('mode', 'N'): 'N'}
        point_chains = {'nu_L', 'nu_L_dot', 'mu_dot', 'nu_L_tilde', 'mu_tilde_dot', 'nu_L_tilde_dot'}   # G's bonds:
                                                                        # L's, but R at bond d (an end bond)
        index_of = {'bond': 'bond', 'tucker': 'site', 'mode': 'mode'}
        corewise_only = set(sv._MANIFOLD_NAME) - set(sv._public(sv._PROBE_GRAPH))
        for name, (index, _, size) in sv._SHAPES.items():
            with self.subTest(name=name):
                if sv._base(name) in sv._BLOCK_CORES:
                    self.assertEqual(len(sv._block_legs(name)), {'V': 2, 'VD': 2, 'H': 3, 'HG': 3}[size])
                    continue
                edge, basis, _ = sv._leg(name, corewise=name.lstrip('_').replace('_top', '') in corewise_only)
                expected = 'rG' if name in point_chains else size_of[edge, basis]
                self.assertEqual((index_of[edge], expected), (index, size))

    # ---- 5. the docs page states these legs -------------------------------------------------------------------------

    def docs_table(self, header):
        lines = open(self.DOCS_PAGE, encoding='utf-8').read().splitlines()
        start = next(n for n, line in enumerate(lines) if line.startswith(header))
        rows = []
        for line in lines[start + 2:]:
            if not line.startswith('|'):
                break
            rows.append([cell.strip() for cell in line.strip().strip('|').split('|')])
        return rows

    LEG = re.compile(r"(bond `i(\+1)?`|bond|Tucker edge|mode edge)(?: in `([LRDU])`)?, `([+-])`")

    def docs_leg(self, text):
        (where, plus_one, basis, sign), = self.LEG.findall(text)
        edge = {'b': 'bond', 'T': 'tucker', 'm': 'mode'}[where[0]]
        return edge, 1 if plus_one else 0, basis or 'N', sign

    def test_the_docs_page_states_these_legs(self):
        cores = {}
        for names, legs in self.docs_table('| Core | Legs, in the order of its axes |'):
            for name in re.findall(r'`([A-Za-z_]+)\[i\]`', names):
                cores[name] = tuple(self.docs_leg(part) for part in legs.split(';'))
        self.assertEqual(cores, {name: sv._CORE_LEGS[name] for name in ('D', 'U', 'L', 'R', 'V', 'Vc', 'H', 'Hc')})

        blocks = {re.findall(r'`([^`]+)`', block)[0]: re.findall(r'`([^`]+)`', core)[0]
                  for block, core in self.docs_table('| Block | Its core |')}
        self.assertEqual(blocks, sv._BLOCK_CORES)

        stated = {}
        for leg, names in self.docs_table('| Leg | Variables |'):
            edge, _, basis, sign = self.docs_leg(leg)
            for name in re.findall(r'`([^`]+)`', names):
                self.assertNotIn(name, stated)
                stated[name] = (edge, basis, sign)
        on_an_edge = {name for name in sv._public(sv._PROBE_GRAPH) if sv._letter(name) in sv._USUAL_BASIS}
        self.assertEqual(set(stated), on_an_edge | set(sv._MODE_SIGNS))
        for name, leg in stated.items():
            with self.subTest(name=name):
                self.assertEqual(leg, sv._leg(name))

        words = {re.findall(r'`([^`]+)`', row[0])[0] for row in self.docs_table('| Type | Which variables | What it is |')}
        self.assertEqual(words, TestTheEngineTypeColumn.VOCABULARY)


def jax_free_like(rng, y):
    """A positive weight per entry, of ``y``'s structure."""
    if isinstance(y, (list, tuple)):
        return [0.5 + rng.random(np.shape(a)) for a in y]
    return 0.5 + rng.random(np.shape(y))


def _rel(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-300))


if __name__ == '__main__':
    unittest.main()
