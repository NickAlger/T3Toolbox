# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""Tests for the padded start: its working-rank rule and its optimizer seam (the aligned-padded-frame plan's T19 and
T14).

T19: ``ranks.oversampled_ranks``, the one home of the working-rank rule ("``+p`` on every Tucker rank and interior
bond, structurally minimal, never below the input"), on integer sequences (Python-int tuples out) and on
per-stack-element ``(d,)+C`` / ``(d+1,)+C`` rank arrays (each element its own sequence call).

T14, the seam (both layers unless stated):

- **(a)** ``require_frame_structure`` through ``local_model(base_point=)``: one rejection per family with every
  other byte identical (each ragged store's shapes; each uniform coordinate-mask family; each boundary entry;
  ``shape``; a padded width); it accepts ``geom.base_point(x)`` and the aligned frame; a geometry without the member
  raises.
- **(b)** ``newton_cg(padded_from=)`` is ``newton_cg(start_base_point=padded_start(...)[:2])``.
- **(c)** The G-bit: without a new keyword the ``stats`` keys and history keys are unchanged; the new keys only with
  the new keywords. (The before/after equality of a seeded run is recorded in the N7 handoff.)
- **(d)** ``'cone'``: deterministic; independent of ``x0``'s values; ``cone_max_passes=0`` equals ``'zero'``;
  ``padded_max_passes=0`` starts from the hint-free padded frame with no projection; zero passes with an unread
  option raises (newton_cg, gradient_descent, padded_start, one option at a time; the seed allowed); the structural
  errors (both keywords, a group's option without its group, ``cone_*`` with ``g0norm_newton``, corewise, a
  geometry without the member, a vanishing explicit cone); ``'cone'`` with ``g0norm_newton`` runs no loop;
  ``gradient_descent``'s cone.
- **(e)** ``padded_start`` on ``probe_derivatives`` at d = 4: the uniform loop against the ragged one, pass by pass.
- **(f)** A shared problem, both layers: one pass against the dense oracle with the TIED tangent projection, from
  each layer's own old frame and start (they differ in span at a shared point: a basis choice at singular-value
  ties).
- **(g1)** At a full-rank point and a gauge-rotated frame of it, the exact model passes the FD criterion and matches
  the default frame's quadratic; **(g2)** exact Newton from a padded start is finite and descends.
- **(h)** A rank-0 and a partially-zero-rank ``padded_from`` through the members give the empty frame's start; a
  stack mixing zero and nonzero old points raises.

(T14 (i), the uniform ``use_jit`` paths, is in ``tests/test_dispatch.py``, where x64 is on.) numpy-only.

P16 part 1 (``TestThePaddedFrameCenters``): both members return the aligned frame's centers, the old point's zero-padded
(zeros from the zero tensor): consistent with the frame to rounding (``fv_centers_consistency_residual`` and its uniform
twin) with zero, one and the default passes; the probe ``z`` read through them equals ``dense_probe`` of ``x0``; the
uniform helper ignores garbage in the old centers' padding; and zero-padding at the trailing slots instead (a mutant)
would fail the residual.

The Newton timing plan's T7 at the member level (``TestMemberTiming``): both members return four elements always (the
frame, its centers -- P16 part 1 --, the movements and the seconds), the seconds ``None`` without ``timing``; with
``timing=True`` the frame, centers and movements bitwise those of ``timing=False``, and one positive float per pass
run, every kind of pass included; ``()`` when no pass runs; the start frame synchronized before pass 1, each
pass ending synchronized, and nothing synchronized when off; the public loops and ``padded_start`` keep their
signatures and return two; the uniform kernel refuses a clock under ``use_jit``. (Its jax and ``use_jit`` cases are in
``tests/test_dispatch.py``.)

The Newton timing plan's T7 through ``newton_cg`` and its T2/T3 with ``padded_from`` and ``'cone'``
(``TestNewtonTimingAtTheSeam``): row 0 carries the alignment's and the cone's seconds per pass, one per movement and
inside their phase; the records tile the run; timing changes no number; every call passes ``timing`` (``True`` only
from a timed ``newton_cg``); a custom member that reads no seconds (``None`` there) runs timed, its passes ``None``, the
run the stock member's; a member without ``timing`` meets Python's ``TypeError``; and one that returns anything but a
tuple of four elements (2026.5.0's two, P16's three, five, a list of four) is refused in the optimizers' words, through
``padded_start``, ``newton_cg(padded_from=)`` and the ``'cone'`` reference.
"""
import dataclasses as dc
import functools
import inspect
import itertools
import os
import re
import sys
import unittest
import unittest.mock
import warnings

import numpy as np

import t3toolbox.tucker_tensor_train as t3
import t3toolbox.uniform_tucker_tensor_train as ut3
import t3toolbox.manifold as t3m
import t3toolbox.backend.optimization.optimizers as bopt
import t3toolbox.backend.optimization.geometry as bgeo
import t3toolbox.backend.algebra.padded_frames as padded_frames
import t3toolbox.backend.algebra.uniform_padded_frames as uniform_padded_frames
import t3toolbox.backend.algebra.fv_conversions as fvc
import t3toolbox.backend.algebra.ufv_conversions as ufc
import t3toolbox.backend.algebra.ranks as ranks
import t3toolbox.backend.algebra.sharing as sharing_module
import t3toolbox.backend.base.common as common
import t3toolbox.backend.algebra.tv_operations as tvo
import t3toolbox.backend.algebra.utv_operations as utvo
import t3toolbox.backend.algebra.fv_operations as fvo
import t3toolbox.backend.algebra.ufv_operations as ufvo
import t3toolbox.backend.algebra.ufv_masking as umasking
import t3toolbox.backend.sampling.packing as packing
import t3toolbox.backend.sampling.probing as probing
import t3toolbox.backend.sampling.sampling_variables as sv
import t3toolbox.backend.base.corewise as cw

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _padded_frame_oracles as oracles
import _uniform_padded_frame_testing as testing
import test_uniform_padded_frame as uniform_tests      # loop_case: both layers' loop level (a module: no re-collection)
import test_optimizers as optimizer_tests              # check_timing, untimed (a module: no re-collection)
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))   # tests/
import _derivative_data as dd       # derivative data from the merged methods (P13b)
import _fits as F                   # a backend fit (geometry, oracle, batch, regularizer) from plain specs (P16)
import collections
Setup = collections.namedtuple('Setup', 'problem x0_cores')         # a fit (tests/_fits.py) and its start cores


def random_minimal_structure(rng, d, sharing=None):
    """A random structurally minimal (shape, tucker_ranks, tt_ranks), shared-minimal under ``sharing``."""
    shape = tuple(int(N) for N in rng.integers(1, 8, size=d))
    if sharing is not None:                                   # a group shares one mode size
        first = {}
        shape = tuple(first.setdefault(g, N) for g, N in zip(sharing, shape))
    tucker = [int(n) for n in rng.integers(1, 7, size=d)]
    if sharing is not None:
        first = {}
        tucker = [first.setdefault(g, n) for g, n in zip(sharing, tucker)]
    tt = (1,) + tuple(int(r) for r in rng.integers(1, 7, size=d - 1)) + (1,)
    return (shape,) + ranks.compute_minimal_ranks(shape, tuple(tucker), tt, sharing=sharing)


class TestOversampledRanks(unittest.TestCase):

    def test_p0_returns_a_minimal_input_unchanged(self):
        rng = np.random.default_rng(0)
        for trial in range(200):
            d = int(rng.integers(1, 6))
            shape, tucker, tt = random_minimal_structure(rng, d)
            with self.subTest(trial=trial, shape=shape, tucker=tucker, tt=tt):
                self.assertEqual(ranks.oversampled_ranks(shape, tucker, tt, 0), (tucker, tt))

    def test_minimal_input_gives_the_reduced_plus_p_ranks(self):
        """For a minimal input the maximum is a no-op (the reduction is monotone): the output is
        ``compute_minimal_ranks`` of the ``+p`` ranks, is itself minimal, and is never below the input."""
        rng = np.random.default_rng(1)
        for trial, p in itertools.product(range(100), (1, 2, 5)):
            d = int(rng.integers(1, 6))
            shape, tucker, tt = random_minimal_structure(rng, d)
            with self.subTest(trial=trial, p=p, shape=shape, tucker=tucker, tt=tt):
                out_tucker, out_tt = ranks.oversampled_ranks(shape, tucker, tt, p)
                plus = (tuple(n + p for n in tucker), (1,) + tuple(r + p for r in tt[1:-1]) + (1,))
                self.assertEqual((out_tucker, out_tt), ranks.compute_minimal_ranks(shape, *plus))
                self.assertEqual(ranks.compute_minimal_ranks(shape, out_tucker, out_tt), (out_tucker, out_tt))
                self.assertTrue(all(a >= b for a, b in zip(out_tucker + out_tt, tucker + tt)))
                self.assertTrue(all(type(r) is int for r in out_tucker + out_tt))

    def test_hand_worked_values(self):
        cases = [
            # (shape, tucker, tt, p) -> expected; the doctest's cases plus the saturated / d = 1 corners
            (((3, 10, 4), (2, 3, 2), (1, 2, 2, 1), 1), ((3, 4, 3), (1, 3, 3, 1))),
            (((3, 10, 4), (2, 3, 2), (1, 2, 2, 1), 5), ((3, 8, 4), (1, 3, 4, 1))),
            (((3, 3), (3, 3), (1, 3, 1), 4), ((3, 3), (1, 3, 1))),           # saturated: nothing to add
            (((5,), (1,), (1, 1), 3), ((1,), (1, 1))),                       # d = 1: the Tucker rank is capped
            (((5,), (2,), (1, 1), 3), ((2,), (1, 1))),                       #   by the bonds' product 1; a
        ]                                                                    #   non-minimal 2 is kept
        for (shape, tucker, tt, p), expected in cases:
            with self.subTest(shape=shape, tucker=tucker, tt=tt, p=p):
                self.assertEqual(ranks.oversampled_ranks(shape, tucker, tt, p), expected)

    def test_never_below_a_non_minimal_input(self):
        """A non-minimal input keeps its slack (elementwise, every store), so the working structure never
        undercuts the target -- including slack the +p reduction would remove."""
        rng = np.random.default_rng(2)
        for trial, p in itertools.product(range(100), (0, 1, 3)):
            d = int(rng.integers(1, 6))
            shape = tuple(int(N) for N in rng.integers(1, 6, size=d))
            tucker = tuple(int(n) for n in rng.integers(1, 9, size=d))
            tt = (1,) + tuple(int(r) for r in rng.integers(1, 9, size=d - 1)) + (1,)
            with self.subTest(trial=trial, p=p, shape=shape, tucker=tucker, tt=tt):
                out_tucker, out_tt = ranks.oversampled_ranks(shape, tucker, tt, p)
                self.assertTrue(all(a >= b for a, b in zip(out_tucker + out_tt, tucker + tt)))
                lo_tucker, lo_tt = ranks.compute_minimal_ranks(shape, tucker, tt)
                self.assertTrue(all(a >= b for a, b in zip(out_tucker + out_tt, lo_tucker + lo_tt)))
        self.assertEqual(ranks.oversampled_ranks((3, 10, 4), (5, 3, 2), (1, 2, 2, 1), 1),
                         ((5, 4, 3), (1, 3, 3, 1)))                          # Tucker 5 > N0 = 3 survives

    def test_sharing_a_group_keeps_one_rank(self):
        rng = np.random.default_rng(3)
        for trial, p in itertools.product(range(100), (0, 1, 4)):
            d = int(rng.integers(2, 6))
            sharing = tuple(int(g) for g in rng.integers(0, max(1, d - 1), size=d))
            shape, tucker, tt = random_minimal_structure(rng, d, sharing)
            with self.subTest(trial=trial, p=p, sharing=sharing, shape=shape, tucker=tucker, tt=tt):
                out_tucker, out_tt = ranks.oversampled_ranks(shape, tucker, tt, p, sharing=sharing)
                for g in set(sharing):
                    self.assertEqual(len({out_tucker[i] for i in range(d) if sharing[i] == g}), 1)
                self.assertEqual(ranks.compute_minimal_ranks(shape, out_tucker, out_tt, sharing=sharing),
                                 (out_tucker, out_tt))                       # shared-minimal
                self.assertTrue(all(a >= b for a, b in zip(out_tucker + out_tt, tucker + tt)))
                if p == 0:
                    self.assertEqual((out_tucker, out_tt), (tucker, tt))
        # the shared notion, not the unshared one: the tied rank may exceed a member's bond product
        self.assertEqual(ranks.oversampled_ranks((8, 3, 8), (2, 1, 2), (1, 1, 1, 1), 1, sharing=('a', 'b', 'a')),
                         ((3, 2, 3), (1, 2, 2, 1)))

    def test_structural_errors(self):
        args = ((3, 10, 4), (2, 3, 2), (1, 2, 2, 1))
        for p in (-1, 1.0, True, None):
            with self.subTest(p=p), self.assertRaisesRegex(ValueError, 'non-negative int'):
                ranks.oversampled_ranks(*args, p)
        with self.assertRaisesRegex(ValueError, '^oversampled_ranks: .*tucker_ranks'):
            ranks.oversampled_ranks((3, 10, 4), (2, 3), (1, 2, 2, 1), 1)
        with self.assertRaisesRegex(ValueError, '^oversampled_ranks: .*tt_ranks'):
            ranks.oversampled_ranks((3, 10, 4), (2, 3, 2), (1, 2, 1), 1)
        with self.assertRaises(TypeError):                                   # integer tuples in
            ranks.oversampled_ranks((3, 10, 4), (2.0, 3, 2), (1, 2, 2, 1), 1)
        with self.assertRaisesRegex(ValueError, 'equal within a sharing group'):
            ranks.oversampled_ranks((3, 10, 3), (2, 3, 1), (1, 2, 2, 1), 1, sharing=(0, 1, 0))

    def test_arrays_are_per_element_calls(self):
        """T19: (d,)+C / (d+1,)+C integer arrays give HOST integer arrays of the same shapes, each stack element
        equal to the sequence call on that element; with and without sharing."""
        rng = np.random.default_rng(4)
        for trial, C, p in itertools.product(range(20), [(), (3,), (2, 2)], (0, 1, 3)):
            d = int(rng.integers(1, 6))
            sharing = None if trial % 2 else tuple(int(g) for g in rng.integers(0, max(1, d - 1), size=d))
            shape = tuple(int(N) for N in rng.integers(1, 8, size=d))
            tucker = rng.integers(1, 9, size=(d,) + C)
            tt = rng.integers(1, 9, size=(d + 1,) + C)
            tt[0], tt[-1] = 1, 1
            if sharing is not None:                               # a group shares one mode size and one rank
                first = {}
                for i, g in enumerate(sharing):
                    j = first.setdefault(g, i)
                    tucker[i] = tucker[j]
                shape = tuple(shape[first[g]] for g in sharing)
            with self.subTest(trial=trial, C=C, p=p, sharing=sharing, shape=shape):
                out_tucker, out_tt = ranks.oversampled_ranks(shape, tucker, tt, p, sharing=sharing)
                for out, inp in ((out_tucker, tucker), (out_tt, tt)):
                    self.assertIsInstance(out, np.ndarray)
                    self.assertTrue(np.issubdtype(out.dtype, np.integer))
                    self.assertEqual(out.shape, inp.shape)
                for idx in np.ndindex(*C):
                    at = (slice(None),) + idx
                    want = ranks.oversampled_ranks(shape, tuple(int(n) for n in tucker[at]),
                                                   tuple(int(r) for r in tt[at]), p, sharing=sharing)
                    self.assertEqual((tuple(out_tucker[at].tolist()), tuple(out_tt[at].tolist())), want)

    def test_array_structural_errors(self):
        shape = (3, 10, 4)
        tucker = np.array([[2, 2], [3, 5], [2, 1]])
        tt = np.array([[1, 1], [2, 2], [2, 1], [1, 1]])
        ranks.oversampled_ranks(shape, tucker, tt, 1)                       # the good input
        with self.assertRaisesRegex(ValueError, '^oversampled_ranks: .*tt_ranks'):
            ranks.oversampled_ranks(shape, tucker, tt[:, :1], 1)
        with self.assertRaisesRegex(ValueError, 'share one stack'):         # a sequence beside a stacked array
            ranks.oversampled_ranks(shape, (2, 3, 2), tt, 1)
        with self.assertRaisesRegex(ValueError, '^oversampled_ranks: .*tucker_ranks.*int'):   # integer arrays in
            ranks.oversampled_ranks(shape, tucker.astype(float), tt, 1)
        with self.assertRaisesRegex(ValueError, '^oversampled_ranks: .*tucker_ranks'):
            ranks.oversampled_ranks(shape, tucker[:2], tt, 1)
        with self.assertRaisesRegex(ValueError, '^oversampled_ranks: .*tt_ranks'):
            ranks.oversampled_ranks(shape, tucker, tt[:3], 1)
        with self.assertRaisesRegex(ValueError, '^oversampled_ranks: .*tt_ranks'):  # d = 1: checked before the boundary
            ranks.oversampled_ranks((7,), np.array([[2, 3]]), np.array([[1, 1]]), 1)   # splice could lengthen it
        with self.assertRaisesRegex(ValueError, 'non-negative int'):
            ranks.oversampled_ranks(shape, tucker, tt, -1)



# ------------------------------------------------------------------------------------------------------------------
# T14: the optimizer seam
# ------------------------------------------------------------------------------------------------------------------
SHAPE, OLD, TARGET = (5, 6, 5, 6), ((2, 2, 2, 2), (1, 2, 2, 2, 1)), ((3, 4, 4, 3), (1, 3, 4, 3, 1))


def fit_case(layer, shape=SHAPE, old=OLD, target=TARGET, seed=0, kind='probe', sharing=None, M=80):
    """(setup, the old point in the layer's backend form, the frontend x_old, x0): a probe (or probe-derivative)
    fit of a random point at the target ranks, x0 = x_old zero-padded to them. ``layer``: 'ragged' | 'uniform'."""
    np.random.seed(seed)
    ww = [np.random.randn(M, n) for n in shape]
    pp = [np.random.randn(M, n) for n in shape]
    truth = t3.TuckerTensorTrain.randn(shape, *target)
    x_old = t3.TuckerTensorTrain.randn(shape, *old)
    if sharing is not None:
        truth = truth.share(sharing, max_tucker_ranks=target[0], max_tt_ranks=target[1])
        x_old = x_old.share(sharing, max_tucker_ranks=old[0], max_tt_ranks=old[1])
    geom = bgeo.ManifoldGeometryOps() if sharing is None else bgeo.ManifoldGeometryOps().with_sharing(sharing, shape)
    fit = F.fit(geom, 'probe', ww, truth.probe(ww)) if kind == 'probe' else \
        F.derivative_fit(geom, 'probe', 1, ww, pp, dd.forward(truth, 'probe', ww, pp, 1))
    x0 = x_old.resize(shape, *target)
    if layer == 'ragged':
        return Setup(fit, x0.data), x_old.data, x_old, x0
    ux0 = ut3.UniformTuckerTensorTrain.from_t3(x0)
    return Setup(*F.uniform(fit, ux0, sharing)), ut3.UniformTuckerTensorTrain.from_t3(x_old, N=ux0.N).data, x_old, x0


def _project_fixed_hint(frame, centers, hint):
    """A member's ``project`` for a fixed tensor ``hint``: its projection at the frame, which needs no point."""
    return tvo.tv_project_t3_onto_tangent_space(frame, hint)


def _uniform_project_fixed_hint(frame, centers, hint):
    """The uniform twin of :func:`_project_fixed_hint`."""
    return utvo.utv_project_ut3_onto_tangent_space(frame, hint)


def _no_projection(message):
    """``_alignment_projector`` patched to a projector that raises ``AssertionError(message)`` when called: no alignment
    pass may project."""
    def project(frame, centers, hint):
        raise AssertionError(message)
    return unittest.mock.patch.object(bopt, '_alignment_projector', lambda geom, oracle: project)


def ragged_view(layer, frame):
    """A frame of either layer as a ragged frame (the uniform read-back)."""
    return frame if layer == 'ragged' else testing.ragged(tuple(np.asarray(a) for a in frame[:4]) + tuple(frame[4:]))


def frame_distance(Fa, Fb):
    return max(oracles.distances(oracles.dense_frames(Fa), oracles.dense_frames(Fb)).values())


LAYERS = ('ragged', 'uniform')


class TestFrameStructure(unittest.TestCase):
    """(a)."""

    def test_accepts_the_frame_and_the_aligned_frame(self):
        for layer in LAYERS:
            with self.subTest(layer=layer):
                setup, old, _, _ = fit_case(layer)
                problem, x = setup.problem, setup.x0_cores
                frame, centers = problem.geom.base_point(x)
                problem.local_model(x, base_point=(frame, centers))
                frame, centers, _ = problem.padded_start(x, old, max_passes=2)
                problem.local_model(x, base_point=(frame, centers))

    def test_ragged_rejections(self):
        setup, _, _, _ = fit_case('ragged')
        problem, x = setup.problem, setup.x0_cores
        F, C = problem.geom.base_point(x)
        for k, store in enumerate(('down', 'up', 'left', 'right')):
            with self.subTest(store=store):
                bad = list(F)
                cores = list(bad[k])
                cores[1] = np.zeros(cores[1].shape[:-1] + (cores[1].shape[-1] + 1,))
                bad[k] = tuple(cores)
                with self.assertRaisesRegex(ValueError, 'the %s cores have shapes' % store):
                    problem.local_model(x, base_point=(tuple(bad), C))

    def test_uniform_rejections(self):
        setup, old, _, _ = fit_case('uniform')
        problem, x = setup.problem, setup.x0_cores
        F, C = problem.geom.base_point(x)
        D, U, L, R, shape, masks = F
        for k, store in enumerate(('down', 'up', 'left', 'right')):
            with self.subTest(family=store):
                m = [np.array(a) for a in masks]
                i = 1                                                          # an interior mode / bond
                m[k][i][..., -1] = ~m[k][i][..., -1]
                with self.assertRaisesRegex(ValueError, 'its %s masks differ' % store):
                    problem.local_model(x, base_point=((D, U, L, R, shape, tuple(m)), C))
        for k, (store, bond) in enumerate((('left', -1), ('right', 0))):
            with self.subTest(boundary=store):
                m = [np.array(a) for a in masks]
                m[2 + k][bond][..., -1] = True                                 # a second real slot on the boundary
                with self.assertRaisesRegex(ValueError, 'its %s mask at the far boundary bond' % store):
                    problem.local_model(x, base_point=((D, U, L, R, shape, tuple(m)), C))
        with self.subTest(part='shape'), self.assertRaisesRegex(ValueError, 'shape'):
            problem.local_model(x, base_point=((D, U, L, R, tuple(shape[:-1]) + (shape[-1] - 1,), masks), C))
        with self.subTest(part='a padded width'), self.assertRaisesRegex(ValueError, 'supercore widths'):
            problem.local_model(x, base_point=((D, np.concatenate([U, U[..., :1, :]], axis=-2), L, R, shape, masks),
                                               C))

    def test_a_geometry_without_the_member(self):
        fit = F.fit(bgeo.CorewiseGeometryOps(), 'probe', [np.ones((3, n)) for n in SHAPE],
                    [np.ones((3, n)) for n in SHAPE])
        x = t3.TuckerTensorTrain.randn(SHAPE, *TARGET).data
        with self.assertRaisesRegex(ValueError, 'require_frame_structure'):
            fit.local_model(x, base_point=bgeo.ManifoldGeometryOps().base_point(x))


class TestNewtonKeywords(unittest.TestCase):
    """(b), (c), (d)."""

    def test_padded_from_is_the_padded_start(self):
        for layer in LAYERS:
            with self.subTest(layer=layer):
                setup, old, _, _ = fit_case(layer)
                x_a, a = setup.problem.newton_cg(setup.x0_cores, max_newton=4, padded_from=old)
                frame, centers, movements = setup.problem.padded_start(setup.x0_cores, old)
                x_b, b = setup.problem.newton_cg(setup.x0_cores, max_newton=4, start_base_point=(frame, centers))
                # the same base point, the same centers
                np.testing.assert_allclose(a['losses'], b['losses'], rtol=1e-12, atol=0.0)
                self.assertEqual(len(a['losses']), len(b['losses']))
                self.assertEqual((a['start_base_point'], b['start_base_point']), ('padded', 'given'))
                self.assertEqual(len(a['start_movements']), int(np.sum(~np.isnan(np.asarray(movements, float)))))
                self.assertNotIn('start_movements', b)

    def test_the_stats_keys(self):
        """The G-bit: the keys of stats and of the history rows without the new keywords; the new keys only with them."""
        setup, old, _, _ = fit_case('ragged')
        _, plain = setup.problem.newton_cg(setup.x0_cores, max_newton=3)
        self.assertEqual(set(plain), {'losses', 'newton_steps', 'newton_accepted', 'stop_reason', 'history'})
        keys = set(plain['history'][0])
        _, padded = setup.problem.newton_cg(setup.x0_cores, max_newton=3, padded_from=old)
        _, cone = setup.problem.newton_cg(setup.x0_cores, max_newton=3, g0_reference='cone')
        self.assertEqual(set(padded) - set(plain), {'start_base_point', 'start_movements'})
        self.assertEqual(set(cone) - set(plain), {'cone_movements'})
        self.assertEqual(set(padded['history'][0]), keys)
        self.assertEqual(cone['history'][0]['g0_reference'], 'cone')
        _, gd = setup.problem.gradient_descent(setup.x0_cores, n_iter=2)
        self.assertEqual(set(gd), {'losses', 'n_iter', 'line_search_failed'})

    def test_the_cone(self):
        """Deterministic; independent of x0's values (its structure only); cone_max_passes=0 is the misfit gradient
        norm at the zero tensor's hint-free start (D-41: no longer 'zero', whose frame has coordinate TT cores);
        gradient_descent's cone is newton_cg's."""
        for layer in LAYERS:
            with self.subTest(layer=layer):
                setup, _, _, _ = fit_case(layer)
                problem, x = setup.problem, setup.x0_cores
                g0 = lambda x_, **kw: problem.newton_cg(x_, max_newton=1, **kw)[1]['history'][0]['g0norm']
                cone = g0(x, g0_reference='cone')
                self.assertEqual(cone, g0(x, g0_reference='cone'))
                self.assertEqual(cone, g0(cw.corewise_scale(x, -2.0), g0_reference='cone'))
                F0, C0, _ = problem.padded_start(x, None, max_passes=0)
                g = bopt._alignment_projector(problem.geom, problem.oracle)(F0, C0, problem.batch)
                hint_free = float(problem.geom.with_frame(F0).inner(g, g)) ** 0.5
                self.assertLessEqual(abs(g0(x, g0_reference='cone', cone_max_passes=0) - hint_free), 1e-12 * hint_free)
                self.assertGreater(cone, hint_free)                            # the aligned frame sees more gradient
                _, gd = problem.gradient_descent(x, n_iter=1, g0_reference='cone')
                _, nc = problem.newton_cg(x, max_newton=1, g0_reference='cone')
                self.assertEqual(gd['cone_movements'], nc['cone_movements'])

    def test_zero_padded_passes_start_from_the_hint_free_frame(self):
        for layer in LAYERS:
            with self.subTest(layer=layer):
                setup, old, x_old, x0 = fit_case(layer)
                seen = []
                with _no_projection('projected'):
                    setup.problem.newton_cg(setup.x0_cores, max_newton=1, padded_from=old, padded_max_passes=0,
                                   padded_seed=3, callback=lambda info: seen.append(info.lm.frame))
                if layer == 'ragged':
                    want = padded_frames.fv_padded_frame(fvc.t3_orthogonal_representations(old)[0], *TARGET, seed=3)
                else:
                    widths = tuple(m.shape[-1] for m in setup.problem.geom.coordinate_masks)
                    want = uniform_padded_frames.ufv_compact_frame(uniform_padded_frames.ufv_padded_frame(
                        ufc.ut3_orthogonal_representations(old)[0], *TARGET, seed=3)[0], widths)
                got = seen[0]
                for a, b in zip(got[:4], want[:4]):
                    for x_, y_ in (zip(a, b) if layer == 'ragged' else ((a, b),)):
                        self.assertLessEqual(float(np.max(np.abs(np.asarray(x_) - y_), initial=0.0)), 1e-14)

    def test_zero_passes_with_an_unread_option(self):
        setup, old, _, _ = fit_case('ragged')
        problem, x = setup.problem, setup.x0_cores
        for option, value in (('oversampling', 3), ('oversampled_passes', 1), ('tol', 0.1), ('alternate', False)):
            with self.subTest(option=option):
                with self.assertRaisesRegex(ValueError, 'max_passes=0'):
                    problem.padded_start(x, old, max_passes=0, **{option: value})
                with self.assertRaisesRegex(ValueError, 'padded_max_passes=0'):
                    problem.newton_cg(x, padded_from=old, padded_max_passes=0, **{'padded_' + option: value})
                with self.assertRaisesRegex(ValueError, 'cone_max_passes=0'):
                    problem.newton_cg(x, g0_reference='cone', cone_max_passes=0, **{'cone_' + option: value})
                with self.assertRaisesRegex(ValueError, 'cone_max_passes=0'):
                    problem.gradient_descent(x, g0_reference='cone', cone_max_passes=0,
                                          **{'cone_' + option: value})
        problem.padded_start(x, old, max_passes=0, seed=4)              # the seed is read
        problem.newton_cg(x, max_newton=1, padded_from=old, padded_max_passes=0, padded_seed=4)
        problem.newton_cg(x, max_newton=1, g0_reference='cone', cone_max_passes=0, cone_seed=4)

    def test_structural_errors(self):
        setup, old, _, _ = fit_case('ragged')
        problem, x = setup.problem, setup.x0_cores
        frame, centers = problem.geom.base_point(x)
        cases = ((dict(start_base_point=(frame, centers), padded_from=old), 'not both'),
                 (dict(padded_tol=0.1), 'without padded_from'),
                 (dict(cone_tol=0.1), "cone reference is not computed"),
                 (dict(g0_reference='zero', cone_seed=1), "cone reference is not computed"),
                 (dict(g0_reference='cone', g0norm_newton=1.0, cone_tol=0.1), "cone reference is not computed"))
        for kw, message in cases:
            with self.subTest(**{k: repr(v)[:20] for k, v in kw.items()}), self.assertRaisesRegex(ValueError, message):
                problem.newton_cg(x, max_newton=1, **kw)
        with self.assertRaisesRegex(ValueError, "cone reference is not computed"):
            problem.gradient_descent(x, n_iter=1, cone_tol=0.1)
        corewise = Setup(problem.with_(geom=bgeo.CorewiseGeometryOps()), x)
        for kw, message in ((dict(g0_reference='cone'), 'aligned_padded_frame member'),
                            (dict(padded_from=old), 'aligned_padded_frame member'),
                            (dict(start_base_point=(frame, centers)), 'require_frame_structure')):
            with self.subTest(corewise=list(kw)), self.assertRaisesRegex(ValueError, message):
                corewise.problem.newton_cg(corewise.x0_cores, max_newton=1, **kw)
        zero_data = Setup(problem.with_(batch=dc.replace(problem.batch, y=[np.zeros_like(y) for y in problem.batch.y])), x)
        with self.assertRaisesRegex(ValueError, 'the cone reference is 0'):
            zero_data.problem.newton_cg(zero_data.x0_cores, max_newton=1, g0_reference='cone')

    def test_cone_with_g0norm_newton_runs_no_loop(self):
        setup, _, _, _ = fit_case('ragged')
        with _no_projection('the loop ran'):
            _, stats = setup.problem.newton_cg(setup.x0_cores, max_newton=1, g0_reference='cone',
                                      g0norm_newton=2.0)
        self.assertEqual(stats['history'][0]['g0_reference'], 'override')
        self.assertNotIn('cone_movements', stats)


class TestSeamNumerics(unittest.TestCase):
    """(e), (f), (g1), (g2), (h)."""

    def test_probe_derivatives_uniform_against_ragged(self):
        """(e): the uniform kinds at block-layout frames, d = 4, against the ragged loop. The two layers' old frames
        agree up to signs, and the Gaussian seeds (D-41) are not sign-covariant, so the starts and the passes differ;
        the aligned frames agree (the fixed point is the gradient's): spans to 1e-9 at tol 1e-10, to 0.2 at the
        default stop."""
        (rs, rold, _, _), (us, uold, _, _) = (fit_case(layer, kind='probe_derivatives') for layer in LAYERS)
        for tol, bound in ((1e-10, 1e-9), (None, 0.2)):
            with self.subTest(tol=tol):
                kw = {} if tol is None else {'tol': tol, 'max_passes': 300}
                Fr, _, mr = rs.problem.padded_start(rs.x0_cores, rold, **kw)
                Fu, _, mu = us.problem.padded_start(us.x0_cores, uold, **kw)
                if tol is not None:                                           # both stopped on tol, not the cap
                    self.assertLess(max(len(mr), len(bopt._movement_record(mu))), 300)
                self.assertLessEqual(frame_distance(ragged_view('uniform', Fu), Fr), bound)

    def shared_one_pass(self, layer):
        """One pass (p = 0) of the shared problem's padded start against the dense pass from the SAME layer's old frame
        and hint-free start, with the hint projected onto the TIED tangent space (the shared geometry's projection).
        Each layer's own: at a shared point the Tucker factors are orthonormal (singular values all 1), and the two
        layers' orthogonal representations then choose different bases of the same subspaces, so their hint-free
        starts differ in span."""
        shape, sharing = (5, 6, 6, 5), (0, 1, 1, 0)
        groups = sharing_module.validate_sharing(sharing, shape)
        stores = ranks.compute_orthogonal_representation_ranks(shape, *TARGET)
        setup, old, x_old, x0 = fit_case(layer, shape=shape, sharing=sharing, M=60)
        F, _, movements = setup.problem.padded_start(setup.x0_cores, old, oversampling=0, max_passes=1)
        if layer == 'ragged':
            old_frame = fvc.t3_orthogonal_representations(old)[0]
            start = padded_frames.fv_padded_frame(old_frame, *TARGET, sharing=sharing)
        else:
            old_frame = ragged_view(layer, ufc.ut3_orthogonal_representations(old)[0])
            start = ragged_view(layer, setup.problem.padded_start(setup.x0_cores, old, max_passes=0)[0])
        ragged_problem = fit_case('ragged', shape=shape, sharing=sharing, M=60)[0].problem   # the same fit
        residual = [a - b for a, b in zip(x0.probe(ragged_problem.batch.sample), ragged_problem.batch.y)]
        G = dense_probe_gradient(ragged_problem.batch.sample, residual)
        start_dense = oracles.dense_frames(start)
        dense, move = oracles.dense_pass(oracles.dense_frames(old_frame), start_dense,
                                     dense_tied_project(start_dense, G, groups, x0.to_dense()), stores,
                                     ('D', 'U', 'L', 'R'), groups)
        self.assertLessEqual(max(oracles.distances(oracles.dense_frames(ragged_view(layer, F)), dense).values()), 1e-9)
        self.assertLessEqual(abs(bopt._movement_record(movements)[0] - move), 1e-9)

    def test_shared_one_pass(self):
        """(f), both layers: the tied projection at a padded frame is the dense tied projection."""
        for layer in LAYERS:
            with self.subTest(layer=layer):
                self.shared_one_pass(layer)

    def test_the_exact_model_at_a_rotated_frame(self):
        """(g1): at a full-rank point, a gauge-rotated frame (another core representation of the same tensor)
        passes the FD criterion along its own retraction and matches the default frame's quadratic."""
        np.random.seed(5)
        shape, rk = (4, 5, 6), ((2, 2, 2), (1, 2, 2, 1))
        ww = [np.random.randn(20, n) for n in shape]
        pp = [np.random.randn(20, n) for n in shape]
        data = dd.forward(t3.TuckerTensorTrain.randn(shape, *rk), 'probe', ww, pp, 1)
        problem = F.derivative_fit(bgeo.ManifoldGeometryOps(), 'probe', 1, ww, pp, data)
        x = t3.TuckerTensorTrain.randn(shape, *rk).data
        Q = [np.linalg.qr(np.random.randn(n, n))[0] for n in rk[0]]
        x_rot = (tuple(q.T @ B for q, B in zip(Q, x[0])), tuple(np.einsum('anb,nm->amb', G, q) for G, q in zip(x[1], Q)))
        F_rot, C_rot = problem.geom.base_point(x_rot)
        default = problem.local_model(x, hessian='exact')
        rotated = problem.local_model(x, base_point=(F_rot, C_rot), hessian='exact')
        import t3toolbox.backend.algebra.tv_operations as tvo
        S = np.random.randn(*shape)
        p, p_rot = tvo.tv_project_dense_onto_tangent_space(default.frame, S), tvo.tv_project_dense_onto_tangent_space(F_rot, S)
        q, q_rot = float(default.quadratic(p)), float(rotated.quadratic(p_rot))
        self.assertLessEqual(abs(q - q_rot), 1e-10 * abs(q))
        scale = 1.0 / float(problem.geom.inner(p_rot, p_rot)) ** 0.5
        f = lambda t: float(problem.objective(rotated.retract(cw.corewise_scale(p_rot, t * scale))))
        fd = (f(1e-3) - 2 * f(0.0) + f(-1e-3)) / 1e-6
        self.assertLessEqual(abs(q_rot * scale ** 2 - fd), 1e-4 * abs(fd))

    def test_exact_newton_from_a_padded_start(self):
        """(g2): finite, and the objective decreases."""
        setup, old, _, _ = fit_case('ragged', kind='probe_derivatives')
        frame, centers, _ = setup.problem.padded_start(setup.x0_cores, old)
        _, stats = setup.problem.newton_cg(setup.x0_cores, max_newton=6, hessian='exact',
                                           start_base_point=(frame, centers))
        self.assertTrue(all(np.isfinite(stats['losses'])))
        self.assertLess(stats['losses'][-1], stats['losses'][0])

    def test_zero_rank_old_points(self):
        """(h): a rank-0 and a partially-zero-rank padded_from (Tucker (0,2,2), TT (1,0,2,1)) through the members:
        the empty frame's start, equal to the zero tensor's; a stack mixing zero and nonzero old points raises."""
        shape, target = (4, 5, 6), ((2, 2, 2), (1, 2, 2, 1))
        np.random.seed(2)
        project = lambda frame, hint: hint                                     # unused: zero passes
        olds = {'rank 0': ((0, 0, 0), (1, 0, 0, 1)), 'partially zero': ((0, 2, 2), (1, 0, 2, 1))}
        x0 = t3.TuckerTensorTrain.zeros(shape, *target)
        ragged_geom = bgeo.ManifoldGeometryOps()
        want = ragged_geom.aligned_padded_frame(x0.data, None, project, None, max_passes=0)[0]
        ux0 = ut3.UniformTuckerTensorTrain.from_t3(x0)
        ugeom = bgeo.UniformManifoldGeometryOps.from_point(ux0.data)
        uwant = ugeom.aligned_padded_frame((ux0.data[0], ux0.data[1]), None, project, None, max_passes=0)[0]
        for name, ranks_ in olds.items():
            with self.subTest(old=name):
                x_old = t3.TuckerTensorTrain.zeros(shape, *ranks_)
                got = ragged_geom.aligned_padded_frame(x0.data, x_old.data, project, None, max_passes=0)[0]
                for a, b in zip(got, want):
                    self.assertTrue(all(np.array_equal(x_, y_) for x_, y_ in zip(a, b)))
                uold = (np.zeros((3, 2, 6)), np.zeros((3, 2, 2, 2)), shape,
                        (np.arange(2) < np.array(ranks_[0])[:, None], np.arange(2) < np.array(ranks_[1])[:, None]))
                ugot = ugeom.aligned_padded_frame((ux0.data[0], ux0.data[1]), uold, project, None, max_passes=0)[0]
                for a, b in zip(ugot[:4], uwant[:4]):
                    self.assertLessEqual(float(np.max(np.abs(a - b), initial=0.0)), 1e-14)
        mixed = (np.zeros((3, 2, 2, 6)), np.zeros((3, 2, 2, 2, 2)), shape,
                 (np.stack([np.arange(2) < np.array(r[0])[:, None] for r in (olds['rank 0'], target)], axis=1),
                  np.stack([np.arange(2) < np.array(r[1])[:, None] for r in (olds['rank 0'], target)], axis=1)))
        ux0s = ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain.zeros(shape, *target, stack_shape=(2,)))
        with self.assertRaisesRegex(ValueError, 'mixes structurally zero and nonzero'):      # x0 on the old stack
            bgeo.UniformManifoldGeometryOps.from_point(ux0s.data).aligned_padded_frame(
                (ux0s.data[0], ux0s.data[1]), mixed, project, None, max_passes=0)


# ------------------------------------------------------------------------------------------------------------------
# The Newton timing plan's T7, member level: the members' timing keyword
# ------------------------------------------------------------------------------------------------------------------
def aligned_by_member(layer, x_old='old', **kw):
    """The member's return for fit_case's level, called as padded_start calls it (the misfit gradient at x0 as the
    hint), plus ``kw``. ``x_old``: 'old' (the case's old point) or None (the zero tensor)."""
    setup, old, _, _ = fit_case(layer)
    problem, x = setup.problem, setup.x0_cores
    return problem.geom.aligned_padded_frame(x, old if x_old == 'old' else None,
                                             bopt._alignment_projector(problem.geom, problem.oracle), problem.batch,
                                             **kw)


def frame_arrays(layer, frame):
    """A frame's arrays in order (ragged: every core; uniform: the supercores, then the host masks)."""
    if layer == 'ragged':
        return [c for cores in frame for c in cores]
    return list(frame[:4]) + list(frame[5])


def center_arrays(centers):
    """The centers' arrays in order (ragged: every core of Vc then Hc; uniform: the two supercores)."""
    return [np.asarray(a) for part in centers for a in (part if isinstance(part, (tuple, list)) else (part,))]


def passes_run(layer, movements):
    """The passes a member's movements record (ragged: one per pass; uniform: the non-NaN slots, C = ())."""
    return len(movements) if layer == 'ragged' else int(np.sum(~np.isnan(np.asarray(movements))))


class TestMemberTiming(unittest.TestCase):
    """The Newton timing plan's T7, at the member level (numpy)."""

    # every kind of pass: oversampled, truncating, pairs and the odd remainder's final ('D', 'L') (tol 0, cap 6:
    # 2 + 1 + one pair + 1); simultaneous passes; the defaults (an early stop may end the pairs); the zero tensor
    CASES = {'two-colour, final pass': ('old', dict(tol=0.0, max_passes=6)),
             'simultaneous':           ('old', dict(alternate=False, tol=0.0, max_passes=4)),
             'defaults':               ('old', {}),
             'the zero tensor':        (None, dict(max_passes=5))}

    def test_four_elements_off_and_on(self):
        """A tuple of four elements always: (frame, centers, movements, seconds) (P16 part 1: the centers). Off (the
        keyword absent, or False): the seconds None. On: the same frame, centers and movements bitwise, then one
        positive float per pass run."""
        for layer in LAYERS:
            for name, (x_old, kw) in self.CASES.items():
                with self.subTest(layer=layer, case=name):
                    off = aligned_by_member(layer, x_old, **kw)
                    off_explicit = aligned_by_member(layer, x_old, timing=False, **kw)
                    on = aligned_by_member(layer, x_old, timing=True, **kw)
                    self.assertTrue(all(type(out) is tuple for out in (off, off_explicit, on)))
                    self.assertEqual((len(off), len(off_explicit), len(on)), (4, 4, 4))
                    self.assertEqual((off[3], off_explicit[3]), (None, None))
                    for got in (off_explicit, on):
                        self.assertTrue(all(np.array_equal(a, b) for a, b in zip(frame_arrays(layer, got[0]),
                                                                                 frame_arrays(layer, off[0]))))
                        self.assertTrue(all(np.array_equal(a, b) for a, b in zip(center_arrays(got[1]),
                                                                                 center_arrays(off[1]))))
                        np.testing.assert_array_equal(np.asarray(got[2], dtype=float), np.asarray(off[2], dtype=float))
                    seconds = on[3]
                    self.assertIsInstance(seconds, tuple)
                    self.assertEqual(len(seconds), passes_run(layer, off[2]))
                    self.assertGreater(len(seconds), 0)
                    self.assertTrue(all(isinstance(t, float) and t > 0.0 for t in seconds))

    def test_no_pass(self):
        """No pass runs -- zero passes (members) or nothing to complete (the loops' private twins, the old frame at
        the target) -- so the seconds are ()."""
        for layer in LAYERS:
            with self.subTest(layer=layer, case='max_passes=0'):
                self.assertEqual(aligned_by_member(layer, max_passes=0, timing=True)[3], ())
        _, old, uold, _, _, widths = uniform_tests.loop_case(SHAPE, OLD, OLD)
        with self.subTest(layer='ragged', case='nothing to complete'):
            self.assertEqual(padded_frames._fv_aligned_padded_frame(old, *OLD, None, None, timing=True)[2], ())
        with self.subTest(layer='uniform', case='nothing to complete'):
            self.assertEqual(uniform_padded_frames._ufv_aligned_padded_frame(uold, *OLD, None, None, widths,
                                                                             timing=True)[2], ())

    def test_the_start_frame_is_synchronized_first(self):
        """With timing=True the first synchronization is the start frame's (the padded start the loop builds), and
        each pass then ends with one, on its own output (its frame and movement): passes + 1 in all, pass k's
        synchronized movement pass k's (ragged: the object itself; uniform: record slot k's value, the record being a
        ``where`` copy). With timing off, none."""
        recorded = {'ragged': (padded_frames, 'fv_padded_frame'),
                    'uniform': (uniform_padded_frames, 'ufv_padded_frame')}
        for layer in LAYERS:
            module, start_name = recorded[layer]
            starts = []
            real_start = getattr(module, start_name)

            @functools.wraps(real_start)     # the real start reads its annotations through its own name, now this one
            def start(*args, **kwargs):
                starts.append(real_start(*args, **kwargs))
                return starts[-1]
            for timing in (True, False):
                with self.subTest(layer=layer, timing=timing):
                    starts.clear()
                    with unittest.mock.patch.object(module, start_name, start), \
                            unittest.mock.patch.object(module, 'tree_block_until_ready',
                                                       wraps=common.tree_block_until_ready) as sync:
                        out = aligned_by_member(layer, timing=timing, tol=0.0, max_passes=6)
                    if not timing:
                        sync.assert_not_called()
                        continue
                    self.assertEqual(len(starts), 1)
                    trees = [c.args[0] for c in sync.call_args_list]
                    self.assertEqual(len(trees), passes_run(layer, out[2]) + 1)
                    if layer == 'ragged':
                        self.assertIs(trees[0], starts[0])                              # the start frame itself
                        self.assertTrue(all(t[1] is m for t, m in zip(trees[1:], out[2])))   # pass k's movement
                    else:
                        cores, _ = trees[0]                                             # (start cores, the record)
                        self.assertTrue(all(a is b for a, b in zip(cores, starts[0][0][:4])))
                        self.assertTrue(all(len(t) == 2 and len(t[0]) == 4 for t in trees[1:]))
                        record = np.asarray(out[2])
                        self.assertTrue(all(np.array_equal(np.asarray(t[1]), record[k])   # pass k's own movement
                                            for k, t in enumerate(trees[1:])))

    def test_public_loops_and_padded_start_are_unchanged(self):
        """The public loops and padded_start keep their signatures (no timing keyword); the loops return two elements
        and padded_start three, the frame with its centers (D2, P16)."""
        for fn in (padded_frames.fv_aligned_padded_frame, uniform_padded_frames.ufv_aligned_padded_frame,
                   bopt.padded_start):
            self.assertNotIn('timing', inspect.signature(fn).parameters)
        for layer in LAYERS:
            with self.subTest(layer=layer):
                setup, old, _, _ = fit_case(layer)
                self.assertEqual(len(setup.problem.padded_start(setup.x0_cores, old, max_passes=3)), 3)
        _, old, uold, hint, uhint, widths = uniform_tests.loop_case(SHAPE, OLD, TARGET)
        self.assertEqual(len(padded_frames.fv_aligned_padded_frame(
            old, *TARGET, hint.data, tvo.tv_project_t3_onto_tangent_space, max_passes=3)), 2)
        self.assertEqual(len(uniform_padded_frames.ufv_aligned_padded_frame(
            uold, *TARGET, uhint.data, utvo.utv_project_ut3_onto_tangent_space, widths, max_passes=3)), 2)

    def test_the_kernel_refuses_a_clock_under_jit(self):
        """A clock with use_jit=True would time the trace, not the passes: a ValueError, raised before anything runs
        (so the placeholder arguments are never read)."""
        with self.assertRaisesRegex(ValueError, 'eager only'):
            uniform_padded_frames._ufv_aligned_loop_kernel(None, 0.05, None, None, None, True, clock=[])


@dc.dataclass(frozen=True, eq=False)
class _NoSecondsMember(bgeo.ManifoldGeometryOps):
    """A custom geometry whose member takes ``timing`` and reads no seconds: ``None`` there, timed or not (the
    protocol allows it)."""

    def aligned_padded_frame(self, *args, timing=False, **kwargs):
        frame, centers, movements, _ = super().aligned_padded_frame(*args, **kwargs)
        return frame, centers, movements, None


@dc.dataclass(frozen=True, eq=False)
class _WithoutTimingMember(bgeo.ManifoldGeometryOps):
    """A custom geometry written for 2026.4.0: its member has a fixed signature, without ``timing``."""

    def aligned_padded_frame(self, x0, x_old, project, hint, oversampling=5, oversampled_passes=2, max_passes=10,
                             tol=0.05, alternate=True, seed=bgeo.ZERO_FRAME_SEED, use_jit=False):
        return super().aligned_padded_frame(x0, x_old, project, hint, oversampling, oversampled_passes, max_passes,
                                            tol, alternate, seed, use_jit)[:3]


def _member_returning(cut):
    """A custom geometry, of the class ``MyGeometry``, whose member takes ``timing`` and returns ``cut`` of the stock
    member's four elements."""
    @dc.dataclass(frozen=True, eq=False)
    class MyGeometry(bgeo.ManifoldGeometryOps):
        def aligned_padded_frame(self, *args, **kwargs):
            return cut(super().aligned_padded_frame(*args, **kwargs))
    return MyGeometry()


class TestNewtonTimingAtTheSeam(unittest.TestCase):
    """The Newton timing plan's T7 through newton_cg, and T2/T3 with padded_from and 'cone' (numpy)."""

    def test_row_zero_carries_the_passes(self):
        """newton_cg(padded_from=, g0_reference='cone', timing=True), both layers: row 0's alignment_passes and
        reference_passes have one positive float per movement and fit inside alignment and reference; stats['timing']
        repeats them; the records tile the run; and the run is the untimed one, bitwise."""
        for layer in LAYERS:
            with self.subTest(layer=layer):
                setup, old, _, _ = fit_case(layer)
                kw = dict(max_newton=3, padded_from=old, g0_reference='cone', cone_tol=0.0, cone_max_passes=4)
                seen = []
                on = setup.problem.newton_cg(setup.x0_cores, timing=True, callback=seen.append, **kw)
                stats, record = on[1], seen[0].timing
                optimizer_tests.check_timing(self, stats, seen)
                for passes, movements, phase in ((record.alignment_passes, stats['start_movements'], record.alignment),
                                                 (record.reference_passes, stats['cone_movements'],
                                                  record.seconds.reference)):
                    self.assertIsInstance(passes, tuple)
                    self.assertEqual(len(passes), len(movements))
                    self.assertGreater(len(passes), 0)
                    self.assertTrue(all(isinstance(t, float) and t > 0.0 for t in passes))
                    self.assertLessEqual(sum(passes), phase)
                self.assertEqual(len(record.reference_passes), 4)
                self.assertEqual(stats['timing']['alignment_passes'], record.alignment_passes)
                self.assertEqual(stats['timing']['reference_passes'], record.reference_passes)
                self.assertEqual(optimizer_tests.untimed(on),
                                 optimizer_tests.untimed(setup.problem.newton_cg(setup.x0_cores, **kw)))

    def test_a_given_start_base_point_and_the_zero_reference(self):
        """start_base_point (no alignment) and the 'zero' reference: no one-off but setup, no pass tuple."""
        setup, old, _, _ = fit_case('ragged')
        frame, centers, _ = setup.problem.padded_start(setup.x0_cores, old)
        seen = []
        x, stats = setup.problem.newton_cg(setup.x0_cores, max_newton=2, start_base_point=(frame, centers),
                                           timing=True, callback=seen.append)
        optimizer_tests.check_timing(self, stats, seen)
        record = seen[0].timing
        self.assertEqual((record.alignment, record.alignment_passes, record.reference_passes), (None, None, None))

    def test_every_call_passes_timing(self):
        """Every call of the member passes ``timing``: ``False`` from padded_start, gradient_descent's cone and an
        untimed newton_cg; ``True`` from a timed newton_cg, to both its calls (padded_from, 'cone')."""
        setup, old, _, _ = fit_case('ragged')
        problem, x = setup.problem, setup.x0_cores
        real = bgeo.ManifoldGeometryOps.aligned_padded_frame
        calls = []
        absent = 'not passed'

        @functools.wraps(real)                       # the member parses: its annotations stay readable
        def member(self, *args, timing=absent, **kwargs):
            calls.append(timing)
            return real(self, *args, **kwargs) if timing is absent else real(self, *args, timing=timing, **kwargs)
        with unittest.mock.patch.object(bgeo.ManifoldGeometryOps, 'aligned_padded_frame', member):
            for name, call in (('padded_start', lambda: problem.padded_start(x, old, max_passes=2)),
                               ('gradient_descent', lambda: problem.gradient_descent(x, n_iter=1,
                                                                                  g0_reference='cone')),
                               ('newton_cg', lambda: problem.newton_cg(x, max_newton=1, padded_from=old,
                                                                    g0_reference='cone')),
                               ('newton_cg(timing=True)', lambda: problem.newton_cg(x, max_newton=1, timing=True,
                                                                                 padded_from=old, g0_reference='cone'))):
                with self.subTest(call=name):
                    calls.clear()
                    call()
                    want = {'padded_start': [False], 'gradient_descent': [False], 'newton_cg': [False, False],
                            'newton_cg(timing=True)': [True, True]}[name]
                    self.assertEqual(calls, want)

    def test_a_member_that_reads_no_seconds(self):
        """A custom member that takes ``timing`` and returns ``None`` for the seconds: the timed run succeeds, reports
        its passes ``None`` (the alignment is still timed whole), and equals the untimed run and the stock member's,
        bitwise."""
        setup, old, _, _ = fit_case('ragged')
        kw = dict(max_newton=2, padded_from=old, g0_reference='cone')
        stock = optimizer_tests.untimed(setup.problem.newton_cg(setup.x0_cores, **kw))
        problem = setup.problem.with_(geom=_NoSecondsMember())
        seen = []
        on = problem.newton_cg(setup.x0_cores, timing=True, callback=seen.append, **kw)
        optimizer_tests.check_timing(self, on[1], seen)
        record = seen[0].timing
        self.assertIsNone(record.alignment_passes)
        self.assertIsNone(record.reference_passes)
        self.assertGreater(record.alignment, 0.0)
        self.assertEqual(optimizer_tests.untimed(on), optimizer_tests.untimed(problem.newton_cg(setup.x0_cores, **kw)))
        self.assertEqual(optimizer_tests.untimed(on), stock)

    def test_a_member_without_timing_meets_python_s_type_error(self):
        """The optimizers pass ``timing`` always, so a member without it (2026.4.0's fixed signature) raises Python's
        own ``TypeError`` at its first call, timed or not (the words are Python's: the type only)."""
        setup, old, _, _ = fit_case('ragged')
        problem, x = setup.problem.with_(geom=_WithoutTimingMember()), setup.x0_cores
        for name, call in (('padded_start', lambda: problem.padded_start(x, old, max_passes=2)),
                           ('newton_cg', lambda: problem.newton_cg(x, max_newton=1, padded_from=old)),
                           ('newton_cg(timing=True)', lambda: problem.newton_cg(x, max_newton=1, padded_from=old,
                                                                                timing=True)),
                           ('gradient_descent', lambda: problem.gradient_descent(x, n_iter=1, g0_reference='cone'))):
            with self.subTest(call=name):
                with self.assertRaises(TypeError):
                    call()

    def test_the_member_s_return_is_checked(self):
        """A member that takes ``timing`` and returns anything but a tuple of four elements -- 2026.5.0's two, P16's
        three, five, or a list of four -- is refused where the optimizers call it, through ``padded_start``,
        ``newton_cg(padded_from=)`` and the ``'cone'`` reference, in the optimizers' words naming the geometry's class
        and the protocol (the whole message): a ``ValueError`` for a tuple of another length, a ``TypeError`` for
        anything else. Returning the stock member's four, each call gives the stock member's result, bitwise."""
        setup, old, _, _ = fit_case('ragged')
        x = setup.x0_cores
        protocol = ("; the Geometry protocol's member returns a tuple of four elements, (frame, centers, movements, "
                    "seconds), seconds None unless timing=True (see t3toolbox.backend.optimization.optimizers.Geometry)")
        calls = {'padded_start': lambda p: p.padded_start(x, old, max_passes=2),
                 'newton_cg(padded_from=)': lambda p: optimizer_tests.untimed(p.newton_cg(x, max_newton=1,
                                                                                          padded_from=old)),
                 "g0_reference='cone'": lambda p: p.gradient_descent(x, n_iter=1, g0_reference='cone')[0]}
        for label, cut, error, given in (('two elements (2026.5.0)', lambda out: (out[0], out[2]), ValueError,
                                          'a tuple of 2 elements'),
                                         ('three elements (P16)', lambda out: out[:3], ValueError,
                                          'a tuple of 3 elements'),
                                         ('five elements', lambda out: out + (None,), ValueError,
                                          'a tuple of 5 elements'),
                                         ('a list of four', list, TypeError, 'a list')):
            problem = setup.problem.with_(geom=_member_returning(cut))
            words = 'MyGeometry.aligned_padded_frame returned %s%s' % (given, protocol)
            for name, call in calls.items():
                with self.subTest(member=label, call=name):
                    with self.assertRaisesRegex(error, '^' + re.escape(words) + '$'):
                        call(problem)
        four = setup.problem.with_(geom=_member_returning(lambda out: out))
        for name, call in calls.items():
            with self.subTest(member='four elements', call=name):
                self.assertEqual(optimizer_tests.canonical(call(four)), optimizer_tests.canonical(call(setup.problem)))


def dense_probe_gradient(ww, residual):
    """The ambient misfit gradient of a probe fit: sum_w sum_m residual[m][w, i_m] prod_(j != m) ww[j][w, i_j]."""
    d = len(ww)
    letters = 'abcdefgh'[:d]
    G = 0.0
    for m in range(d):
        operands = [residual[m]] + [ww[j] for j in range(d) if j != m]
        subs = ['w' + letters[m]] + ['w' + letters[j] for j in range(d) if j != m]
        G = G + np.einsum(','.join(subs) + '->' + letters, *operands)
    return G


def dense_tied_project(dense, S, groups, X):
    """The orthogonal projection of the dense S onto the TIED tangent space at the dense frames of the point X: the
    TT directions as they are, and per group one shared Tucker coordinate V moving every member's factor,
    sum_(i in g) Y_i x_i V with Y_i = X x_i D_i^T (the untied up-frame Tucker columns are replaced)."""
    import math
    D, phi, psi, U = dense
    N = S.shape
    d = len(N)
    cols, tucker = [], {}
    for i in range(d):
        nx, ny = math.prod(N[:i]), math.prod(N[i + 1:])
        cols.append(np.einsum('xa,in,yb->xiyanb', phi[i], D[i], psi[i + 1]).reshape(math.prod(N), -1))
        Y = np.einsum('xiy,in->xny', X.reshape(nx, N[i], ny), D[i])
        tucker[i] = np.einsum('ij,xny->xiyjn', np.eye(N[i]), Y).reshape(math.prod(N), -1)
    for group in groups:
        cols.append(sum(tucker[i] for i in group))
    Q, s, _ = np.linalg.svd(np.concatenate(cols, axis=1), full_matrices=False)
    Q = Q[:, s > 1e-9 * s[0]]
    return (Q @ (Q.T @ S.ravel())).reshape(S.shape)


if __name__ == '__main__':
    unittest.main()


class TestThePaddedFrameCenters(unittest.TestCase):
    """P16 part 1: the members return the aligned frame's centers, the old point's zero-padded (zeros from the zero
    tensor). Checked against the frame through the consistency residual (the tensor with each center in the frame's
    hole, against the base point), and against an independent dense construction: the probe ``z`` read through the
    centers equals ``dense_probe`` of ``x0``."""

    PASSES = {'no pass': dict(max_passes=0), 'one pass': dict(max_passes=1), 'defaults': {}}

    def residual(self, layer, frame, centers):
        if layer == 'ragged':
            return np.asarray(fvo.fv_centers_consistency_residual(frame, centers))
        return np.asarray(ufvo.ufv_centers_consistency_residual(frame, centers))

    def test_consistent_and_reproducing_x0(self):
        for layer in LAYERS:
            setup, _, _, x0 = fit_case(layer)
            ww = [np.random.RandomState(5).randn(9, n) for n in SHAPE]
            want = probing.dense_probe(np.asarray(x0.to_dense()), ww)
            for name, kw in self.PASSES.items():
                for x_old in ('old', None):
                    with self.subTest(layer=layer, passes=name, old='the old point' if x_old else 'the zero tensor'):
                        frame, centers, movements, seconds = aligned_by_member(layer, x_old, **kw)
                        self.assertIsNone(seconds)                                  # untimed
                        self.assertLess(float(self.residual(layer, frame, centers).max()), 1e-12)
                        if x_old is None:                                   # the cone: zero centers, a zero point
                            self.assertTrue(all(not np.any(a) for a in center_arrays(centers)))
                            continue
                        sample = ww if layer == 'ragged' else packing.pack_vectors(ww, N=frame[0].shape[-1])
                        (z,) = sv.sampling_variables('probe', frame, sample, ('z',), centers=centers)
                        z = z if layer == 'ragged' else [np.asarray(z[i])[..., :n] for i, n in enumerate(SHAPE)]
                        self.assertLess(max(float(np.max(np.abs(a - b))) for a, b in zip(z, want)),
                                        1e-12 * max(float(np.max(np.abs(b))) for b in want))

    def test_a_stack_and_garbage_in_the_old_point(self):
        """C = (2,), both layers through the members with a fixed hint (one tensor projected at each frame); on the
        uniform layer the old point carries garbage in its padding, which must not reach the centers."""
        np.random.seed(17)
        C = (2,)
        x_old = t3.TuckerTensorTrain.randn(SHAPE, *OLD, stack_shape=C)
        x0 = x_old.resize(SHAPE, *TARGET)
        hint = t3.TuckerTensorTrain.randn(SHAPE, *TARGET, stack_shape=C)
        geom = bgeo.ManifoldGeometryOps()
        frame, centers, _, _ = geom.aligned_padded_frame(x0.data, x_old.data, _project_fixed_hint, hint.data,
                                                         max_passes=3)
        self.assertEqual(self.residual('ragged', frame, centers).shape, C)
        self.assertLess(float(self.residual('ragged', frame, centers).max()), 1e-12)
        ux0 = ut3.UniformTuckerTensorTrain.from_t3(x0, N=8)
        ux_old = ut3.UniformTuckerTensorTrain.from_t3(x_old, N=8, n=4, r=4)
        ind = type(ux_old)(np.ones_like(ux_old.data[0]), np.ones_like(ux_old.data[1]), ux_old.shape,
                           ux_old.masks).apply_masks()
        dirty = (ux_old.data[0] + 1e3 * (1 - np.asarray(ind.data[0])), ux_old.data[1] - 1e3 * (1 - np.asarray(ind.data[1])),
                 ux_old.data[2], ux_old.data[3])
        uhint = ut3.UniformTuckerTensorTrain.from_t3(hint, N=8)
        ugeom = bgeo.UniformManifoldGeometryOps.from_point(ux0.data)
        for old in (ux_old.data, dirty):
            uframe, ucenters, _, _ = ugeom.aligned_padded_frame((ux0.data[0], ux0.data[1]), old,
                                                                _uniform_project_fixed_hint, uhint.data, max_passes=3)
            residual = self.residual('uniform', uframe, ucenters)
            self.assertEqual(residual.shape, C)
            self.assertLess(float(residual.max()), 1e-12)

    def test_the_uniform_helper_ignores_garbage_in_the_old_centers(self):
        _, _, _, x0 = fit_case('uniform')
        x_old = t3.TuckerTensorTrain.randn(SHAPE, *OLD)
        ux_old = ut3.UniformTuckerTensorTrain.from_t3(x_old, N=8, n=4, r=4)
        old_frame, coordinates = ufc.ut3_orthogonal_representations(ux_old.data)
        old_masks = umasking.ufv_coordinate_masks(old_frame[5])
        ux0 = ut3.UniformTuckerTensorTrain.from_t3(x0, N=8)
        frame = bgeo.UniformManifoldGeometryOps.from_point(ux0.data).base_point((ux0.data[0], ux0.data[1]))[0]
        V, H = (np.asarray(a) for a in coordinates[:2])
        ones = umasking.ufv_apply_coordinates_masks((np.ones_like(V), np.ones_like(H)), old_frame[4], old_masks)
        dirty = (V + 1e3 * (1 - np.asarray(ones[0])), H - 1e3 * (1 - np.asarray(ones[1])))
        clean = uniform_padded_frames.ufv_padded_centers(coordinates, old_masks, frame)
        got = uniform_padded_frames.ufv_padded_centers(dirty, old_masks, frame)
        for a, b in zip(got, clean):
            self.assertTrue(np.array_equal(a, b))
        self.assertTrue(any(np.any(a) for a in clean))

    def test_the_uniform_helper_reads_real_slots_anywhere(self):
        """The helper places the old centers' REAL slots first, in their order, wherever they sit: the old centers with
        the last (padded) slot of every rank axis moved to the front (the masks moved alike, so the real slots no longer
        form a prefix, and keep their order) give the same padded centers."""
        _, _, _, x0 = fit_case('uniform')
        x_old = t3.TuckerTensorTrain.randn(SHAPE, *OLD)
        ux_old = ut3.UniformTuckerTensorTrain.from_t3(x_old, N=8, n=4, r=4)
        old_frame, (V, H) = ufc.ut3_orthogonal_representations(ux_old.data)
        down, up, left, right = umasking.ufv_coordinate_masks(old_frame[5])
        ux0 = ut3.UniformTuckerTensorTrain.from_t3(x0, N=8)
        frame = bgeo.UniformManifoldGeometryOps.from_point(ux0.data).base_point((ux0.data[0], ux0.data[1]))[0]
        for m in (down, up, left, right):
            self.assertFalse(np.any(np.asarray(m)[..., -1]))                    # the last slot is padding everywhere
        pu, pl, pd, pr = (np.roll(np.arange(m.shape[-1]), 1) for m in (up, left, down, right))
        V2 = np.asarray(V)[..., pu, :]
        H2 = np.asarray(H)[..., pl, :, :][..., pd, :][..., pr]
        masks2 = (np.asarray(down)[..., pd], np.asarray(up)[..., pu], np.asarray(left)[..., pl],
                  np.asarray(right)[..., pr])
        self.assertFalse(all(np.array_equal(a, b) for a, b in zip(masks2, (down, up, left, right))))
        want = uniform_padded_frames.ufv_padded_centers((V, H), (down, up, left, right), frame)
        got = uniform_padded_frames.ufv_padded_centers((V2, H2), masks2, frame)
        for a, b in zip(got, want):
            self.assertTrue(np.array_equal(a, b))
