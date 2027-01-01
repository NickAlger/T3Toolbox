# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""Tests for the augmented start: its working-rank rule and ``fitting.augmented_start`` (the aligned-padded-frame plan's
T19 and T14, as the augmented start now stands: one function beside the geometry, called before ``newton_cg``).

T19: ``ranks.oversampled_ranks``, the one home of the working-rank rule ("``+p`` on every Tucker rank and interior
bond, structurally minimal, never below the input"), on integer sequences (Python-int tuples out) and on
per-stack-element ``(d,)+C`` / ``(d+1,)+C`` rank arrays (each element its own sequence call).

T14 (both layers unless stated):

- **(a)** ``require_frame_structure`` through ``local_model(base_point=)``: one rejection per family with every
  other byte identical (each ragged store's shapes; each uniform coordinate-mask family; each boundary entry;
  ``shape``; a padded width); it accepts ``geom.base_point(x)`` and the augmented start; a geometry without the member
  raises.
- **(b)** ``augmented_start`` gives a start of ``x0`` (``x_old`` zero-padded) that ``newton_cg(start_base_point=)`` takes;
  its movements are floats, one per pass; its seconds a positive float; ``max_passes=0`` is the hint-free augmented frame
  (compacted on the uniform layer); from the zero tensor the aligned start sees more of the gradient than the hint-free
  one (the reference a caller computes there); a stack is refused.
- **(e)** ``augmented_start`` on ``probe_derivatives`` at d = 4: the uniform loop against the ragged one.
- **(f)** A shared problem, both layers: one pass against the dense oracle with the TIED tangent projection, from
  each layer's own old frame and start (they differ in span at a shared point: a basis choice at singular-value
  ties).
- **(g1)** At a full-rank point and a gauge-rotated frame of it, the exact model passes the FD criterion and matches
  the default frame's quadratic; **(g2)** exact Newton from an augmented start is finite and descends.
- **(h)** A rank-0 and a partially-zero-rank old point give the empty frame's start.

(T14 (i), the uniform ``use_jit`` paths, is in ``tests/test_dispatch.py``, where x64 is on.) numpy-only.

P16 part 1 (``TestTheAugmentedFrameCenters``): ``augmented_start`` returns the aligned frame's centers, the old point's
zero-padded (zeros from the zero tensor): consistent with the frame to rounding (``fv_centers_consistency_residual`` and
its uniform twin) with zero, one and the default passes; the probe ``z`` read through them equals ``dense_probe`` of
``x0``; garbage in the uniform old point's padding does not reach them; the uniform helper ignores garbage in the old
centers' padding and reads real slots anywhere.
"""
import itertools
import os
import sys
import unittest

import numpy as np

import _frames_as_data as frames_as_data
import t3toolbox.backend.optimization.fitting as bfit
import t3toolbox.tucker_tensor_train as t3
import t3toolbox.uniform_tucker_tensor_train as ut3
import t3toolbox.manifold as t3m
import t3toolbox.backend.optimization.geometry as bgeo
import t3toolbox.backend.algebra.augmented_frames as augmented_frames
import t3toolbox.backend.algebra.fv_conversions as fvc
import t3toolbox.backend.algebra.ufv_conversions as ufc
import t3toolbox.backend.algebra.ranks as ranks
import t3toolbox.backend.algebra.sharing as sharing_module
import t3toolbox.backend.algebra.tv_operations as tvo
import t3toolbox.backend.algebra.fv_operations as fvo
import t3toolbox.backend.algebra.ufv_operations as ufvo
import t3toolbox.backend.algebra.ufv_masking as umasking
import t3toolbox.backend.sampling.packing as packing
import t3toolbox.backend.sampling.probing as probing
import t3toolbox.backend.sampling.sampling_variables as sv
import t3toolbox.backend.base.corewise as cw
import t3toolbox.backend.optimization.uniform_fitting as uf
from t3toolbox.backend.optimization.fitting import ProbeBatch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _augmented_frame_oracles as oracles
import _uniform_augmented_frame_testing as testing
import test_uniform_augmented_frame as uniform_tests      # loop_case: both layers' loop level (a module: no re-collection)
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))   # tests/
import _derivative_data as dd       # derivative data from the merged methods (P13b)
from _masking_caller import masked_sampling_variables, orthogonal_representations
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
        with self.assertRaisesRegex(ValueError, 'non-negative int'):
            ranks.oversampled_ranks(*args, -1)
        for p in (1.0, True, None):
            with self.subTest(p=p), self.assertRaisesRegex(TypeError, 'oversampled_ranks: p must'):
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
    fit of a random point at the target ranks, x0 = x_old zero-padded to them. ``layer``: 'ragged' | 'uniform'; the
    uniform x_old is padded to x0's widths."""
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
    return Setup(*F.uniform(fit, ux0, sharing)), padded_like(ux0.data, x_old).data, x_old, x0


def padded_like(cores, x):
    """The ragged ``x`` as a uniform T3 at the widths of the supercores ``cores``."""
    n, N = cores[0].shape[-2:]
    return ut3.UniformTuckerTensorTrain.from_t3(x, N=N, n=n, r=cores[1].shape[-1])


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
                start, _, _ = problem.augmented_start(old, *TARGET, oversampled_passes=1, max_passes=2)
                problem.local_model(x, base_point=start)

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

    def test_a_corewise_geometry_refuses_a_base_point(self):
        """On a corewise geometry the base point is the point itself: a given one is refused, by class."""
        fit = F.fit(bgeo.CorewiseGeometryOps(), 'probe', [np.ones((3, n)) for n in SHAPE],
                    [np.ones((3, n)) for n in SHAPE])
        x = t3.TuckerTensorTrain.randn(SHAPE, *TARGET).data
        with self.assertRaisesRegex(ValueError, 'base_point= needs a manifold geometry'):
            fit.local_model(x, base_point=bgeo.ManifoldGeometryOps().base_point(x))


class TestAugmentedStart(unittest.TestCase):
    """(b)."""

    def test_a_start_of_x0_for_newton(self):
        """The start is x0 as a base point: its model's objective is x0's, and Newton takes it."""
        for layer in LAYERS:
            with self.subTest(layer=layer):
                setup, old, _, _ = fit_case(layer)
                problem, x = setup.problem, setup.x0_cores
                start, movements, seconds = problem.augmented_start(old, *TARGET)
                lm = problem.local_model(x, base_point=start)
                self.assertAlmostEqual(float(lm.f), float(problem.objective(x)), delta=1e-11 * float(lm.f))
                _, stats = problem.newton_cg(x, max_newton=3, start_base_point=start)
                self.assertLess(stats['losses'][-1], stats['losses'][0])
                self.assertTrue(all(type(m) is float for m in movements) and 0 < len(movements) <= 10)
                self.assertTrue(type(seconds) is float and seconds > 0.0)

    def test_zero_passes_is_the_hint_free_start(self):
        for layer in LAYERS:
            with self.subTest(layer=layer):
                setup, old, _, _ = fit_case(layer)
                (got, _), movements, _ = setup.problem.augmented_start(old, *TARGET, max_passes=0, seed=3)
                self.assertEqual(movements, ())
                if layer == 'ragged':
                    want = augmented_frames.fv_augment_frame(fvc.t3_orthogonal_representations(old)[0], *ranks.compute_orthogonal_representation_ranks(SHAPE, *TARGET), seed=3)[0]
                else:
                    widths = tuple(m.shape[-1] for m in setup.problem.geom.coordinate_masks)
                    want = frames_as_data.ufv_compact_frame(frames_as_data.ufv_augmented_frame(
                        orthogonal_representations(old)[0], *TARGET, seed=3)[0], widths)
                for a, b in zip(got[:4], want[:4]):
                    for x_, y_ in (zip(a, b) if layer == 'ragged' else ((a, b),)):
                        self.assertLessEqual(float(np.max(np.abs(np.asarray(x_) - y_), initial=0.0)), 1e-14)

    def test_from_the_zero_tensor(self):
        """From the zero tensor: zero centers, and the aligned frame sees more of the misfit gradient there than the
        hint-free start (the reference ``‖Π g(0)‖`` a caller computes at it, as the cone reference was)."""
        for layer in LAYERS:
            with self.subTest(layer=layer):
                setup, _, _, _ = fit_case(layer)
                problem, x = setup.problem, setup.x0_cores
                zero = t3.TuckerTensorTrain.zeros(SHAPE, (0,) * 4, (1, 0, 0, 0, 1))
                zero = zero.data if layer == 'ragged' else padded_like(x, zero).data

                def gradient_norm(**kw):
                    start, _, _ = problem.augmented_start(zero, *TARGET, **kw)
                    self.assertTrue(all(not np.any(c) for part in start[1] for c in (
                        part if isinstance(part, tuple) else (part,))))
                    lm = problem.local_model(cw.corewise_scale(x, 0.0), base_point=start)
                    g = lm.riesz(lm.gradient)
                    return float(problem.geom.inner(lm.frame, g, g)) ** 0.5
                cone = gradient_norm()
                self.assertEqual(cone, gradient_norm())                                      # deterministic
                self.assertGreater(cone, gradient_norm(max_passes=0))

    def test_a_stack_is_refused(self):
        setup, _, _, _ = fit_case('ragged')
        x_old = t3.TuckerTensorTrain.randn(SHAPE, *OLD, stack_shape=(2,))
        with self.assertRaisesRegex(ValueError, r'augmented_start: x_old\..* has shape(.|\n)*It takes no stack'):
            setup.problem.augmented_start(x_old.data, *TARGET)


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
                (Fr, _), mr, _ = rs.problem.augmented_start(rold, *TARGET, **kw)
                (Fu, _), mu, _ = us.problem.augmented_start(uold, *TARGET, **kw)
                if tol is not None:                                           # both stopped on tol, not the cap
                    self.assertLess(max(len(mr), len(mu)), 300)
                self.assertLessEqual(frame_distance(ragged_view('uniform', Fu), Fr), bound)

    def shared_one_pass(self, layer):
        """One pass (p = 0) of the shared problem's augmented start against the dense pass from the SAME layer's old frame
        and hint-free start, with the hint projected onto the TIED tangent space (the shared geometry's projection).
        Each layer's own: at a shared point the Tucker factors are orthonormal (singular values all 1), and the two
        layers' orthogonal representations then choose different bases of the same subspaces, so their hint-free
        starts differ in span."""
        shape, sharing = (5, 6, 6, 5), (0, 1, 1, 0)
        groups = sharing_module.validate_sharing(sharing, shape)
        stores = ranks.compute_orthogonal_representation_ranks(shape, *TARGET)
        setup, old, x_old, x0 = fit_case(layer, shape=shape, sharing=sharing, M=60)
        (F, _), movements, _ = setup.problem.augmented_start(old, *TARGET, oversampling=0, oversampled_passes=0, max_passes=1)
        if layer == 'ragged':
            old_frame = fvc.t3_orthogonal_representations(old)[0]
            start = augmented_frames.fv_augment_frame(old_frame, *stores, sharing=sharing)[0]
        else:
            old_frame = ragged_view(layer, orthogonal_representations(old)[0])
            start = ragged_view(layer, setup.problem.augmented_start(old, *TARGET, max_passes=0)[0][0])
        ragged_problem = fit_case('ragged', shape=shape, sharing=sharing, M=60)[0].problem   # the same fit
        residual = [a - b for a, b in zip(x0.probe(ragged_problem.batch.sample), ragged_problem.batch.y)]
        G = dense_probe_gradient(ragged_problem.batch.sample, residual)
        start_dense = oracles.dense_frames(start)
        dense, move = oracles.dense_pass(oracles.dense_frames(old_frame), start_dense,
                                     dense_tied_project(start_dense, G, groups, x0.to_dense()), stores,
                                     ('D', 'U', 'L', 'R'), groups)
        self.assertLessEqual(max(oracles.distances(oracles.dense_frames(ragged_view(layer, F)), dense).values()), 1e-9)
        self.assertLessEqual(abs(movements[0] - move), 1e-9)

    def test_shared_one_pass(self):
        """(f), both layers: the tied projection at an augmented frame is the dense tied projection."""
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
        scale = 1.0 / float(problem.geom.inner(F_rot, p_rot, p_rot)) ** 0.5
        f = lambda t: float(problem.objective(rotated.retract(cw.corewise_scale(p_rot, t * scale))))
        fd = (f(1e-3) - 2 * f(0.0) + f(-1e-3)) / 1e-6
        self.assertLessEqual(abs(q_rot * scale ** 2 - fd), 1e-4 * abs(fd))

    def test_exact_newton_from_a_augmented_start(self):
        """(g2): finite, and the objective decreases."""
        setup, old, _, _ = fit_case('ragged', kind='probe_derivatives')
        start, _, _ = setup.problem.augmented_start(old, *TARGET)
        _, stats = setup.problem.newton_cg(setup.x0_cores, max_newton=6, hessian='exact', start_base_point=start)
        self.assertTrue(all(np.isfinite(stats['losses'])))
        self.assertLess(stats['losses'][-1], stats['losses'][0])

    def test_zero_rank_old_points(self):
        """(h): a rank-0 and a partially-zero-rank old point (Tucker (0,2,2), TT (1,0,2,1)): the empty frame's
        start."""
        shape, target = (4, 5, 6), ((2, 2, 2), (1, 2, 2, 1))
        ww = [np.random.RandomState(2).randn(7, n) for n in shape]
        batch = ProbeBatch((), ww, [np.zeros((7, n)) for n in shape])
        want = augmented_frames.fv_augment_frame(augmented_frames.fv_empty_frame(shape), *ranks.compute_orthogonal_representation_ranks(shape, *target))[0]
        uwant = fvo.fv_zero_point_frame(want)      # on the uniform layer the start from zero is the canonical zero-point frame
        ubatch = uf.pack_batch(batch, 6)
        for name, ranks_ in {'rank 0': ((0, 0, 0), (1, 0, 0, 1)), 'partially zero': ((0, 2, 2), (1, 0, 2, 1))}.items():
            with self.subTest(old=name):
                x_old = t3.TuckerTensorTrain.zeros(shape, *ranks_)
                (got, _), _, _ = bfit.augmented_start(batch, x_old.data, *target, max_passes=0)
                for a, b in zip(got, want):
                    self.assertTrue(all(np.array_equal(x_, y_) for x_, y_ in zip(a, b)))
                ux_old = ut3.UniformTuckerTensorTrain.from_t3(x_old, N=6, n=2, r=2)
                (ugot, _), _, _ = bfit.augmented_start(ubatch, ux_old.data, *target, max_passes=0)
                for a, b in zip(ufc.ut3frame_to_t3frame(tuple(ugot[:4]), shape, ugot[5]), uwant):
                    for x_, y_ in zip(a, b):
                        self.assertLessEqual(float(np.max(np.abs(x_ - y_), initial=0.0)), 1e-14)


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


class TestTheAugmentedFrameCenters(unittest.TestCase):
    """P16 part 1: augmented_start returns the aligned frame's centers, the old point's zero-padded (zeros from the zero
    tensor). Checked against the frame through the consistency residual (the tensor with each center in the frame's
    hole, against the base point), and against an independent dense construction: the probe ``z`` read through the
    centers equals ``dense_probe`` of ``x0``."""

    PASSES = {'no pass': dict(max_passes=0), 'one pass': dict(oversampled_passes=0, max_passes=1), 'defaults': {}}

    def assert_consistent(self, layer, frame, centers):
        error, norm = (fvo.fv_centers_consistency_residual(frame, centers) if layer == 'ragged' else
                       ufvo.ufv_centers_consistency_residual(frame[:4], centers, frame[4], frame[5]))
        self.assertTrue(np.all(error <= 1e-12 * norm))                      # 0 <= 0 at the zero tensor

    def test_consistent_and_reproducing_x0(self):
        for layer in LAYERS:
            setup, old, _, x0 = fit_case(layer)
            ww = [np.random.RandomState(5).randn(9, n) for n in SHAPE]
            want = probing.dense_probe(np.asarray(x0.to_dense()), ww)
            zero = t3.TuckerTensorTrain.zeros(SHAPE, (0,) * 4, (1, 0, 0, 0, 1))
            zero = zero.data if layer == 'ragged' else padded_like(setup.x0_cores, zero).data
            for name, kw in self.PASSES.items():
                for x_old in (old, None):
                    with self.subTest(layer=layer, passes=name, old='the zero tensor' if x_old is None else 'x_old'):
                        (frame, centers), _, _ = setup.problem.augmented_start(zero if x_old is None else x_old, *TARGET,
                                                                            **kw)
                        self.assert_consistent(layer, frame, centers)
                        if x_old is None:                                   # zero centers: the zero tensor
                            self.assertTrue(all(not np.any(a) for part in centers for a in (
                                part if isinstance(part, tuple) else (part,))))
                            continue
                        sample = ww if layer == 'ragged' else packing.pack_vectors(ww, N=frame[0].shape[-1])
                        (z,) = masked_sampling_variables('probe', frame, sample, ('z',), centers=centers)
                        z = z if layer == 'ragged' else [np.asarray(z[i])[..., :n] for i, n in enumerate(SHAPE)]
                        self.assertLess(max(float(np.max(np.abs(a - b))) for a, b in zip(z, want)),
                                        1e-12 * max(float(np.max(np.abs(b))) for b in want))

    def test_garbage_in_the_old_point(self):
        """On the uniform layer the old point carries garbage in its padding, which must not reach the centers."""
        setup, _, x_old, _ = fit_case('uniform')
        ux_old = ut3.UniformTuckerTensorTrain.from_t3(x_old, N=setup.x0_cores[0].shape[-1], n=4, r=4)
        ind = type(ux_old)(np.ones_like(ux_old.data[0]), np.ones_like(ux_old.data[1]), ux_old.shape,
                           ux_old.masks).apply_masks()
        dirty = (ux_old.data[0] + 1e3 * (1 - np.asarray(ind.data[0])), ux_old.data[1] - 1e3 * (1 - np.asarray(ind.data[1])),
                 ux_old.data[2], ux_old.data[3])
        clean = setup.problem.augmented_start(ux_old.data, *TARGET, max_passes=3)[0]
        for old in (ux_old.data, dirty):
            (frame, centers), _, _ = setup.problem.augmented_start(old, *TARGET, max_passes=3)
            self.assert_consistent('uniform', frame, centers)
            self.assertTrue(all(np.array_equal(a, b) for a, b in zip(centers, clean[1])))

    def test_the_uniform_helper_ignores_garbage_in_the_old_centers(self):
        _, _, _, x0 = fit_case('uniform')
        x_old = t3.TuckerTensorTrain.randn(SHAPE, *OLD)
        ux_old = ut3.UniformTuckerTensorTrain.from_t3(x_old, N=8, n=4, r=4)
        old_frame, coordinates = orthogonal_representations(ux_old.data)
        old_masks = umasking.ufv_coordinate_masks(old_frame[5])
        ux0 = ut3.UniformTuckerTensorTrain.from_t3(x0, N=8)
        frame = bgeo.UniformManifoldGeometryOps.from_point(ux0.data).base_point((ux0.data[0], ux0.data[1]))[0]
        V, H = (np.asarray(a) for a in coordinates[:2])
        ones = umasking.ufv_apply_coordinates_masks((np.ones_like(V), np.ones_like(H)), old_frame[4], old_masks)
        dirty = (V + 1e3 * (1 - np.asarray(ones[0])), H - 1e3 * (1 - np.asarray(ones[1])))
        clean = frames_as_data.ufv_augmented_centers(coordinates, old_masks, frame)
        got = frames_as_data.ufv_augmented_centers(dirty, old_masks, frame)
        for a, b in zip(got, clean):
            self.assertTrue(np.array_equal(a, b))
        self.assertTrue(any(np.any(a) for a in clean))

    def test_the_uniform_helper_reads_real_slots_anywhere(self):
        """The helper places the old centers' REAL slots first, in their order, wherever they sit: the old centers with
        the last (padded) slot of every rank axis moved to the front (the masks moved alike, so the real slots no longer
        form a prefix, and keep their order) give the same padded centers. The two boundary legs are not such an axis: a slot of a leg
        is not moved, so a frame whose leg has another real slot is refused."""
        _, _, _, x0 = fit_case('uniform')
        x_old = t3.TuckerTensorTrain.randn(SHAPE, *OLD)
        ux_old = ut3.UniformTuckerTensorTrain.from_t3(x_old, N=8, n=4, r=4)
        old_frame, (V, H) = orthogonal_representations(ux_old.data)
        down, up, left, right = umasking.ufv_coordinate_masks(old_frame[5])
        ux0 = ut3.UniformTuckerTensorTrain.from_t3(x0, N=8)
        frame = bgeo.UniformManifoldGeometryOps.from_point(ux0.data).base_point((ux0.data[0], ux0.data[1]))[0]
        for m in (down, up, left, right):
            self.assertFalse(np.any(np.asarray(m)[..., -1]))                    # the last slot is padding everywhere
        pu, pl, pd, pr = (np.roll(np.arange(m.shape[-1]), 1) for m in (up, left, down, right))
        V2 = np.asarray(V)[..., pu, :]
        H2, left2, right2 = np.asarray(H)[..., pd, :], np.array(left), np.array(right)
        H2[1:], left2[1:] = H2[1:][..., pl, :, :], left2[1:][..., pl]
        H2[:-1], right2[:-1] = H2[:-1][..., pr], right2[:-1][..., pr]
        masks2 = (np.asarray(down)[..., pd], np.asarray(up)[..., pu], left2, right2)
        self.assertFalse(all(np.array_equal(a, b) for a, b in zip(masks2, (down, up, left, right))))
        want = frames_as_data.ufv_augmented_centers((V, H), (down, up, left, right), frame)
        got = frames_as_data.ufv_augmented_centers((V2, H2), masks2, frame)
        for a, b in zip(got, want):
            self.assertTrue(np.array_equal(a, b))
        for leg, k, moved in (('left', 2, np.asarray(left)[..., pl]), ('right', 3, np.asarray(right)[..., pr])):
            masks3 = masks2[:k] + (moved,) + masks2[k + 1:]
            with self.assertRaisesRegex(ValueError, leg + r'\[.\] of the old frame .* do not fit'):
                frames_as_data.ufv_augmented_centers((V2, H2), masks3, frame)


if __name__ == '__main__':
    unittest.main()
