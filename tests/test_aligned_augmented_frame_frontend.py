# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""The aligned augmented frame's frontend twins and the frontend augmented start.

- **Each twin is its backend call** (bitwise; on the ragged layer the alignment first makes the old frame orthonormal, and the
  space is compared): ``T3BasePoint.augmented`` / ``UT3BasePoint.augmented``, the
  loop twins ``fv_aligned_augmented_frame`` / ``ufv_aligned_augmented_frame`` (a frame in, a frame out, ``project`` on
  frontend objects), ``T3Tangent.align_augmented`` / ``UT3Tangent.align_augmented``, the tensors' ``oversampled_ranks``, and
  ``fitting.augmented_start`` (the backend's with the old point reduced); stacks and sharing included where the
  function takes them.
- **The zero old point**: a rank-0 tensor and a partially-zero-rank one give the empty frame's start, on both layers,
  through the frame twins and through ``augmented_start``.
- **The messages** and the **safe-mode checks** (tied factors, an orthonormal start frame representing x0), which
  raise in safe mode and are skipped under ``safety.unsafe()``.

The twins' doctests run with the modules'. numpy-only (jax dispatch is in ``tests/test_dispatch.py``).
"""
import unittest

import numpy as np

import _frames_as_data as frames_as_data
from _masking_caller import orthogonal_representations, project_onto
import t3toolbox.backend.optimization.fitting as bfit
import t3toolbox.tucker_tensor_train as t3
from t3toolbox.fitting import _minimal as _fitting_minimal   # the fit's reduction to minimal ranks
import t3toolbox.uniform_tucker_tensor_train as ut3
import t3toolbox.tangent_vectors as bvf
import t3toolbox.uniform_tangent_vectors as ubv
import t3toolbox.manifold as t3m
import t3toolbox.optimizers as topt
import t3toolbox.safety as safety
import t3toolbox.backend.optimization.optimizers as bopt
import t3toolbox.backend.algebra.augmented_frames as augmented_frames
import t3toolbox.backend.algebra.fv_conversions as fvc
import t3toolbox.backend.algebra.ufv_conversions as ufc
import t3toolbox.backend.algebra.ufv_masking as ufv_masking
import t3toolbox.backend.algebra.tv_operations as tvo
import t3toolbox.backend.algebra.utv_operations as utvo
import t3toolbox.backend.optimization.uniform_fitting as uniform_fitting
import t3toolbox.backend.optimization.geometry as bgeo
import t3toolbox.fitting as fitting
from t3toolbox.fitting import ProbeBatch
import t3toolbox.backend.algebra.ranks as ranks

SHAPE, OLD, TARGET = (5, 6, 5), ((2, 2, 2), (1, 2, 2, 1)), ((3, 4, 3), (1, 3, 3, 1))
ZERO = ((0, 0, 0), (1, 0, 0, 1))
PARTIAL = ((0, 2, 2), (1, 0, 2, 1))


def equal_trees(a, b):
    """Bitwise equality of two (nested) tuples of arrays and static leaves."""
    if isinstance(a, (tuple, list)):
        return len(a) == len(b) and all(equal_trees(x, y) for x, y in zip(a, b))
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return np.array_equal(np.asarray(a), np.asarray(b))
    return a == b


def points(seed=0):
    np.random.seed(seed)
    x_old = t3.TuckerTensorTrain.randn(SHAPE, *OLD)
    hint = t3.TuckerTensorTrain.randn(SHAPE, (5, 6, 5), (1, 5, 5, 1))
    return x_old, hint, ut3.UniformTuckerTensorTrain.from_t3(x_old), ut3.UniformTuckerTensorTrain.from_t3(hint)


class TestTwinsAreTheirBackendCalls(unittest.TestCase):

    def test_frame_padded(self):
        x_old, _, ux_old, _ = points()
        P = bvf.T3BasePoint.augmented(x_old, *TARGET, seed=3)
        old_frame, old_centers = fvc.t3_orthogonal_representations(x_old.data)
        want = augmented_frames.fv_augmented_frame(old_frame, *TARGET, seed=3)
        self.assertTrue(equal_trees(P.frame.data, want))
        self.assertTrue(equal_trees(P.centers, augmented_frames.fv_augmented_centers(old_centers, want)))
        UP, split = ubv.UT3BasePoint.augmented(ux_old, *TARGET, seed=3)
        uold_frame, uold_centers = orthogonal_representations(_fitting_minimal(ux_old).data)
        uwant, usplit = frames_as_data.ufv_augmented_frame(uold_frame, *TARGET, seed=3)
        self.assertTrue(equal_trees(UP.frame.data, uwant) and split == usplit)
        self.assertTrue(equal_trees(UP.centers, frames_as_data.ufv_augmented_centers(
            uold_centers, ufv_masking.ufv_coordinate_masks(uold_frame[5]), uwant)))
        self.assertTrue(UP.to_ut3().allclose(ux_old))

    def test_frame_padded_stack_and_sharing(self):
        np.random.seed(1)
        x_stack = t3.TuckerTensorTrain.randn(SHAPE, *OLD, stack_shape=(2,))
        F = bvf.T3BasePoint.augmented(x_stack, *TARGET).frame
        self.assertTrue(equal_trees(F.data, augmented_frames.fv_augmented_frame(
            fvc.t3_orthogonal_representations(x_stack.data)[0], *TARGET)))
        sharing = (0, 1, 0)
        x_shared = t3.TuckerTensorTrain.randn(SHAPE, *OLD).share(sharing, max_tucker_ranks=OLD[0], max_tt_ranks=OLD[1])
        F = bvf.T3BasePoint.augmented(x_shared, *TARGET, sharing=sharing).frame
        self.assertTrue(equal_trees(F.data, augmented_frames.fv_augmented_frame(
            fvc.t3_orthogonal_representations(x_shared.data)[0], *TARGET, sharing=sharing)))
        self.assertTrue(np.array_equal(F.down_tucker_cores[0], F.down_tucker_cores[2]))
        ux = ut3.UniformTuckerTensorTrain.from_t3(x_stack)
        targets = (np.array([[3, 3], [4, 3], [3, 3]]), np.array([[1, 1], [3, 3], [3, 3], [1, 1]]))
        UF = ubv.UT3BasePoint.augmented(ux, *targets)[0].frame
        uwant, _ = frames_as_data.ufv_augmented_frame(orthogonal_representations(
            _fitting_minimal(ux).data)[0], *targets)
        self.assertTrue(equal_trees(UF.data, uwant))

    def assert_one_space(self, F, G, hint):
        """The projections of ``hint`` agree. The frontend makes the old frame orthonormal first, which moves it by rounding, and the sign of a new
        vector is free, so the cores are not compared."""
        a, b = (t3m.MANIFOLD.project_ambient(f, hint).to_dense() for f in (F, G))
        np.testing.assert_allclose(a, b, atol=1e-8 * np.linalg.norm(b))

    def test_loop_twins(self):
        """A frame in, a frame out, the backend's movements; ``project`` receives a frontend frame."""
        x_old, hint, ux_old, uhint = points()
        kw = dict(max_passes=4, tol=0.0)
        old = fvc.t3_orthogonal_representations(x_old.data)[0]
        seen = []

        def project(frame, h):
            seen.append(type(frame).__name__)
            return bvf.T3Tangent(frame, tvo.tv_project_t3_onto_tangent_space(frame.data, h.data))
        F, m = bvf.fv_aligned_augmented_frame(bvf.T3Frame(*old), *TARGET, hint, project, **kw)
        Fb, mb = augmented_frames.fv_aligned_augmented_frame(old, *TARGET, hint.data, tvo.tv_project_t3_onto_tangent_space,
                                                       **kw)
        np.testing.assert_allclose(m, mb, atol=1e-8)
        self.assert_one_space(F, bvf.T3Frame(*Fb), hint)
        self.assertEqual(set(seen), {'T3Frame'})
        uold = orthogonal_representations(ux_old.data)[0]
        widths = ufv_masking.ufv_frame_widths(ux_old.N, 4, 3)
        UF, um = ubv.ufv_aligned_augmented_frame(ubv._frame_of(uold), *TARGET, uhint, t3m.MANIFOLD.project_ambient,
                                              widths, **kw)
        UFb, umb = frames_as_data.ufv_aligned_augmented_frame(uold, *TARGET, uhint.data,
                                                                  project_onto, widths, **kw)
        self.assertTrue(equal_trees(UF.data, UFb) and np.array_equal(um, umb))

    def test_align_augmented_depends_on_the_tangent_only(self):
        """Ungauged and gauged coordinates of one tangent give the same tangent space (the slots' bases may differ, so the
        spaces are compared, by the projection of one tensor); another tangent gives another."""
        for seed in range(3):
            np.random.seed(seed)
            x_old = t3.TuckerTensorTrain.randn((6, 7, 5, 6), (2, 3, 2, 2), (1, 2, 3, 2, 1))
            F = bvf.T3BasePoint.augmented(x_old, (4, 6, 5, 4), (1, 4, 6, 4, 1)).frame
            raw, other = (bvf.T3Tangent(F, tuple(tuple(np.random.randn(*c.shape) for c in cores)
                                                 for cores in t3m.MANIFOLD.randn(F).coordinates)) for _ in range(2))
            T = np.random.randn(*F.shape)
            seen = [t3m.MANIFOLD.project_ambient(v.align_augmented((2, 3, 2, 2), (1, 2, 3, 2, 1))[0], T).to_dense()
                    for v in (raw, raw.gauged(), other)]
            with self.subTest(seed=seed):
                self.assertFalse(raw.is_gauged())
                self.assertLess(np.linalg.norm(seen[0] - seen[1]), 1e-12 * np.linalg.norm(T))
                self.assertGreater(np.linalg.norm(seen[0] - seen[2]), 0.05 * np.linalg.norm(T))

    def test_align_augmented(self):
        x_old, hint, ux_old, uhint = points()
        F = bvf.T3BasePoint.augmented(x_old, *TARGET).frame
        v = t3m.MANIFOLD.project_ambient(F, hint)
        F1, mv = v.align_augmented(*OLD)
        Fb, mvb = augmented_frames.tv_align_augmented_frame(F.data, v.coordinates, *OLD)
        np.testing.assert_allclose(mv, mvb, atol=1e-8)
        self.assert_one_space(F1, bvf.T3Frame(*Fb), hint)
        UP, split = ubv.UT3BasePoint.augmented(ux_old, *TARGET)
        UF = UP.frame
        uv = t3m.MANIFOLD.project_ambient(UF, uhint)
        UF1, umv = uv.align_augmented(split, update=('D', 'L'))
        UFb, umvb = frames_as_data.utv_align_augmented_frame(UF.data, uv.coordinates, split, update=('D', 'L'))
        self.assertTrue(equal_trees(UF1.data, UFb) and np.array_equal(umv, umvb))

    def test_the_same_tucker_rank_at_every_mode(self):
        """In the start, a step and the loop."""
        x_old, hint, _, _ = points()
        ranks = (3, 3, 3), TARGET[1]
        p = bvf.T3BasePoint.augmented(x_old, *ranks)
        step, _ = t3m.MANIFOLD.project_ambient(p.frame, hint).align_augmented(*OLD, *ranks)
        loop, _ = bvf.fv_aligned_augmented_frame(t3m.MANIFOLD.base_point(x_old).frame, *ranks, hint, t3m.MANIFOLD.project_ambient)
        for frame in (p.frame, step, loop):
            self.assertEqual((frame.down_ranks, frame.left_ranks), ranks)
        self.assertTrue(p.to_t3().allclose(x_old))

    def test_one_rank_for_all_is_refused(self):
        """Ranks are a sequence: one integer in its place is a ``TypeError`` that names the argument, in the start, a step and the loop."""
        x_old, hint, _, _ = points()
        v = t3m.MANIFOLD.project_ambient(bvf.T3BasePoint.augmented(x_old, *TARGET).frame, hint)
        old_frame = t3m.MANIFOLD.base_point(x_old).frame
        for name, ranks in [('tucker_ranks', (3, TARGET[1])), ('tt_ranks', (TARGET[0], 3))]:
            for call in (lambda: bvf.T3BasePoint.augmented(x_old, *ranks), lambda: v.align_augmented(*OLD, *ranks),
                         lambda: bvf.fv_aligned_augmented_frame(old_frame, *ranks, hint, t3m.MANIFOLD.project_ambient)):
                with self.subTest(name), self.assertRaisesRegex(TypeError, name):
                    call()

    def test_at_augmented_frame(self):
        """A base point at an augmented frame of its own: at the hint-free frame it is ``padded``'s result; at an aligned
        frame it is the same point; a frame with a store narrower than its own is refused."""
        x_old, hint, ux_old, uhint = points()
        np.random.seed(5)
        narrow = t3.TuckerTensorTrain.randn(SHAPE, (1, 1, 1), (1, 1, 1, 1))
        old, uold = bvf.t3_orthogonal_representations(x_old), ubv.ut3_orthogonal_representations(ux_old)
        P = bvf.T3BasePoint.augmented(x_old, *TARGET)
        self.assertTrue(equal_trees(old.at_augmented_frame(P.frame).centers, P.centers))
        UP, _ = ubv.UT3BasePoint.augmented(ux_old, *TARGET)
        self.assertTrue(uold.at_augmented_frame(UP.frame).allclose(UP))
        F, _ = bvf.fv_aligned_augmented_frame(old.frame, *TARGET, hint, t3m.MANIFOLD.project_ambient, max_passes=3)
        self.assertTrue(old.at_augmented_frame(F).to_t3().allclose(x_old))
        UF, _ = ubv.ufv_aligned_augmented_frame(uold.frame, *TARGET, uhint, t3m.MANIFOLD.project_ambient,
                                             ufv_masking.ufv_frame_widths(ux_old.N, 4, 3), max_passes=3)
        self.assertTrue(uold.at_augmented_frame(UF).to_ut3().allclose(ux_old))
        with self.assertRaisesRegex(ValueError, 'old_centers'):
            old.at_augmented_frame(bvf.t3_orthogonal_representations(narrow).frame)
        with self.assertRaisesRegex(ValueError, 'old_masks'):
            uold.at_augmented_frame(ubv.ut3_orthogonal_representations(ut3.UniformTuckerTensorTrain.from_t3(narrow)).frame)

    def test_oversampled_ranks(self):
        x_old, _, ux_old, _ = points()
        self.assertEqual(x_old.oversampled_ranks(2, sharing=(0, 1, 0)),
                         ranks.oversampled_ranks(SHAPE, *OLD, 2, (0, 1, 0)))
        got = ux_old.oversampled_ranks(2)
        want = ranks.oversampled_ranks(SHAPE, np.asarray(ux_old.tucker_ranks), np.asarray(ux_old.tt_ranks), 2)
        self.assertTrue(all(np.array_equal(a, b) for a, b in zip(got, want)))

    def test_augmented_start(self):
        """The frontend augmented_start is the backend call with the old point's (reduced) data and the geometry's
        sharing, its result rewrapped as a base point of the layer; it is x_old at the target ranks."""
        np.random.seed(2)
        ww = [np.random.randn(60, n) for n in SHAPE]
        data = t3.TuckerTensorTrain.randn(SHAPE, *TARGET).probe(ww)
        x_old = t3.TuckerTensorTrain.randn(SHAPE, *OLD)
        batch = ProbeBatch((), ww, data)
        for layer in ('ragged', 'uniform'):
            with self.subTest(layer=layer):
                old = x_old if layer == 'ragged' else ut3.UniformTuckerTensorTrain.from_t3(x_old, n=4, r=3)
                fbatch = batch if layer == 'ragged' else batch.pack(N=old.N)
                bbatch = batch.data if layer == 'ragged' else uniform_fitting.pack_batch(batch.data, old.N)
                P, m, seconds = fitting.augmented_start(t3m.MANIFOLD, fbatch, old, *TARGET, max_passes=4)
                (Fb, Cb), mb, _ = bfit.augmented_start(bbatch, old.data, *TARGET, max_passes=4)
                self.assertTrue(equal_trees(P.frame.data, Fb) and equal_trees(P.centers, Cb) and m == mb)
                self.assertIsInstance(P, bvf.T3BasePoint if layer == 'ragged' else ubv.UT3BasePoint)
                self.assertTrue((P.to_t3() if layer == 'ragged' else P.to_ut3()).allclose(old))
                self.assertTrue(isinstance(seconds, float) and seconds > 0.0)


class TestZeroOldPoint(unittest.TestCase):
    """T14 (h), the frontend half."""

    def test_frame_twins(self):
        for layer in ('ragged', 'uniform'):
            with self.subTest(layer=layer):
                frames = []
                for old_ranks in (ZERO, PARTIAL):
                    x_old = t3.TuckerTensorTrain.zeros(SHAPE, *old_ranks)
                    if layer == 'ragged':
                        frames.append(bvf.T3BasePoint.augmented(x_old, *TARGET).frame.data)
                    else:
                        frames.append(ubv.UT3BasePoint.augmented(ut3.UniformTuckerTensorTrain.from_t3(x_old, N=6, n=4, r=3), *TARGET)[0]
                                      .frame.data)
                self.assertTrue(equal_trees(frames[0], frames[1]))
                empty = (augmented_frames.fv_augmented_frame(augmented_frames.fv_empty_frame(SHAPE), *TARGET) if layer == 'ragged'
                         else frames_as_data.ufv_augmented_frame(frames_as_data.ufv_empty_frame(SHAPE, 6, legs=(np.arange(3) == 0,) * 2),
                                                                     *TARGET, tucker_block=4, tt_block=3)[0])
                self.assertTrue(equal_trees(frames[0], empty))

    def test_augmented_start(self):
        """augmented_start from a rank-0 point and from a partially-zero-rank one: the same start, the zero tensor at the
        target ranks."""
        np.random.seed(3)
        ww = [np.random.randn(60, n) for n in SHAPE]
        data = t3.TuckerTensorTrain.randn(SHAPE, *TARGET).probe(ww)
        for layer in ('ragged', 'uniform'):
            with self.subTest(layer=layer):
                batch = ProbeBatch((), ww, data)
                batch = batch if layer == 'ragged' else batch.pack(N=6)
                starts = []
                for old_ranks in (ZERO, PARTIAL):
                    old = t3.TuckerTensorTrain.zeros(SHAPE, *old_ranks)
                    old = old if layer == 'ragged' else ut3.UniformTuckerTensorTrain.from_t3(old, N=6, n=4, r=3)
                    starts.append(fitting.augmented_start(t3m.MANIFOLD, batch, old, *TARGET)[0])
                self.assertTrue(equal_trees(starts[0].frame.data, starts[1].frame.data))
                self.assertTrue(all(not np.any(c) for cores in starts[0].centers for c in cores))


class TestValidation(unittest.TestCase):
    """The messages, and the safe-mode checks (raised in safe mode, skipped under safety.unsafe())."""

    def setUp(self):
        np.random.seed(4)
        self.ww = [np.random.randn(60, n) for n in SHAPE]
        self.data = t3.TuckerTensorTrain.randn(SHAPE, *TARGET).probe(self.ww)
        self.x_old = t3.TuckerTensorTrain.randn(SHAPE, *OLD)
        self.x0 = self.x_old.resize(SHAPE, *TARGET)

    def batch(self, x):
        batch = ProbeBatch((), self.ww, self.data)
        return batch.pack(N=x.N) if isinstance(x, ut3.UniformTuckerTensorTrain) else batch

    def run_newton(self, x0=None, geometry=t3m.MANIFOLD, **kw):
        x0 = self.x0 if x0 is None else x0
        return topt.newton_cg(geometry, self.batch(x0), x0, max_newton=1, **kw)

    def run_start(self, x_old=None, geometry=t3m.MANIFOLD, **kw):
        x_old = self.x_old if x_old is None else x_old
        return fitting.augmented_start(geometry, self.batch(x_old), x_old, *TARGET, **kw)

    def test_structural_messages(self):
        ux0 = ut3.UniformTuckerTensorTrain.from_t3(self.x0)
        cases = (
            (lambda: self.run_newton(start_base_point=ubv.ut3_orthogonal_representations(ux0)), TypeError,
             'is a T3BasePoint'),
            (lambda: self.run_newton(geometry=t3m.COREWISE, start_base_point=bvf.t3_orthogonal_representations(self.x0)),
             ValueError, 'manifold geometry'),
            (lambda: self.run_start(geometry=t3m.COREWISE), ValueError, 'manifold geometry'),
            (lambda: self.run_start(x_old=t3.TuckerTensorTrain.randn(SHAPE, *OLD, stack_shape=(2,))), ValueError,
             'one at a time'),
            (lambda: self.run_newton(g0_reference='cone'), ValueError, "'zero' or 'warm_start'"),
        )
        for call, error, message in cases:
            with self.subTest(message=message), self.assertRaisesRegex(error, message):
                call()

    def test_safe_mode_checks(self):
        other = t3.TuckerTensorTrain.randn(SHAPE, *OLD)                      # not x0's tensor
        P = bvf.t3_orthogonal_representations(self.x0)
        F = P.frame
        scaled = bvf.T3BasePoint(bvf.T3Frame(tuple(2.0 * D for D in F.down_tucker_cores), F.up_tt_cores,
                                             F.left_tt_cores, F.right_tt_cores), P.centers)   # not orthonormal
        np.random.seed(5)
        shared = (0, 1, 0)
        untied = t3.TuckerTensorTrain.randn(SHAPE, *OLD)
        cases = ((lambda: self.run_newton(start_base_point=scaled), 'not orthonormal'),
                 (lambda: self.run_newton(start_base_point=bvf.t3_orthogonal_representations(
                     other.resize(SHAPE, *TARGET))), 'does not represent the point'),
                 (lambda: self.run_start(x_old=untied, geometry=t3m.shared(t3m.MANIFOLD, shared)), 'tied'))
        for call, message in cases:
            with self.subTest(check=message):
                with self.assertRaisesRegex(ValueError, message):
                    call()
                with safety.unsafe():
                    call()


if __name__ == '__main__':
    unittest.main()
