# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""The aligned augmented start with the masks on jax: the start that host masks give, and one compiled loop for every set of ranks."""
import os
import unittest

import numpy as np

import t3toolbox.backend.algebra.ufv_operations as ufv_operations
import t3toolbox.backend.algebra.ufv_masking as ufv_masking
import t3toolbox.backend.algebra.ut3_constructors as ut3_constructors
import t3toolbox.backend.algebra.ut3_conversions as ut3_conversions
import t3toolbox.backend.algebra.ut3_masking as ut3_masking
import t3toolbox.backend.optimization.fitting as bfit
import t3toolbox.backend.optimization.geometry as bgeo
import t3toolbox.backend.sampling.ut3_sampling as ut3_sampling
from t3toolbox.backend.base import common

SHAPE = (6, 5, 7, 6)
LEVELS = [((1, 1, 1, 1), (1, 1, 1, 1, 1)), ((2, 2, 1, 2), (1, 2, 2, 2, 1)), ((3, 3, 3, 3), (1, 3, 4, 3, 1)), ((4, 4, 4, 4), (1, 4, 4, 4, 1))]


def problem(n=4, r=4, seed=0):
    np.random.seed(seed)
    N = max(SHAPE)
    cores, masks = ut3_constructors.ut3_corewise_randn(SHAPE, (4, 4, 4, 4), (1, 4, 4, 4, 1))
    ww = np.random.randn(len(SHAPE), 200, N) * (np.arange(N) < np.array(SHAPE)[:, None, None])
    batch = bfit.ApplyBatch((), ww, ut3_sampling.ut3_apply(ut3_masking.ut3_apply_masks(cores, SHAPE, masks), ww))
    x, _ = ut3_constructors.ut3_corewise_randn(SHAPE, (n,) * 4, (r,) * 5)
    return batch, x


def captured(batch, frame, centers, sharing=None):
    """The length of the misfit gradient's projection on the tangent space of the start."""
    geom = bgeo.UT3ManifoldGeometryOps(SHAPE).with_sharing(sharing)
    (g,), _ = bfit.fit_variables(frame, batch, ('g',), plan=bfit.Plan(), centers=centers)
    g = geom.riesz(frame, g, aux=geom.precompute(frame, centers))
    return float(geom.inner(frame, g, g)) ** 0.5


@unittest.skipUnless(common.jax_available, 'jax not available')
class TestMasksAsData(unittest.TestCase):

    def test_the_same_start(self):
        batch, x = problem()
        every = ({}, {'tol': 0.3}, {'max_passes': 0}, {'oversampled_passes': 2, 'max_passes': 3, 'oversampling': 1})
        for old, new, cases in ((*LEVELS[1:3], every), (LEVELS[0], LEVELS[1], every[:1])):
            masks = ut3_masking.ut3_make_masks(*old, 4, 4)
            for options in cases:
                with self.subTest(old=old, options=options):
                    data = (*common.tree_to_jax(x), SHAPE)
                    (frame, centers), movements, _ = bfit.augmented_start(common_batch(batch), (*data, masks), *new, use_jit=True, **options)
                    (own, own_centers), own_movements, _ = bfit.augmented_start(common_batch(batch), (*data, common.tree_to_jax(masks)), *new, use_jit=True, **options)
                    self.assertTrue(all(common.is_jax_ndarray(m) for m in own[5]))
                    for a, b in zip(frame[5], own[5]):
                        np.testing.assert_array_equal(a, b)
                    self.assertEqual(len(movements), len(own_movements))
                    # another completion may differ by rounding or signs; what it is for does not
                    np.testing.assert_allclose(captured(batch, own, own_centers), captured(batch, frame, centers), rtol=2e-2)
                    self.assertLess(float(ufv_operations.ufv_frame_orthogonality_residual(own[:4], SHAPE, own[5])), 1e-5)
                    point = ut3_masking.ut3_apply_masks(ufv_operations.ufv_point_cores(own[:4], own_centers), SHAPE, ufv_masking.ufv_point_cores_masks(own[5]))
                    np.testing.assert_allclose(ut3_conversions.ut3_to_dense(point, SHAPE),
                                               ut3_conversions.ut3_to_dense(ut3_masking.ut3_apply_masks(x, SHAPE, masks), SHAPE), atol=2e-4)

    @unittest.skipIf(os.environ.get('T3TOOLBOX_TYPE_TEST_MODE'), 'that mode computes with every value it checks, and its operations compile')
    def test_other_ranks_compile_nothing(self):
        from jax import monitoring
        batch, x = problem(seed=1)
        batch, x, programs = common_batch(batch), common.tree_to_jax(x), []
        monitoring.register_event_duration_secs_listener(lambda event, seconds, **kwargs: programs.append(kwargs.get('fun_name', event)) if 'backend_compile' in event else None)
        nothing = (0,) * 4, (1, 0, 0, 0, 1)                                                      # the zero tensor: its masks are made anew
        for from_zero in (False, True):
            for i, (old, new) in enumerate(zip(LEVELS, LEVELS[1:])):
                del programs[:]
                masks = common.tree_to_jax(ut3_masking.ut3_make_masks(*(nothing if from_zero else old), 4, 4))
                (frame, _), _, _ = bfit.augmented_start(batch, (*x, SHAPE, masks), *new, use_jit=True)
                self.assertTrue(all(common.is_jax_ndarray(m) for m in frame[5]))
                if i:
                    self.assertEqual(programs, [], (from_zero, new))


def common_batch(batch):
    return bfit.ApplyBatch((), *common.tree_to_jax((batch.sample, batch.y)))


if __name__ == '__main__':
    unittest.main()
