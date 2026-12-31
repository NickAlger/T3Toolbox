# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""The start of a fit that continues at higher ranks, on raw arrays: ``backend.optimization.fitting.augmented_start`` from a uniform point.

What it computes is said in ``test_augmented_start_of_a_fit.py``, the tests of the frontend, and the fits and the dense definition of a pass are taken from there. The backend
differs in this:

- the point is ``(B, G, shape, masks)``, and the start ``((D, U, L, R, shape, masks), (Vc, Hc))``. The sharing is an argument;
- the point is taken as it is. Its ranks need not be minimal, and all its old frame is kept, also what the tensor does not need;
- nothing is checked but structure.
"""
import unittest

import numpy as np

import _uniform_reference as ref
import t3toolbox.uniform as ut3
from _uniform_reference import assert_close
from t3toolbox.backend.algebra.ufv_operations import ufv_zero_point_frame
from t3toolbox.backend.optimization.fitting import Plan, augmented_start
from test_alignment import STORES, bases
from test_augmented_start_of_a_fit import CASES, FROM_ZERO, assert_pass, assert_start, fit, random_x

# Bond 1 has rank 3 beside a mode of Tucker rank 1 and a bond of 2: the left chain has 3 vectors there and the right one 2, so the up edge of mode 0 has 2.
NOT_MINIMAL = dict(kind='probe', W=(8,), old=((3, 1, 2), (1, 3, 2, 1)), old_ranks=((3, 1, 2), (2, 1, 2), (1, 3, 2, 1), (1, 2, 2, 1)),
                   new=((3, 2, 3), (1, 3, 3, 1)), new_ranks=((3, 2, 3), (3, 2, 3), (1, 3, 3, 1), (1, 3, 3, 1)))
FROM_RANKS_WITH_A_ZERO = dict(FROM_ZERO, old=((2, 0, 2), (1, 2, 2, 1)))
# Mode 0 has size 4, so of its 5 Tucker slots an orthonormal down core keeps 4. Between bonds of 1 and 3 its new up edge has 3.
ABOVE_THE_MODES = dict(kind='entries', W=(60,), old=((5, 3, 2), (1, 2, 2, 1)), old_ranks=((4, 3, 2), (2, 3, 2), (1, 2, 2, 1), (1, 2, 2, 1)),
                       new=((4, 4, 3), (1, 3, 3, 1)), new_ranks=((4, 4, 3), (3, 4, 3), (1, 3, 3, 1), (1, 3, 3, 1)))
ALL_CASES = {**CASES, 'ranks that are not minimal': NOT_MINIMAL, 'from the zero tensor': FROM_ZERO, 'from ranks with a zero': FROM_RANKS_WITH_A_ZERO,
             'Tucker ranks above the modes': ABOVE_THE_MODES}


def data(it):
    return *it.x.supercores, it.x.shape, it.masks.data


def start_of(it, **options):
    """The start as objects, ``(p, masks)``, and the movements."""
    ((*stores, shape, masks), centers), movements, seconds = augmented_start(it.batch.data, data(it), *it.new, **{'sharing': it.sharing, **options})
    assert type(seconds) is float and all(type(m) is float for m in movements)
    return (ut3.UT3BasePointSupercores(ut3.UT3FrameSupercores(*stores, shape), centers), ut3.UT3FrameMasks(*masks)), movements


def spaces(start):
    """The projector onto the span of each basis of the frame."""
    return {key: A @ A.T for key, A in bases(ref.frame_blocks(start[0].frame, start[1])).items()}


class TestAugmentedStart(unittest.TestCase):
    def test_result(self):
        """The tensor of ``x``, at an orthonormal frame of the ranks and widths asked for. The centers of the zero tensor are zero."""
        for name, case in ALL_CASES.items():
            with self.subTest(name):
                it = fit(**case)
                (p, masks), movements = start_of(it, max_passes=4)
                assert_start(it, p, masks)
                self.assertLessEqual(len(movements), 4)
                if case in (FROM_ZERO, FROM_RANKS_WITH_A_ZERO):
                    for center in sum(ref.coordinate_blocks(p, masks), []):
                        assert_close(center, np.zeros(center.shape), scale=1.0)

    def test_passes(self):
        """From the start without a hint for the seed, each pass is one step with the projection of the gradient of the misfit at the frame reached so far."""
        for name, options, updates in [('applies, jets', {}, [STORES, 'DL', 'UR']), ('shared, jets', {}, [STORES, 'DL']), ('ranks that are not minimal', {}, [STORES, 'DL']),
                                       ('entries', dict(alternate=False, seed=5), [STORES] * 2)]:
            it = fit(**ALL_CASES[name])
            before, movements = start_of(it, max_passes=0, **options)
            self.assertEqual(movements, ())
            for k, update in enumerate(updates):
                with self.subTest(name, passes=k + 1):
                    after, movements = start_of(it, max_passes=k + 1, oversampling=0, tol=0.0, **options)
                    self.assertEqual(len(movements), k + 1)
                    assert_pass(it, before, after, movements[k], tuple(update))
                    before = after

    def test_from_the_zero_tensor_the_start_is_the_zero_point_frame(self):
        """Fitting takes one frame at the zero tensor: before any pass of the alignment, the start from zero is ``ufv_zero_point_frame`` at the ranks
        asked for, the frame at which the optimizers measure their reference gradient."""
        it = fit(**FROM_ZERO)
        (p, masks), _ = start_of(it, max_passes=0)
        expected = ufv_zero_point_frame(p.frame.supercores, p.shape, masks.data)
        for A, B in zip(ref.frame_blocks(ut3.UT3FrameSupercores(*expected, p.shape), masks), ref.frame_blocks(p.frame, masks)):
            for a, b in zip(A, B):
                assert_close(b, a, scale=1.0)

    def test_seed(self):
        """Without passes the same seed gives the same new directions, and another seed others."""
        it = fit(**CASES['entries'])
        one, again, other = (spaces(start_of(it, max_passes=0, seed=seed)[0]) for seed in (1, 1, 2))
        for key in [('D', 1), ('U', 1), ('L', 1), ('R', 1)]:
            assert_close(again[key], one[key])
            self.assertGreater(np.abs(other[key] - one[key]).max(), 1e-3)

    def test_schedule(self):
        """With a ``tol`` above every movement the loop stops as soon as it may: after the oversampled passes, one that lowers the ranks, and one pair."""
        it = fit(**CASES['entries'])
        for options, passes in [(dict(oversampled_passes=3), 3 + 1 + 2), (dict(oversampled_passes=3, oversampling=0), 1 + 2)]:
            with self.subTest(**options):
                self.assertEqual(len(start_of(it, tol=100.0, **options)[1]), passes)

    def test_oversampling(self):
        """At ranks one above the target there is more to choose from than at the target, and less than at five above: three different frames after two passes."""
        it = fit(**CASES['entries'])
        D = [spaces(start_of(it, max_passes=2, oversampling=k)[0])['D', 1] for k in (0, 1, 5)]
        for a, b in [(0, 1), (0, 2), (1, 2)]:
            self.assertGreater(np.abs(D[a] - D[b]).max(), 1e-3)

    def test_plan(self):
        """The plan says how the samples are run through, and not what is computed. It reaches the engine, which refuses a chunk of -1 axes."""
        it = fit(**CASES['applies, jets'])
        without, chunked = (spaces(start_of(it, max_passes=2, plan=plan)[0]) for plan in (None, Plan(chunk_ndim=1)))
        for key in without:
            assert_close(chunked[key], without[key], rtol=1e-7, scale=1.0)              # as in assert_step: a small gap costs digits
        with self.assertRaises(ValueError):
            start_of(it, max_passes=1, plan=Plan(chunk_ndim=-1))

    def test_refusals(self):
        """Read from shapes and masks: ranks above the widths or below those of ``x``, a boundary leg that is not of size 1 (a limitation), a stack, a sharing of modes of
        unequal sizes, a batch of other sizes."""
        rng = np.random.default_rng(1)
        it = fit(**CASES['entries'], shape=(5, 6, 7))
        (B, G, shape, masks), batch = data(it), it.batch.data
        wide = lambda *tt_ranks: (lambda x, m: (*x.supercores, x.shape, m.data))(*random_x(rng, shape, ((2, 3, 2), tt_ranks), N=it.x.N))
        stacked = np.stack([B, B], 1), np.stack([G, G], 1), shape, tuple(np.stack([m, m], 1) for m in masks)
        good = dict(batch=batch, x_old=(B, G, shape, masks), tucker_ranks=(4, 5, 4), tt_ranks=(1, 4, 4, 1), max_passes=1)
        augmented_start(**good)
        for name, change in [('a Tucker rank above',        dict(tucker_ranks=(4, 6, 4))),
                             ('a TT rank above',            dict(tucker_ranks=(4, 5, 5), tt_ranks=(1, 4, 5, 1))),
                             ('a Tucker rank below',        dict(tucker_ranks=(4, 2, 4))),
                             ('a wide left leg',            dict(x_old=wide(2, 2, 2, 1))),
                             ('a wide right leg',           dict(x_old=wide(1, 2, 2, 2))),
                             ('a stack',                    dict(x_old=stacked)),
                             ('groups of unequal modes',    dict(sharing=(0, 0, 1))),
                             ('one mode short',             dict(tucker_ranks=(4, 5)))]:
            with self.subTest(name), self.assertRaises(ValueError):
                augmented_start(**{**good, **change})


if __name__ == '__main__':
    unittest.main()
