# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""The backend's random coordinates at a uniform frame, and the fixed frame at the zero tensor.

- ``ufv_coordinates_randn`` draws independent standard normal numbers for ``(V, H)``. It takes no masks: every slot is real to it.
- ``ufv_zero_point_frame`` makes an orthonormal frame with the ranks of its masks. At the zero tensor every orthonormal frame of those ranks is a frame
  of the point, and the function fixes the choice: one frame for given ranks and mode sizes. Its down cores come from a fixed random stream for each
  mode, or each group of tied modes, so that their spaces are uniformly distributed over the seeds.
"""
import importlib.util
import math
import unittest

import numpy as np

import t3toolbox.uniform as ut3
import _uniform_reference as ref
from _uniform_reference import assert_close
from t3toolbox.backend.algebra.ufv_operations import ufv_coordinates_randn, ufv_zero_point_frame

HAS_JAX = importlib.util.find_spec('jax') is not None


class TestUfvCoordinatesRandn(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)
        np.random.seed(0)

    def test_law(self):
        """Independent standard normal numbers in every slot, over ``K`` and ``C``, and where one of the two or both are missing. Of 2000 samples an entry of the
        second moments has standard deviation 0.03 or less, and the distribution of all the numbers is within 0.01 of the normal one but for a chance of
        ``2 exp(-2 * 0.01^2 * a.size)`` (Dvoretzky, Kiefer and Wolfowitz; Massart, Ann. Probab. 18, 1990)."""
        for K, C, draws in [((40, 50), (2,), 1), ((40, 50), (), 1), ((), (40, 50), 1), ((), (), 2000)]:
            with self.subTest(K=K, C=C):
                frame, _ = ref.random_frame(self.rng, (2, 3), C, nD=2, nU=3, rL=2, rR=4, N=5, legs=(1, 1))
                drawn = [ufv_coordinates_randn(frame.supercores, K) for _ in range(draws)]
                self.assertEqual([A.shape for A in drawn[0]], [(2,) + K + C + (3, 5), (2,) + K + C + (2, 2, 4)])
                a = np.concatenate([np.moveaxis(A.reshape(2, 2000 // draws, -1), 1, 0).reshape(2000 // draws, -1) for pair in drawn for A in pair], axis=1)
                a = a.reshape(2000, -1)
                self.assertGreater(a.size, 100000)
                assert_close(a.mean(axis=0), np.zeros(a.shape[1]), rtol=0.2, scale=1.0)
                assert_close(a.T @ a / 2000, np.eye(a.shape[1]), rtol=0.2, scale=1.0)
                numbers = np.sort(a.ravel())
                normal = np.array([(1 + math.erf(t / math.sqrt(2))) / 2 for t in numbers])
                self.assertLess(np.abs(np.arange(1, a.size + 1) / a.size - normal).max(), 0.01)

    def test_one_vector_by_default(self):
        """At one frame, and at each frame of a stack with two axes. Each slot has its own number, also between ``V`` and ``H``."""
        for C in ((), (2, 3)):
            with self.subTest(C=str(C)):
                frame, _ = ref.random_frame(self.rng, stack=C, N=7)
                V, H = ufv_coordinates_randn(frame.supercores)
                self.assertEqual((V.shape, H.shape), ((3,) + C + (3, 7), (3,) + C + (5, 4, 6)))
                self.assertEqual(np.unique(np.concatenate([V.ravel(), H.ravel()])).size, V.size + H.size)

    @unittest.skipUnless(HAS_JAX, 'needs jax')
    def test_numpy_or_jax_as_the_frame(self):
        import jax
        frame, _ = ref.random_frame(self.rng)
        for cores, array_type in [(frame.supercores, np.ndarray), (tuple(jax.numpy.asarray(S) for S in frame.supercores), jax.Array)]:
            for A in ufv_coordinates_randn(cores):
                self.assertIsInstance(A, array_type)


# --------------------------------------------------------------------------------------------------
def prefix(ranks, width):
    return np.arange(width) < np.array(ranks)[:, None]


def template(rng, shape=(5, 6, 5), down=(2, 3, 2), up=(2, 3, 1), left=(2, 3, 2, 2), right=(1, 3, 3, 3)):
    """A frame with any numbers and with these ranks, whose real slots come first except on the two boundary legs, where there are gaps."""
    mL, mR = prefix(left, 5), prefix(right, 6)
    mL[0], mR[-1] = ref.random_masks(rng, 1, (), 5, left[0])[0], ref.random_masks(rng, 1, (), 6, right[-1])[0]
    return ref.random_frame(rng, shape, masks=ut3.UT3FrameMasks(prefix(down, 4), prefix(up, 4), mL, mR))


def zero_point_blocks(frame, masks, *args, **kwargs):
    """The function's frame, as the cores ``D, U, L, R`` without their padding."""
    cores = ufv_zero_point_frame(frame.shape, frame.N, masks.data, *args, **kwargs)
    for A, B in zip(cores, frame.supercores):
        assert A.shape == B.shape, (A.shape, B.shape)
    return ref.frame_blocks(ut3.UT3FrameSupercores(*cores, frame.shape), masks)


class TestUfvZeroPointFrame(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def test_orthonormal(self):
        """At the real slots and in the widths of the template, which is not orthonormal itself."""
        for name, options in [('three modes', dict()), ('one mode', dict(shape=(5,), down=(3,), up=(2,), left=(2, 3), right=(2, 3))),
                              ('an up rank of zero', dict(up=(2, 0, 1)))]:
            with self.subTest(name):
                for cores, axis in zip(zero_point_blocks(*template(self.rng, **options)), (0, 1, 2, 0)):
                    for A in cores:
                        others = [k for k in range(A.ndim) if k != axis]
                        assert_close(np.tensordot(A, A, (others, others)), np.eye(A.shape[axis]), scale=1.0)

    def test_one_frame_for_given_ranks(self):
        """The numbers of the template and numpy's global state do not matter."""
        frame, masks = template(self.rng)
        other, _ = ref.random_frame(self.rng, frame.shape, N=frame.N, masks=masks)
        np.random.seed(0)
        first = zero_point_blocks(frame, masks)
        np.random.seed(1)
        for cores, others in zip(first, zero_point_blocks(other, masks)):
            for A, B in zip(cores, others):
                assert_close(B, A)

    def test_leaves_numpys_global_state(self):
        """The next number a caller draws is the one it would have been."""
        frame, masks = template(self.rng)
        np.random.seed(3)
        expected = np.random.rand()
        np.random.seed(3)
        ufv_zero_point_frame(frame.shape, frame.N, masks.data)
        assert_close(np.random.rand(), expected)

    def test_down_cores_are_nested(self):
        """A higher rank of a mode adds rows to its down core."""
        low, high = (zero_point_blocks(*template(self.rng, down=down))[0] for down in ((2, 3, 2), (4, 3, 2)))
        self.assertEqual(high[0].shape, (4, 5))
        assert_close(high[0][:2], low[0])

    def test_down_cores_do_not_depend_on_the_other_modes(self):
        """Another rank or another size of mode 0 leaves those of modes 1 and 2 as they are."""
        D = zero_point_blocks(*template(self.rng))[0]
        for name, options in [('rank', dict(down=(4, 3, 2))), ('size', dict(shape=(7, 6, 5)))]:
            with self.subTest(name):
                other = zero_point_blocks(*template(self.rng, **options))[0]
                assert_close(other[1], D[1])
                assert_close(other[2], D[2])

    def test_groups(self):
        """The modes of each group have one down core. Without the groups, modes of equal size and rank have different spaces."""
        frame, masks = template(self.rng, (5, 6, 5, 6), (2, 3, 2, 3), (2, 2, 2, 1), (2, 3, 2, 2, 2), (1, 2, 3, 3, 3))
        D = zero_point_blocks(frame, masks, ((0, 2), (1, 3)))[0]
        apart = zero_point_blocks(frame, masks)[0]
        for i, j in ((0, 2), (1, 3)):
            assert_close(D[j], D[i])
            self.assertGreater(np.abs(apart[i].T @ apart[i] - apart[j].T @ apart[j]).max(), 1e-2)

    def test_law_over_the_seeds(self):
        """The mean of the projector ``D^T D`` is ``n/N`` times the identity, as for a uniformly distributed space. An entry of a projector lies in an
        interval of length 1, so the mean of 500 is off by 0.15 with a chance of at most ``2 exp(-2 * 500 * 0.15^2)`` = 4e-10 (Hoeffding)."""
        frame, masks = template(self.rng)
        draws = [zero_point_blocks(frame, masks, seed=seed)[0] for seed in range(500)]
        for D in zip(*draws):
            n, N = D[0].shape
            assert_close(sum(D_i.T @ D_i for D_i in D) / 500, n / N * np.eye(N), rtol=0.15, scale=1.0)

    def test_refuses_ranks_without_an_orthonormal_frame(self):
        """One core with too high a rank for its other axes."""
        for name, options in [('down', dict(shape=(5, 2, 5))), ('up', dict(up=(2, 3, 1), left=(1, 2, 2, 2), right=(1, 1, 3, 3), down=(2, 3, 2))),
                              ('left', dict(left=(1, 3, 2, 2))), ('right', dict(right=(1, 3, 5, 2)))]:
            frame, masks = template(self.rng, **options)
            with self.subTest(name), self.assertRaisesRegex(ValueError, 'zero_point_frame'):
                ufv_zero_point_frame(frame.shape, frame.N, masks.data)

    def test_refuses_a_group_that_does_not_fit(self):
        """Modes of different sizes, or of different ranks."""
        for name, options in [('sizes', dict(shape=(5, 6, 6))), ('ranks', dict(down=(2, 3, 3)))]:
            frame, masks = template(self.rng, **options)
            with self.subTest(name), self.assertRaisesRegex(ValueError, 'group'):
                ufv_zero_point_frame(frame.shape, frame.N, masks.data, ((0, 2), (1,)))

    def test_real_slots_anywhere(self):
        """The frame depends on the ranks, not on where the real slots of an edge are: with a gap before them the real blocks are the same."""
        frame, masks = template(self.rng)
        expected = zero_point_blocks(frame, masks)
        for k, edge in [(0, 1), (1, 1), (2, 1), (3, 1)]:
            gap = [m.copy() for m in masks.data]
            gap[k][edge] = np.roll(gap[k][edge], 1)
            self.assertFalse(np.array_equal(gap[k][edge], masks.data[k][edge]))
            with self.subTest(mask='DULR'[k]):
                for cores, expected_cores in zip(zero_point_blocks(frame, ut3.UT3FrameMasks(*gap)), expected):
                    for A, B in zip(cores, expected_cores):
                        assert_close(A, B, scale=1.0)

    def test_a_stack(self):
        """With masks of a stack, each element has the frame of its own ranks."""
        stacked, masks = ref.random_frame(self.rng, stack=(2,), orthonormal=True)
        cores = ufv_zero_point_frame(stacked.shape, stacked.N, masks.data)
        for c in range(2):
            alone = ufv_zero_point_frame(stacked.shape, stacked.N, tuple(m[:, c] for m in masks.data))
            for A, B in zip(cores, alone):
                assert_close(A[:, c], B, scale=1.0)


if __name__ == '__main__':
    unittest.main()
