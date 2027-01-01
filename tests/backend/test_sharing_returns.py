# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""What ``backend/algebra/sharing.py`` and the augmented frames state of their returns, where the suite's test mode has no way to
ask it (coordinates that are ``tied`` or ``gauged``, given without their frame), and on frames of non-minimal ranks."""
import unittest

import numpy as np

import _properties
from _masking_caller import uniform_frame
import t3toolbox.backend.algebra.augmented_frames as augmented_frames
import t3toolbox.backend.algebra.ranks as ranks
import t3toolbox.backend.algebra.fv_conversions as fvc
import t3toolbox.backend.algebra.sharing as sharing
import t3toolbox.backend.algebra.tv_operations as tvo
import t3toolbox.backend.algebra.ufv_conversions as ufvc
import t3toolbox.backend.algebra.ufv_masking as ufv_masking

SHAPE, SHARING, GROUPS = (6, 6, 5), (0, 0, 1), ((0, 1), (2,))
WIDTHS = dict(N=7, nD=6, nU=6, rL=5, rR=5)


def _tied_point(rng, n, r):
    """The cores of a T3 whose modes 0 and 1 share one Tucker factor."""
    B0, B2 = rng.standard_normal((n[0], 6)), rng.standard_normal((n[2], 5))
    return (B0, B0, B2), tuple(rng.standard_normal((r[i], n[i], r[i + 1])) for i in range(3))


def _distance_to_tied(V, frame, centers):
    """How far ``(V_0, V_1)`` is from ``(S_0^T Ddot, S_1^T Ddot)`` for one ``Ddot``, by least squares."""
    M = np.concatenate([np.einsum('axb,aub->xu', frame[1][i], centers[1][i]) for i in (0, 1)])
    b = np.concatenate([V[0], V[1]])
    return np.linalg.norm(b - M @ np.linalg.lstsq(M, b, rcond=1e-10)[0])


class TestTiedAndGaugedCoordinates(unittest.TestCase):
    def test_the_manifold_post_pass_ties_and_keeps_the_gauge(self):
        rng = np.random.default_rng(0)
        for n, r, legs in (((3, 3, 2), (1, 2, 3, 1), {}), ((5, 5, 2), (1, 2, 3, 1), {}),       # the second: slack Tucker ranks
                           ((3, 3, 2), (2, 2, 3, 3), dict(left_boundary='open', right_boundary='open'))):
            with self.subTest(n=n, r=r):
                frame, centers = fvc.t3_orthogonal_representations(_tied_point(rng, n, r))
                companion = sharing.fv_shared_frame_data(frame, centers, GROUPS)
                raw = tuple(tuple(rng.standard_normal((4,) + c.shape) for c in cores) for cores in centers)     # K = (4,)
                gauged = tvo.tv_orthogonal_gauge_projection(frame, raw)
                V, H = sharing.fv_share_tucker_coordinates(gauged, companion)

                uframe, ucenters = uniform_frame(frame, **WIDTHS), ufvc.t3coordinates_to_ut3coordinates(centers, **WIDTHS)
                masks = tuple(np.broadcast_to(m[:, None], (3, 4) + m.shape[1:]) for m in ufv_masking.ufv_coordinate_masks(uframe[5]))
                uV, uH = sharing.ufv_share_tucker_coordinates(ufvc.t3coordinates_to_ut3coordinates(gauged, **WIDTHS), SHAPE, masks,
                                                              sharing.ufv_shared_frame_data(uframe[:4], ucenters, uframe[4], uframe[5], GROUPS))
                uV = [uV[i][..., :V[i].shape[-2], :SHAPE[i]] for i in range(3)]

                self.assertGreater(_distance_to_tied([W[0] for W in gauged[0]], frame, centers), 1e-3)     # untied before
                for k in range(4):
                    for W in ([v[k] for v in V], [v[k] for v in uV]):
                        self.assertLess(_distance_to_tied(W, frame, centers), 1e-12)
                        for i in range(3):
                            self.assertLess(np.abs(np.einsum('uo,no->un', W[i], frame[0][i])).max(), 1e-12)
                self.assertTrue(all(np.array_equal(a, b) for a, b in zip(H, gauged[1])))

    def test_the_corewise_post_pass_makes_the_factors_of_a_group_equal(self):
        rng = np.random.default_rng(1)
        n, r = np.array((3, 3, 2)), np.array((1, 2, 4, 1))
        dB = tuple(rng.standard_normal((2, n[i], SHAPE[i])) for i in range(3))
        dG = tuple(rng.standard_normal((2, r[i], n[i], r[i + 1])) for i in range(3))
        tied, _ = sharing.fv_share_tucker_coordinates_corewise((dB, dG), GROUPS)
        np.testing.assert_allclose(tied[0], (dB[0] + dB[1]) / 2, atol=1e-14)
        np.testing.assert_array_equal(tied[0], tied[1])

        uB, uG = np.full((3, 2, 4, 7), 9.0), np.full((3, 2, 5, 4, 5), 9.0)                     # 9: junk in the padding
        for i in range(3):
            uB[i, :, :n[i], :SHAPE[i]], uG[i, :, :r[i], :n[i], :r[i + 1]] = dB[i], dG[i]
        mn, mr = (np.broadcast_to((np.arange(w) < k[:, None])[:, None], (len(k), 2, w)) for w, k in ((4, n), (5, r)))
        utied, _ = sharing.ufv_share_tucker_coordinates_corewise((uB, uG), SHAPE, (mn, mn, mr[:-1], mr[1:]), GROUPS)
        for i in range(3):
            np.testing.assert_array_equal(utied[i][:, :n[i], :SHAPE[i]], tied[i])


class TestAugmentedFramesOfAnyRanks(unittest.TestCase):
    def test_orthonormal_tied_squashed_and_the_old_blocks_kept(self):
        rng = np.random.default_rng(2)
        hint = rng.standard_normal(SHAPE)
        cases = (((2, 2, 2), (1, 2, 2, 1), (4, 4, 3), (1, 4, 3, 1)), ((5, 5, 2), (1, 2, 3, 1), (5, 5, 3), (1, 4, 3, 1)),  # slack old
                 ((2, 2, 2), (1, 2, 2, 1), (6, 6, 5), (1, 3, 6, 1)))                                            # slack target
        for n, r, *target in cases:
            old, _ = fvc.t3_orthogonal_representations(_tied_point(rng, n, r))
            target = ranks.compute_orthogonal_representation_ranks(SHAPE, *target)
            for name, new in (('start', augmented_frames.fv_augment_frame(old, *target, sharing=SHARING)[0]),
                              ('aligned', augmented_frames.fv_aligned_augmented_frame(
                                  old, *target, hint, lambda frame, S: (tvo.tv_dense_to_cotangent(frame, S), (None, None)), sharing=SHARING, oversampled_passes=2, max_passes=4)[0])):
                with self.subTest(n=n, target=target, frame=name):
                    for word in ('orthonormal frame', 'squashed'):
                        self.assertTrue(_properties.holds(word, new))
                    np.testing.assert_array_equal(new[0][0], new[0][1])
                    for a, b in zip(sum(old, ()), sum(new, ())):
                        np.testing.assert_allclose(b[tuple(slice(0, m) for m in a.shape)], a, atol=1e-12)


if __name__ == '__main__':
    unittest.main()
