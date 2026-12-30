"""The doubled-rank embedding of a tangent, and the retraction, at tensors of any norm.

A manifold is a cone: the retraction of ``c x`` along ``c p`` is ``c`` times that of ``x`` along ``p``. The embedding
``tv_to_t3`` puts blocks of the frame (entries of size 1) beside blocks of the coordinates (entries of the size of the
tensor); if their sizes differ much, the truncation loses the smaller ones to rounding. So the sizes here are 1e-17, 1 and 1e17.
The ground truth of the embedding is the sum of the tangent's networks, by ``np.einsum``.
"""
import unittest

import numpy as np

from _masking_caller import closed_chain, dense_of, masked_chain, retracted, tangent_chain, uniform_frame

import t3toolbox.tucker_tensor_train as t3
import t3toolbox.manifold as t3m
import t3toolbox.backend.algebra.fv_conversions as fvc
import t3toolbox.backend.algebra.sharing as sharing
import t3toolbox.backend.algebra.t3_conversions as t3c
import t3toolbox.backend.algebra.tv_operations as tvo
import t3toolbox.backend.algebra.ufv_conversions as ufc
import t3toolbox.backend.algebra.ufv_masking as ufm
import t3toolbox.backend.algebra.utv_operations as utvo

SHAPE, TUCKER, TT = (6, 6, 5, 7), (3, 3, 2, 4), (1, 3, 4, 2, 1)
K, C = (2,), (3,)
WIDTHS = dict(N=8, nD=5, nU=6, rL=5, rR=6)
SCALES = (1e-17, 1.0, 1e17)


def _scaled(c, pair):
    return tuple(tuple(c * a for a in part) for part in pair)


def _point_and_step(d=4, tied=False):
    """``(frame, centers, companion, step)``: a stack ``C`` of points of norms 1, 3 and 0.2, the sharing companion if modes 0 and
    1 are tied (else ``None``), and a gauged stack ``K`` of steps about as large as the points."""
    rng = np.random.default_rng(3)
    ranks = TT[:d] + (1,)
    tucker = [rng.standard_normal(C + (TUCKER[i], SHAPE[i])) for i in range(d)]
    tt = [rng.standard_normal(C + (ranks[i], TUCKER[i], ranks[i + 1])) for i in range(d)]
    if tied:
        tucker[1] = tucker[0]
    norms = np.linalg.norm(t3c.t3_to_dense((tuple(tucker), tuple(tt))).reshape(C + (-1,)), axis=-1)
    tt[0] = tt[0] * (np.array([1.0, 3.0, 0.2]) / norms)[:, None, None, None]
    frame, centers = fvc.t3_orthogonal_representations((tuple(tucker), tuple(tt)))
    companion = sharing.fv_shared_frame_data(frame, centers, sharing.validate_sharing((0, 0, 1, 2), SHAPE)) if tied else None
    raw = tuple(tuple(0.1 * rng.standard_normal(K + a.shape) for a in part) for part in centers)
    return frame, centers, companion, tvo.tv_orthogonal_gauge_projection(frame, raw, companion)


def _uniform(coordinates):
    return ufc.t3coordinates_to_ut3coordinates(coordinates, **WIDTHS)


def _companion(uframe, centers, companion):   # the uniform companion of the point with these centers
    return None if companion is None else sharing.ufv_shared_frame_data(uframe[:4], _uniform(centers), uframe[4], uframe[5], companion.groups)


def _network(tucker, tt):
    """The tensor of one chain with boundary legs of size 1, unstacked."""
    out = np.ones(1)
    for B, G in zip(tucker, tt):
        out = np.einsum('...a,anb,nN->...Nb', out, G, B)
    return out[..., 0]


def _tangent_dense(frame, coordinates):
    """The sum of the ``2d`` networks with one slot filled, stack element by stack element."""
    d = len(frame[0])
    out = np.zeros(K + C + SHAPE[:d])
    for k, c in np.ndindex(K + C):
        D, U, L, R = (tuple(a[c] for a in part) for part in frame)
        V, H = (tuple(a[k, c] for a in part) for part in coordinates)
        out[k, c] = (sum(_network(D[:i] + (V[i],) + D[i + 1:], L[:i] + (U[i],) + R[i + 1:]) for i in range(d))
                     + sum(_network(D, L[:i] + (H[i],) + R[i + 1:]) for i in range(d)))
    return out


class TestScale(unittest.TestCase):
    def assert_close(self, a, b, rtol):   # relative to the norm of b, in every stack element
        self.assertEqual(a.shape, b.shape)
        a, b = (np.asarray(x).reshape(K + C + (-1,)) for x in (a, b))
        self.assertLess(np.max(np.linalg.norm(a - b, axis=-1) / np.linalg.norm(b, axis=-1)), rtol)

    def assert_balanced(self, tucker_cores, nD):
        """Every stack element's Tucker cores have their two blocks within a factor of 100 of one another."""
        for B, n in zip(tucker_cores, nD):
            top, bottom = (np.max(np.abs(x), axis=(-2, -1)) for x in (B[..., :n, :], B[..., n:, :]))
            self.assertLess(np.max(np.maximum(top / bottom, bottom / top)), 100)

    def test_embedding(self):
        for d, tied in ((1, False), (2, False), (4, False), (4, True)):
            frame, centers, companion, p = _point_and_step(d, tied)
            uframe = uniform_frame(frame, **WIDTHS)
            truth = _tangent_dense(frame, p)
            for c in SCALES:
                with self.subTest(d=d, tied=tied, c=c):
                    companion_c = companion and sharing.fv_shared_frame_data(frame, _scaled(c, centers), companion.groups)
                    y = tvo.tv_to_t3(frame, _scaled(c, p), companion_c)
                    at_uframe = uframe, _uniform(_scaled(c, p)), _companion(uframe, _scaled(c, centers), companion)
                    uy = tangent_chain(*at_uframe)
                    self.assert_close(t3c.t3_to_dense(y, *tvo.tv_to_t3_boundaries(frame, p)), c * truth, 1e-12)
                    self.assert_close(closed_chain(*at_uframe), c * truth, 1e-12)
                    if d > 1:
                        self.assert_balanced(y[0], TUCKER)
                        self.assert_balanced(uy[0], (WIDTHS['nD'],) * d)

    def test_retraction_is_homogeneous(self):
        for tied in (False, True):
            frame, centers, companion, p = _point_and_step(tied=tied)
            uframe = uniform_frame(frame, **WIDTHS)

            def ragged(c):
                companion_c = companion and sharing.fv_shared_frame_data(frame, _scaled(c, centers), companion.groups)
                return t3c.t3_to_dense(tvo.tv_retract(frame, _scaled(c, centers), _scaled(c, p), companion_c))

            def uniform(c):
                return dense_of(retracted(uframe, _uniform(_scaled(c, centers)), _uniform(_scaled(c, p)),
                                                          _companion(uframe, _scaled(c, centers), companion)))

            for name, retract in (('ragged', ragged), ('uniform', uniform)):
                for c in (1e-17, 1e17):
                    with self.subTest(layer=name, tied=tied, c=c):
                        self.assert_close(retract(c), c * retract(1.0), 1e-9)

    def test_uniform_retraction_in_single_precision(self):   # the squares of the entries are not representable
        for tied in (False, True):
            frame, centers, companion, p = _point_and_step(tied=tied)
            truth = t3c.t3_to_dense(tvo.tv_retract(frame, centers, p, companion))

            def single(pair):
                return tuple(tuple(a.astype(np.float32) for a in part) for part in pair)

            uframe = uniform_frame(tuple(single(frame)), **WIDTHS)
            for c in (1e-30, 1e25, 1e30):
                with self.subTest(tied=tied, c=c):
                    uc, up = _uniform(single(_scaled(c, centers))), _uniform(single(_scaled(c, p)))
                    ucompanion = companion and sharing.ufv_shared_frame_data(uframe[:4], uc, uframe[4], uframe[5], companion.groups)
                    tucker, tt, shape, masks = retracted(uframe, uc, up, ucompanion)
                    self.assertEqual(tt.dtype, np.float32)
                    tt = tt.astype(np.float64)
                    tt[-1] /= c                                      # the scale is in the last core
                    self.assert_close(dense_of((tucker, tt, shape, masks)), truth, 1e-4)

    def test_zero(self):
        for tied in (False, True):
            frame, centers, companion, p = _point_and_step(tied=tied)
            zero = _scaled(0.0, p)
            uframe, ucenters = uniform_frame(frame, **WIDTHS), _uniform(centers)
            ucompanion = _companion(uframe, centers, companion)
            point = np.broadcast_to(t3c.t3_to_dense(fvc.fv_to_t3((True, 3), frame, centers)), K + C + SHAPE)
            with self.subTest(tied=tied):
                for x in (t3c.t3_to_dense(tvo.tv_to_t3(frame, zero, companion), *tvo.tv_to_t3_boundaries(frame, zero)),
                          closed_chain(uframe, _uniform(zero), ucompanion)):
                    np.testing.assert_array_equal(x, np.zeros(K + C + SHAPE))
                self.assert_close(t3c.t3_to_dense(tvo.tv_retract(frame, centers, zero, companion)), point, 1e-12)
                self.assert_close(dense_of(retracted(uframe, ucenters, _uniform(zero), ucompanion)), point, 1e-12)

    def test_padding_does_not_set_the_scale(self):
        frame, centers, _, p = _point_and_step()
        uframe, up = uniform_frame(frame, **WIDTHS), _uniform(p)
        masks = ufm.ufv_coordinate_masks_over_stack(uframe[5], C, K + C)
        real = ufm.ufv_apply_coordinates_masks(tuple(np.ones(a.shape) for a in up), SHAPE, masks)
        clean, dirty = (masked_chain(tangent_chain(uframe, tuple(np.where(m == 1, a, junk) for m, a in zip(real, up)))) for junk in (0.0, 1e100))
        for a, b in zip(clean[:2], dirty[:2]):
            np.testing.assert_array_equal(a, b)

    def test_frontend(self):
        np.random.seed(0)
        x = t3.TuckerTensorTrain.randn(SHAPE, TUCKER, TT)
        x = x * (1.0 / float(x.norm()))
        point = t3m.MANIFOLD.base_point(x)
        p = t3m.MANIFOLD.randn(point.frame)
        ends = p.to_t3_boundaries()
        p = p * (1.0 / float(p.to_t3().norm(*ends)))
        np.testing.assert_allclose((p * 1e17).to_t3().norm(*ends), 1e17 * p.to_t3().norm(*ends), rtol=1e-9)

        far = t3m.MANIFOLD.base_point(x * 1e17)     # its frame may differ from the point's, so the step is carried by its tensor
        step = t3m.MANIFOLD.project_ambient(far.frame, p.to_dense()) * 1e17
        y, Y = t3m.MANIFOLD.retract(point, p).to_dense(), t3m.MANIFOLD.retract(far, step).to_dense()
        self.assertLess(np.linalg.norm(Y - 1e17 * y), 1e-9 * np.linalg.norm(Y))


if __name__ == '__main__':
    unittest.main()
