"""Anchor tests: the frame, the tangent, the gauge, the metric, the retraction, the lift and the sampling maps,
each against dense ground truth.

Each test states a definition and checks it on the dense tensor. The ground truth shares nothing with the library
beyond ``.to_dense()`` of a point: the network of a frame with one slot filled is contracted here by hand
(:func:`_dense`, :func:`_slot_terms`).

Everything runs in both layers (ragged, uniform) at ``d = 1, 2, 4`` on three kinds of input:

- ``one``: a point with boundary TT ranks 1;
- ``tails``: a point with boundary TT ranks above 1, through the default path (which squashes the tails);
- ``tailed_frame``: a frame whose boundary legs are above 1 (``squash_tails=False``).

On ``tailed_frame`` the operations that use the metric or the gauge give wrong numbers today; the design makes them
raise (``dev/simplification/design/SPEC.md`` section 3.7). Those tests state the designed contract and are expected
failures until slice 4. Wrong answers already recorded in ``dev/simplification/README.md`` ("Wrong answers found along
the way") are expected failures that name their row.
"""
import unittest

import numpy as np

import t3toolbox.tucker_tensor_train as t3
import t3toolbox.frame_variations_format as bvf
import t3toolbox.manifold as t3m
import t3toolbox.uniform_tucker_tensor_train as ut3
import t3toolbox.uniform_frame_variations_format as ubv
import t3toolbox.uniform_manifold as utm
import t3toolbox.backend.algebra.fv_operations as fvo
import t3toolbox.backend.algebra.tv_operations as tvo
import t3toolbox.backend.algebra.ufv_operations as ufo
import t3toolbox.backend.algebra.utv_operations as utvo


SLICE4 = 'slice 4: on a frame with boundary legs above 1 this gives a wrong number today; the design makes it raise'
ROW_ORTHREP = 'README wrong answers, row 2: ut3_orthogonal_representations(squash_tails=False) with tails'
ROW_D1 = 'README wrong answers, row 5: the uniform doubled-rank tangent (to_dense, retract) raises at d = 1'
ROW_SAME_SPACE = 'README wrong answers, row 13: tangents at x and 2x are refused although the tangent space is one'

# Minimal ranks once the tails are squashed, so that the retraction keeps them all; at d = 1 and d = 2 minimality
# leaves no room for the ranks to differ from one another.
#        shape            Tucker ranks     TT ranks with tails
SIZES = {1: ((5,),         (1,),            (2, 3)),
         2: ((5, 6),       (3, 3),          (2, 3, 4)),
         4: ((5, 6, 7, 8), (3, 4, 2, 5),    (2, 3, 4, 5, 3))}
DS = (1, 2, 4)


# ------------------------------------------------------------------------------------------------ ground truth by hand
def _dense(tucker, tt):
    """The tensor of the network ``1 -- G0 -- ... -- G(d-1) -- 1`` with ``B_i`` below ``G_i``: ones close both legs."""
    out = np.ones(tt[0].shape[0])
    for B, G in zip(tucker, tt):
        out = np.einsum('...a,anb,nN->...Nb', out, G, B)
    return out @ np.ones(out.shape[-1])


def _slot_terms(frame, coordinates):
    """The ``2d`` terms of the frame's network with one slot filled: Tucker slots first, then TT slots.

    ``frame = (D, U, L, R)`` and ``coordinates = (V, H)``, ragged data. The term of Tucker slot ``i`` is ``D`` with
    ``V_i`` at site ``i`` under the chain ``L_0 .. L_(i-1), U_i, R_(i+1) .. R_(d-1)``; the term of TT slot ``i`` is
    ``D`` under ``L_0 .. L_(i-1), H_i, R_(i+1) .. R_(d-1)``. A tangent's tensor is their sum.
    """
    D, U, L, R = frame
    V, H = coordinates
    d = len(D)
    tucker = [_dense(D[:i] + (V[i],) + D[i + 1:], L[:i] + (U[i],) + R[i + 1:]) for i in range(d)]
    tt = [_dense(D, L[:i] + (H[i],) + R[i + 1:]) for i in range(d)]
    return tucker + tt


def _coordinate_dot(a, b):
    """The Euclidean dot of two ragged coordinate tuples ``(V, H)``."""
    return sum(float(np.vdot(x, y)) for x, y in zip(a[0] + a[1], b[0] + b[1]))


def _max_cross_inner(terms):
    """The largest ``|<t_i, t_j>|``, ``i != j``, relative to the largest ``|t_i|^2``: zero when the terms are
    mutually orthogonal, which is what the gauge conditions mean."""
    scale = max(float(np.vdot(t, t)) for t in terms) or 1.0
    return max((abs(float(np.vdot(a, b))) for i, a in enumerate(terms) for b in terms[i + 1:]), default=0.0) / scale


def _point(d, tails):
    shape, n, r = SIZES[d]
    return t3.TuckerTensorTrain.randn(shape, n, r if tails else (1,) + r[1:-1] + (1,))


# ------------------------------------------------------------------------------------------------ the two layers
class _Anchors:
    """The definitions, written once. A subclass picks the layer (``uniform``) and the kind of input (``kind``)."""
    uniform = False
    kind = 'one'

    def setUp(self):
        np.random.seed(0)

    # -- input, in the layer under test
    def ragged_frame(self, d):
        """``(x, frame, centers)``: the dense point and its ragged orthogonal representation for this kind."""
        x = _point(d, self.kind != 'one')
        p = bvf.t3_orthogonal_representations(x, squash_tails=self.kind != 'tailed_frame')
        return x.to_dense(), p.frame, p.centers

    def tangent(self, frame, coordinates):
        """A tangent in the layer under test. The uniform frame is the ragged one padded, one wider than the largest
        real size everywhere (the uniform orthogonal representation has its own test)."""
        v = t3m.T3Tangent(frame, coordinates)
        if not self.uniform:
            return v
        return utm.UT3Tangent.from_t3tangent(
            v, N=max(frame.shape) + 1, nD=max(frame.down_ranks) + 1, nU=max(frame.up_ranks) + 1,
            rL=max(frame.left_ranks) + 1, rR=max(frame.right_ranks) + 1)

    def random_tangent(self, frame):
        return self.tangent(frame, fvo.fv_variations_randn(frame.coordinate_shapes, (), False))

    @property
    def geometry(self):
        return utm.UNIFORM_MANIFOLD if self.uniform else t3m.MANIFOLD

    def to_ragged(self, v):
        return v.to_t3tangent() if self.uniform else v

    def dense(self, v):
        """The tangent's tensor by hand: the sum of its slot terms."""
        r = self.to_ragged(v)
        return sum(_slot_terms(r.frame.data, r.coordinates))

    def coordinates(self, v):
        return self.to_ragged(v).coordinates

    def gauged(self, v):
        """The same vector, gauged (the oblique projection)."""
        return self.geometry.project_oblique(v) if self.uniform else v.gauged()

    def project(self, v):
        """The orthogonal projection of the coordinates onto the gauged subspace: on the ragged layer, the Riesz map
        of the same arrays read as a covector."""
        if self.uniform:
            return self.geometry.project(v)
        return self.geometry.riesz(bvf.T3Cotangent(v.frame, v.coordinates))

    def base_point(self, frame, centers):
        return bvf.T3BasePoint(frame, centers)

    def transpose(self, kind, v, *args):
        """The transpose of a sampling map at ``v``'s frame, applied to ``args``."""
        if self.uniform:
            return getattr(type(v), kind + '_transpose')(v.frame, *args)
        return getattr(v.frame, kind + '_transpose')(*args)

    def ds(self, uses_doubled_rank=False):
        """The orders to run. The uniform doubled-rank tangent does not exist at d = 1 (a known wrong answer, tested
        on its own), so the tests that go through it skip d = 1 in the uniform layer."""
        return (2, 4) if (self.uniform and uses_doubled_rank) else DS

    # -- the orthogonal representation of a point
    def orthogonal_representation(self, x):
        if not self.uniform:
            return bvf.t3_orthogonal_representations(x, squash_tails=self.kind != 'tailed_frame').data
        if self.kind == 'tailed_frame':
            ux = ut3.UniformTuckerTensorTrain.from_t3(x)
            uf, uc = ubv.ut3_orthogonal_representations(ux, squash_tails=False)
        else:
            uf, uc = ubv.ut3_orthogonal_representations(ut3.UniformTuckerTensorTrain.from_t3(x))
        return uf.to_t3frame(), uc.to_t3variations()

    def test_orthogonal_representation(self):
        """The frame is orthonormal, its base point is ``x``, and each of the ``2d`` centers alone in its slot is ``x``.

        Orthonormal: ``D_i D_i^T = I``; ``U_i`` contracted with itself over both TT legs is ``I``; ``L_i`` (``i < d-1``)
        has orthonormal columns as a matrix ``(left, n) x right``; ``R_i`` (``i > 0``) has orthonormal rows as a matrix
        ``left x (n, right)``.
        """
        for d in DS:
            x = _point(d, self.kind != 'one')
            X = x.to_dense()
            frame, centers = self.orthogonal_representation(x)
            frame = frame if isinstance(frame, bvf.T3Frame) else bvf.T3Frame(*frame)
            D, U, L, R = frame.data
            for i in range(d):
                np.testing.assert_allclose(D[i] @ D[i].T, np.eye(D[i].shape[0]), atol=1e-10, err_msg='D, d=%d' % d)
                np.testing.assert_allclose(np.einsum('anb,amb->nm', U[i], U[i]), np.eye(U[i].shape[1]), atol=1e-10,
                                           err_msg='U, d=%d' % d)
            for i in range(d - 1):
                Li = L[i].reshape(-1, L[i].shape[-1])
                np.testing.assert_allclose(Li.T @ Li, np.eye(Li.shape[1]), atol=1e-10, err_msg='L, d=%d' % d)
                Ri = R[i + 1].reshape(R[i + 1].shape[0], -1)
                np.testing.assert_allclose(Ri @ Ri.T, np.eye(Ri.shape[0]), atol=1e-10, err_msg='R, d=%d' % d)
            np.testing.assert_allclose(self.base_point(frame, centers).to_t3().to_dense(), X, atol=1e-10,
                                       err_msg='base point, d=%d' % d)
            for k, term in enumerate(_slot_terms(frame.data, centers)):
                np.testing.assert_allclose(term, X, atol=1e-10, err_msg='center %d, d=%d' % (k, d))

    # -- a tangent's tensor
    def test_tangent_dense(self):
        """``to_dense`` and the doubled-rank T3 of a tangent are the sum of its ``2d`` slot terms."""
        for d in self.ds(uses_doubled_rank=True):
            X, frame, _ = self.ragged_frame(d)
            v = self.random_tangent(frame)
            T = self.dense(v)
            doubled = v.to_ut3() if self.uniform else v.to_t3()
            np.testing.assert_allclose(v.to_dense(), T, atol=1e-10, err_msg='to_dense, d=%d' % d)
            np.testing.assert_allclose(doubled.to_dense(), T, atol=1e-10, err_msg='doubled rank, d=%d' % d)

    def test_shifted_tangent_dense(self):
        """The tensor ``x + v``: ``include_shift=True`` on the uniform layer, ``x.as_tangent() + v`` on the ragged."""
        for d in self.ds(uses_doubled_rank=True):
            X, frame, centers = self.ragged_frame(d)
            v = self.random_tangent(frame)
            T = self.dense(v)
            if self.uniform:
                doubled, shifted = v.to_ut3(include_shift=True), v.to_dense(include_shift=True)
            else:
                s = self.base_point(frame, centers).as_tangent() + v
                doubled, shifted = s.to_t3(), s.to_dense()
            np.testing.assert_allclose(shifted, X + T, atol=1e-10, err_msg='d=%d' % d)
            np.testing.assert_allclose(doubled.to_dense(), X + T, atol=1e-10, err_msg='doubled rank, d=%d' % d)

    # -- the gauge projections
    def test_oblique_projection(self):
        """The oblique projection keeps the tangent's tensor and gauges it: the slot terms become mutually orthogonal."""
        for d in DS:
            X, frame, _ = self.ragged_frame(d)
            v = self.random_tangent(frame)
            w = self.gauged(v)
            np.testing.assert_allclose(self.dense(w), self.dense(v), atol=1e-10, err_msg='d=%d' % d)
            r = self.to_ragged(w)
            self.assertLess(_max_cross_inner(_slot_terms(r.frame.data, r.coordinates)), 1e-10, 'd=%d' % d)

    def test_orthogonal_projection(self):
        """The orthogonal projection is idempotent, its result is gauged, and what it removes is orthogonal (as
        coordinates) to every gauged coordinate array."""
        for d in DS:
            X, frame, _ = self.ragged_frame(d)
            v = self.random_tangent(frame)
            w = self.project(v)
            ww = self.project(w)
            for a, b in zip(sum(self.coordinates(w), ()), sum(self.coordinates(ww), ())):
                np.testing.assert_allclose(a, b, atol=1e-10, err_msg='idempotent, d=%d' % d)
            r = self.to_ragged(w)
            self.assertLess(_max_cross_inner(_slot_terms(r.frame.data, r.coordinates)), 1e-10, 'd=%d' % d)
            g = self.project(self.random_tangent(frame))
            removed = tuple(tuple(a - b for a, b in zip(p, q)) for p, q in zip(self.coordinates(v), self.coordinates(w)))
            self.assertAlmostEqual(_coordinate_dot(removed, self.coordinates(g)), 0.0, places=9, msg='d=%d' % d)

    # -- the metric
    def test_inner_product(self):
        """The inner product of two gauged tangents is the dense inner product of their tensors."""
        for d in DS:
            X, frame, _ = self.ragged_frame(d)
            a = self.project(self.random_tangent(frame))
            b = self.project(self.random_tangent(frame))
            self.assertAlmostEqual(float(self.geometry.inner(a, b)), float(np.vdot(self.dense(a), self.dense(b))),
                                   places=9, msg='d=%d' % d)

    # -- the retraction
    def test_retraction(self):
        """``retract(0) = x``; ``retract(t v) = x + t v + O(t^2)``; the result has the frame's Tucker and internal TT
        ranks."""
        for d in self.ds(uses_doubled_rank=True):
            X, frame, centers = self.ragged_frame(d)
            v = self.random_tangent(frame)
            T = self.dense(v)
            if self.uniform:
                retract = self.geometry.retract
                zero = utm.UT3Tangent.zeros(v.frame)
            else:
                retract = lambda u: self.geometry.retract(self.base_point(frame, centers), u)
                zero = t3m.T3Tangent.zeros(frame)
            np.testing.assert_allclose(retract(zero).to_dense(), X, atol=1e-10, err_msg='d=%d' % d)
            t = 1e-3
            y = retract(v * t)
            self.assertLess(np.linalg.norm(y.to_dense() - X - t * T), 1e-2 * t * np.linalg.norm(T), 'd=%d' % d)
            y = y.to_t3() if self.uniform else y
            self.assertEqual(y.tucker_ranks, frame.down_ranks, 'd=%d' % d)
            self.assertEqual(y.tt_ranks[1:-1], frame.left_ranks[1:-1], 'd=%d' % d)

    # -- the lift used by the exact Hessian
    def lift(self, v, centers):
        """``(dB, dG)``, ragged: the lift of ``v`` to a direction of the point's cores ``(D, L[0], ..., L[d-2],
        Hc[d-1])``. ``centers`` are the point's, ragged."""
        if not self.uniform:
            return tvo.tv_corewise_lift(v.frame.data, v.coordinates, fvo.fv_lift_factors(v.frame.data, centers, 0.0))
        centers = ufo.ufv_centers_from_carrier_frame(v.frame.data)
        dB, dG, _, _ = utvo.utv_corewise_lift(v.frame.data, v.variations.data,
                                              ufo.ufv_lift_factors(v.frame.data, centers, 0.0))
        D, _, L, _ = self.to_ragged(v).frame.data
        return (tuple(dB[i][:D[i].shape[0], :D[i].shape[1]] for i in range(len(D))),
                tuple(dG[i][:L[i].shape[0], :L[i].shape[1], :L[i].shape[2]] for i in range(len(L))))

    def test_lift(self):
        """The derivative of the cores-to-tensor map at the frame's cores ``(D, L)``, along the lift of ``v``, is the
        tensor of ``v`` (a central difference)."""
        for d in DS:
            X, frame, centers = self.ragged_frame(d)
            v = self.random_tangent(frame)
            dB, dG = self.lift(v, centers)
            D, L = fvo.fv_point_cores(frame.data, centers)
            np.testing.assert_allclose(_dense(D, L), X, atol=1e-10, err_msg='the cores are x, d=%d' % d)
            h = 1e-5
            plus = _dense(tuple(a + h * b for a, b in zip(D, dB)), tuple(a + h * b for a, b in zip(L, dG)))
            minus = _dense(tuple(a - h * b for a, b in zip(D, dB)), tuple(a - h * b for a, b in zip(L, dG)))
            T = self.dense(v)
            np.testing.assert_allclose((plus - minus) / (2 * h), T, atol=1e-6 * np.max(np.abs(T)), err_msg='d=%d' % d)

    # -- the sampling maps and their transposes
    def vectors(self, shape, W=3):
        return [np.random.randn(W, N) for N in shape]

    def pack(self, ww, frame):
        return ut3.PackedVectors.pack(ww, N=frame.N) if self.uniform else ww

    def test_probe(self):
        """``probe(v)_i[w] = T`` contracted with ``ww_j[w]`` in every mode ``j != i``; its transpose satisfies
        ``<probe^T(c), v> = sum_i <c_i, probe(v)_i>``."""
        for d in DS:
            X, frame, _ = self.ragged_frame(d)
            v = self.random_tangent(frame)
            T = self.dense(v)
            ww = self.vectors(frame.shape)
            z = v.probe(self.pack(ww, v.frame))
            z = z.unpack() if self.uniform else z
            for i in range(d):
                expected = np.stack([self._probe_one(T, [w[s] for w in ww], i) for s in range(3)])
                np.testing.assert_allclose(z[i], expected, atol=1e-10, err_msg='mode %d, d=%d' % (i, d))
            c = [np.random.randn(*zi.shape) for zi in z]
            cT = self.transpose('probe', v, self.pack(ww, v.frame), self.pack(c, v.frame))
            self.assertAlmostEqual(_coordinate_dot(self.coordinates(cT), self.coordinates(v)),
                                   sum(float(np.vdot(a, b)) for a, b in zip(c, z)), places=9, msg='d=%d' % d)

    @staticmethod
    def _probe_one(T, w, i):
        """``T`` contracted with ``w_j`` in every mode except ``i``."""
        out = T
        for j in reversed(range(T.ndim)):
            if j != i:
                out = np.tensordot(out, w[j], axes=([j], [0]))
        return out

    def test_apply(self):
        """``apply(v)[w] = <T, ww_0[w] x ... x ww_(d-1)[w]>``; its transpose by the adjoint identity."""
        for d in DS:
            X, frame, _ = self.ragged_frame(d)
            v = self.random_tangent(frame)
            T = self.dense(v)
            ww = self.vectors(frame.shape)
            a = v.apply(self.pack(ww, v.frame))
            expected = [self._probe_one(T, [w[s] for w in ww], -1) for s in range(3)]
            np.testing.assert_allclose(a, expected, atol=1e-10, err_msg='d=%d' % d)
            c = np.random.randn(3)
            cT = self.transpose('apply', v, self.pack(ww, v.frame), c)
            self.assertAlmostEqual(_coordinate_dot(self.coordinates(cT), self.coordinates(v)), float(c @ a),
                                   places=9, msg='d=%d' % d)

    def test_entries(self):
        """``entries(v)[w] = T[index[w]]``; its transpose by the adjoint identity."""
        for d in DS:
            X, frame, _ = self.ragged_frame(d)
            v = self.random_tangent(frame)
            T = self.dense(v)
            index = tuple(np.random.randint(0, N, size=4) for N in frame.shape)
            e = v.entries(np.stack(index) if self.uniform else index)
            np.testing.assert_allclose(e, T[index], atol=1e-10, err_msg='d=%d' % d)
            c = np.random.randn(4)
            cT = self.transpose('entries', v, np.stack(index) if self.uniform else index, c)
            self.assertAlmostEqual(_coordinate_dot(self.coordinates(cT), self.coordinates(v)), float(c @ e),
                                   places=9, msg='d=%d' % d)


class _TailedFrame(_Anchors):
    """Input kind 3. The operations that need boundary size 1 (SPEC 3.7) are to raise a structural ``ValueError``
    naming ``squash_tails``; today they return wrong numbers."""
    kind = 'tailed_frame'

    def assert_raises_for_tails(self, operation):
        for d in DS:
            X, frame, centers = self.ragged_frame(d)
            self.centers = centers
            with self.assertRaisesRegex(ValueError, 'squash_tails'):
                operation(self.random_tangent(frame), self.random_tangent(frame))

    @unittest.expectedFailure  # slice 4
    def test_oblique_projection(self):
        self.assert_raises_for_tails(lambda a, b: self.gauged(a))

    @unittest.expectedFailure  # slice 4
    def test_orthogonal_projection(self):
        self.assert_raises_for_tails(lambda a, b: self.project(a))

    @unittest.expectedFailure  # slice 4
    def test_inner_product(self):
        self.assert_raises_for_tails(lambda a, b: self.geometry.inner(a, b))

    @unittest.expectedFailure  # slice 4; in the uniform layer also README row 3 (the last slot's pass-through)
    def test_lift(self):
        self.assert_raises_for_tails(lambda a, b: self.lift(a, self.centers))


class TestRaggedBoundaryOne(_Anchors, unittest.TestCase):
    pass


class TestRaggedTails(_Anchors, unittest.TestCase):
    kind = 'tails'


class TestRaggedTailedFrame(_TailedFrame, unittest.TestCase):
    pass


class TestUniformBoundaryOne(_Anchors, unittest.TestCase):
    uniform = True


class TestUniformTails(_Anchors, unittest.TestCase):
    uniform = True
    kind = 'tails'


class TestUniformTailedFrame(_TailedFrame, unittest.TestCase):
    uniform = True

    @unittest.expectedFailure  # README row 2
    def test_orthogonal_representation(self):
        super().test_orthogonal_representation()


# ------------------------------------------------------------------------------------------------ other known wrong answers
class TestKnownWrongAnswers(unittest.TestCase):
    """Rows of the README's table of wrong answers not covered above, each stated as the correct behaviour."""

    def setUp(self):
        np.random.seed(0)

    @unittest.expectedFailure  # README row 5
    def test_uniform_doubled_rank_tangent_at_d1(self):
        """At ``d = 1`` the uniform tangent's tensor is ``V_0`` under ``U_0`` plus ``D_0`` under ``H_0``, and its
        retraction at zero is the point, as on the ragged layer."""
        x = _point(1, tails=False)
        X = x.to_dense()
        frame = bvf.t3_orthogonal_representations(x).frame
        v = utm.UT3Tangent.from_t3tangent(t3m.T3Tangent(frame, fvo.fv_variations_randn(frame.coordinate_shapes, (), False)))
        np.testing.assert_allclose(v.to_dense(), sum(_slot_terms(frame.data, v.to_t3tangent().coordinates)),
                                   atol=1e-10)
        np.testing.assert_allclose(utm.UNIFORM_MANIFOLD.retract(utm.UT3Tangent.zeros(v.frame)).to_dense(), X,
                                   atol=1e-10)

    @unittest.expectedFailure  # README row 13
    def test_tangents_at_x_and_2x_add(self):
        """``x`` and ``2x`` have one tangent space, so tangents there add, to the sum of their tensors."""
        x = _point(2, tails=False)
        a = t3m.MANIFOLD.randn(t3m.MANIFOLD.base_point(x).frame)
        b = t3m.MANIFOLD.randn(t3m.MANIFOLD.base_point(x * 2.0).frame)
        np.testing.assert_allclose((a + b).to_dense(), a.to_dense() + b.to_dense(), atol=1e-10)


if __name__ == '__main__':
    unittest.main()
