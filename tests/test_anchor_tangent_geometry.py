"""Anchor tests: the frame, the tangent, the gauge, the metric, the retraction, the lift and the sampling maps,
each against dense ground truth.

Each test states a definition and checks it on the dense tensor. The ground truth shares nothing with the library
beyond ``.to_dense()`` of a point: the network of a frame with one slot filled is contracted here by hand
(:func:`_dense`, :func:`_slot_terms`).

Everything runs in both layers (ragged, uniform) at ``d = 1, 2, 4`` on three kinds of input:

- ``one``: a point with boundary TT ranks 1;
- ``tails``: a point with boundary TT ranks above 1, through the default path (which squashes the tails);
- ``tailed_frame``: a frame whose boundary legs are above 1 (``left_boundary=None, right_boundary=None``).

On ``tailed_frame`` the operations that use the metric or the gauge need each boundary leg open or of size 1
(``docs/boundary_legs.md``): with the default they raise, and with the legs open (``None``) they are checked against
the dense tensors with their legs open (:func:`_dense_open`). Wrong answers already recorded in
``dev/simplification/README.md`` ("Wrong answers found along the way") are expected failures that name their row.
"""
import unittest

import numpy as np

import t3toolbox.tucker_tensor_train as t3
import t3toolbox.frame_variations_format as bvf
import t3toolbox.manifold as t3m
import t3toolbox.safety as safety
import t3toolbox.uniform_tucker_tensor_train as ut3
import t3toolbox.uniform_frame_variations_format as ubv
import t3toolbox.backend.algebra.fv_operations as fvo
import t3toolbox.backend.algebra.tv_operations as tvo
import t3toolbox.backend.algebra.ufv_operations as ufo
import t3toolbox.backend.algebra.utv_operations as utvo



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


def _dense_open(tucker, tt):
    """The tensor of the network ``G0 -- ... -- G(d-1)`` with ``B_i`` below ``G_i`` and both boundary legs open: the
    left leg first, the right leg last."""
    out = np.eye(tt[0].shape[0])
    for B, G in zip(tucker, tt):
        out = np.einsum('...a,anb,nN->...Nb', out, G, B)
    return out


def _slot_terms(frame, coordinates, dense=_dense):
    """The ``2d`` terms of the frame's network with one slot filled: Tucker slots first, then TT slots.

    ``frame = (D, U, L, R)`` and ``coordinates = (V, H)``, ragged data. The term of Tucker slot ``i`` is ``D`` with
    ``V_i`` at site ``i`` under the chain ``L_0 .. L_(i-1), U_i, R_(i+1) .. R_(d-1)``; the term of TT slot ``i`` is
    ``D`` under ``L_0 .. L_(i-1), H_i, R_(i+1) .. R_(d-1)``. A tangent's tensor is their sum.
    """
    D, U, L, R = frame
    V, H = coordinates
    d = len(D)
    tucker = [dense(D[:i] + (V[i],) + D[i + 1:], L[:i] + (U[i],) + R[i + 1:]) for i in range(d)]
    tt = [dense(D, L[:i] + (H[i],) + R[i + 1:]) for i in range(d)]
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

    @property
    def boundaries(self):
        """The boundary arguments of the orthogonal representation: open for ``tailed_frame``, else the default."""
        return dict(left_boundary=None, right_boundary=None) if self.kind == 'tailed_frame' else {}

    # -- input, in the layer under test
    def ragged_frame(self, d):
        """``(x, frame, centers)``: the dense point and its ragged orthogonal representation for this kind."""
        x = _point(d, self.kind != 'one')
        p = bvf.t3_orthogonal_representations(x, **self.boundaries)
        return x.to_dense(), p.frame, p.centers

    @staticmethod
    def widths(frame):
        """The uniform padded widths: one wider than the largest real size everywhere."""
        return dict(N=max(frame.shape) + 1, nD=max(frame.down_ranks) + 1, nU=max(frame.up_ranks) + 1,
                    rL=max(frame.left_ranks) + 1, rR=max(frame.right_ranks) + 1)

    def tangent(self, frame, coordinates):
        """A tangent in the layer under test. The uniform frame is the ragged one padded (:py:meth:`widths`; the
        uniform orthogonal representation has its own test)."""
        v = t3m.T3Tangent(frame, coordinates)
        if not self.uniform:
            return v
        return ubv.UT3Tangent.from_t3tangent(v, **self.widths(frame))

    def random_tangent(self, frame):
        return self.tangent(frame, fvo.fv_variations_randn(frame.coordinate_shapes, (), False))

    @property
    def geometry(self):
        return t3m.MANIFOLD

    def to_ragged(self, v):
        if isinstance(v, ubv.UT3Cotangent):
            return v.to_t3cotangent()
        return v.to_t3tangent() if self.uniform else v

    def dense(self, v, legs=_dense):
        """The tangent's tensor by hand: the sum of its slot terms (``legs=_dense_open``: with its legs open)."""
        r = self.to_ragged(v)
        return sum(_slot_terms(r.frame.data, r.coordinates, legs))

    def coordinates(self, v):
        return self.to_ragged(v).coordinates

    def gauged(self, v, **boundaries):
        """The same vector, gauged (the oblique projection)."""
        return v.gauged(**boundaries)

    def project(self, v, **boundaries):
        """The orthogonal projection of the coordinates onto the gauged subspace: the Riesz map of the same arrays
        read as a covector."""
        cotangent = ubv.UT3Cotangent if self.uniform else bvf.T3Cotangent
        return self.geometry.riesz(cotangent(v.frame, v.coordinates), **boundaries)

    def base_point(self, frame, centers):
        """The ragged base point ``(frame, centers)`` in the layer under test (uniform: at :py:meth:`widths`)."""
        p = bvf.T3BasePoint(frame, centers)
        return ubv.UT3BasePoint.from_t3basepoint(p, **self.widths(frame)) if self.uniform else p

    def transpose(self, kind, v, *args):
        """The transpose of a sampling map at ``v``'s frame, applied to ``args``."""
        return getattr(v.frame, kind + '_transpose')(*args)

    def ds(self, uses_doubled_rank=False):
        """The orders to run. The uniform doubled-rank tangent does not exist at d = 1 (a known wrong answer, tested
        on its own), so the tests that go through it skip d = 1 in the uniform layer."""
        return (2, 4) if (self.uniform and uses_doubled_rank) else DS

    # -- the orthogonal representation of a point
    def orthogonal_representation(self, x):
        if not self.uniform:
            return bvf.t3_orthogonal_representations(x, **self.boundaries).data
        up = ubv.ut3_orthogonal_representations(ut3.UniformTuckerTensorTrain.from_t3(x),
                                                **self.boundaries).to_t3basepoint()
        return up.frame, up.centers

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
            np.testing.assert_allclose(bvf.T3BasePoint(frame, centers).to_t3().to_dense(), X, atol=1e-10,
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
        """The tensor ``x + v``: ``x.as_tangent() + v``."""
        for d in self.ds(uses_doubled_rank=True):
            X, frame, centers = self.ragged_frame(d)
            v = self.random_tangent(frame)
            T = self.dense(v)
            s = self.base_point(frame, centers).as_tangent() + v
            doubled, shifted = (s.to_ut3() if self.uniform else s.to_t3()), s.to_dense()
            np.testing.assert_allclose(shifted, X + T, atol=1e-10, err_msg='d=%d' % d)
            np.testing.assert_allclose(doubled.to_dense(), X + T, atol=1e-10, err_msg='doubled rank, d=%d' % d)

    # -- the gauge projections
    def test_oblique_projection(self, legs=_dense, **boundaries):
        """The oblique projection keeps the tangent's tensor and gauges it: the slot terms become mutually orthogonal."""
        for d in DS:
            X, frame, _ = self.ragged_frame(d)
            v = self.random_tangent(frame)
            w = self.gauged(v, **boundaries)
            np.testing.assert_allclose(self.dense(w, legs), self.dense(v, legs), atol=1e-10, err_msg='d=%d' % d)
            r = self.to_ragged(w)
            self.assertLess(_max_cross_inner(_slot_terms(r.frame.data, r.coordinates, legs)), 1e-10, 'd=%d' % d)

    def test_orthogonal_projection(self, legs=_dense, **boundaries):
        """The orthogonal projection is idempotent, its result is gauged, and what it removes is orthogonal (as
        coordinates) to every gauged coordinate array."""
        for d in DS:
            X, frame, _ = self.ragged_frame(d)
            v = self.random_tangent(frame)
            w = self.project(v, **boundaries)
            ww = self.project(w, **boundaries)
            for a, b in zip(sum(self.coordinates(w), ()), sum(self.coordinates(ww), ())):
                np.testing.assert_allclose(a, b, atol=1e-10, err_msg='idempotent, d=%d' % d)
            r = self.to_ragged(w)
            self.assertLess(_max_cross_inner(_slot_terms(r.frame.data, r.coordinates, legs)), 1e-10, 'd=%d' % d)
            g = self.project(self.random_tangent(frame), **boundaries)
            removed = tuple(tuple(a - b for a, b in zip(p, q)) for p, q in zip(self.coordinates(v), self.coordinates(w)))
            self.assertAlmostEqual(_coordinate_dot(removed, self.coordinates(g)), 0.0, places=9, msg='d=%d' % d)

    # -- the metric
    def test_inner_product(self, legs=_dense, **boundaries):
        """The inner product of two gauged tangents is the dense inner product of their tensors."""
        for d in DS:
            X, frame, _ = self.ragged_frame(d)
            a = self.project(self.random_tangent(frame), **boundaries)
            b = self.project(self.random_tangent(frame), **boundaries)
            self.assertAlmostEqual(float(self.geometry.inner(a, b, **boundaries)),
                                   float(np.vdot(self.dense(a, legs), self.dense(b, legs))), places=9, msg='d=%d' % d)

    # -- the retraction
    def test_retraction(self):
        """``retract(0) = x``; ``retract(t v) = x + t v + O(t^2)``; the result has the frame's Tucker and internal TT
        ranks."""
        for d in self.ds(uses_doubled_rank=True):
            X, frame, centers = self.ragged_frame(d)
            v = self.random_tangent(frame)
            T = self.dense(v)
            retract = lambda u: self.geometry.retract(self.base_point(frame, centers), u)
            zero = type(v).zeros(v.frame)
            np.testing.assert_allclose(retract(zero).to_dense(), X, atol=1e-10, err_msg='d=%d' % d)
            t = 1e-3
            y = retract(v * t)
            self.assertLess(np.linalg.norm(y.to_dense() - X - t * T), 1e-2 * t * np.linalg.norm(T), 'd=%d' % d)
            y = y.to_t3() if self.uniform else y
            self.assertEqual(y.tucker_ranks, frame.down_ranks, 'd=%d' % d)
            self.assertEqual(y.tt_ranks[1:-1], frame.left_ranks[1:-1], 'd=%d' % d)

    # -- the lift used by the exact Hessian
    def lift(self, v, centers, **boundaries):
        """``(dB, dG)``, ragged: the lift of ``v`` to a direction of the point's cores ``(D, L[0], ..., L[d-2],
        Hc[d-1])``. ``centers`` are the point's, ragged."""
        if not self.uniform:
            return tvo.tv_corewise_lift(v.frame.data, v.coordinates,
                                        fvo.fv_lift_factors(v.frame.data, centers, 0.0, **boundaries))
        uniform_centers = self.base_point(self.to_ragged(v).frame, centers).centers
        dB, dG, _, _ = utvo.utv_corewise_lift(v.frame.data, v._variations,
                                              ufo.ufv_lift_factors(v.frame.data, uniform_centers, 0.0, **boundaries))
        D, G = fvo.fv_point_cores(self.to_ragged(v).frame.data, centers)   # the real blocks have the point's shapes
        return (tuple(dB[i][:D[i].shape[0], :D[i].shape[1]] for i in range(len(D))),
                tuple(dG[i][:G[i].shape[0], :G[i].shape[1], :G[i].shape[2]] for i in range(len(G))))

    def test_lift(self, legs=_dense, **boundaries):
        """The derivative of the cores-to-tensor map at the frame's cores ``(D, L)``, along the lift of ``v``, is the
        tensor of ``v`` (a central difference)."""
        for d in DS:
            X, frame, centers = self.ragged_frame(d)
            v = self.random_tangent(frame)
            dB, dG = self.lift(v, centers, **boundaries)
            D, L = fvo.fv_point_cores(frame.data, centers)
            np.testing.assert_allclose(_dense(D, L), X, atol=1e-10, err_msg='the cores are x, d=%d' % d)
            h = 1e-5
            plus = legs(tuple(a + h * b for a, b in zip(D, dB)), tuple(a + h * b for a, b in zip(L, dG)))
            minus = legs(tuple(a - h * b for a, b in zip(D, dB)), tuple(a - h * b for a, b in zip(L, dG)))
            T = self.dense(v, legs)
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
    """Input kind 3: a frame whose boundary legs are wider than 1. The operations that use the metric or the gauge
    raise a structural ``ValueError`` naming ``None`` under the default, in safe and unsafe mode, and with the legs
    open (``None``) they are those of the tensors with their legs open."""
    kind = 'tailed_frame'
    OPEN = dict(legs=_dense_open, left_boundary=None, right_boundary=None)

    def assert_raises_under_the_default(self, operation):
        for d in DS:
            X, frame, centers = self.ragged_frame(d)
            for mode in (safety.safe, safety.unsafe):
                with mode(), self.subTest(d=d, mode=mode.__name__), \
                        self.assertRaisesRegex(ValueError, r"boundary='ones'.*boundary=None"):
                    operation(self.random_tangent(frame), centers)

    def test_oblique_projection(self):
        self.assert_raises_under_the_default(lambda a, c: self.gauged(a))

    def test_oblique_projection_with_the_legs_open(self):
        super().test_oblique_projection(**self.OPEN)

    def test_orthogonal_projection(self):
        self.assert_raises_under_the_default(lambda a, c: self.project(a))

    def test_orthogonal_projection_with_the_legs_open(self):
        super().test_orthogonal_projection(**self.OPEN)

    def test_inner_product(self):
        self.assert_raises_under_the_default(lambda a, c: self.geometry.inner(a, a))

    def test_inner_product_with_the_legs_open(self):
        super().test_inner_product(**self.OPEN)

    def test_lift(self):
        self.assert_raises_under_the_default(lambda a, c: self.lift(a, c))

    def test_lift_with_the_legs_open(self):
        super().test_lift(**self.OPEN)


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


# ------------------------------------------------------------------------------------------------ other known wrong answers
class TestKnownWrongAnswers(unittest.TestCase):
    """Rows of the table "Wrong answers found along the way" in ``dev/simplification/README.md`` not covered above,
    each stated as the correct behaviour."""

    def setUp(self):
        np.random.seed(0)

    @unittest.expectedFailure  # dev/simplification/README.md, "Wrong answers found along the way", row 5
    def test_uniform_doubled_rank_tangent_at_d1(self):
        """At ``d = 1`` the uniform tangent's tensor is ``V_0`` under ``U_0`` plus ``D_0`` under ``H_0``, and its
        retraction at zero is the point, as on the ragged layer."""
        x = _point(1, tails=False)
        X = x.to_dense()
        p = bvf.t3_orthogonal_representations(x)
        frame = p.frame
        up = ubv.UT3BasePoint.from_t3basepoint(p)
        v = ubv.UT3Tangent(up.frame, ubv.UT3Tangent.from_t3tangent(
            t3m.T3Tangent(frame, fvo.fv_variations_randn(frame.coordinate_shapes, (), False))).coordinates)
        np.testing.assert_allclose(v.to_dense(), sum(_slot_terms(frame.data, v.to_t3tangent().coordinates)),
                                   atol=1e-10)
        np.testing.assert_allclose(t3m.MANIFOLD.retract(up, ubv.UT3Tangent.zeros(up.frame)).to_dense(), X,
                                   atol=1e-10)

    def test_tangents_at_x_and_2x_add(self):
        """``x`` and ``2x`` have one tangent space, so tangents there add, to the sum of their tensors."""
        x = _point(2, tails=False)
        a = t3m.MANIFOLD.randn(t3m.MANIFOLD.base_point(x).frame)
        b = t3m.MANIFOLD.randn(t3m.MANIFOLD.base_point(x * 2.0).frame)
        np.testing.assert_allclose((a + b).to_dense(), a.to_dense() + b.to_dense(), atol=1e-10)


if __name__ == '__main__':
    unittest.main()
