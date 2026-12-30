# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""The base point, the cotangent and the typed geometry members, against dense ground truth.

Every expected value is a dense tensor contracted here with ``np.einsum`` from the stored cores (:func:`_dense`,
:func:`_slot_terms`), or a dense orthogonal projector built from such tensors; nothing else of the library is used for
an expected value. Mode sizes and ranks differ from each other (except at ``d = 2``, where minimal ranks force the two
Tucker ranks and the TT rank to agree), ``d = 1, 2, 4``, the frame stack ``C`` and the vector stack ``K`` are both
exercised, and the point is scaled far from norm 1.
"""
import unittest

import numpy as np

import t3toolbox.tucker_tensor_train as t3
import t3toolbox.tangent_vectors as bvf
import t3toolbox.manifold as t3m
import t3toolbox.safety as safety

M = t3m.MANIFOLD
SCALE = 37.0                     # ||x|| far from 1
#        shape            Tucker ranks     TT ranks (minimal)
SIZES = {1: ((5,),         (1,),            (1, 1)),
         2: ((5, 6),       (3, 3),          (1, 3, 1)),
         4: ((5, 6, 7, 4), (3, 4, 2, 2),    (1, 3, 4, 2, 1))}
DS = (1, 2, 4)
STACKS = (((), ()), ((2,), ()), ((), (3,)), ((2,), (3,)))     # (C, K)


# ------------------------------------------------------------------------------------------------ dense ground truth
def _dense(tucker, tt):
    """The tensor of ``1 -- G0 -- ... -- G(d-1) -- 1`` with ``B_i`` below ``G_i`` (unstacked cores)."""
    out = np.ones(tt[0].shape[0])
    for B, G in zip(tucker, tt):
        out = np.einsum('...a,anb,nN->...Nb', out, G, B)
    return out @ np.ones(out.shape[-1])


def _slot_terms(frame, coordinates):
    """The ``2d`` slot networks of an unstacked frame ``(D, U, L, R)`` with coordinates ``(V, H)``."""
    D, U, L, R = frame
    V, H = coordinates
    d = len(D)
    tucker = [_dense(D[:i] + (V[i],) + D[i + 1:], L[:i] + (U[i],) + R[i + 1:]) for i in range(d)]
    tt = [_dense(D, L[:i] + (H[i],) + R[i + 1:]) for i in range(d)]
    return tucker + tt


def _at(cores, idx):
    """Nested tuples of arrays, each indexed at the leading ``idx``."""
    return tuple(_at(c, idx) if isinstance(c, tuple) else np.asarray(c)[idx] for c in cores)


def _vector_dense(v, kidx=(), cidx=()):
    """The tensor of one vector of ``v`` (stack index ``kidx`` in ``K``, ``cidx`` in ``C``), by hand."""
    return sum(_slot_terms(_at(v.frame.data, cidx), _at(v.coordinates, kidx + cidx)))


def _tangent_basis(frame):
    """An orthonormal basis (columns) of the tangent space at an unstacked frame: the slot networks of every unit
    coordinate, flattened, orthonormalized with an explicit cutoff."""
    tucker_shapes, tt_shapes = frame.coordinate_shapes
    cols = []
    for family, shapes in ((0, tucker_shapes), (1, tt_shapes)):
        for i, shape in enumerate(shapes):
            for index in np.ndindex(*shape):
                coordinates = [[np.zeros(s) for s in tucker_shapes], [np.zeros(s) for s in tt_shapes]]
                coordinates[family][i][index] = 1.0
                cols.append(sum(_slot_terms(frame.data, (tuple(coordinates[0]), tuple(coordinates[1])))).ravel())
    return _orthonormal_columns(np.stack(cols, axis=1))


def _orthonormal_columns(A):
    u, s, _ = np.linalg.svd(A, full_matrices=False)
    return u[:, s > 1e-9 * s[0]]


def _random_point(d, C=(), seed=0):
    np.random.seed(seed)
    return SCALE * t3.TuckerTensorTrain.randn(*SIZES[d], stack_shape=C)


def _scaled_tied(x, sharing):
    """``x`` with tied Tucker factors at its own ranks, scaled by ``SCALE`` through a TT core (the factors stay tied)."""
    y = x.share(sharing, max_tucker_ranks=x.tucker_ranks, max_tt_ranks=x.tt_ranks)
    B, G = y.data
    return t3.TuckerTensorTrain(B, (SCALE * G[0],) + tuple(G[1:]))


def _gauge_violation(v, kidx=(), cidx=()):
    """The largest entry of ``D_i V_i^T`` and of ``L_i^T H_i`` (``i < d-1``), by hand, relative to the coordinates."""
    D, U, L, R = _at(v.frame.data, cidx)
    V, H = _at(v.coordinates, kidx + cidx)
    scale = max(np.linalg.norm(a) for a in V + H) or 1.0
    grams = [D[i] @ V[i].T for i in range(len(D))] + [np.einsum('abi,abj->ij', L[i], H[i]) for i in range(len(D) - 1)]
    return max((np.max(np.abs(g)) for g in grams if g.size), default=0.0) / scale


class TestBasePoint(unittest.TestCase):

    def test_to_t3_and_as_tangent_are_the_point(self):
        for d in DS:
            for C, _ in STACKS:
                with self.subTest(d=d, C=C):
                    x = _random_point(d, C)
                    p = bvf.t3_orthogonal_representations(x)
                    X = x.to_dense()
                    np.testing.assert_allclose(p.to_t3().to_dense(), X, atol=1e-10 * SCALE)
                    u = p.as_tangent()
                    for cidx in np.ndindex(*C):
                        np.testing.assert_allclose(_vector_dense(u, (), cidx), X[cidx], atol=1e-10 * SCALE)
                        self.assertLess(_gauge_violation(u, (), cidx), 1e-12)

    def test_every_center_alone_is_the_point(self):
        for d in DS:
            x = _random_point(d)
            p = bvf.t3_orthogonal_representations(x)
            X = x.to_dense()
            for term in _slot_terms(p.frame.data, p.centers):
                np.testing.assert_allclose(term, X, atol=1e-10 * SCALE)
            self.assertLess(float(p.consistency_residual), 1e-12 * float(p.to_t3().norm()))


class TestTangent(unittest.TestCase):

    def test_gauged_keeps_the_tensor_and_satisfies_the_gauge(self):
        for d in DS:
            for C, K in STACKS:
                with self.subTest(d=d, C=C, K=K):
                    frame = bvf.t3_orthogonal_representations(_random_point(d, C)).frame
                    v = M.randn(frame, K, entrywise=True)
                    g = v.gauged()
                    for kidx in np.ndindex(*K):
                        for cidx in np.ndindex(*C):
                            np.testing.assert_allclose(_vector_dense(g, kidx, cidx), _vector_dense(v, kidx, cidx),
                                                       atol=1e-10)
                            self.assertLess(_gauge_violation(g, kidx, cidx), 1e-12)
                            if d > 1:
                                self.assertGreater(_gauge_violation(v, kidx, cidx), 1e-3)   # discriminating

    def test_inner_and_norm_of_ungauged_tangents(self):
        for d in DS:
            for C, K in STACKS:
                with self.subTest(d=d, C=C, K=K):
                    frame = bvf.t3_orthogonal_representations(_random_point(d, C)).frame
                    u, v = M.randn(frame, K, entrywise=True), M.randn(frame, K, entrywise=True)
                    inner, norm = np.asarray(M.inner(u, v)), np.asarray(M.norm(v))
                    self.assertEqual(inner.shape, K + C)
                    for kidx in np.ndindex(*K):
                        for cidx in np.ndindex(*C):
                            U, V = _vector_dense(u, kidx, cidx), _vector_dense(v, kidx, cidx)
                            self.assertAlmostEqual(float(inner[kidx + cidx]), float(np.sum(U * V)), places=8)
                            self.assertAlmostEqual(float(norm[kidx + cidx]), float(np.linalg.norm(V)), places=8)

    def test_normalized_has_tensor_norm_one_from_ungauged_coordinates(self):
        frame = bvf.t3_orthogonal_representations(_random_point(4, (2,))).frame
        v = M.randn(frame, (3,), entrywise=True)                        # not gauged
        n = v.normalized()
        for kidx in np.ndindex(3):
            for cidx in np.ndindex(2):
                self.assertAlmostEqual(np.linalg.norm(_vector_dense(n, kidx, cidx)), 1.0, places=10)
                V = _vector_dense(v, kidx, cidx)
                np.testing.assert_allclose(_vector_dense(n, kidx, cidx) * np.linalg.norm(V), V,
                                           atol=1e-10 * np.linalg.norm(V))

    def test_a_tiny_divisor(self):
        """(1e-305 v) / 1e-310 is 1e5 v, and a vector of size 1e-310 is normalized like any other (its numbers still have a dozen digits)."""
        frame = bvf.t3_orthogonal_representations(_random_point(4, (2,))).frame
        v = M.randn(frame, (3,))                # gauged: the signature test mode takes any vector this small as gauged
        for w, expected in (((v * 1e-305) / 1e-310, v * 1e5), ((v * 1e-310).normalized(), v.normalized())):
            for A, B in zip(w.coordinates[0] + w.coordinates[1], expected.coordinates[0] + expected.coordinates[1]):
                np.testing.assert_allclose(A, B, rtol=0, atol=1e-9 * np.max(expected.coordinate_norm()))

    def test_allclose_compares_the_vectors(self):
        frame = bvf.t3_orthogonal_representations(_random_point(4, (2,))).frame
        v = M.randn(frame, (3,), entrywise=True)
        self.assertTrue(v.allclose(v.gauged()).all())                     # other coordinates, same vector
        self.assertFalse(np.any(v.allclose(v.gauged() * 1.01)))

    def test_randn_is_gauged_and_entrywise_is_not(self):
        for d in DS:
            frame = bvf.t3_orthogonal_representations(_random_point(d, (2,))).frame
            self.assertTrue(np.all(M.randn(frame, (3,)).is_gauged()))
            if d > 1:
                self.assertFalse(np.any(M.randn(frame, (3,), entrywise=True).is_gauged()))


class TestCotangent(unittest.TestCase):

    def _covector(self, frame, C, K=()):
        """``g = J^T c`` of the apply map with ``W = 4`` samples (a stack ``K`` of them), and the dense tensors ``A``
        (stack ``K + C``) they are the functionals of: ``g(v) = <A, v>``."""
        ww = [np.random.randn(4, N) for N in frame.shape]
        c = np.random.randn(*((4,) + K + C))
        g = frame.apply_transpose(ww, c)
        d = frame.d
        letters = 'abcdefgh'[:d]
        A = np.einsum('w...,' + ','.join('w' + l for l in letters) + '->...' + letters, c, *ww)
        return g, A

    def test_pair_is_the_dense_pairing(self):
        for d in DS:
            for C, K in STACKS:
                with self.subTest(d=d, C=C, K=K):
                    frame = bvf.t3_orthogonal_representations(_random_point(d, C)).frame
                    g, A = self._covector(frame, C, K)
                    v = M.randn(frame, K, entrywise=True)                   # not gauged
                    paired = np.asarray(g.pair(v))
                    self.assertEqual(paired.shape, K + C)
                    for kidx in np.ndindex(*K):
                        for cidx in np.ndindex(*C):
                            self.assertAlmostEqual(float(paired[kidx + cidx]),
                                                   float(np.sum(A[kidx + cidx] * _vector_dense(v, kidx, cidx))),
                                                   places=8)

    def test_pair_of_a_covector_that_does_not_annihilate_the_gauge(self):
        # white-noise coordinates read as a covector: g(v) is g's coordinates dotted with v's gauged coordinates,
        # whatever coordinates v is given in -- the same number for v and for v plus a gauge direction
        frame = bvf.t3_orthogonal_representations(_random_point(4)).frame
        g = bvf.T3Cotangent(frame, M.randn(frame, entrywise=True).coordinates)
        v = M.randn(frame, entrywise=True)
        gauge_direction = v - v.gauged()                                # tensor zero, coordinates not
        self.assertLess(np.linalg.norm(_vector_dense(gauge_direction)), 1e-10)
        self.assertAlmostEqual(float(g.pair(v)), float(g.pair(v.gauged())), places=10)
        self.assertNotAlmostEqual(float(g.coordinate_dot(v)), float(g.pair(v)), places=3)

    def test_riesz_of_a_transpose_is_the_dense_projection(self):
        for d in DS:
            for C, _ in STACKS:
                if C:
                    continue
                with self.subTest(d=d):
                    frame = bvf.t3_orthogonal_representations(_random_point(d)).frame
                    g, A = self._covector(frame, C)
                    Q = _tangent_basis(frame)
                    expected = (Q @ (Q.T @ A.ravel())).reshape(A.shape)
                    r = M.riesz(g)
                    np.testing.assert_allclose(_vector_dense(r), expected, atol=1e-10 * np.linalg.norm(expected))
                    self.assertTrue(bool(r.is_gauged()))
        # stacked C: per element
        frame = bvf.t3_orthogonal_representations(_random_point(2, (2,))).frame
        g, A = self._covector(frame, (2,))
        r = M.riesz(g)
        for c in range(2):
            Q = _tangent_basis(bvf.T3Frame(*_at(frame.data, (c,))))
            np.testing.assert_allclose(_vector_dense(r, (), (c,)), (Q @ (Q.T @ A[c].ravel())).reshape(A[c].shape),
                                       atol=1e-10 * np.linalg.norm(A[c]))

    def test_riesz_of_a_k_stack_is_the_dense_projection_per_member(self):
        frame = bvf.t3_orthogonal_representations(_random_point(4)).frame
        g, A = self._covector(frame, (), (2,))
        r = M.riesz(g)
        self.assertEqual(r.stack_shape, (2,))
        Q = _tangent_basis(frame)
        for k in range(2):
            np.testing.assert_allclose(_vector_dense(r, (k,)), (Q @ (Q.T @ A[k].ravel())).reshape(A[k].shape),
                                       atol=1e-10 * np.linalg.norm(A[k]))

    def test_riesz_represents_a_covector_that_is_not_a_transpose(self):
        # white-noise coordinates, read as a covector: they do not annihilate the gauge directions, so pair and
        # coordinate_dot differ; the Riesz image must represent pair, the dense inner product computed by hand
        for d in (2, 4):
            with self.subTest(d=d):
                frame = bvf.t3_orthogonal_representations(_random_point(d)).frame
                g = bvf.T3Cotangent(frame, M.randn(frame, (2,), entrywise=True).coordinates)    # K = (2,)
                v = M.randn(frame, (2,), entrywise=True)                                       # not gauged
                r = M.riesz(g)
                paired = np.asarray(g.pair(v))
                for k in range(2):
                    dense_inner = float(np.sum(_vector_dense(r, (k,)) * _vector_dense(v, (k,))))
                    self.assertAlmostEqual(dense_inner, float(paired[k]), places=8)
                self.assertGreater(float(np.max(np.abs(np.asarray(g.coordinate_dot(v)) - paired))), 1e-3)

    def test_allclose_through_riesz_images(self):
        frame = bvf.t3_orthogonal_representations(_random_point(2)).frame
        g, _ = self._covector(frame, ())
        h = bvf.T3Cotangent(frame, M.randn(frame, entrywise=True).coordinates)
        off = h - bvf.T3Cotangent(frame, M.riesz(h).coordinates)          # orthogonal to the gauged subspace
        self.assertTrue(bool(g.allclose(g + off)))                          # the same covector
        self.assertFalse(bool(g.allclose(g * 1.01)))


class TestGeometry(unittest.TestCase):

    def test_retract(self):
        for d in DS:
            for C, _ in STACKS:
                if C:
                    continue
                with self.subTest(d=d):
                    x = _random_point(d)
                    p = M.base_point(x)
                    X = x.to_dense()
                    np.testing.assert_allclose(M.retract(p, bvf.T3Tangent.zeros(p.frame)).to_dense(), X,
                                               atol=1e-10 * SCALE)
                    v = M.randn(p.frame, entrywise=True)
                    V = _vector_dense(v)
                    for t in (1e-2, 1e-3):
                        y = M.retract(p, t * v)
                        self.assertEqual((y.tucker_ranks, y.tt_ranks), (x.tucker_ranks, x.tt_ranks))
                        err = np.linalg.norm(y.to_dense() - X - t * V)
                        self.assertLess(err, 1e-3 * t * np.linalg.norm(V))
                    # and the truncated T3-SVD of x + v, read from the dense tensor
                    ref, _, _ = t3.TuckerTensorTrain.t3svd_dense(X + V, max_tucker_ranks=x.tucker_ranks,
                                                                 max_tt_ranks=x.tt_ranks)
                    np.testing.assert_allclose(M.retract(p, v).to_dense(), ref.to_dense(), atol=1e-8 * SCALE)

    def test_retract_refuses_a_vector_at_another_frame(self):
        p = M.base_point(_random_point(2))
        q = M.base_point(_random_point(2, seed=1))
        with self.assertRaisesRegex(ValueError, 'different frames'):
            M.retract(p, M.randn(q.frame))
        other_shape = M.base_point(SCALE * t3.TuckerTensorTrain.randn((5, 6), (2, 2), (1, 2, 1)))
        with safety.unsafe(), self.assertRaisesRegex(ValueError, r'^ManifoldGeometry.retract: v.frame.\S+ and x.frame'):
            M.retract(p, M.randn(other_shape.frame))

    def test_project_tied_is_the_dense_projection_onto_the_tied_tangent_space(self):
        # the tied manifold's tangent space at x: the derivatives of (B_g, G) -> T3 along every parameter entry,
        # with one factor B_g per group, contracted here by hand
        sharing = (0, 1, 0)
        np.random.seed(5)
        x = _scaled_tied(t3.TuckerTensorTrain.randn((5, 4, 5), (3, 2, 3), (1, 3, 3, 1)), sharing)
        geom = t3m.shared(M, sharing)
        p = geom.base_point(x)
        B, G = (tuple(np.asarray(c) for c in cs) for cs in x.data)
        cols = []
        for g_label, modes in ((0, (0, 2)), (1, (1,))):
            Bg = B[modes[0]]
            for index in np.ndindex(*Bg.shape):
                E = np.zeros(Bg.shape)
                E[index] = 1.0
                cols.append(sum(_dense(B[:m] + (E,) + B[m + 1:], G) for m in modes).ravel())
        for i, Gi in enumerate(G):
            for index in np.ndindex(*Gi.shape):
                E = np.zeros(Gi.shape)
                E[index] = 1.0
                cols.append(_dense(B, G[:i] + (E,) + G[i + 1:]).ravel())
        Q = _orthonormal_columns(np.stack(cols, axis=1))
        v = M.randn(p.frame, entrywise=True)                        # not gauged, not tied
        V = _vector_dense(v)
        expected = (Q @ (Q.T @ V.ravel())).reshape(V.shape)
        w = geom.project_tied(p, v)
        np.testing.assert_allclose(_vector_dense(w), expected, atol=1e-9 * np.linalg.norm(V))
        self.assertGreater(np.linalg.norm(V - expected), 1e-3 * np.linalg.norm(V))   # discriminating
        self.assertEqual(x.tucker_ranks, (3, 2, 3))
        self.assertEqual(Q.shape[1], t3m.manifold_dim((x.shape, x.tucker_ranks, x.tt_ranks), sharing=sharing))
        self.assertLess(Q.shape[1], t3m.manifold_dim((x.shape, x.tucker_ranks, x.tt_ranks)))

    def test_shared_retract_gauges_its_vector(self):
        # a tied v and the same vector plus a gauge direction (tensor zero, coordinates not) retract to the same
        # point, near x + v; computed from the ungauged coordinates, the second would be off at first order
        sharing = (0, 1, 0)
        np.random.seed(7)
        x = _scaled_tied(t3.TuckerTensorTrain.randn((5, 4, 5), (3, 2, 3), (1, 3, 3, 1)), sharing)
        geom = t3m.shared(M, sharing)
        p = geom.base_point(x)
        X = _dense(*(tuple(np.asarray(c) for c in cs) for cs in x.data))
        r = geom.randn(p)
        v = r * (1e-3 * np.linalg.norm(X) / float(M.norm(r)))
        w = M.randn(p.frame, entrywise=True) * (1e-3 * np.linalg.norm(X))
        gauge_direction = w - w.gauged()
        V = _vector_dense(v)
        self.assertLess(np.linalg.norm(_vector_dense(gauge_direction)), 1e-10 * np.linalg.norm(X))
        self.assertGreater(gauge_direction.coordinate_norm(), 0.1 * v.coordinate_norm())
        y1 = geom.retract(p, v).to_dense()
        y2 = geom.retract(p, v + gauge_direction).to_dense()
        np.testing.assert_allclose(y2, y1, atol=1e-9 * np.linalg.norm(X))
        for y in (y1, y2):                                          # x + v, to second order in v
            self.assertLess(np.linalg.norm(y - X - V), 1e-2 * np.linalg.norm(V))

    def test_shared_randn_is_tied_and_gauged(self):
        sharing = (0, 1, 0)
        np.random.seed(6)
        x = _scaled_tied(t3.TuckerTensorTrain.randn((5, 4, 5), (3, 2, 3), (1, 3, 3, 1), stack_shape=(2,)), sharing)
        geom = t3m.shared(M, sharing)
        p = geom.base_point(x)
        v = geom.randn(p, (3,))
        self.assertTrue(np.all(v.is_gauged()))
        w = geom.project_tied(p, v)
        self.assertTrue(np.all(v.allclose(w)))                       # already tied: a fixed point


class TestTypes(unittest.TestCase):

    def setUp(self):
        np.random.seed(7)
        self.p = M.base_point(_random_point(2))
        self.v = M.randn(self.p.frame)
        self.g = self.p.frame.apply_transpose([np.random.randn(3, N) for N in self.p.shape], np.random.randn(3))

    def test_a_cotangent_has_no_tensor(self):
        for name in ('to_dense', 'to_t3', 'gauged', 'gauge_residual', 'probe', 'apply', 'entries'):
            self.assertFalse(hasattr(self.g, name), name)

    def test_a_cotangent_is_refused_where_a_tangent_is_required(self):
        g, v, p = self.g, self.v, self.p
        for name, call in (('inner', lambda: M.inner(g, v)), ('inner, second', lambda: M.inner(v, g)),
                           ('norm', lambda: M.norm(g)), ('retract', lambda: M.retract(p, g)),
                           ('transport', lambda: M.transport(g, p.frame)), ('pair', lambda: g.pair(g)),
                           ('add', lambda: v + g), ('coordinate_dot', lambda: v.coordinate_dot(g))):
            with self.subTest(call=name), self.assertRaises(TypeError):
                call()

    def test_riesz_refuses_a_tangent(self):
        with self.assertRaises(TypeError):
            M.riesz(self.v)
        with self.assertRaises(TypeError):
            t3m.shared(M, (0, 1)).riesz(self.p, self.v)

    def test_retract_takes_a_base_point(self):
        with self.assertRaises(TypeError):
            M.retract(self.p.frame, self.v)


if __name__ == '__main__':
    unittest.main()
