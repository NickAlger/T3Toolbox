# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""The geometries of ``t3toolbox.uniform``, against dense tensors with their boundary legs open, with junk at every slot that is not real, and two optimizers written
once for all of them: a trust-region Newton-CG and gradient descent."""
import unittest

import numpy as np

import t3toolbox as t3t
import t3toolbox.safety as safety
import t3toolbox.uniform as ut3
from t3toolbox.backend.base import common
from test_ut3 import JUNK, SHAPE, W_FRAME, dense, dense_tangent, orthonormal_tangent, random_t3, random_tangent, random_vector

SHARING = (0, 0, 1)


def with_junk(rng, x, masks):
    """``x`` with junk at the slots that are not real."""
    used = ut3.apply_masks(ut3.UT3Supercores(*map(np.ones_like, x.supercores), x.shape), masks).supercores
    return ut3.UT3Supercores(*(np.where(u != 0, A, JUNK * rng.standard_normal(A.shape)) for A, u in zip(x.supercores, used)), x.shape)


def tensor(v, masks):
    """The tensor of a vector with its legs open, flat: stack + (entries,)."""
    return dense_tangent(v, masks, np.eye(v.frame.rL), np.eye(v.frame.rR)).reshape(v.stack_shape + (-1,))


def dot(a, b):
    return (a * b).sum(axis=-1)


class TestManifold(unittest.TestCase):

    def setUp(self):
        np.random.seed(0)
        self.rng = np.random.default_rng(10)
        self.v, self.m = orthonormal_tangent(self.rng, (2,), (3,))
        self.frame = self.v.frame

    def random(self):
        return ut3.UT3TangentSupercores(self.frame, tuple(self.rng.standard_normal(A.shape) for A in self.v.coordinates))

    def test_the_metric(self):
        u, v, m = self.random(), self.v, self.m
        np.testing.assert_allclose(ut3.MANIFOLD.inner(u, v, m), dot(tensor(u, m), tensor(v, m)), atol=1e-8)
        np.testing.assert_allclose(ut3.MANIFOLD.inner(v, v, m), ut3.MANIFOLD.norm(v, m) ** 2)
        np.testing.assert_allclose(ut3.MANIFOLD.norm(v, m), np.linalg.norm(tensor(v, m), axis=-1))
        g = ut3.UT3CotangentSupercores(self.frame, u.coordinates)
        r = ut3.MANIFOLD.riesz(g, m)
        self.assertTrue(np.all(ut3.is_gauged(r, m)))
        np.testing.assert_allclose(ut3.MANIFOLD.inner(r, v, m), ut3.tangent_pair(g, v, m), atol=1e-8)

    def test_retract(self):
        """``x + v`` to second order in ``v``, at the ranks of ``x``; and as the ragged retraction, element by element."""
        x, x_m = random_t3(self.rng, stack=(2,), legs=(2, 3))
        p, m = ut3.MANIFOLD.base_point(x, x_m)
        v = ut3.UT3TangentSupercores(p.frame, tuple(np.stack([self.rng.standard_normal(A.shape) for _ in range(3)], axis=1) for A in p.centers))
        a, b = self.rng.standard_normal((2, x.r))
        X, V = dense(x, x_m, a, b), dense_tangent(v, m, a[None], b[:, None])[..., 0, :, :, :, 0]
        error = []
        for s in (1e-3, 1e-4):
            y, y_m = ut3.MANIFOLD.retract(p, s * v, m)
            self.assertEqual((y.n, y.r, y.stack_shape), (p.frame.nD, max(p.frame.rL, p.frame.rR), (3, 2)))
            self.assertTrue(np.all(ut3.is_left_orthogonal(y, y_m)))
            self.assertTrue(np.all(y_m.tucker_ranks <= m.down_ranks[:, None]) and np.all(y_m.tt_ranks[:-1] <= m.left_ranks[:-1, None]))
            error.append(np.linalg.norm(dense(y, y_m, a, b) - X - s * V))
        self.assertLess(error[1], 0.02 * error[0])
        ragged = [[t3t.MANIFOLD.retract(q, w).to_dense() for q, w in zip(ut3.to_t3basepoint(p, m), row)] for row in ut3.to_t3tangent(v, m)]
        np.testing.assert_allclose(ut3.to_dense(*ut3.MANIFOLD.retract(p, v, m)), ragged, atol=1e-8)

    def test_the_widths_settle(self):
        """After a step the padded widths stay, so that in a loop only the masks can change."""
        x, m = random_t3(self.rng, legs=(1, 1), n=9, r=5)
        widths = []
        for _ in range(3):
            p, m = ut3.MANIFOLD.base_point(x, m)
            x, m = ut3.MANIFOLD.retract(p, 0.1 * ut3.MANIFOLD.randn(p.frame, m), m)
            widths.append((x.n, x.r, p.frame.nD, p.frame.nU, p.frame.rL, p.frame.rR))
        self.assertEqual(len(set(widths)), 1)

    def a_tensor(self):
        """A uniform T3 on the frame's legs, and its dense tensor with them open, flat."""
        z, z_m = random_t3(self.rng, stack=(3, 2), r=7)
        ends = np.array(z_m.tt_edge_mask)
        for row, mask in ((0, self.m.frame_left_mask[0]), (-1, self.m.frame_right_mask[-1])):
            ends[row] = np.pad(mask, ((0, 0), (0, 7 - mask.shape[-1])))
        z, z_m = with_junk(self.rng, ut3.UT3Supercores(*(self.rng.standard_normal(A.shape) for A in z.supercores), SHAPE), ut3.UT3Masks(z_m.tucker_edge_mask, ends)), \
            ut3.UT3Masks(z_m.tucker_edge_mask, ends)
        slots_L, slots_R = np.eye(7)[:W_FRAME['L']], np.eye(7)[:W_FRAME['R']]            # slot k of an open leg: the leg closed with e_k
        Z = np.stack([np.stack([dense(z, z_m, a, b) for b in slots_R], axis=-1) for a in slots_L], axis=2)
        return z, z_m, Z.reshape(3, 2, -1)

    def test_project_ambient(self):
        z, z_m, Z = self.a_tensor()
        w = ut3.MANIFOLD.project_ambient(self.frame, z, self.m, z_m)
        self.assertTrue(np.all(ut3.is_gauged(w, self.m)))
        W = tensor(w, self.m)
        self.assertGreater(np.linalg.norm(Z - W), 0.1 * np.linalg.norm(Z))
        np.testing.assert_allclose(dot(Z - W, tensor(self.random(), self.m)), 0.0, atol=1e-7 * np.linalg.norm(Z))
        v, v_m = ut3.tangent_to_ut3(self.v, self.m)
        ends = ut3.tangent_to_ut3_boundaries(self.v, 'open', 'open')
        self.assertTrue(np.all(ut3.tangent_allclose(ut3.MANIFOLD.project_ambient(self.frame, v, self.m, v_m, *ends), self.v, self.m)))
        with self.assertRaisesRegex(ValueError, 'project_ambient'):
            ut3.MANIFOLD.project_ambient(self.frame, v, self.m, v_m)                                   # attached otherwise

    def test_transport(self):
        z, z_m, _ = self.a_tensor()
        old, old_m = ut3.MANIFOLD.base_point(z.unstack()[0][0], z_m.unstack()[0][0])                      # another point, other widths, on the legs of element 0
        new, new_m = self.frame.unstack()[0], self.m.unstack()[0]
        v = ut3.MANIFOLD.randn(old.frame, old_m, (3,), entrywise=True)
        w = ut3.MANIFOLD.transport(v, new, old_m, new_m)
        self.assertIs(w.frame, new)
        V = dense_tangent(v, old_m, np.eye(7), np.eye(7))[:, :W_FRAME['L'], ..., :W_FRAME['R']].reshape(3, -1)
        u = ut3.MANIFOLD.randn(new, new_m, (3,))
        np.testing.assert_allclose(dot(V - tensor(w, new_m), tensor(u, new_m)), 0.0, atol=1e-7 * np.linalg.norm(V))
        moved = np.array(old_m.frame_left_mask)
        moved[0] = ~moved[0]
        with safety.unsafe(), self.assertRaisesRegex(ValueError, r'left\[0\]'):
            ut3.MANIFOLD.transport(v, new, ut3.UT3FrameMasks(old_m.down_mask, old_m.up_mask, moved, old_m.frame_right_mask), new_m)

    def test_randn(self):
        """The standard Gaussian: ``E <v, u>^2 = <u, u>`` for every vector ``u``."""
        frame, m = self.frame.unstack()[0], self.m.unstack()[0]
        v, u = ut3.MANIFOLD.randn(frame, m, (20000,)), ut3.MANIFOLD.randn(frame, m)
        self.assertTrue(np.all(ut3.is_gauged(v, m)))
        self.assertFalse(np.all(ut3.is_gauged(ut3.MANIFOLD.randn(frame, m, entrywise=True), m)))
        many = ut3.UT3TangentSupercores(frame, tuple(np.broadcast_to(A[:, None], A.shape[:1] + (20000,) + A.shape[1:]) for A in u.coordinates))
        self.assertAlmostEqual(np.mean(ut3.tangent_coordinate_dot(v, many, m) ** 2) / ut3.MANIFOLD.norm(u, m) ** 2, 1.0, delta=0.06)

    def test_refusals(self):
        v, m = random_tangent(self.rng)
        g = ut3.UT3CotangentSupercores(v.frame, v.coordinates)
        for call in (lambda: ut3.MANIFOLD.riesz(g, m), lambda: ut3.MANIFOLD.norm(v, m), lambda: ut3.MANIFOLD.inner(v, v, m), lambda: ut3.MANIFOLD.randn(v.frame, m),
                     lambda: ut3.MANIFOLD.norm(self.v, None)):
            with self.assertRaisesRegex(ValueError, 'UT3ManifoldGeometry.* requires an orthonormal frame'):
                call()
        with self.assertRaisesRegex(TypeError, "'masks'"):
            ut3.MANIFOLD.norm(self.v)
        p = t3t.MANIFOLD.base_point(t3t.TuckerTensorTrain.randn(SHAPE, (2, 3, 2), (1, 2, 2, 1)))
        with self.assertRaisesRegex(TypeError, 'must be a UT3BasePointSupercores'):
            ut3.MANIFOLD.retract(p, self.v, self.m)


def tied_t3(rng, stack=()):
    """A uniform T3 with the factors of modes 0 and 1 tied, gaps in the masks and junk; the mode sizes (5, 5, 6)."""
    x, m = random_t3(rng, shape=(5, 5, 6), stack=stack)
    B, mn = np.array(x.tucker_supercore), np.array(m.tucker_edge_mask)
    B[1], mn[1] = B[0], mn[0]
    m = ut3.UT3Masks(mn, m.tt_edge_mask)
    return with_junk(rng, ut3.UT3Supercores(rng.standard_normal(B.shape)[[0, 0, 2]], rng.standard_normal(x.tt_supercore.shape), x.shape), m), m


class TestSharedManifold(unittest.TestCase):

    def setUp(self):
        np.random.seed(1)
        self.rng = np.random.default_rng(11)
        self.geom = ut3.shared(ut3.MANIFOLD, SHARING)
        self.x, self.x_m = tied_t3(self.rng, (2,))
        self.p, self.m = self.geom.base_point(self.x, self.x_m)

    def test_the_point(self):
        np.testing.assert_allclose(ut3.to_dense(*ut3.base_point_to_ut3(self.p, self.m)), dense(self.x, self.x_m), atol=1e-9)
        loose, m = ut3.randn((5, 5, 6), (3, 3, 2), (1, 3, 2, 1))
        y, y_m = ut3.base_point_to_ut3(*self.geom.base_point(loose, m))
        self.assertTrue(ut3.has_shared_tucker_factors(y, y_m, SHARING))

    def test_tied_vectors(self):
        """The nearest tied vector, the Riesz map on tied vectors, and the retraction, which stays tied."""
        p, m, geom = self.p, self.m, self.geom
        v, u = ut3.MANIFOLD.randn(p.frame, m, (3,), entrywise=True), geom.randn(p, m, (3,))
        w = geom.project_tied(p, v, m)
        self.assertTrue(np.all(ut3.tangent_allclose(geom.project_tied(p, u, m), u, m)) and not np.any(ut3.tangent_allclose(w, v, m)))
        np.testing.assert_allclose(dot(tensor(v, m) - tensor(w, m), tensor(u, m)), 0.0, atol=1e-7)
        g = ut3.UT3CotangentSupercores(p.frame, v.coordinates)
        r = geom.riesz(p, g, m, shared_data=geom.shared_frame_data(p, m))
        np.testing.assert_allclose(geom.inner(r, u, m), ut3.tangent_pair(g, u, m), atol=1e-8)
        self.assertTrue(np.all(ut3.tangent_allclose(geom.project_tied(p, r, m), r, m)))
        np.testing.assert_allclose(geom.norm(r, m) ** 2, geom.inner(r, r, m))
        y, y_m = geom.retract(p, u, m)
        self.assertTrue(np.all(ut3.has_shared_tucker_factors(y, y_m, SHARING)))
        X, V = dense(self.x, self.x_m), ut3.tangent_to_dense(u, m)
        errors = [np.linalg.norm(ut3.to_dense(*geom.retract(p, s * u, m)) - X - s * V) for s in (1e-3, 1e-4)]
        self.assertLess(errors[1], 0.02 * errors[0])

    def test_projections(self):
        p, m, geom = self.p, self.m, self.geom
        u, v = geom.randn(p, m), ut3.MANIFOLD.randn(p.frame, m, entrywise=True)
        z, z_m = ut3.tangent_to_ut3(v, m)
        w = geom.project_ambient(p, z, m, z_m, *ut3.tangent_to_ut3_boundaries(v, 'open', 'open'))
        np.testing.assert_allclose(dot(tensor(v, m) - tensor(w, m), tensor(u, m)), 0.0, atol=1e-7)
        self.assertTrue(np.all(ut3.tangent_allclose(geom.transport(v, p, m, m), w, m)))
        self.assertTrue(np.all(ut3.tangent_allclose(geom.project_tied(p, v, m), w, m)))

    def test_refusals(self):
        p, m, geom = self.p, self.m, self.geom
        v = ut3.MANIFOLD.randn(p.frame, m)
        with self.assertRaisesRegex(ValueError, 'requires a tied vector'):
            geom.retract(p, v, m)
        q, q_m = ut3.MANIFOLD.base_point(*ut3.randn((5, 5, 6), (3, 3, 2), (1, 3, 2, 1)))
        with self.assertRaisesRegex(ValueError, 'requires p tied'):
            geom.randn(q, q_m)
        other, _ = geom.base_point(ut3.UT3Supercores(self.x.tucker_supercore, self.x.tt_supercore[::-1], self.x.shape), self.x_m)
        with self.assertRaisesRegex(ValueError, 'made at another point'):
            geom.randn(p, m, shared_data=geom.shared_frame_data(other, m))
        with self.assertRaisesRegex(ValueError, 'of the groups'):
            geom.randn(p, m, shared_data=ut3.shared(ut3.MANIFOLD, (0, 1, 2)).shared_frame_data(p, m))
        x, x_m = random_t3(self.rng, shape=(5, 5, 6))
        mn = np.array(x_m.tucker_edge_mask)
        mn[1] = ~mn[0]
        with self.assertRaisesRegex(ValueError, 'masks must be equal within a sharing group'):
            geom.base_point(x, ut3.UT3Masks(mn, x_m.tt_edge_mask))


class TestCorewise(unittest.TestCase):

    def setUp(self):
        np.random.seed(2)
        self.rng = np.random.default_rng(12)

    def test_the_core_space(self):
        x, m = random_t3(self.rng, stack=(2,))
        u, v = (random_vector(self.rng, x, m, (3,)) for _ in range(2))
        g = ut3.UT3CorewiseCotangentSupercores(u.coordinates, x.shape)
        self.assertIs(ut3.COREWISE.base_point(x, m)[0], x)
        np.testing.assert_allclose(ut3.COREWISE.inner(ut3.COREWISE.riesz(g, m), v, m), ut3.pair(g, v, m))
        np.testing.assert_allclose(ut3.COREWISE.norm(v, m) ** 2, ut3.COREWISE.inner(v, v, m))
        y, y_m = ut3.COREWISE.retract(x, v, m)
        self.assertEqual((y.stack_shape, y_m.stack_shape), ((3, 2), (3, 2)))
        one, one_m = y.unstack()[1][0], y_m.unstack()[1][0]
        np.testing.assert_allclose(dense(one, one_m), dense(ut3.UT3Supercores(*(A[:, 0] + d[:, 1, 0] for A, d in zip(x.supercores, v.coordinates)), x.shape), m.unstack()[0]), rtol=1e-8)
        self.assertEqual(ut3.COREWISE.randn(x, m, (4,)).stack_shape, (4, 2))

    def test_tied_factors(self):
        geom = ut3.shared(ut3.COREWISE, SHARING)
        x, m = tied_t3(self.rng, (2,))
        x, m = geom.base_point(x, m)
        v, g = geom.randn(x, m, (3,)), ut3.UT3CorewiseCotangentSupercores(ut3.COREWISE.randn(x, m, (3,)).coordinates, x.shape)
        np.testing.assert_allclose(geom.inner(geom.riesz(g, m), v, m), ut3.pair(g, v, m))
        y, y_m = geom.retract(x, v, m)
        self.assertTrue(np.all(ut3.has_shared_tucker_factors(y, y_m, SHARING)))
        np.testing.assert_allclose(dense(y, y_m), dense(*ut3.COREWISE.retract(x, v, m)), rtol=1e-8)
        with self.assertRaisesRegex(ValueError, 'requires v tied'):
            geom.retract(x, ut3.COREWISE.randn(x, m), m)
        loose, l_m = ut3.randn((5, 5, 6), (3, 3, 2), (1, 3, 2, 1))
        with self.assertRaisesRegex(ValueError, 'requires x tied'):
            geom.retract(loose, geom.randn(loose, l_m), l_m)


    def test_groups_that_do_not_fit(self):
        """Sizes, the number of labels, and the real slots of a group, by every member."""
        x, m = random_t3(self.rng, shape=(5, 5, 6))
        v, g = ut3.COREWISE.randn(x, m), ut3.UT3CorewiseCotangentSupercores(x.supercores, x.shape)
        mn = np.array(m.tucker_edge_mask)
        mn[1] = ~mn[0]
        for sharing, masks in (((0, 1, 1), m), ((0, 0), m), ((0, 0, 1), ut3.UT3Masks(mn, m.tt_edge_mask))):
            geom = ut3.shared(ut3.COREWISE, sharing)
            for call in (lambda: geom.inner(v, v, masks), lambda: geom.norm(v, masks), lambda: geom.riesz(g, masks), lambda: geom.base_point(x, masks), lambda: geom.randn(x, masks)):
                with self.assertRaises(ValueError):
                    call()


class TestSharing(unittest.TestCase):

    def test_shared(self):
        for flat, cls in ((ut3.MANIFOLD, ut3.UT3SharedManifoldGeometry), (ut3.COREWISE, ut3.UT3CorewiseGeometry)):
            a, b, c = (ut3.shared(flat, s) for s in ((0, 0, 1), ('x', 'x', 'y'), (0, 1, 1)))
            self.assertIsInstance(a, cls)
            self.assertTrue(a == b and hash(a) == hash(b) and a != c and a != flat)
            with self.assertRaisesRegex(ValueError, 'already shared'):
                ut3.shared(a, (0, 0, 1))
        with self.assertRaisesRegex(TypeError, 'ut3.shared takes'):
            ut3.shared(t3t.MANIFOLD, (0, 0, 1))
        with self.assertRaisesRegex(ValueError, 'hashable'):
            ut3.shared(ut3.MANIFOLD, ([0], 0, 1))


    @unittest.skipUnless(common.jax_available, 'needs jax')
    def test_a_geometry_passes_through_jit(self):
        """As a static argument, compared by value: equal geometries share a compiled program."""
        import jax
        x, m = ut3.randn((5, 5, 6), (2, 2, 2), (1, 2, 2, 1))
        traces = []
        def size(geom, v):
            traces.append(geom)
            return geom.norm(v, m)
        size = jax.jit(size)
        v = ut3.COREWISE.randn(x.to_jax(), m)
        for labels in ((0, 0, 1), ('a', 'a', 'b'), (0, 1, 2)):
            size(ut3.shared(ut3.COREWISE, labels), v)
        self.assertEqual(len(traces), 2)
        self.assertEqual(jax.tree_util.tree_leaves(ut3.MANIFOLD), [])


class Problem:
    """``1/2 ||apply(x, ww) - y||^2`` on a geometry: what differs between the geometries, by name, and the rest once."""

    def __init__(self, geom, shape, rng, n_samples=300):
        self.geom, manifold = geom, not isinstance(geom, ut3.UT3CorewiseGeometry)
        self.ww = ut3.PackedVectors.pack([rng.standard_normal((n_samples, N)) for N in shape], N=max(shape) + 1)
        if manifold:
            self.jacobian = lambda p, v, m: ut3.tangent_apply(v, self.ww, m)
            self.transpose = lambda p, r, m: ut3.tangent_apply_transpose(p.frame, self.ww, r, m)
            self.add = ut3.tangent_add
        else:
            self.jacobian = lambda x, v, m: ut3.apply_corewise_tangent(x, self.ww, v, m)
            self.transpose = lambda x, r, m: ut3.apply_corewise_transpose(x, self.ww, r, m)
            self.add = lambda u, v, m: u + v
        self.riesz = geom.riesz if not isinstance(geom, ut3.UT3SharedManifoldGeometry) else None

    def gradient(self, p, r, m):
        g = self.transpose(p, r, m)
        return self.geom.riesz(p, g, m) if self.riesz is None else self.riesz(g, m)

    def value(self, x, m):
        return ut3.apply(x, self.ww, m)


def steihaug(problem, p, m, gradient, radius, tolerance, max_steps=100):
    """Minimize ``<gradient, s> + 1/2 ||J s||^2`` over ``||s|| <= radius`` by conjugate gradients."""
    inner, add = (lambda a, b: float(problem.geom.inner(a, b, m))), (lambda a, b: problem.add(a, b, m))
    s, r = 0.0 * gradient, -gradient
    d, rr = r, inner(r, r)
    stop = tolerance * rr ** 0.5
    for _ in range(max_steps):
        Jd = problem.jacobian(p, d, m)
        curvature = float(Jd @ Jd)
        alpha = rr / curvature if curvature > 0.0 else np.inf
        ss, sd, dd = inner(s, s), inner(s, d), inner(d, d)
        if ss + 2.0 * alpha * sd + alpha ** 2 * dd >= radius ** 2:
            tau = (-sd + (sd ** 2 + dd * (radius ** 2 - ss)) ** 0.5) / dd
            return add(s, tau * d)
        s, r = add(s, alpha * d), add(r, -alpha * problem.gradient(p, Jd, m))
        rr, old = inner(r, r), rr
        if rr ** 0.5 <= stop:
            break
        d = add(r, (rr / old) * d)
    return s


def newton_cg(problem, x, m, y, max_steps=40):
    """Trust-region Gauss-Newton-CG. The misfits, relative to the data, and the last point."""
    misfit = lambda x, m: 0.5 * float(np.sum((problem.value(x, m) - y) ** 2))
    history, radius = [misfit(x, m)], None
    for _ in range(max_steps):
        p, masks = problem.geom.base_point(x, m)
        r = problem.value(x, m) - y
        gradient = problem.gradient(p, r, masks)
        size = float(problem.geom.norm(gradient, masks))
        first, radius = (size if len(history) == 1 else first), (size if radius is None else radius)
        s = steihaug(problem, p, masks, gradient, radius, min(0.5, (size / first) ** 0.5))
        Js = problem.jacobian(p, s, masks)
        predicted = -float(r @ Js) - 0.5 * float(Js @ Js)
        x_new, m_new = problem.geom.retract(p, s, masks)
        ratio = (history[-1] - misfit(x_new, m_new)) / predicted
        step = float(problem.geom.norm(s, masks))
        if ratio < 0.25:
            radius = 0.25 * step
        elif ratio > 0.75 and step > 0.99 * radius:
            radius *= 2.0
        if ratio > 0.1:
            x, m = x_new, m_new
            history.append(misfit(x, m))
        if history[-1] < 1e-18 * float(y @ y):
            break
    return np.array(history) / float(y @ y), x, m


class TestOptimizers(unittest.TestCase):
    """A tensor of low rank from its applies, exact data: each geometry in the same loop."""

    def problems(self):
        shape = (5, 5, 6)
        for geom in (ut3.MANIFOLD, ut3.COREWISE, ut3.shared(ut3.MANIFOLD, SHARING), ut3.shared(ut3.COREWISE, SHARING)):
            with self.subTest(geometry=repr(geom)):
                np.random.seed(3)
                rng = np.random.default_rng(13)
                x, m = tied_t3(rng)
                m = ut3.UT3Masks(np.array([[1, 0, 1, 0], [1, 0, 1, 0], [0, 1, 0, 1]], bool),            # gaps, and the leg of size 1 in slot 2
                                 np.array([[0, 0, 1, 0, 0], [1, 0, 1, 0, 0], [0, 1, 0, 0, 1], [0, 0, 1, 0, 0]], bool))
                x = ut3.apply_masks(ut3.UT3Supercores(rng.standard_normal(x.tucker_supercore.shape)[[0, 0, 2]], rng.standard_normal(x.tt_supercore.shape), shape), m)
                x = x / float(ut3.norm(x, m))
                problem = Problem(geom, shape, rng)
                y = problem.value(x, m)
                start = ut3.UT3Supercores(*(A + 0.2 * rng.standard_normal(A.shape) for A in x.supercores), shape)
                B = np.array(start.tucker_supercore)
                B[1] = B[0]
                yield problem, with_junk(rng, ut3.UT3Supercores(B, start.tt_supercore, shape), m), m, y

    def test_newton_cg(self):
        for problem, x, m, y in self.problems():
            history, x, m = newton_cg(problem, x, m, y)
            self.assertLess(history[-1], 1e-16)
            self.assertEqual((m.tucker_ranks.tolist(), m.tt_ranks.tolist()), ([2, 2, 2], [1, 2, 2, 1]))

    def test_gradient_descent(self):
        for problem, x, m, y in self.problems():
            geom, history = problem.geom, []
            for _ in range(30):
                p, masks = geom.base_point(x, m)
                r = problem.value(x, m) - y
                v = problem.gradient(p, r, masks)
                Jv = problem.jacobian(p, v, masks)
                t = float(geom.inner(v, v, masks)) / float(Jv @ Jv)                                    # the minimizer of the model along v
                while np.sum((problem.value(*geom.retract(p, -t * v, masks)) - y) ** 2) > float(r @ r):
                    t /= 2.0
                x, m = geom.retract(p, -t * v, masks)
                history.append(float(r @ r))
            self.assertLess(history[-1], 0.2 * history[0])

    @unittest.skipUnless(common.jax_available, 'needs jax')
    def test_a_newton_product_compiles(self):
        """One product with the Gauss-Newton Hessian, as Newton-CG makes many of at a point: the point and the vector traced, the masks closed over."""
        import jax
        for problem, x, m, y in self.problems():
            p, masks = problem.geom.base_point(ut3.apply_masks(x, m), m)
            v = problem.gradient(p, problem.value(x, m) - y, masks)
            product = lambda p, v: problem.gradient(p, problem.jacobian(p, v, masks), masks)
            compiled = jax.jit(product)(p.to_jax(), v.to_jax()).to_numpy()
            plain = product(p, v)
            difference = problem.geom.norm(problem.add(type(plain)(plain.frame, compiled.coordinates) if hasattr(plain, 'frame') else compiled, -plain, masks), masks)
            self.assertLess(float(difference), 1e-3 * float(problem.geom.norm(plain, masks)))


if __name__ == '__main__':
    unittest.main()
