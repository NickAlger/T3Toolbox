# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""The local model of a fit on raw arrays: ``backend.optimization.fitting.local_model`` on ``UT3ManifoldGeometryOps`` and ``UT3CorewiseGeometryOps``.

What it computes, and why each identity holds, is said in ``test_local_model.py``, the tests of the frontend. The fits and the dense definitions of the objective,
of a tangent space and of the tensor of a covector are taken from there. The backend differs in this:

- a point is ``(cores, masks)``, a frame ``(D, U, L, R, shape, masks)``, and a vector or a covector a pair of arrays, read through the masks of the frame;
- a vector must have gauged coordinates (and tied ones where factors are shared), so the vectors here are gauged, with junk in their padding;
- nothing is checked but structure;
- the model says ``misfit`` and ``regularization`` apart, and has the Riesz map.
"""
import functools
import unittest

import numpy as np

import _uniform_reference as ref
import t3toolbox.backend.optimization.fitting as backend_fitting
import t3toolbox.uniform as ut3
import test_local_model as dense
from _uniform_reference import assert_close
from t3toolbox.backend.optimization.geometry import UT3CorewiseGeometryOps, UT3ManifoldGeometryOps
from t3toolbox.backend.optimization.regularization import IdentityRegularizer
from test_local_model import COREWISE_FITS, MANIFOLD_FITS, for_each, tensor


def gauged(v, masks):
    """Gauged coordinates of the vector ``v``: the part of ``V[i]`` along ``D[i]`` is moved to ``H[i]``, and the part of ``H[i]`` along ``L[i]`` to ``H[i+1]``."""
    v = ut3.UT3TangentSupercores(v.frame, tuple(A.copy() for A in v.coordinates))
    mD, mU, mL, mR = masks.data
    for s in np.ndindex(*v.stack_shape):
        c = s[len(s) - len(v.frame.stack_shape):]
        D, U, L, R, V, H = dense.coordinates_of(v, masks, s)
        for i in range(v.d):
            along_D = V[i] @ D[i].T
            V[i], H[i] = V[i] - along_D @ D[i], H[i] + np.einsum('aub,un->anb', U[i], along_D)
        for i in range(v.d - 1):
            along_L = np.einsum('anb,anr->br', L[i], H[i])
            H[i], H[i + 1] = H[i] - np.einsum('anb,br->anr', L[i], along_L), H[i + 1] + np.einsum('br,rnq->bnq', along_L, R[i + 1])
        for i in range(v.d):
            v.tucker_coordinates[(i,) + s][mU[(i,) + c], :v.shape[i]] = V[i]
            v.tt_coordinates[(i,) + s][np.ix_(mL[(i,) + c], mD[(i,) + c], mR[(i + 1,) + c])] = H[i]
    return v


def holder(it, coordinates, cls=None):
    """Raw coordinates in the class that the reference module reads."""
    if it.on_manifold:
        return (cls or ut3.UT3CotangentSupercores)(it.p.frame, tuple(coordinates))
    return ut3.UT3CorewiseCotangentSupercores(tuple(coordinates), it.point.shape)


@functools.lru_cache(maxsize=None)
def vectors(it):
    """The coordinates of ``p`` and ``q``, gauged on the manifold."""
    return tuple((gauged(v, it.frame_masks) if it.on_manifold else v).coordinates for v in (it.p, it.q))


@functools.lru_cache(maxsize=None)
def model(it, hessian='gauss_newton', damping=None):
    """The backend's model of the fit, at the frame where ``p`` is. The last core of ``L`` and the first of ``R``, which are no part of the point or of its tangent
    vectors, are overwritten: nothing the model computes reads them."""
    base_point = None
    if it.on_manifold:
        p, masks = it.base
        D, U, L, R = (A.copy() for A in p.frame.supercores)
        L[-1], R[0] = 7.0, 7.0
        base_point = ((D, U, L, R, p.shape, masks.data), p.centers)
    return backend_fitting.local_model(geometry(it), it.batch.data, (it.point.supercores, it.masks.data), IdentityRegularizer(it.ridge) if it.ridge else None,
                                       hessian, damping, base_point=base_point, misfit_scale=it.options['misfit_scale'])


def geometry(it):
    return (UT3ManifoldGeometryOps if it.on_manifold else UT3CorewiseGeometryOps)(it.point.shape).with_sharing(it.sharing)


def scaled(p, t):
    return tuple(t * A for A in p)


def value_at(it, covector, v, s, at=None):
    """The covector, raw, at the vector ``v`` of the fit, ``it.p`` or ``it.q``."""
    return dense.value_at(it, holder(it, covector), v, s, at)


def assert_numbers(it, z, expected):
    """The raw residual or Jacobian product ``z``, where a probe has the mode axis first."""
    z = ut3.PackedVectors(z, it.point.shape) if isinstance(it.batch.y, ut3.PackedVectors) else z
    for s, z_s in expected.items():
        assert_close(dense.numbers(z, it.point.shape, it.lead, s), z_s)


class TestFirstOrder(unittest.TestCase):
    @for_each(MANIFOLD_FITS, COREWISE_FITS)
    def test_objective(self, it):
        """``objective`` is ``misfit + regularization``, each by its definition: the ridge is of the tensor on the manifold, else of the cores."""
        misfit = {c: 0.5 * np.sum(f.M * f.residual(it.X[c]) ** 2) for c, f in it.f.items()}
        ridge = {c: 0.5 * it.ridge * (np.sum(it.X[c] ** 2) if it.on_manifold else dense.dot(it.x[c], it.x[c])) for c in it.f}
        stacked = lambda values: np.reshape(list(values.values()), it.C)
        for hessian in ('gauss_newton', 'exact'):
            m = model(it, hessian)
            assert_close(m.misfit, stacked(misfit))
            assert_close(m.objective, stacked(misfit) + stacked(ridge))
            assert_close(np.broadcast_to(m.regularization, it.C), stacked(ridge), scale=np.max(m.objective))

    @for_each(MANIFOLD_FITS, COREWISE_FITS)
    def test_residual_and_jacobian(self, it):
        """``A X - y`` and ``A P``, with ``P`` the tensor of the vector, on the corewise geometry the derivative of the tensor of ``x + t p``."""
        assert_numbers(it, model(it).residual, {c: f.residual(it.X[c]) for c, f in it.f.items()})
        P = it.P if it.on_manifold else {
            s: dense.taylor(lambda t: tensor(dense.plus(it.x[c], dense.core_blocks(it.p, it.masks, s), t)), 2 * it.point.d)[1] for s, c in it.places}
        assert_numbers(it, model(it).jacobian(vectors(it)[0]), {s: it.f[c].A @ P[s].ravel() for s, c in it.places})

    @for_each(MANIFOLD_FITS, COREWISE_FITS)
    def test_gradient(self, it):
        """``<g, p>`` is the odd part of ``f(X + P)``, on the corewise geometry the coefficient of ``t`` in ``f(x + t p)``."""
        for s, c in it.places:
            f, X = it.f[c], it.X[c]
            expected = (f(X + it.P[s]) - f(X - it.P[s])) / 2 if it.on_manifold else dense.along(it, it.p, s)[1]
            for hessian in ('gauss_newton', 'exact'):
                assert_close(value_at(it, model(it, hessian).gradient, it.p, s, at=c), expected, scale=f(X))

    @for_each(MANIFOLD_FITS)
    def test_riesz_on_the_manifold(self, it):
        """``riesz(g)`` is the Riemannian gradient, the part of ``grad f(X)`` in the tangent space, in gauged coordinates. A stack ``K`` of covectors, here
        ``H_GN p``, has one image each: the part of ``grad f(X + P) - grad f(X)``."""
        v = holder(it, model(it).riesz(model(it).gradient), ut3.UT3TangentSupercores)
        for c, f in it.f.items():
            V = ref.dense_tangent_element(v, it.frame_masks, c)
            assert_close(V, dense.part_in(it.T[c], f.gradient(it.X[c])))
            blocks = sum(ref.coordinate_blocks(v, it.frame_masks, c), [])
            assert_close(sum(np.sum(A ** 2) for A in blocks), np.sum(V ** 2))                   # only gauged coordinates have the norm of the tensor
        images = holder(it, model(it).riesz(model(it).hvp(vectors(it)[0])), ut3.UT3TangentSupercores)
        for s, c in it.places:
            f, X = it.f[c], it.X[c]
            expected = dense.part_in(it.T[c], f.gradient(X + it.P[s]) - f.gradient(X))
            assert_close(ref.dense_tangent_element(images, it.frame_masks, s), expected, scale=np.abs(f.gradient(X)).max())

    @for_each(corewise=COREWISE_FITS)
    def test_riesz_on_the_corewise_geometry(self, it):
        """``riesz(g)`` has the numbers of ``g``, with the mean over a group at each of its Tucker cores."""
        g = holder(it, model(it).gradient)
        v = holder(it, model(it).riesz(model(it).gradient))
        for c in it.f:
            dB, dG = dense.core_blocks(g, it.masks, c)
            for group in dense.groups_of(it.sharing, it.point.d):
                mean = sum(dB[i] for i in group) / len(group)
                for i in group:
                    dB[i] = mean
            for A, B in zip(sum(dense.core_blocks(v, it.masks, c), []), dB + dG):
                assert_close(A, B)


class TestGaussNewton(unittest.TestCase):
    """The model is ``m(p) = f(X + P)``, a quadratic function (``test_local_model.linear_value``)."""

    @for_each(MANIFOLD_FITS, COREWISE_FITS)
    def test_gn_quadratic(self, it):
        """``m(p) + m(-p) - 2 m(0)``, in both modes, and ``quadratic`` of a Gauss-Newton model."""
        p, _ = vectors(it)
        expected = np.reshape([sum(dense.linear_value(it, it.p * t, s) * w for t, w in [(1.0, 1), (-1.0, 1), (0.0, -2)]) for s, _ in it.places], it.stack)
        for actual in (model(it).gn_quadratic(p), model(it, 'exact').gn_quadratic(p), model(it).quadratic(p)):
            assert_close(actual, expected, scale=np.abs(expected).max() + np.max(model(it).objective))

    @for_each(MANIFOLD_FITS, COREWISE_FITS)
    def test_hvp(self, it):
        """``<q, H p> = m(p + q) - m(p) - m(q) + m(0)``."""
        Hp = model(it).hvp(vectors(it)[0])
        for s, _ in it.places:
            m = lambda v: dense.linear_value(it, v, s)
            assert_close(value_at(it, Hp, it.q, s), m(dense.plus_vector(it.p, it.q)) - m(it.p) - m(it.q) + m(it.p * 0.0), scale=m(it.p) + m(it.q))


class TestExact(unittest.TestCase):
    RTOL = 1e-4                                                         # of a difference quotient: test_local_model.py

    @for_each(MANIFOLD_FITS)
    def test_curvature_on_the_manifold(self, it):
        """``<N, R(t p) + R(-t p) - 2 X> / t^2`` with ``N`` the normal part of ``grad f(X)``, for the form and for the covector; the retraction is the model's."""
        m, (p, _), t = model(it, 'exact'), vectors(it), 1e-3
        (forward, forward_masks), (backward, backward_masks) = m.retract(scaled(p, t)), m.retract(scaled(p, -t))
        at = lambda cores, masks, s: tensor(dense.core_blocks(ut3.UT3Supercores(*cores, it.point.shape), ut3.UT3Masks(*masks), s))
        expected = np.zeros(it.stack)
        for s, c in it.places:
            ambient = it.f[c].gradient(it.X[c])
            acceleration = (at(forward, forward_masks, s) + at(backward, backward_masks, s) - 2 * it.X[c]) / t ** 2
            expected[s] = np.sum((ambient - dense.part_in(it.T[c], ambient)) * acceleration)
        assert_close(m.curvature_quadratic(p), expected, rtol=self.RTOL)
        assert_close(m.quadratic(p) - m.gn_quadratic(p), expected, rtol=self.RTOL)
        Hp, Cp, GNp = m.hvp(p), m.curvature_hvp(p), model(it).hvp(p)
        for s, _ in it.places:
            assert_close(value_at(it, Cp, it.p, s), expected[s], rtol=self.RTOL, scale=np.abs(expected).max())
            assert_close(*(sum(dense.tensor_of_covector(holder(it, g), it.frame_masks, s) for g in parts) for parts in ([Hp], [GNp, Cp])))

    @for_each(('entries', 'a stack of points', 'shared, a stack'))
    def test_symmetric(self, it):
        """``<q, H p> = <p, H q>``. All of ``H p`` is compared in the tests of the frontend, with the derivative of the gradient."""
        Hp, Hq = (model(it, 'exact').hvp(v) for v in vectors(it))
        for s, _ in it.places:
            size = np.linalg.norm(dense.tensor_of_covector(holder(it, Hp), it.frame_masks, s)) * np.linalg.norm(it.Q[s])
            assert_close(value_at(it, Hp, it.q, s), value_at(it, Hq, it.p, s), scale=size)

    @for_each(corewise=COREWISE_FITS)
    def test_corewise(self, it):
        """``f(x + t p)`` has the coefficient ``1/2 <p, H p>`` of ``t^2``, and ``<q, H p>`` is that along ``p + q``, less those along ``p`` and ``q``."""
        m, (p, _) = model(it, 'exact'), vectors(it)
        Hp, Cp, GNp = m.hvp(p), m.curvature_hvp(p), model(it).hvp(p)
        for s, _ in it.places:
            both, along_p, along_q = (dense.along(it, v, s)[2] for v in (dense.plus_vector(it.p, it.q), it.p, it.q))
            size = abs(along_p) + abs(along_q)
            assert_close(m.quadratic(p)[s], 2 * along_p, scale=size)
            assert_close(m.gn_quadratic(p)[s] + m.curvature_quadratic(p)[s], 2 * along_p, scale=size)
            assert_close(value_at(it, Hp, it.q, s), both - along_p - along_q, scale=size)
            assert_close(value_at(it, GNp, it.q, s) + value_at(it, Cp, it.q, s), both - along_p - along_q, scale=size)

    def test_one_mode(self):
        """With one mode every tensor is a point, and the curvature term is zero, of the shapes of the vector."""
        rng = np.random.default_rng(0)
        x, masks = dense.random_point(rng, (5,), tucker_ranks=(1,), tt_ranks=(1, 1))
        batch = dense.random_batch(rng, 'apply', x, (20,))
        m = backend_fitting.local_model(UT3ManifoldGeometryOps(x.shape), batch.data, (x.supercores, masks.data), hessian='exact')
        frame = ut3.UT3FrameSupercores(*m.frame[:4], x.shape)
        v = gauged(ref.random_tangent(rng, frame, ut3.UT3FrameMasks(*m.frame[5]), (3,)), ut3.UT3FrameMasks(*m.frame[5]))
        assert_close(m.curvature_quadratic(v.coordinates), np.zeros(3), scale=1.0)
        for A, B in zip(m.curvature_hvp(v.coordinates), v.coordinates):
            assert_close(A, np.zeros(B.shape), scale=1.0)

    def test_damping(self):
        """Without damping the curvature term is right, and damping of a tenth of the size of the point changes it."""
        it = dense.fit('manifold', 'entries')
        p, _ = vectors(it)
        default, none, much = (model(it, 'exact', damping).curvature_quadratic(p) for damping in (None, 0.0, 0.1))
        assert_close(default, none)
        self.assertGreater(abs(much - none), 1e-4 * abs(none))


class TestThePoint(unittest.TestCase):
    def test_own_frame(self):
        """Without ``base_point=`` the model makes the frame, and is that of the same point: the gradient has the same tensor."""
        for name in ('a stack of points', 'ranks not minimal', 'shared'):
            with self.subTest(fit=name):
                it = dense.fit('manifold', name)
                m = backend_fitting.local_model(geometry(it), it.batch.data, (it.point.supercores, it.masks.data), IdentityRegularizer(it.ridge))
                frame, masks = ut3.UT3FrameSupercores(*m.frame[:4], it.point.shape), ut3.UT3FrameMasks(*m.frame[5])
                g = ut3.UT3TangentSupercores(frame, m.riesz(m.gradient))
                self.assertFalse(m.is_exact)
                for c, f in it.f.items():
                    assert_close(ref.dense_tangent_element(g, masks, c), dense.part_in(it.T[c], f.gradient(it.X[c])))

    def test_plan(self):
        """The model runs under the plan it is given, here in eight chunks of five samples, and computes the same."""
        it, plan = dense.fit('manifold', 'applies, jets'), backend_fitting.Plan(chunk_ndim=1)
        p, _ = vectors(it)
        m = backend_fitting.local_model(geometry(it), it.batch.data, (it.point.supercores, it.masks.data), IdentityRegularizer(it.ridge), 'exact', plan=plan,
                                        base_point=(model(it).frame, model(it).centers), misfit_scale=it.options['misfit_scale'])
        self.assertEqual(m.plan, plan)
        assert_close(m.quadratic(p), model(it, 'exact').quadratic(p))

    @for_each(corewise=COREWISE_FITS)
    def test_corewise_retract(self, it):
        """``x + p``, core by core."""
        cores, masks = model(it).retract(vectors(it)[0])
        y, y_masks = ut3.UT3Supercores(*cores, it.point.shape), ut3.UT3Masks(*masks)
        for s, c in it.places:
            for A, B in zip(sum(dense.core_blocks(y, y_masks, s), []), sum(dense.plus(it.x[c], dense.core_blocks(it.p, it.masks, s)), [])):
                assert_close(A, B)


class TestSharedCorewiseRetraction(unittest.TestCase):
    def test_ties_its_result(self):
        """``retract`` of the shared geometry, by itself, takes any vector ``p`` and gives a tied point: ``x + p`` with the mean of ``p`` over each group."""
        it = dense.fit('corewise', 'shared')
        untied = dense.random_core_vector(np.random.default_rng(0), it.point, it.masks)
        cores, masks = geometry(it).retract((*it.point.supercores, it.point.shape, it.masks.data), None, untied.coordinates)
        dB, dG = dense.core_blocks(untied, it.masks)
        expected = dense.plus(it.x[()], ([(dB[0] + dB[1]) / 2] * 2 + dB[2:], dG))
        for A, B in zip(sum(dense.core_blocks(ut3.UT3Supercores(*cores, it.point.shape), ut3.UT3Masks(*masks)), []), sum(expected, [])):
            assert_close(A, B)


class TestRefusals(unittest.TestCase):
    def test_structure(self):
        rng = np.random.default_rng(0)
        x, masks = dense.random_point(rng)
        batch = dense.random_batch(rng, 'probe', x, (4,)).data
        manifold, corewise, point = UT3ManifoldGeometryOps(x.shape), UT3CorewiseGeometryOps(x.shape), (x.supercores, masks.data)
        frame, centers = manifold.base_point(point)
        wide, wide_masks = ref.random_t3(rng, x.shape, N=x.N, legs=(1, 2))
        base = lambda **change: tuple({**dict(D=frame[0], U=frame[1], L=frame[2], R=frame[3], shape=frame[4], masks=frame[5]), **change}.values())
        cases = [
            ('an unknown Hessian',           dict(hessian='newton'), ValueError),
            ('damping and Gauss-Newton',     dict(curvature_damping=1e-3), ValueError),
            ('a negative damping',           dict(curvature_damping=-1e-3, hessian='exact'), ValueError),
            ('damping, corewise',            dict(curvature_damping=1e-3, hessian='exact', geom=corewise), ValueError),
            ('a number as the regularizer',  dict(regularizer=1.0), TypeError),
            ('a wide leg',                   dict(x_cores=(wide.supercores, wide_masks.data)), ValueError),
            ('a wide leg, corewise',         dict(x_cores=(wide.supercores, wide_masks.data), geom=corewise), ValueError),
            ('a base point, corewise',       dict(base_point=(frame, centers), geom=corewise), ValueError),
            ('a frame without its centers',  dict(base_point=(frame, None)), ValueError),
            ('a bare frame',                 dict(base_point=frame), ValueError),
            ('a frame of other mode sizes',  dict(base_point=(base(shape=(4, 5, 5)), centers)), ValueError),
            ('a frame with other legs',      dict(base_point=(base(masks=(*frame[5][:2], np.roll(frame[5][2], 1, axis=-1), frame[5][3])), centers)), ValueError),
        ]
        backend_fitting.local_model(manifold, batch, point, base_point=(frame, centers))
        for name, change, error in cases:
            with self.subTest(case=name), self.assertRaises(error):
                backend_fitting.local_model(**{**dict(geom=manifold, batch=batch, x_cores=point), **change})

    def test_curvature_of_a_gauss_newton_model(self):
        it = dense.fit('manifold', 'entries')
        for method in ('curvature_hvp', 'curvature_quadratic'):
            with self.subTest(method=method), self.assertRaises(ValueError):
                getattr(model(it), method)(vectors(it)[0])


if __name__ == '__main__':
    unittest.main()
