'''The Newton system of a local model, typed, against dense ground truth built independently of the code's gauge.

With ``J: T -> Y*`` the derivative of the sampling map at the point, ``M: Y* -> Y`` the data metric and ``r`` the
residual, a local model states ``H p = -g`` with ``H = Jᵀ M J (+ λ): T -> T*`` and ``g = Jᵀ M r (+ λ X)`` in ``T*``;
Newton-CG solves it on the tangent space as the sandwiched system ``R H R p = -R g``, ``R`` the geometry's Riesz map.

The ground truth uses none of the library's projections, gauges, lifts or sampling. The tangent space is the span of
``D``, the derivatives of the core parametrization ``θ -> X(θ)`` (a shared factor perturbed in every mode of its group),
as dense tensors; ``A`` is the apply kind's sampling map on dense tensors (an einsum); ``M = diag(full_weight²)``. The
exact Hessian's truth is the Hessian of the Lagrangian ``θ -> F(X(θ)) - <G, X(θ)>`` with ``G`` the Riemannian gradient
(the projection of the ambient gradient onto span ``D``), from the exact second derivatives of the multilinear
parametrization. ``to_dense`` of a tangent is the one library call used, to read the code's coordinates as a tensor.
Checked, unshared and shared, ragged and uniform, with and without the regularizer:

* the gradient paired with gauged (tied) vectors ``v`` is ``<A Φv, M r> + λ <X, Φv>``;
* the Gauss-Newton form ``<H u, v>`` is ``<A Φu, M A Φv> + λ <Φu, Φv>``, unchanged when a gauge direction is added
  to ``u`` (no regularizer, unshared); the exact form is the Lagrangian's;
* the CG solution to tight tolerance is the dense Newton step on span ``D``; its residual norm is never negative;
* with a radius that binds, the step has that length;
* the iterates are those of plain CG on the sandwiched system ``R H R p = -R g`` in numpy;
* each CG iteration hands the Hessian the projected direction ``R d`` and projects the product: ``R`` is applied
  twice per iteration, once more at the start.
'''

import unittest

import numpy as np

import t3toolbox.tucker_tensor_train as t3
import t3toolbox.uniform_tucker_tensor_train as ut3
import t3toolbox.tangent_vectors as bvf
import t3toolbox.uniform_tangent_vectors as ubv
import t3toolbox.backend.base.corewise as cw
import t3toolbox.backend.optimization.geometry as bgeo
import t3toolbox.backend.optimization.optimizers as bopt
import t3toolbox.backend.optimization.fitting as bfit
import t3toolbox.backend.optimization.uniform_fitting as ufit
import t3toolbox.backend.algebra.sharing as bsharing
import t3toolbox.backend.algebra.ufv_masking as ufv_masking
import t3toolbox.backend.algebra.tv_operations as tv
from t3toolbox.backend.base.common import _supercore_real_slots
from t3toolbox.backend.optimization.fitting import LeastSquaresOracle, LeastSquaresBatch

SHAPE, TUCKER, TT, SHARING = (4, 4, 5), (2, 2, 3), (1, 2, 3, 1), (0, 0, 1)
CASES = [(layer, sharing) for layer in ('ragged', 'uniform') for sharing in (None, SHARING)]


# ---- the dense parametrization: slots are the 2d cores; a parameter feeds one slot, or every slot of its group ------
def _dense(slots):
    d = len(slots) // 2
    return np.ravel(np.asarray(t3.TuckerTensorTrain(tuple(slots[:d]), tuple(slots[d:])).to_dense()))


def _parameters(x, sharing):
    """``[(slot list, entry index)]``: each parameter of the parametrization and the slots it feeds."""
    d = len(x.shape)
    labels = sharing if sharing is not None else tuple(range(d))
    groups = {}
    for i, lab in enumerate(labels):
        groups.setdefault(lab, []).append(i)
    params = []
    for modes in groups.values():
        params += [(tuple(modes), idx) for idx in np.ndindex(np.shape(x.data[0][modes[0]]))]
    for c in range(d):
        params += [((d + c,), idx) for idx in np.ndindex(np.shape(x.data[1][c]))]
    return params


def _replace(slots, pairs):
    out = list(slots)
    for s, idx in pairs:
        E = np.zeros_like(out[s])
        E[idx] = 1.0
        out[s] = E
    return out


def _first_and_second_derivatives(x, sharing):
    """``D`` (columns: ``∂X/∂θ_a``) and ``K[a][b] = ∂²X/∂θ_a∂θ_b``, exact: ``X`` is multilinear in the slots, so a
    second derivative replaces two distinct slots by unit cores."""
    slots = [np.asarray(c) for c in x.data[0]] + [np.asarray(c) for c in x.data[1]]
    params = _parameters(x, sharing)
    D = np.stack([sum(_dense(_replace(slots, [(s, idx)])) for s in feeds) for feeds, idx in params], axis=1)
    n = len(params)
    K = np.zeros((n, n, D.shape[0]))
    for a, (fa, ia) in enumerate(params):
        for b, (fb, ib) in enumerate(params):
            if b < a:
                continue
            K[a, b] = K[b, a] = sum(_dense(_replace(slots, [(s, ia), (t, ib)])) for s in fa for t in fb if s != t)
    return D, K


def _problem(layer, sharing, lam=0.0, hessian='gauss_newton', seed=0):
    """A local model of an apply fit with a per-sample full weight, and its dense pieces."""
    rng = np.random.default_rng(seed)
    np.random.seed(seed)
    x = t3.TuckerTensorTrain.randn(SHAPE, TUCKER, TT)
    if sharing is not None:
        x = t3.TuckerTensorTrain(bsharing.tucker_tie_factors(x.tucker_cores, sharing), x.tt_cores)
    ww = [rng.standard_normal((60, N)) for N in SHAPE]
    y = rng.standard_normal(60)
    fw = rng.uniform(0.5, 2.0, 60)
    batch = LeastSquaresBatch('apply', (), ww, y, full_weight=fw)
    if layer == 'ragged':
        geom = bgeo.ManifoldGeometryOps()
        geom = geom if sharing is None else geom.with_sharing(sharing, SHAPE)
        cores = x.data
    else:
        ux = ut3.UniformTuckerTensorTrain.from_t3(x)
        geom = bgeo.UniformManifoldGeometryOps.from_point(ux.data, sharing)
        batch = ufit.pack_batch(batch, ux.N)
        cores = (ux.data[0], ux.data[1])
    kw = dict(curvature_damping=0.0) if hessian == 'exact' else {}
    lm = bfit.local_model(geom, LeastSquaresOracle(), batch, cores, hessian=hessian,
                          regularizer=bopt.IdentityRegularizer(lam) if lam else None, **kw)
    A = np.einsum('wi,wj,wk->wijk', *ww).reshape(60, -1)                  # the apply map on dense tensors
    M = np.diag(fw ** 2)
    X = np.ravel(x.to_dense())
    return lm, _Coordinates(lm, layer), A, M, A @ X - y, X, x


class _Coordinates:
    """The model's coordinate space flattened to the real slots: ``flat(t)``, ``tree(v)``, the dense tensor of a
    coordinate tree, and random gauged (tied) vectors."""

    def __init__(self, lm, layer):
        self.lm, self.layer = lm, layer
        template = lm.riesz(lm.gradient)
        self.leaves = [np.asarray(a) for a in self._leaves(template)]
        if layer == 'ragged':
            self.real = [np.ones(a.shape, bool) for a in self.leaves]
            self.frame = bvf.T3Frame(*lm.frame)
        else:
            masks = bgeo._coordinate_masks_for(lm.geom.coordinate_masks, template)
            self.real = list(_supercore_real_slots(
                lambda c: ufv_masking.ufv_apply_coordinates_masks(c, lm.geom.shape, masks), template))
            self.frame = ubv.UT3Frame(*lm.frame[:5], ubv.UT3FrameMasks(*lm.frame[5]))
        self.n = sum(int(m.sum()) for m in self.real)

    def _leaves(self, t):
        return list(t[0]) + list(t[1]) if self.layer == 'ragged' else [t[0], t[1]]

    def flat(self, t):
        return np.concatenate([np.asarray(a)[m] for a, m in zip(self._leaves(t), self.real)])

    def tree(self, v):
        out, k = [], 0
        for a, m in zip(self.leaves, self.real):
            b = np.zeros(a.shape)
            b[m] = v[k:k + int(m.sum())]
            out.append(b)
            k += int(m.sum())
        if self.layer == 'ragged':
            nV = len(self.lm.frame[0])
            return (tuple(out[:nV]), tuple(out[nV:]))
        return (out[0], out[1])

    def dense(self, t):
        cls = bvf.T3Tangent if self.layer == 'ragged' else ubv.UT3Tangent
        return np.asarray(cls(self.frame, t).to_dense()).ravel()

    def vector(self, rng):
        return self.lm.riesz(self.tree(rng.standard_normal(self.n)))

    def matrix(self, f):
        """The matrix of a linear map of coordinate trees, column by column on the unit vectors."""
        return np.stack([self.flat(f(self.tree(e))) for e in np.eye(self.n)], axis=1)


def _old_sandwiched_cg(R, H, b, steps):
    """The CG before the typed Newton system: plain CG on ``R H R p = R b`` (here ``b = -g``), the iterates."""
    x, res = np.zeros(len(b)), R @ b
    d, out = res.copy(), []
    for _ in range(steps):
        Hd = R @ (H @ (R @ d))
        a = (res @ res) / (d @ Hd)
        x = x + a * d
        new = res - a * Hd
        d = new + (new @ new) / (res @ res) * d
        res = new
        out.append(x.copy())
    return out


def _orthonormal_columns(D):
    U, s, _ = np.linalg.svd(D, full_matrices=False)
    return U[:, s > 1e-10 * s[0]]


class TestNewtonSystem(unittest.TestCase):

    def test_gradient_and_gauss_newton_form_against_the_dense_jacobian(self):
        for layer, sharing in CASES:
            for lam in (0.0, 0.3):
                with self.subTest(layer=layer, shared=sharing is not None, lam=lam):
                    lm, X, A, M, r, Xd, _ = _problem(layer, sharing, lam)
                    rng = np.random.default_rng(1)
                    for _ in range(3):
                        u, v = X.vector(rng), X.vector(rng)            # gauged (tied) vectors
                        Tu, Tv = X.dense(u), X.dense(v)
                        truth = (A @ Tv) @ M @ r + lam * Xd @ Tv
                        self.assertLess(abs(float(lm.geom.inner(lm.frame, lm.gradient, v)) - truth), 1e-11 * abs(truth))
                        truth = (A @ Tu) @ M @ (A @ Tv) + lam * Tu @ Tv
                        self.assertLess(abs(float(lm.geom.inner(lm.frame, lm.hvp(u), v)) - truth), 1e-11 * abs(truth))
                    if lam == 0.0 and sharing is None:                  # Gauss-Newton reads the vector
                        n = rng.standard_normal(X.n)
                        if layer == 'ragged':
                            n = n - X.flat(tv.tv_oblique_gauge_projection(lm.frame, X.tree(n)))
                        else:
                            n = n - X.flat(_uniform_gauged(lm, X.tree(n)))
                        self.assertLess(np.linalg.norm(X.dense(X.tree(n))), 1e-12 * np.linalg.norm(n))
                        u = X.flat(X.vector(rng))
                        Hu, Hun = X.flat(lm.hvp(X.tree(u))), X.flat(lm.hvp(X.tree(u + n)))
                        self.assertLess(np.linalg.norm(Hun - Hu), 1e-11 * np.linalg.norm(Hu))

    def test_the_solver_solves_the_dense_newton_step(self):
        for layer, sharing in CASES:
            for lam in (0.0, 0.3):
                with self.subTest(layer=layer, shared=sharing is not None, lam=lam):
                    lm, X, A, M, r, Xd, x = _problem(layer, sharing, lam)
                    D, _ = _first_and_second_derivatives(x, sharing)
                    Q = _orthonormal_columns(D)                         # the tangent space, independently
                    H = Q.T @ (A.T @ M @ A + lam * np.eye(len(Xd))) @ Q
                    b = Q.T @ (A.T @ M @ r + lam * Xd)
                    T_true = Q @ np.linalg.solve(H, -b)
                    neg_g = cw.corewise_scale(lm.gradient, -1.0)
                    g_norm = np.linalg.norm(b)
                    p, i, rr, ok, boundary = bopt._cg_solve(lm, neg_g, 1e-13 * g_norm, 4 * X.n, False)
                    self.assertGreaterEqual(float(rr), 0.0)
                    self.assertLess(np.linalg.norm(X.dense(p) - T_true), 1e-9 * np.linalg.norm(T_true))
                    radius = 0.3 * float(np.linalg.norm(T_true))      # a radius that binds
                    pb, _, rr, _, boundary = bopt._cg_solve(lm, neg_g, 1e-13 * g_norm, 4 * X.n, False, radius)
                    self.assertTrue(bool(boundary))
                    self.assertGreaterEqual(float(rr), 0.0)
                    self.assertAlmostEqual(float(lm.geom.inner(lm.frame, pb, pb)) ** 0.5, radius, delta=1e-12 * radius)
                    self.assertAlmostEqual(float(np.linalg.norm(X.dense(pb))), radius, delta=1e-10 * radius)

    def test_the_exact_form_is_the_lagrangian_hessian(self):
        for layer, sharing in CASES:
            for lam in (0.0, 0.3):
                with self.subTest(layer=layer, shared=sharing is not None, lam=lam):
                    lm, X, A, M, r, Xd, x = _problem(layer, sharing, lam, hessian='exact')
                    D, K = _first_and_second_derivatives(x, sharing)
                    Q = _orthonormal_columns(D)
                    grad = A.T @ M @ r + lam * Xd                       # the ambient gradient of F
                    G = Q @ (Q.T @ grad)                                # the Riemannian gradient
                    H_L = D.T @ (A.T @ M @ A + lam * np.eye(len(Xd))) @ D + K @ (grad - G)   # the Lagrangian's
                    rng = np.random.default_rng(2)
                    for _ in range(3):
                        u, v = X.vector(rng), X.vector(rng)
                        tu = np.linalg.lstsq(D, X.dense(u), rcond=None)[0]
                        tv_ = np.linalg.lstsq(D, X.dense(v), rcond=None)[0]
                        truth = tu @ H_L @ tv_
                        got = float(lm.geom.inner(lm.frame, lm.hvp(u), v))
                        self.assertLess(abs(got - truth), 1e-9 * np.linalg.norm(H_L @ tv_) * np.linalg.norm(tu))

    def test_the_iterates_are_those_of_the_sandwiched_cg(self):
        for layer, sharing in CASES:
            for lam in (0.0, 0.3):
                with self.subTest(layer=layer, shared=sharing is not None, lam=lam):
                    lm, X, A, M, r, Xd, _ = _problem(layer, sharing, lam)
                    R = X.matrix(lm.riesz)
                    H = X.matrix(lm.hvp)
                    g = X.flat(lm.gradient)
                    old = _old_sandwiched_cg(R, H, -g, 6)
                    neg_g = cw.corewise_scale(lm.gradient, -1.0)
                    for k, x_old in enumerate(old, start=1):
                        p, i, _, _, _ = bopt._cg_solve(lm, neg_g, 0.0, k, False)
                        self.assertEqual(int(i), k)
                        self.assertLess(np.linalg.norm(X.flat(p) - x_old), 1e-10 * np.linalg.norm(x_old))


    def test_each_iteration_projects_the_direction_and_the_product(self):
        for layer, sharing in CASES:
            with self.subTest(layer=layer, shared=sharing is not None):
                lm, X, *_ = _problem(layer, sharing, 0.3)
                spy = _Spy(lm)
                neg_g = cw.corewise_scale(lm.gradient, -1.0)
                k = 5
                _, i, _, _, _ = bopt._cg_solve(spy, neg_g, 0.0, k, False)
                self.assertEqual(int(i), k)
                self.assertEqual([name for name, _, _ in spy.calls], ['riesz'] + ['riesz', 'hvp', 'riesz'] * k)
                for j in range(1, len(spy.calls) - 1, 3):     # the Hessian's argument is the projection just made
                    self.assertIs(spy.calls[j + 1][1], spy.calls[j][2])
                    d = X.flat(spy.calls[j + 1][1])
                    self.assertLess(np.linalg.norm(X.flat(lm.riesz(X.tree(d))) - d), 1e-12 * np.linalg.norm(d))


class _Spy:
    """The local model, recording each call CG makes to ``riesz`` and ``hvp``: ``(name, argument, result)``."""

    def __init__(self, lm):
        self.lm, self.geom, self.frame, self.calls = lm, lm.geom, lm.frame, []

    def riesz(self, t):
        out = self.lm.riesz(t)
        self.calls.append(('riesz', t, out))
        return out

    def hvp(self, t):
        out = self.lm.hvp(t)
        self.calls.append(('hvp', t, out))
        return out


def _uniform_gauged(lm, t):
    """The uniform vector ``t`` in gauged coordinates (the oblique projection along the gauge directions)."""
    import t3toolbox.backend.algebra.utv_operations as utv
    return tuple(utv.utv_oblique_gauge_projection(lm.frame, t))


if __name__ == '__main__':
    unittest.main()
