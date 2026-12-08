'''Tests for ``fitting.point_value_and_gradient``: the objective of a least-squares fit and its gradient with respect
to the cores, for an external optimizer.

The expected values are dense: ``x.to_dense()`` sampled by a hand-written ``np.einsum``, then ``½ Σ (ω r)²``, and
its central difference quotient along random core directions. One check uses the library on purpose: the regularized
value against ``point_objective``.
'''
import itertools
import unittest

import numpy as np

import t3toolbox.tucker_tensor_train as t3
import t3toolbox.uniform_tucker_tensor_train as ut3
import t3toolbox.manifold as t3m
import t3toolbox.uniform_manifold as ut3m
import t3toolbox.shared_geometry as sg
import t3toolbox.fitting as fitting
import t3toolbox.backend.optimization.geometry as bgeo
import t3toolbox.backend.optimization.optimizers as bopt
from t3toolbox.backend.optimization.regularization import IdentityRegularizer
from t3toolbox.backend.algebra.t3_conversions import t3_to_vector

SHAPE = (4, 5, 6)
TUCKER_RANKS = (2, 3, 2)
TT_RANKS = (1, 2, 3, 1)
W = 7                                    # samples
ORACLE = fitting.LeastSquaresOracle()


# ------------------------------------------------------------------ the dense objective
def _dense_outputs(T, kind, sample):
    '''The sampled outputs of the dense tensor ``T`` (shape ``C + (n0, n1, n2)``), with the stack ``W`` first.'''
    if kind == 'entries':
        return np.moveaxis(T[(Ellipsis,) + tuple(sample)], -1, 0)                  # W + C
    w0, w1, w2 = sample
    if kind == 'apply':
        return np.einsum('...ijk,wi,wj,wk->w...', T, w0, w1, w2)                    # W + C
    if kind == 'apply_jet':                       # the line w + s p: z_k, the coefficient of s^k, is the sum over the
        return np.stack([sum(np.einsum('...ijk,wi,wj,wk->w...', T, w0[c[0]], w1[c[1]], w2[c[2]])   # choices of p
                             for c in itertools.product((0, 1), repeat=3) if sum(c) == k)          # in k modes;
                         for k in range(4)])                                                       # (4,) + W + C
    return (np.einsum('...ijk,wj,wk->w...i', T, w1, w2),                            # probe: W + C + (ni,)
            np.einsum('...ijk,wi,wk->w...j', T, w0, w2),
            np.einsum('...ijk,wi,wj->w...k', T, w0, w1))


def _dense_f(cores, kind, sample, y, block_weight=1.0, full_weight=1.0, scale=1.0):
    '''``½ γ Σ_W (ω r)²`` per stack element, ``ω`` the block weight times the full weight, from the dense tensor.'''
    z = _dense_outputs(t3.TuckerTensorTrain(*cores).to_dense(), kind, sample)
    if kind == 'apply_jet':                       # the jet shape F = y.shape[:1]; the block weight has the shape F
        z = z[:np.shape(y)[0]]
        bw = np.reshape(block_weight, (-1,) + (1,) * (z.ndim - 1))
        return 0.5 * scale * np.sum((bw * full_weight * (z - y)) ** 2, axis=(0, 1))
    if kind != 'probe':
        return 0.5 * scale * np.sum((block_weight * full_weight * (z - y)) ** 2, axis=0)
    bw = np.broadcast_to(block_weight, (3,))
    fw = full_weight if isinstance(full_weight, (tuple, list)) else (full_weight,) * 3
    return sum(0.5 * scale * np.sum((bw[i] * fw[i] * (z[i] - y[i])) ** 2, axis=(0, -1)) for i in range(3))


def _moved(cores, u, t):
    return tuple(tuple(a + t * b for a, b in zip(ca, ua)) for ca, ua in zip(cores, u))


def _slope(g, u, n_stack):
    '''``<g, u>`` per stack element: the core axes after the first ``n_stack`` summed.'''
    return sum(np.sum(a * b, axis=tuple(range(n_stack, a.ndim))) for ga, ua in zip(g, u) for a, b in zip(ga, ua))


def _randn_like(cores):
    return tuple(tuple(np.random.randn(*a.shape) for a in group) for group in cores)


def _sample(kind, stack_shape=()):
    '''A sample of ``kind`` and data of the type of its outputs with the stack ``W + C``.'''
    if kind == 'entries':
        sample = tuple(np.random.randint(0, N, W) for N in SHAPE)
        return sample, np.random.randn(W, *stack_shape)
    sample = [np.random.randn(W, N) for N in SHAPE]
    if kind == 'apply':
        return sample, np.random.randn(W, *stack_shape)
    return sample, [np.random.randn(W, *stack_shape, N) for N in SHAPE]


def _tied_point():
    '''A point of the mode sizes ``(5, 4, 5)`` whose Tucker factors of modes 0 and 2 are one array.'''
    (B0, B1, _), tt_cores = t3.TuckerTensorTrain.randn((5, 4, 5), (2, 3, 2), TT_RANKS).data
    return t3.TuckerTensorTrain((B0, B1, B0), tt_cores)


class TestValueAndGradient(unittest.TestCase):

    def setUp(self):
        np.random.seed(0)

    def _check_against_dense(self, x, kind, sample, y, h=1e-5, order=(), **weights):
        batch = fitting.LeastSquaresBatch('apply' if kind == 'apply_jet' else kind, order, sample, y, **weights)
        f, g = fitting.point_value_and_gradient(t3m.COREWISE, ORACLE, batch, x)
        fd = lambda cores: _dense_f(cores, kind, sample, y, **weights)
        self.assertEqual(np.shape(f), x.stack_shape)
        np.testing.assert_allclose(f, fd(x.data), rtol=1e-10)
        self.assertEqual([[a.shape for a in grp] for grp in g], [[a.shape for a in grp] for grp in x.data])
        for _ in range(2):
            u = _randn_like(x.data)
            quotient = (fd(_moved(x.data, u, h)) - fd(_moved(x.data, u, -h))) / (2 * h)
            np.testing.assert_allclose(_slope(g, u, len(x.stack_shape)), quotient, rtol=1e-6)

    def test_plain_corewise_full_batch_against_dense(self):
        for stack_shape in ((), (2,), (2, 3)):
            x = t3.TuckerTensorTrain.randn(SHAPE, TUCKER_RANKS, TT_RANKS, stack_shape=stack_shape)
            for kind in ('entries', 'apply', 'probe'):
                with self.subTest(stack_shape=stack_shape, kind=kind):
                    sample, y = _sample(kind, stack_shape)
                    self._check_against_dense(x, kind, sample, y)

    def test_weighted_against_dense(self):
        x = t3.TuckerTensorTrain.randn(SHAPE, TUCKER_RANKS, TT_RANKS, stack_shape=(2,))
        sample, y = _sample('apply', (2,))
        self._check_against_dense(x, 'apply', sample, y, block_weight=1.7,
                                  full_weight=np.random.uniform(0.5, 2.0, (W, 2)))
        sample, y = _sample('probe', (2,))
        self._check_against_dense(x, 'probe', sample, y, block_weight=np.array([0.6, 1.3, 2.1]),
                                  full_weight=[np.random.uniform(0.5, 2.0, (W, 2, N)) for N in SHAPE])

    def test_jets_against_dense(self):
        # apply along the lines w + s p, jet shape (2,): the coefficients of s^0, s^1, s^2, block-weighted
        x = t3.TuckerTensorTrain.randn(SHAPE, TUCKER_RANKS, TT_RANKS, stack_shape=(3,))
        ww, pp = ([np.random.randn(W, N) for N in SHAPE] for _ in range(2))
        jet = fitting.affine_jet(ww, pp)
        self._check_against_dense(x, 'apply_jet', jet, np.random.randn(3, W, 3), order=(2,),
                                  block_weight=np.array([1.0, 0.7, 0.4]))

    def test_shared_factors_slope_along_a_tied_direction(self):
        sharing = (0, 1, 0)                                                     # modes 0 and 2 share one factor
        geometry = sg.shared_corewise(sharing)
        x = _tied_point()
        sample = [np.random.randn(W, N) for N in x.shape]
        y = np.random.randn(W)
        f, g = fitting.point_value_and_gradient(geometry, ORACLE, fitting.LeastSquaresBatch('apply', (), sample, y), x)
        np.testing.assert_array_equal(g[0][0], g[0][2])                         # one direction per group
        fd = lambda cores: 0.5 * np.sum((np.einsum('ijk,wi,wj,wk->w', t3.TuckerTensorTrain(*cores).to_dense(),
                                                   *sample) - y) ** 2)
        np.testing.assert_allclose(f, fd(x.data), rtol=1e-10)
        uB, u1 = np.random.randn(2, 5), np.random.randn(3, 4)                   # tied: (u, u1, u) on the factors
        u = ((uB, u1, uB), tuple(np.zeros_like(G) for G in x.data[1]))
        h = 1e-5
        quotient = (fd(_moved(x.data, u, h)) - fd(_moved(x.data, u, -h))) / (2 * h)
        np.testing.assert_allclose(_slope(g, u, 0), quotient, rtol=1e-6)
        # the sum replicated would double the group's part of the slope
        summed = ((2 * g[0][0], g[0][1], 2 * g[0][2]), g[1])
        self.assertGreater(abs(_slope(summed, u, 0) - quotient), 1e-3 * abs(quotient))
        stepped = t3.TuckerTensorTrain(*_moved(x.data, g, -0.1))
        self.assertTrue(bool(stepped.has_shared_tucker_factors(sharing)))

    def test_shared_factors_untied_point(self):
        # an untied point: f is the objective at the tied point (each group's mean) and g the gradient of
        # x -> f(tied x), checked along an untied direction
        sharing = (0, 1, 0)
        x = t3.TuckerTensorTrain.randn((5, 4, 5), (2, 3, 2), TT_RANKS)
        sample = [np.random.randn(W, N) for N in x.shape]
        y = np.random.randn(W)
        f, g = fitting.point_value_and_gradient(sg.shared_corewise(sharing), ORACLE,
                                                fitting.LeastSquaresBatch('apply', (), sample, y), x)

        def fd(cores):                            # f(tied x), the tie written out: modes 0 and 2 averaged
            (B0, B1, B2), G = cores
            mean = 0.5 * (B0 + B2)
            T = t3.TuckerTensorTrain((mean, B1, mean), G).to_dense()
            return 0.5 * np.sum((np.einsum('ijk,wi,wj,wk->w', T, *sample) - y) ** 2)
        np.testing.assert_allclose(f, fd(x.data), rtol=1e-10)
        u, h = _randn_like(x.data), 1e-5
        quotient = (fd(_moved(x.data, u, h)) - fd(_moved(x.data, u, -h))) / (2 * h)
        np.testing.assert_allclose(_slope(g, u, 0), quotient, rtol=1e-6)

    def test_regularized(self):
        x = t3.TuckerTensorTrain.randn(SHAPE, TUCKER_RANKS, TT_RANKS)
        sample, y = _sample('entries')
        batch = fitting.LeastSquaresBatch('entries', (), sample, y)
        reg = IdentityRegularizer(0.3)
        f, g = fitting.point_value_and_gradient(t3m.COREWISE, ORACLE, batch, x, regularizer=reg)
        np.testing.assert_allclose(f, bopt.point_objective(bgeo.CorewiseGeometryOps(), ORACLE, batch.data, x.data,
                                                           reg), rtol=1e-12)
        fd = lambda cores: (_dense_f(cores, 'entries', sample, y)
                            + 0.15 * sum(np.sum(a ** 2) for grp in cores for a in grp))
        np.testing.assert_allclose(f, fd(x.data), rtol=1e-10)
        u, h = _randn_like(x.data), 1e-5
        quotient = (fd(_moved(x.data, u, h)) - fd(_moved(x.data, u, -h))) / (2 * h)
        np.testing.assert_allclose(_slope(g, u, 0), quotient, rtol=1e-6)

    def test_drawn_batch(self):
        # the misfit on the drawn samples scaled by n / b, the regularizer not
        x = t3.TuckerTensorTrain.randn(SHAPE, TUCKER_RANKS, TT_RANKS)
        sample, y = _sample('apply')
        reg = IdentityRegularizer(0.2)
        indices = np.array([1, 4, 5])
        drawn = fitting.LeastSquaresBatch('apply', (), sample, y).take(indices)
        f, g = fitting.point_value_and_gradient(t3m.COREWISE, ORACLE, drawn, x, regularizer=reg)
        fd = lambda cores: (_dense_f(cores, 'apply', [w[indices] for w in sample], y[indices], scale=W / len(indices))
                            + 0.1 * sum(np.sum(a ** 2) for grp in cores for a in grp))
        np.testing.assert_allclose(f, fd(x.data), rtol=1e-10)
        u, h = _randn_like(x.data), 1e-5
        quotient = (fd(_moved(x.data, u, h)) - fd(_moved(x.data, u, -h))) / (2 * h)
        np.testing.assert_allclose(_slope(g, u, 0), quotient, rtol=1e-6)

    def test_uniform_agrees_with_ragged(self):
        x = _tied_point()
        ux = ut3.UniformTuckerTensorTrain.from_t3(x)
        for kind in ('entries', 'apply', 'probe'):
            if kind == 'entries':
                sample, y = tuple(np.random.randint(0, N, W) for N in x.shape), np.random.randn(W)
            else:
                sample = [np.random.randn(W, N) for N in x.shape]
                y = np.random.randn(W) if kind == 'apply' else [np.random.randn(W, N) for N in x.shape]
            batch = fitting.LeastSquaresBatch(kind, (), sample, y)
            for ragged, uniform in ((t3m.COREWISE, ut3m.UNIFORM_COREWISE),
                                    (sg.shared_corewise((0, 1, 0)), sg.shared(ut3m.UNIFORM_COREWISE, (0, 1, 0)))):
                with self.subTest(kind=kind, geometry=repr(ragged)):
                    f, g = fitting.point_value_and_gradient(ragged, ORACLE, batch, x)
                    uf, ug = fitting.point_value_and_gradient(uniform, ORACLE, batch.pack(), ux)
                    np.testing.assert_allclose(uf, f, rtol=1e-12)
                    back = ut3.UniformTuckerTensorTrain(ug[0], ug[1], ux.shape, ux.masks).to_t3()
                    np.testing.assert_allclose(t3_to_vector(back.data), t3_to_vector(g), rtol=1e-12, atol=1e-12)

    def test_a_manifold_geometry_is_refused(self):
        x = t3.TuckerTensorTrain.randn(SHAPE, TUCKER_RANKS, TT_RANKS)
        sample, y = _sample('apply')
        batch = fitting.LeastSquaresBatch('apply', (), sample, y)
        for geometry, point, b in ((t3m.MANIFOLD, x, batch), (sg.shared_manifold((0, 1, 2)), x, batch),
                                   (ut3m.UNIFORM_MANIFOLD, ut3.UniformTuckerTensorTrain.from_t3(x), batch.pack())):
            with self.subTest(geometry=repr(geometry)), self.assertRaisesRegex(ValueError, 'retract'):
                fitting.point_value_and_gradient(geometry, ORACLE, b, point)


class TestExternalOptimizers(unittest.TestCase):

    def setUp(self):
        np.random.seed(0)
        target = t3.TuckerTensorTrain.randn(SHAPE, TUCKER_RANKS, TT_RANKS)
        index = tuple(np.random.randint(0, N, 80) for N in SHAPE)
        self.batch = fitting.LeastSquaresBatch('entries', (), index, target.entries(index))
        self.x0 = t3.TuckerTensorTrain.randn(SHAPE, TUCKER_RANKS, TT_RANKS)

    def test_scipy_lbfgs_decreases_f(self):
        try:
            from scipy.optimize import minimize
        except ImportError:
            self.skipTest('scipy not available')

        def fun(v):
            x = t3.TuckerTensorTrain.from_vector(v, SHAPE, TUCKER_RANKS, TT_RANKS)
            f, g = fitting.point_value_and_gradient(t3m.COREWISE, ORACLE, self.batch, x)
            return float(f), t3_to_vector(g)
        v0 = self.x0.to_vector()
        result = minimize(fun, v0, jac=True, method='L-BFGS-B', options=dict(maxiter=10))
        self.assertLess(result.fun, 0.5 * fun(v0)[0])

    def test_one_optax_step(self):
        try:
            import optax
            import jax.numpy as jnp
        except ImportError:
            self.skipTest('optax not available')
        cores = tuple(tuple(jnp.asarray(a) for a in grp) for grp in self.x0.data)
        f0, g = fitting.point_value_and_gradient(t3m.COREWISE, ORACLE, self.batch, t3.TuckerTensorTrain(*cores))
        optimizer = optax.sgd(1e-3)
        updates, _ = optimizer.update(g, optimizer.init(cores), cores)
        f1, _ = fitting.point_value_and_gradient(t3m.COREWISE, ORACLE, self.batch,
                                                 t3.TuckerTensorTrain(*optax.apply_updates(cores, updates)))
        self.assertLess(float(f1), float(f0))


if __name__ == '__main__':
    unittest.main()
