# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
"""Scaling and shifting a stacked T3 by one number, or by one number per stack element; and scaling ragged vectors and covectors so.

``s`` of shape ``()`` acts on every tensor of the stack; ``s`` of shape ``C`` lines up with the stack axes, so tensor
``c`` is scaled (or shifted) by ``s[c]``. The expected values are built one stack element at a time from the dense
tensor. The stacks include one whose size is the last mode's size, and one whose size is the uniform layer's padded
mode width: there, numpy's own alignment of ``s`` against the last axis of a core runs without an error.
"""
import re
import unittest

import numpy as np

from _masking_caller import dense_of
import t3toolbox.manifold as t3m
import t3toolbox.tangent_vectors as bvf
import t3toolbox.tucker_tensor_train as t3
import t3toolbox.corewise_vectors as cv
import t3toolbox.uniform_tucker_tensor_train as ut3
import t3toolbox.backend.algebra.t3_linalg as t3_linalg
import t3toolbox.backend.algebra.ut3_linalg as ut3_linalg
from t3toolbox.backend.algebra.t3_conversions import t3_to_dense

try:
    import jax
    import jax.numpy as jnp
    jax.config.update("jax_enable_x64", True)
    HAS_JAX = True
except ImportError:
    HAS_JAX = False

SHAPE, TUCKER_RANKS, TT_RANKS = (4, 7, 5), (2, 3, 2), (1, 2, 3, 1)  # last mode 5, uniform pad 7
STACKS = [(3,), (2, 3), (5,), (7,)]                                 # (5,): the last mode; (7,): the pad


def _per_element(f, X, s):
    """f(X[c], s[c]) for each stack element c, from the dense tensor."""
    out = np.empty(X.shape)
    for c in np.ndindex(np.shape(s)):
        out[c] = f(X[c], s[c])
    return out


def _libraries():
    return [np.asarray] + ([jnp.asarray] if HAS_JAX else [])


class TestOnePerStackElement(unittest.TestCase):

    def _case(self, stack, lib):
        x = t3.TuckerTensorTrain.randn(SHAPE, TUCKER_RANKS, TT_RANKS, stack_shape=stack, use_jax=lib is not np.asarray)
        s = lib(np.random.uniform(0.5, 2.0, stack))
        return x, ut3.UniformTuckerTensorTrain.from_t3(x), np.asarray(x.to_dense()), s

    def test_backend(self):
        np.random.seed(0)
        for stack in STACKS:
            for lib in _libraries():
                with self.subTest(stack=stack, jax=lib is not np.asarray):
                    x, ux, X, s = self._case(stack, lib)
                    times, plus = _per_element(np.multiply, X, s), _per_element(np.add, X, s)
                    np.testing.assert_allclose(t3_to_dense(t3_linalg.t3_scale(x.data, s)), times, rtol=1e-12)
                    np.testing.assert_allclose(t3_to_dense(t3_linalg.t3_plus_scalar(x.data, s)), plus, rtol=1e-12)
                    np.testing.assert_allclose(dense_of((*ut3_linalg.ut3_scale(ux.supercores, s), ux.shape, ux.masks.data)), times, rtol=1e-12)

    def test_operators(self):
        np.random.seed(1)
        for stack in STACKS:
            for lib in _libraries():
                with self.subTest(stack=stack, jax=lib is not np.asarray):
                    x, ux, X, s = self._case(stack, lib)
                    times = _per_element(np.multiply, X, s)
                    over = _per_element(np.divide, X, s)
                    for got, want in [((x * s).to_dense(), times), ((s * x).to_dense(), times),
                                      ((x / s).to_dense(), over),
                                      ((x + s).to_dense(), _per_element(np.add, X, s)),
                                      ((x - s).to_dense(), _per_element(np.subtract, X, s)),
                                      ((ux * s).to_dense(), times), ((s * ux).to_dense(), times),
                                      ((ux / s).to_dense(), over)]:
                        np.testing.assert_allclose(np.asarray(got), want, rtol=1e-12, atol=1e-13 * np.max(np.abs(want)))

    @unittest.skipUnless(HAS_JAX, "jax not available")
    def test_under_jit(self):
        np.random.seed(2)
        x, ux, X, s = self._case((2, 3), jnp.asarray)
        got = jax.jit(t3_linalg.t3_scale)(x.data, s)
        np.testing.assert_allclose(t3_to_dense(got), _per_element(np.multiply, X, s), rtol=1e-12)
        got = jax.jit(lambda cores, s: ut3_linalg.ut3_scale(cores, s))(ux.supercores, s)
        np.testing.assert_allclose(dense_of(got + ux.data[2:]), _per_element(np.multiply, X, s), rtol=1e-12)

    def test_unstacked(self):
        """C = (): a number, as a Python float or an array of shape ()."""
        np.random.seed(3)
        x, ux, X, _ = self._case((), np.asarray)
        for s in (2.5, np.array(2.5)):
            np.testing.assert_allclose((x * s).to_dense(), 2.5 * X, rtol=1e-12)
            np.testing.assert_allclose((x + s).to_dense(), X + 2.5, rtol=1e-12)
            np.testing.assert_allclose((ux * s).to_dense(), 2.5 * X, rtol=1e-12)


class TestRaggedVectors(unittest.TestCase):
    """``v * s``, ``s * v`` and ``v / s`` for the four ragged classes of vectors: one number, or one for each vector of the stack ``K + C``."""

    def _vectors(self, K, C):
        x = t3.TuckerTensorTrain.randn(SHAPE, TUCKER_RANKS, (2, 2, 3, 3), stack_shape=C)
        v, w = t3m.MANIFOLD.randn(t3m.MANIFOLD.base_point(x).frame, K), t3m.COREWISE.randn(x, K)
        return v, bvf.T3Cotangent(v.frame, v.coordinates), w, cv.T3CorewiseCotangent(w.coordinates)

    def test_each_vector_by_its_own_number(self):
        """Every array of vector ``c`` times ``s[c]``; so the tensor of a tangent vector too."""
        np.random.seed(6)
        for K, C in [((), ()), ((4,), ()), ((), (2, 3)), ((4,), (2, 3)), ((3,), (3,))]:
            stack = K + C
            for v in self._vectors(K, C):
                for name, s in [('one for each', np.array(np.random.uniform(0.5, 2.0, stack))), ('one', -2.5)]:
                    each = np.broadcast_to(s, stack)
                    for op, w, f in [('v * s', v * s, np.multiply), ('s * v', s * v, np.multiply), ('v / s', v / s, np.divide)]:
                        with self.subTest(name, op=op, K=K, C=C, cls=type(v).__name__):
                            self.assertIs(type(w), type(v))
                            for A, B in zip(w.coordinates[0] + w.coordinates[1], v.coordinates[0] + v.coordinates[1]):
                                np.testing.assert_allclose(A, _per_element(f, B, each), rtol=1e-12)
                            if isinstance(v, bvf.T3Tangent):
                                T = _per_element(f, v.to_dense(), each)
                                np.testing.assert_allclose(w.to_dense(), T, rtol=1e-12, atol=1e-13 * np.max(np.abs(T)))

    def test_refused(self):
        """Numbers for ``C`` or ``K`` alone, or of a shape that numpy would broadcast."""
        np.random.seed(7)
        for v in self._vectors((4,), (3,)):
            for shape in [(3,), (4,), (4, 1), (1, 3), (1,)]:
                for call in (lambda s: v * s, lambda s: s * v, lambda s: v / s):
                    with self.subTest(shape=shape, cls=type(v).__name__), self.assertRaisesRegex(TypeError, 'one for each vector of the stack'):
                        call(np.ones(shape))


class TestRefused(unittest.TestCase):
    """A stack of numbers with axes of size 1 after the stack, or of another stack, is refused by name."""

    def test_backend(self):
        np.random.seed(4)
        x = t3.TuckerTensorTrain.randn(SHAPE, TUCKER_RANKS, TT_RANKS, stack_shape=(3,))
        ux = ut3.UniformTuckerTensorTrain.from_t3(x)
        s = np.random.uniform(0.5, 2.0, (3,))
        for name, call in [('t3_scale', lambda v: t3_linalg.t3_scale(x.data, v)),
                           ('t3_plus_scalar', lambda v: t3_linalg.t3_plus_scalar(x.data, v)),
                           ('ut3_scale', lambda v: ut3_linalg.ut3_scale(ux.supercores, v))]:
            for bad in (s[:, None, None], np.ones(4)):
                with self.subTest(function=name, shape=bad.shape):
                    with self.assertRaisesRegex(ValueError, r'^%s: .*\bs\b' % re.escape(name)):
                        call(bad)

    def test_operators(self):
        np.random.seed(5)
        x = t3.TuckerTensorTrain.randn(SHAPE, TUCKER_RANKS, TT_RANKS, stack_shape=(3,))
        ux = ut3.UniformTuckerTensorTrain.from_t3(x)
        bad = np.ones((3, 1, 1))
        for op, kind, call in [('TuckerTensorTrain.__mul__', ValueError, lambda: x * bad),
                               ('TuckerTensorTrain.__add__', ValueError, lambda: x + bad),
                               ('TuckerTensorTrain.__truediv__', TypeError, lambda: x / bad),
                               ('UniformTuckerTensorTrain.__mul__', TypeError, lambda: ux * bad),
                               ('UniformTuckerTensorTrain.__truediv__', TypeError, lambda: ux / bad)]:
            with self.subTest(op=op):
                with self.assertRaisesRegex(kind, '^%s' % re.escape(op)):
                    call()


if __name__ == '__main__':
    unittest.main()
