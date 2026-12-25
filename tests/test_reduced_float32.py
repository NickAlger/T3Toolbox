"""The warning of the frontend optimizers for float32 on a GPU at jax's default matmul precision. No GPU is needed: the
condition takes the device kind and the setting as arguments, and what a fit passes to it is recorded."""
import os
import unittest
import warnings
from unittest import mock

import numpy as np

import t3toolbox.manifold as t3m
import t3toolbox.optimizers as topt
import t3toolbox.tucker_tensor_train as t3
from t3toolbox.backend.base.common import jax_available
from t3toolbox.fitting import ApplyBatch


def _problem():  # a batch and a start, numpy float64
    np.random.seed(0)
    A, x0 = (t3.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1)) for _ in range(2))
    ww = [np.random.randn(20, N) for N in A.shape]
    return ApplyBatch((), ww, A.apply(ww)), x0


def _fits(use_jit):  # one step of each optimizer that takes use_jit
    batch, x0 = _problem()
    rng = np.random.default_rng(0)
    return {
        'newton_cg': lambda: topt.newton_cg(t3m.MANIFOLD, batch, x0, max_newton=1, use_jit=use_jit),
        'mc_sgd':    lambda: topt.mc_sgd(t3m.MANIFOLD, batch, x0, rng, 5, max_iter=1, use_jit=use_jit),
        'adam':      lambda: topt.adam(t3m.COREWISE, batch, x0, rng, 5, max_iter=1, use_jit=use_jit),
    }


def _on_cpu():  # jax's default device is a CPU inside, on a machine with a GPU too
    import jax
    return jax.default_device(jax.devices('cpu')[0])


def _reduced_warnings(fit):  # the messages of this warning that a fit emits
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        fit()
    return [w for w in caught if 'jax_default_matmul_precision' in str(w.message)]


class TestReducedFloat32(unittest.TestCase):
    def test_condition(self):
        for dtype, platform, setting, expected in (
                (np.dtype('float32'), 'gpu', None,            True),
                (np.dtype('float64'), 'gpu', None,            False),
                (np.dtype('float32'), 'cpu', None,            False),
                (np.dtype('float32'), 'gpu', 'highest',       False),
                (np.dtype('float32'), 'gpu', 'tensorfloat32', False),  # chosen by the user
        ):
            with self.subTest(dtype=str(dtype), platform=platform, setting=setting):
                self.assertIs(topt._float32_is_reduced(dtype, platform, setting), expected)

    def test_numpy_fit_does_not_ask(self):
        batch, x0 = _problem()
        with mock.patch.object(topt, '_float32_is_reduced', side_effect=AssertionError):
            topt.gradient_descent(t3m.MANIFOLD, batch, x0, n_iter=1)
            for fit in _fits(use_jit=False).values():
                fit()

    @unittest.skipUnless(jax_available, 'needs jax')
    def test_cpu_fit_does_not_warn(self):
        for who, fit in _fits(use_jit=True).items():
            with self.subTest(who), _on_cpu():
                self.assertEqual(_reduced_warnings(fit), [])

    @unittest.skipUnless(jax_available, 'needs jax')
    def test_what_a_fit_passes_and_says(self):
        import jax
        batch, x0 = _problem()
        fits = dict(_fits(use_jit=True))
        fits['gradient_descent'] = lambda: topt.gradient_descent(t3m.MANIFOLD, batch, x0.to_jax(), n_iter=1)  # eager jax
        before = jax.config.jax_default_matmul_precision
        before_x64 = jax.config.jax_enable_x64      # another test of the same process may have switched it on
        jax.config.update('jax_enable_x64', False)
        try:
            for setting in (None, 'highest'):
                jax.config.update('jax_default_matmul_precision', setting)
                for who, fit in fits.items():
                    with self.subTest(who, setting=setting), _on_cpu(), \
                            mock.patch.object(topt, '_float32_is_reduced', return_value=True) as condition:
                        caught = _reduced_warnings(fit)
                        condition.assert_called_once_with(np.dtype('float32'), 'cpu', setting)
                        self.assertEqual(len(caught), 1)
                        self.assertTrue(str(caught[0].message).startswith(who + ':'))
                        self.assertIn('jax_enable_x64', str(caught[0].message))
                        if not os.environ.get('T3TOOLBOX_TYPE_TEST_MODE'):   # that mode wraps every function,
                            self.assertEqual(caught[0].filename, __file__)   # which adds a frame: else the caller's line
        finally:
            jax.config.update('jax_default_matmul_precision', before)
            jax.config.update('jax_enable_x64', before_x64)

    @unittest.skipUnless(jax_available, 'needs jax')
    def test_x64_fit_passes_float64(self):
        import jax
        before = jax.config.jax_enable_x64
        jax.config.update('jax_enable_x64', True)
        try:
            with mock.patch.object(topt, '_float32_is_reduced', return_value=False) as condition:
                _fits(use_jit=True)['newton_cg']()
            self.assertEqual(condition.call_args[0][0], np.dtype('float64'))
        finally:
            jax.config.update('jax_enable_x64', before)


if __name__ == '__main__':
    unittest.main()
