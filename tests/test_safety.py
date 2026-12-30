'''Tests for the safe/unsafe-mode mechanism (``t3toolbox/safety.py``).

The mechanism only -- no per-op preconditions are wired yet (those are S3-S5). Checks: the ambient mode +
context managers (scoped, nesting, restore), the two-tolerance numpy/jax picking (``effective_rtol`` via
``tree_contains_jax``), ``frames_equal`` (accepts value-equal-different-object, rejects genuine
difference), and the eager-only behaviour (checks skip in unsafe mode and under a jax trace).
'''

import unittest

import numpy as np

import t3toolbox as t3t
import t3toolbox.safety as safety

try:
    import jax
    import jax.numpy as jnp
    HAS_JAX = True
except ImportError:
    HAS_JAX = False


class TestSafetyMode(unittest.TestCase):
    def test_default_is_safe(self):
        s = safety.current_safety()
        self.assertEqual(s, safety.SafetyTolerances(safety.DEFAULT_RTOL_DOUBLE, safety.DEFAULT_RTOL_SINGLE))
        self.assertIsNotNone(s)

    def test_context_managers_scope_and_restore(self):
        self.assertIsNotNone(safety.current_safety())
        with safety.unsafe():
            self.assertIsNone(safety.current_safety())
            with safety.safe(rtol_double=1e-12, rtol_single=1e-6):     # nesting
                self.assertEqual(safety.current_safety().rtol_double, 1e-12)
                self.assertEqual(safety.current_safety().rtol_single, 1e-6)
            self.assertIsNone(safety.current_safety())             # inner restored
        self.assertIsNotNone(safety.current_safety())              # outer restored

    def test_safe_checks_its_tolerances(self):
        with safety.safe(None, None):                              # both None: unsafe mode, as in set_default_safety
            self.assertIsNone(safety.current_safety())
        for bad in ((None, 1e-5), (1e-9, None), (0.0, 1e-5), (1e-9, -1.0)):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, 'safe: '):
                with safety.safe(*bad):
                    pass
        self.assertIsNotNone(safety.current_safety())

    def test_effective_rtol_double(self):
        self.assertEqual(safety.effective_rtol((np.zeros(3),)), safety.DEFAULT_RTOL_DOUBLE)
        with safety.unsafe():
            self.assertIsNone(safety.effective_rtol((np.zeros(3),)))

    def test_the_tolerance_follows_the_precision(self):
        """Of the arrays, numpy or jax; the looser one for a mixture; what is not a floating-point array is passed over."""
        double, single = safety.DEFAULT_RTOL_DOUBLE, safety.DEFAULT_RTOL_SINGLE
        f8, f4, i4, b = np.zeros(2), np.zeros(2, np.float32), np.zeros(2, np.int32), np.zeros(2, bool)
        for data, rtol in ((f8, double), (f4, single), ((f8, (f4,)), single), ((f8, i4, b, 3, 'x', None), double), ((), double)):
            self.assertEqual(safety.effective_rtol(data), rtol)
            self.assertEqual(safety.comparison_rtol(data), rtol)

    def test_a_numpy_frame_in_single_precision_is_used(self):
        np.random.seed(0)
        x = t3t.TuckerTensorTrain.randn((10, 11, 12), (4, 5, 4), (1, 4, 4, 1))
        x32 = t3t.TuckerTensorTrain(*(tuple(c.astype(np.float32) for c in f) for f in x.data))
        v = t3t.MANIFOLD.randn(t3t.MANIFOLD.base_point(x32).frame)
        self.assertGreater(t3t.MANIFOLD.norm(v), 0)

    def test_checks_active(self):
        a = np.zeros(3)
        self.assertTrue(safety.checks_active(a))                  # default safe, eager
        with safety.unsafe():
            self.assertFalse(safety.checks_active(a))
        self.assertTrue(safety.checks_active(a))

    def test_require(self):
        safety.require(True, 'should not raise')
        with self.assertRaises(ValueError):
            safety.require(False, 'boom')


def _frame(C=()):  # raw cores of a frame with d = 2, stack C, standard normal: not orthonormal
    shapes = (((2, 5), (3, 6)), ((1, 2, 3), (2, 3, 1)), ((1, 2, 2), (2, 3, 2)), ((2, 2, 3), (3, 3, 1)))      # D, U, L, R
    return tuple(tuple(np.random.randn(*C, *core) for core in family) for family in shapes)


def _with_core(frame, k, i, core):  # the frame with core i of family k replaced
    return tuple(tuple(core if (l, j) == (k, i) else A for j, A in enumerate(family)) for l, family in enumerate(frame))


class TestFramesEqual(unittest.TestCase):
    def setUp(self):
        np.random.seed(0)
        self.frame = _frame()
        self.other = _with_core(self.frame, 0, 0, np.zeros((2, 5)))

    def test_value_equal_different_object(self):
        a, b = self.frame, tuple(tuple(A.copy() for A in family) for family in self.frame)    # value-equal, different objects
        self.assertIsNot(a, b)
        self.assertTrue(safety.frames_equal(a, b))                # the jit round-trip case -> accepted

    def test_genuinely_different(self):
        self.assertFalse(safety.frames_equal(self.frame, self.other))

    def test_different_shapes(self):
        self.assertFalse(safety.frames_equal(self.frame, _with_core(self.frame, 0, 0, np.ones((2, 4)))))

    def test_or_skip_unsafe(self):
        self.assertFalse(safety.frames_equal_or_skip(self.frame, self.other))      # safe -> the real (False) result
        with safety.unsafe():
            self.assertTrue(safety.frames_equal_or_skip(self.frame, self.other))   # unsafe -> skipped (passes)

    def test_rounding_of_a_zero(self):
        """An entry that is 0 in one frame and 1e-16 in the other, in a core of size 1: one frame."""
        for k in range(4):
            cores = [self.frame[k][1].copy() for _ in range(2)]
            for core, entry in zip(cores, (0.0, 1e-16)):
                core[(0,) * core.ndim] = entry
            a, b = (_with_core(self.frame, k, 1, core) for core in cores)
            with self.subTest('DULR'[k]):
                self.assertTrue(safety.frames_equal(a, b))

    def test_each_core_of_each_stack_element_is_measured_by_itself(self):
        """One core of one element of the stack changed by a relative 1e-6 makes another frame, also where every other core is a million times
        larger."""
        C, at = (2, 3), (1, 2)
        frame = _frame(C)
        for k in range(4):
            large = tuple(tuple(1e6 * A for A in family) for family in frame)
            large[k][1][at] /= 1e6
            changed = large[k][1].copy()
            changed[at] *= 1 + 1e-6
            with self.subTest('DULR'[k]):
                self.assertFalse(safety.frames_equal(large, _with_core(large, k, 1, changed)))

    def test_cores_whose_squared_norm_is_not_representable(self):
        """The rule at any scale."""
        for scale in (1e-200, 1e200):
            a, b, c = (tuple(tuple(scale * s * A for A in family) for family in self.frame) for s in (1.0, 1 + 1e-14, 1 + 1e-6))
            with self.subTest(scale=scale):
                self.assertTrue(safety.frames_equal(a, b))
                self.assertFalse(safety.frames_equal(a, c))


@unittest.skipUnless(HAS_JAX, 'jax not available')
class TestJaxTolerance(unittest.TestCase):
    def test_effective_rtol_of_jax_arrays(self):
        self.assertEqual(safety.effective_rtol((jnp.zeros(3, jnp.float32),)), safety.DEFAULT_RTOL_SINGLE)
        x = jnp.zeros(3, float)                                         # float32 unless x64 is on
        self.assertEqual(safety.effective_rtol((x,)),
                         safety.DEFAULT_RTOL_DOUBLE if x.dtype == np.float64 else safety.DEFAULT_RTOL_SINGLE)

    def test_frames_equal_in_single_precision_uses_the_loose_tolerance(self):
        # two frames differing by ~1e-7, the size of float32's rounding
        a, b = (tuple(tuple(jnp.ones(A.shape, jnp.float32) + np.float32(e) for A in family) for family in _frame()) for e in (0.0, 1.2e-7))
        self.assertTrue(safety.frames_equal(a, b))                      # 1e-5: equal
        self.assertFalse(safety.frames_equal(a, b, rtol=safety.DEFAULT_RTOL_DOUBLE))  # 1e-9: different


@unittest.skipUnless(HAS_JAX, 'jax not available')
class TestEagerOnlyUnderJit(unittest.TestCase):
    def test_is_tracing(self):
        self.assertFalse(safety.is_tracing(np.zeros(3)))         # eager numpy
        captured = {}
        def f(x):
            captured['tracing'] = safety.is_tracing(x)           # x is a tracer inside jit
            return x
        jax.jit(f)(jnp.ones(3))
        self.assertTrue(captured['tracing'])

    def test_checks_skip_under_trace(self):
        out, frame = {}, _frame()
        def f(x):
            out['active'] = safety.checks_active(x)
            out['or_skip'] = safety.frames_equal_or_skip(_with_core(frame, 0, 0, x), frame)  # would be False eagerly
            return x
        jax.jit(f)(jnp.ones((2, 5)))
        self.assertFalse(out['active'])                          # safe mode, but tracing -> inactive
        self.assertTrue(out['or_skip'])                          # skipped under trace -> passes

    def test_checks_skip_under_trace_closed_over_concrete(self):
        # the subtle case: the CHECKED operand is a closed-over CONCRETE array (not a tracer), but we are
        # globally inside a trace -- a jnp op then still yields a (constant) tracer, so checks must skip.
        const = jnp.ones(3)                                      # committed concrete array, closed over
        out = {}
        def f(y):                                                # y is the only traced arg
            out['tracing'] = safety.is_tracing(const)            # const is concrete, yet we ARE tracing
            out['active'] = safety.checks_active(const)
            return y
        jax.jit(f)(jnp.zeros(2))
        self.assertTrue(out['tracing'])                          # global-trace detection, not input-tracer
        self.assertFalse(out['active'])                          # so the check correctly skips
        self.assertFalse(safety.is_tracing(const))               # eager again: not tracing



@unittest.skipUnless(HAS_JAX, 'jax not available')
class TestFirstCheckInsideATrace(unittest.TestCase):
    """The trace probe is built once per process. When the first safe-mode check of a process runs inside a ``jit``
    trace (on closed-over concrete arrays), the probe must still be a concrete array: a later, fresh trace would
    otherwise meet a leaked tracer. A fresh process, since the probe is module state."""

    def test_two_fresh_traces_after_a_first_check_inside_jit(self):
        import os
        import subprocess
        import sys
        script = (
            'import numpy as np, jax, jax.numpy as jnp\n'
            'import t3toolbox.safety as safety\n'
            'a = np.ones(3)\n'
            'f = lambda y: y + (1.0 if safety.checks_active(a) else 0.0)\n'
            'print(float(jax.jit(f)(jnp.zeros(()))), float(jax.jit(lambda y: 2 * f(y))(jnp.zeros(()))),\n'
            '      safety.checks_active(a))\n')
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        env = dict(os.environ, PYTHONPATH=root + os.pathsep + os.environ.get('PYTHONPATH', ''))
        out = subprocess.run([sys.executable, '-c', script], capture_output=True, text=True, env=env, timeout=300)
        self.assertEqual(out.returncode, 0, out.stderr[-2000:])
        self.assertEqual(out.stdout.split(), ['0.0', '0.0', 'True'])   # skipped under both traces, active eagerly


class TestSetDefaultSafety(unittest.TestCase):
    def test_none_none_is_unsafe_and_a_lone_none_is_rejected(self):
        token_before = safety.current_safety()
        try:
            safety.set_default_safety(None, None)
            self.assertIsNone(safety.current_safety())
            self.assertFalse(safety.checks_active(np.zeros(3)))
            with self.assertRaises(ValueError):
                safety.set_default_safety(None, 1e-5)
            with self.assertRaises(ValueError):
                safety.set_default_safety(-1.0, 1e-5)
        finally:
            safety.set_default_safety()
            self.assertIsNotNone(safety.current_safety())

if __name__ == '__main__':
    unittest.main()
