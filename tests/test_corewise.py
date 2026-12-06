# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""Direct tests for the small ``corewise`` helpers the 2026-08-22 review found untested (Phase D,
finding R4-15): ``corewise_err``, ``corewise_logical_not``, ``corewise_stack_scale``,
``corewise_stack_sum``; and the ``mask=`` of the comparisons and reductions."""
import unittest
import numpy as np

import t3toolbox.backend.base.corewise as cw


def _tree():
    np.random.seed(3)
    return ((np.random.randn(2, 3, 4, 5), np.random.randn(2, 3, 3)),
            (np.random.randn(2, 3, 2, 4, 2),))


class TestCorewiseHelpers(unittest.TestCase):
    def test_corewise_err(self):
        X = _tree()
        self.assertEqual(float(cw.corewise_err(X, X)), 0.0)
        Y = cw.corewise_scale(X, 2.0)
        self.assertTrue(np.isclose(float(cw.corewise_err(X, Y)), float(cw.corewise_norm(X))))

    def test_corewise_logical_not(self):
        X = ((np.array([True, False]),), (np.array([[False, True], [True, True]]),))
        out = cw.corewise_logical_not(X)
        self.assertTrue(np.array_equal(out[0][0], np.array([False, True])))
        self.assertTrue(np.array_equal(out[1][0], np.array([[True, False], [False, False]])))

    def test_corewise_stack_scale(self):
        X = _tree()                                            # every leaf: stack (2, 3) leading
        s = np.random.randn(2, 3)
        out = cw.corewise_stack_scale(X, s)
        for fam_out, fam_in in zip(out, X):
            for a, b in zip(fam_out, fam_in):
                ref = b * s.reshape(s.shape + (1,) * (b.ndim - 2))
                self.assertTrue(np.allclose(a, ref))
        # a 0-d factor scales uniformly
        out2 = cw.corewise_stack_scale(X, np.asarray(2.0))
        self.assertTrue(np.allclose(out2[0][0], 2.0 * X[0][0]))

    def test_corewise_stack_sum(self):
        X = _tree()
        out_all = cw.corewise_stack_sum(X, None, 2)            # axis=None: all stack axes summed
        self.assertTrue(np.allclose(out_all[0][0], X[0][0].sum(axis=(0, 1))))
        out0 = cw.corewise_stack_sum(X, 0, 2)
        self.assertTrue(np.allclose(out0[1][0], X[1][0].sum(axis=0)))
        out_neg = cw.corewise_stack_sum(X, -1, 2)              # negative wraps relative to n_stack
        self.assertTrue(np.allclose(out_neg[0][1], X[0][1].sum(axis=1)))


def _masks(X, seed=4):
    """A tree of HOST bool masks shaped like ``X``, about half the entries real, varying over the stack."""
    rng = np.random.default_rng(seed)
    return tuple(tuple(rng.random(x.shape) < 0.5 for x in fam) for fam in X)


def _leaves(T):
    return [leaf for fam in T for leaf in fam]


def _junked(X, M, junk):
    """``X`` with ``junk`` (a value, or 'finite' for large random numbers) outside the mask ``M``."""
    rng = np.random.default_rng(5)
    def j(x, m):
        return np.where(m, x, 1e6 * rng.standard_normal(x.shape) if junk == 'finite' else junk)
    return tuple(tuple(j(x, m) for x, m in zip(fx, fm)) for fx, fm in zip(X, M))


class TestCorewiseMask(unittest.TestCase):
    """``mask=`` on ``corewise_equal``, ``corewise_dot``, ``corewise_stack_dot``, the norms and the errors: each against
    a reference computed on the real entries only (``x[m]``); ``mask=None`` bitwise today's; ``nan``, ``inf`` and
    finite junk outside the mask change nothing; a mask tree that does not match ``X``'s raises."""

    def setUp(self):
        self.X = _tree()
        self.Y = cw.corewise_scale(_tree(), -0.5)
        self.Y = tuple(tuple(y + np.random.default_rng(6).standard_normal(y.shape) for y in fam) for fam in self.Y)
        self.M = _masks(self.X)

    def test_reductions_against_the_real_entries(self):
        X, Y, M = self.X, self.Y, self.M
        dot = sum(float(np.sum(x[m] * y[m])) for x, y, m in zip(_leaves(X), _leaves(Y), _leaves(M)))
        nx = np.sqrt(sum(float(np.sum(x[m] ** 2)) for x, m in zip(_leaves(X), _leaves(M))))
        err = np.sqrt(sum(float(np.sum((x[m] - y[m]) ** 2)) for x, y, m in zip(_leaves(X), _leaves(Y), _leaves(M))))
        stack = sum(np.array([[np.sum(x[i, j][m[i, j]] * y[i, j][m[i, j]]) for j in range(3)] for i in range(2)])
                    for x, y, m in zip(_leaves(X), _leaves(Y), _leaves(M)))      # every leaf: stack (2, 3)
        for junk in (None, np.nan, np.inf, -np.inf, 'finite'):
            Xj, Yj = (X, Y) if junk is None else (_junked(X, M, junk), _junked(Y, M, junk))
            with self.subTest(junk=repr(junk)), np.errstate(invalid='ignore'):     # inf - inf outside the mask
                self.assertTrue(np.isclose(float(cw.corewise_dot(Xj, Yj, mask=M)), dot, rtol=1e-13, atol=0))
                self.assertTrue(np.allclose(cw.corewise_stack_dot(Xj, Yj, 2, mask=M), stack, rtol=1e-13, atol=0))
                self.assertTrue(np.isclose(float(cw.corewise_norm(Xj, mask=M)), nx, rtol=1e-13, atol=0))
                self.assertTrue(np.allclose(cw.corewise_stack_norm(Xj, 2, mask=M),
                                            np.sqrt(cw.corewise_stack_dot(X, X, 2, mask=M)), rtol=1e-13, atol=0))
                self.assertTrue(np.isclose(float(cw.corewise_err(Xj, Yj, mask=M)), err, rtol=1e-13, atol=0))
                self.assertTrue(np.isclose(float(cw.corewise_relerr(Xj, Yj, mask=M)), err / nx, rtol=1e-13, atol=0))

    def test_no_mask_is_todays_code(self):
        """``mask=None`` and no keyword give bitwise today's values: the formulas of the code before ``mask=``."""
        X, Y = self.X, self.Y
        today_dot = np.sum(np.array([np.sum(np.array([np.sum(x * y) for x, y in zip(fx, fy)]))
                                     for fx, fy in zip(X, Y)]))
        today_stack = None
        for fx, fy in zip(X, Y):
            for x, y in zip(fx, fy):
                t = np.sum(x * y, axis=tuple(range(2, x.ndim)))
                today_stack = t if today_stack is None else today_stack + t
        for kw in ({}, {'mask': None}):
            with self.subTest(**{'keyword': bool(kw)}):
                self.assertEqual(np.asarray(cw.corewise_dot(X, Y, **kw)).tobytes(), np.asarray(today_dot).tobytes())
                self.assertEqual(np.asarray(cw.corewise_stack_dot(X, Y, 2, **kw)).tobytes(), today_stack.tobytes())
                self.assertEqual(np.asarray(cw.corewise_norm(X, **kw)).tobytes(),
                                 np.sqrt(np.abs(cw.corewise_dot(X, X))).tobytes())
                self.assertTrue(cw.corewise_equal(X, X, **kw))
                Xn = _junked(X, self.M, np.nan)
                self.assertFalse(cw.corewise_equal(Xn, Xn, **kw))     # numpy's nan rule, everywhere

    def test_equal(self):
        X, M = self.X, self.M
        for junk in (np.nan, np.inf, 'finite'):
            with self.subTest(junk=repr(junk)):
                self.assertTrue(cw.corewise_equal(_junked(X, M, junk), X, mask=M))
                self.assertFalse(cw.corewise_equal(_junked(X, M, junk), X))
        leaf = X[0][0]
        i = tuple(np.argwhere(M[0][0])[0])
        for name, value in (('changed', leaf[i] + 1.0), ('nan', np.nan)):   # a real entry changed; a nan inside
            changed = np.array(leaf, copy=True)
            changed[i] = value
            Z = ((changed,) + X[0][1:],) + X[1:]
            with self.subTest(real_entry=name):
                self.assertFalse(cw.corewise_equal(Z, X, mask=M))
                self.assertEqual(cw.corewise_equal(Z, Z, mask=M), name == 'changed')   # nan != nan inside the mask
        self.assertFalse(cw.corewise_equal(X, ((X[0][0][:1],) + X[0][1:],) + X[1:], mask=M))   # a shape: False

    def test_broadcast_mask(self):
        """A mask that broadcasts to its leaf (here without the stack axes, and with ones on the inner axes)."""
        X = (np.random.default_rng(1).standard_normal((2, 3, 4)),)
        m = np.array([True, False, True, True])[None, None, :]
        ref = np.sum(X[0][..., [0, 2, 3]] ** 2)
        self.assertTrue(np.isclose(float(cw.corewise_dot(X, X, mask=(m,))), ref, rtol=1e-13, atol=0))
        self.assertTrue(cw.corewise_equal((np.where(m, X[0], np.nan),), X, mask=(m,)))

    def test_a_mismatched_mask_raises(self):
        X, M = self.X, self.M
        for bad in (M[:1],                                       # too short
                    (M[0], (M[1][0], M[1][0])),                  # a leaf where X has a 1-tuple: lengths differ
                    ((M[0][0][..., None],) + M[0][1:],) + M[1:],     # a leaf larger than its leaf
                    ((M[0],) + M[0][1:],) + M[1:]):              # a tuple where X has a leaf
            with self.subTest(bad=len(bad)):
                for f in (lambda: cw.corewise_dot(X, X, mask=bad), lambda: cw.corewise_stack_dot(X, X, 2, mask=bad),
                          lambda: cw.corewise_norm(X, mask=bad), lambda: cw.corewise_equal(X, X, mask=bad)):
                    with self.assertRaises(ValueError):
                        f()
