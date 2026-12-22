# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""The promoted oracle sweeps (Phase D of the 2026-08-22 review) -- the review's O1 (sampling/tangent:
dense einsum + exact combinatorial jet oracles + adjoint identities, ragged and uniform incl.
varying-rank stacks) and O2 (fitting: polynomial-interpolation oracle vs fitting.LocalModel; optimizer
trajectories vs hand recomputation, ragged == uniform) sweeps, run from verbatim copies in
``tests/oracle_sweeps/``.

TWO TIERS (Nick's ruling, 2026-08-25: no coverage is dropped from what gates a release):

- ALWAYS-ON: the full O1 sweep, the full O2 model sweep, and a 2-way-covering subset of the O2
  optimizer sweep (rule below).
- SLOW (set ``T3TOOLBOX_SLOW_TESTS=1``): the FULL optimizer matrix -- required at every release
  (the tag checklist) in addition to the always-on tier. Nothing the review matrix covered ever
  stops being enforced; only higher-order optimizer-trajectory crossings move off the per-commit path.

Optimizer subset (pairwise coverage of the review's bug distribution -- 2-way interactions): 27 of the 176
configurations, each run ragged and uniform, chosen so that every pair of values of two factors (d, geometry, kind,
weight, regularizer) that occurs in the full matrix occurs in one of them; the test checks that it does. (A greedy
covering design.)

EXCLUDED ops (harness defect, not library defect): the six ``u_*_corewise[_derivatives]_transpose
(_vs_ragged)`` checks were broken in the review harness itself -- their real-block slicing uses the
structure tuple's ranks, which ``share()``-entered and padded objects outgrow, and the ARCHIVED review
results carry the same EXC rows, so these checks never delivered coverage. The ops themselves have
dedicated per-element uniform-vs-ragged tests (``test_uniform_manifold``, ``test_uniform_probing``)
and jit entries in ``test_dispatch``. Repairing the harness comparison is a recorded follow-up.

THE EXACT-HESSIAN SWEEP (2026.3.0, ``sweep_exact.py``; new, not a review copy): the exact Hessian action of
``fitting.LocalModel(hessian='exact')`` against a dense extrinsic oracle (the Weingarten form of the Riemannian
Hessian through the parametrization's exact Jacobians; the plain Hessian of ``f o Phi`` on corewise) -- every kind x
geometry x representation x sharing x weight x regularizer, d in {3, 2, 1}. Always-on: the whole matrix at one seed,
``W = (12,)``, orders 1-2 (~25 s). Slow: four seeds, ``W = (12,)`` and the multi-axis ``(3, 4)``, orders 1-3.

KNOWN CAVEAT rows (documented, not failures): ``retract_fd_jacobian`` / ``u_retract_fd_jacobian`` on
the SHARING structures probe the retraction at a non-minimal shared frame, where the FD ladder is
legitimately flat (the review's resolved D-item: retract preserves frame ranks only on a minimal
frame -- a caveat, not a precondition; ``docs/numerical_contracts.md``). Unshared FD rows accept a
convergence ratio >= 2.5 (h^2 truncation wobble, per the review's fd_convergence analysis).
"""
import os
import sys
import unittest
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'oracle_sweeps'))
import o1_common
import o1_ragged
import o1_uniform


def _fd_ratio_ok(note):
    if 'ratio=' not in note:
        return False
    try:
        return float(note.split('ratio=')[1].split()[0]) >= 2.5
    except ValueError:
        return False


class _SweepCase(unittest.TestCase):
    _FD_OPS = ('retract_fd_jacobian', 'u_retract_fd_jacobian')

    def _assert_results(self):
        self.assertGreater(len(o1_common.RESULTS), 0)
        for op, sname, rep, C, W, K, sh, status, err, note in o1_common.RESULTS:
            if '_corewise' in op and '_vs_ragged' in op:
                continue                          # harness defect (see module docstring), never asserted
            with self.subTest(op=op, struct=sname, rep=rep, C=C, W=W, K=K, sharing=sh):
                if op in self._FD_OPS and sh is not None:
                    continue                      # the documented non-minimal-shared retract caveat
                if op in self._FD_OPS and status == 'FAIL' and _fd_ratio_ok(note):
                    continue                      # h^2 truncation wobble, still converging
                self.assertEqual(status, 'PASS', '%s err=%.2e %s' % (status, err, note))


class TestO1RaggedOracleSweep(_SweepCase):
    def test_full_sweep(self):
        o1_common.RESULTS.clear()
        for sname in o1_common.STRUCTS:
            o1_ragged.sweep_structure(sname, o1_common.STRUCTS[sname], o1_common.SHARING.get(sname))
        self._assert_results()


class TestO1UniformOracleSweep(_SweepCase):
    def test_full_sweep(self):
        o1_common.RESULTS.clear()
        for sname in ['d2', 'd3', 'd4', 'rank1', 'nonmin', 'sh2', 'shall']:
            for fp in (False, True):
                o1_uniform.sweep(sname, o1_common.STRUCTS[sname], o1_common.SHARING.get(sname), fp)
        o1_uniform.varying_rank()
        self._assert_results()


class TestExactHessianOracleSweep(unittest.TestCase):
    def test_full_sweep(self):
        import sweep_exact
        sweep_exact.failures.clear()
        sweep_exact.rows.clear()
        sweep_exact.main()
        self.assertGreater(len(sweep_exact.rows), 0)
        self.assertEqual(sweep_exact.failures, [])

    @unittest.skipUnless(os.environ.get('T3TOOLBOX_SLOW_TESTS'),
                         'seeds x sample layouts x order 3: set T3TOOLBOX_SLOW_TESTS=1 (required at release)')
    def test_seeds_layouts_and_order_three_slow(self):
        import sweep_exact
        sweep_exact.failures.clear()
        sweep_exact.rows.clear()
        sweep_exact.main(seeds=(13, 29, 47, 71), Ws=((12,), (3, 4)), orders=(1, 2, 3))
        self.assertEqual(sweep_exact.failures, [])


class TestO2ModelOracleSweep(unittest.TestCase):
    def test_full_sweep(self):
        import sweep_models
        sweep_models.failures.clear()
        sweep_models.main()
        self.assertEqual(sweep_models.failures, [])


_M, _C, _SM, _SC = ('manifold', False), ('corewise', False), ('manifold', True), ('corewise', True)
_PAIRWISE = {   # (d, (geometry, shared), kind, weight, regularizer): every 2-way pair of the full matrix
    (3, _M, 'apply', 'none', False), (3, _C, 'probe', 'mode', True), (2, _M, 'apply_derivatives', 'order', True),
    (2, _C, 'probe_derivatives', 'matrix', False), (3, _SM, 'entries_derivatives', 'order', False),
    (2, _SM, 'entries', 'none', True), (3, _SC, 'probe_derivatives', 'matrix', True), (2, _SC, 'probe', 'mode', False),
    (3, _C, 'apply_derivatives', 'none', False), (2, _SC, 'entries_derivatives', 'none', True),
    (3, _M, 'entries', 'none', False), (2, _C, 'apply', 'none', True), (3, _M, 'probe', 'none', False),
    (3, _M, 'probe_derivatives', 'none', False), (3, _C, 'entries_derivatives', 'order', False),
    (3, _SM, 'probe', 'mode', False), (3, _SM, 'probe_derivatives', 'order', False),
    (3, _SC, 'apply_derivatives', 'order', False), (3, _M, 'probe', 'mode', False),
    (3, _M, 'entries_derivatives', 'none', False), (3, _M, 'probe_derivatives', 'matrix', False),
    (3, _C, 'entries', 'none', False), (3, _SM, 'apply', 'none', False),
    (3, _SM, 'apply_derivatives', 'none', False), (3, _SM, 'probe_derivatives', 'matrix', False),
    (3, _SC, 'apply', 'none', False), (3, _SC, 'entries', 'none', False)}


def _configuration(key):    # a sweep case's key without its representation (ragged / uniform) and its order (kind's)
    d, _rep, geom_name, shared, kind, _order, wspec, regspec = key
    return (d, (geom_name, shared), kind, wspec, regspec)


def _optimizer_subset(key):
    return _configuration(key) in _PAIRWISE


class TestO2OptimizerOracleSweep(unittest.TestCase):
    def test_pairwise_subset(self):
        import itertools
        import sweep_optimizers
        sweep_optimizers.failures.clear()
        offered = []                                    # every key of the full matrix passes through the filter
        sweep_optimizers.main(case_filter=lambda key: offered.append(key) or _optimizer_subset(key))
        self.assertEqual(sweep_optimizers.failures, [])
        pairs = lambda configs: {(i, c[i], j, c[j]) for c in configs for i, j in itertools.combinations(range(5), 2)}
        full = {_configuration(key) for key in offered}
        self.assertEqual(len(full), 176)
        self.assertEqual(pairs(_PAIRWISE & full), pairs(full))

    @unittest.skipUnless(os.environ.get('T3TOOLBOX_SLOW_TESTS'),
                         'full optimizer matrix: set T3TOOLBOX_SLOW_TESTS=1 (required at release)')
    def test_full_matrix_slow(self):
        import sweep_optimizers
        sweep_optimizers.failures.clear()
        sweep_optimizers.main()
        self.assertEqual(sweep_optimizers.failures, [])
