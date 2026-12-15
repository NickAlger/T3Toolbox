# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""Tests for ``backend/base/linalg.py`` -- the ``pad_safe_svd`` invariant suite and the pinned completions.

(The ``truncated_svd`` / directional-SVD family is covered by its module doctests and by every
downstream orthogonalization/SVD test; what needs its own suite is ``pad_safe_svd``, whose
guarantees -- BITWISE pad avoidance, tolerance-free counting, the symmetric ``min(n, m)``
contract -- are exactly the properties nothing downstream would pin precisely.)

The invariants follow the pad-safe SVD design packet (``dev/archive/review_2026-08-22/repros/S1b/packet/``):

  1. ``U[pad_rows][:, :q] == 0.0`` and ``Vt[:q, :][:, pad_cols] == 0.0`` -- **bitwise**, not small;
  2. all ``K`` columns of ``U`` / rows of ``Vt`` orthonormal to ~1e-14 (float64);
  3. ``ss[:q]`` matches ``numpy.linalg.svd`` of the unpadded real block; ``ss[q:] == 0.0`` exactly;
  4. ``U @ diag(ss) @ Vt`` reconstructs the padded matrix;
  5. the real block of ``U[:, :q]`` is orthonormal at full ``q`` -- NO lost directions (the S1b
     failure mode this function exists to fix);
  6. the ``c = 4||A||_F`` margin keeps the largest triplet on generic rank-1 data (``c = 2 sigma_max``
     deletes it in ~38%% of cases -- ``dev/archive/review_2026-08-22/repros/S1b/s1b_c_study.py``).

The pinned completions (``pinned_completion``, ``pinned_leading_columns``; the padded-frame plan's T1) are
pinned on the properties their callers rely on: orthonormal and orthogonal to the pinned block for EVERY
input (degenerate seeds included, no threshold), the Haar recipe at ``s = 0``, the leading subspace of the
projected content, and the stack ``C`` equal to per-element calls.

``pad_safe_pinned_completion`` (the aligned-padded-frame plan's T7) is pinned against ``pinned_completion`` of the
unpadded real block (to 1e-14, the same sign rule): interior pads in the rows, the pins and the seeds; a per-element
``seed_mask`` in a stack; an offset seed mask (columns ``t .. t+k-1``); junk rows and unselected columns exactly 0;
garbage in junk entries changing nothing (bitwise, equal layouts); degenerate seeds still completed; the count
rejection.

numpy-only (house testing strategy); jit dispatch + the compile-once-across-mask-patterns property
are covered in ``tests/test_dispatch.py``.
"""
import re
import unittest
import unittest.mock

import numpy as np

import t3toolbox.backend.base.common as common
import t3toolbox.backend.base.linalg as linalg
import t3toolbox.backend.algebra.fv_operations as fv_operations


def random_case(rng, N, M, pad_density=0.6):
    """Random interior masks (no n >= m constraint), random rank, optional zero data rows/cols."""
    row_pad = rng.random(N) < rng.uniform(0, pad_density)
    col_pad = rng.random(M) < rng.uniform(0, pad_density)
    n, m = int((~row_pad).sum()), int((~col_pad).sum())
    k = int(rng.integers(0, min(n, m) + 1))
    A = np.zeros((N, M))
    if k:
        G = rng.standard_normal((n, k)) @ rng.standard_normal((k, m))
        if n > 1 and rng.random() < 0.5:
            G[rng.integers(n), :] = 0.0     # a data row that is numerically zero (z vs p: allowed)
        if m > 1 and rng.random() < 0.3:
            G[:, rng.integers(m)] = 0.0
        A[np.ix_(~row_pad, ~col_pad)] = G
    return A, ~row_pad, ~col_pad            # library polarity: True = real


class TestPadSafeSvd(unittest.TestCase):

    def check_contract(self, A, row_mask, col_mask, U, ss, Vt, tol=1e-11):
        """The symmetric contract: first q = min(n, m) triplets are the SVD of the real block."""
        N, M = A.shape[-2:]
        K = min(N, M)
        n = int(row_mask.sum()); m = int(col_mask.sum()); q = min(n, m)
        V = Vt.T
        real = A[np.ix_(row_mask, col_mask)]
        sA = max(1.0, np.linalg.norm(A))
        self.assertTrue(np.all(U[~row_mask][:, :q] == 0.0), "U pad rows not bitwise zero")
        self.assertTrue(np.all(V[~col_mask][:, :q] == 0.0), "Vt pad coords not bitwise zero")
        self.assertLess(np.linalg.norm(U.T @ U - np.eye(K)), tol, "U not orthonormal")
        self.assertLess(np.linalg.norm(V.T @ V - np.eye(K)), tol, "Vt not orthonormal")
        self.assertLess(np.linalg.norm(U * ss @ Vt - A), 100 * tol * sA, "reconstruction failed")
        if q:
            sig = np.linalg.svd(real, compute_uv=False)[:q]
            self.assertTrue(np.allclose(ss[:q], sig, atol=100 * tol * sA), "sigma mismatch")
            Ur = U[row_mask][:, :q]
            self.assertLess(np.linalg.norm(Ur.T @ Ur - np.eye(q)), tol,
                            "real block of U lost rank (the S1b failure)")
        self.assertTrue(np.all(ss[q:] == 0.0), "don't-care sigmas not exactly zero")

    def test_stress_random(self):
        """300 random cases: tall / wide / statically-wide, interior pads, zero data rows/cols."""
        rng = np.random.default_rng(1)
        counts = {'tall': 0, 'wide(n<m)': 0, 'static wide (N<M)': 0}
        for trial in range(300):
            N = int(rng.integers(2, 18)); M = int(rng.integers(1, 18))
            A, rm, cm = random_case(rng, N, M)
            with self.subTest(trial=trial, N=N, M=M, n=int(rm.sum()), m=int(cm.sum())):
                U, ss, Vt = linalg.pad_safe_svd(A, rm, cm)
                self.check_contract(A, rm, cm, U, ss, Vt)
            counts['static wide (N<M)' if N < M else
                   ('wide(n<m)' if rm.sum() < cm.sum() else 'tall')] += 1
        for regime, hits in counts.items():                    # the sweep must exercise all three
            self.assertGreater(hits, 15, f"sweep failed to exercise the {regime} regime")

    def test_batched_matches_per_element(self):
        """Multi-axis leading batch with a DIFFERENT mask pattern per element == per-element calls."""
        rng = np.random.default_rng(2)
        S1, S2, N, M = 2, 3, 9, 4
        A = np.zeros((S1, S2, N, M))
        rms = np.zeros((S1, S2, N), bool)
        cms = np.zeros((S1, S2, M), bool)
        for i in range(S1):
            for j in range(S2):
                A[i, j], rms[i, j], cms[i, j] = random_case(rng, N, M, pad_density=0.5)
        Ub, sb, Vtb = linalg.pad_safe_svd(A, rms, cms)
        self.assertEqual(Ub.shape, (S1, S2, N, M))
        for i in range(S1):
            for j in range(S2):
                with self.subTest(elem=(i, j)):
                    self.check_contract(A[i, j], rms[i, j], cms[i, j], Ub[i, j], sb[i, j], Vtb[i, j])
                    _, s1, _ = linalg.pad_safe_svd(A[i, j], rms[i, j], cms[i, j])
                    self.assertTrue(np.allclose(sb[i, j], s1, atol=1e-12),
                                    "batched sigmas differ from the per-element call")

    def test_unbatched_masks_broadcast_over_batched_A(self):
        """One shared mask pattern, stacked matrices (the common sweep-site configuration)."""
        rng = np.random.default_rng(3)
        A0, rm, cm = random_case(rng, 8, 5, pad_density=0.5)
        A1, _, _ = random_case(rng, 8, 5, pad_density=0.0)
        A1p = np.zeros((8, 5)); A1p[np.ix_(rm, cm)] = A1[np.ix_(rm, cm)]
        A = np.stack([A0, A1p])
        U, ss, Vt = linalg.pad_safe_svd(A, rm, cm)
        for b in range(2):
            with self.subTest(elem=b):
                self.check_contract(A[b], rm, cm, U[b], ss[b], Vt[b])

    def test_edge_cases(self):
        cases = {
            'A = 0 with pads':      (np.zeros((5, 3)), np.array([1, 0, 1, 0, 1], bool), np.array([1, 0, 1], bool)),
            'all columns padded':   (np.zeros((4, 2)), np.ones(4, bool), np.zeros(2, bool)),
            'no pads at all':       (np.arange(12.0).reshape(4, 3), np.ones(4, bool), np.ones(3, bool)),
            'single column':        (np.array([[1.0], [0.0], [2.0]]), np.array([1, 0, 1], bool), np.ones(1, bool)),
            'square N == M':        (np.diag([3.0, 0.0, 0.0]), np.array([1, 1, 0], bool), np.array([1, 1, 0], bool)),
        }
        rng = np.random.default_rng(4)
        A, rm, cm = np.zeros((6, 4)), np.array([0, 1, 1, 0, 1, 0], bool), np.array([1, 0, 1, 1], bool)
        A[np.ix_(rm, cm)] = rng.standard_normal((3, 3))
        cases['n == m'] = (A, rm, cm)
        for name, (A, rm, cm) in cases.items():
            with self.subTest(case=name):
                U, ss, Vt = linalg.pad_safe_svd(A, rm, cm)
                self.check_contract(A, rm, cm, U, ss, Vt)

    def test_rank1_margin_regression(self):
        """Generic rank-1 data: the top triplet must survive classification (the c-margin killer).

        With ``c = 2 * sigma_max`` the {pin, data} threshold sits exactly at ``sigma_max`` and
        one-ulp rounding classifies the LARGEST triplet as a pin, silently zeroing it -- measured
        ~38%% of generic rank-1 cases. ``c = 4 * ||A||_F`` must get 100%%."""
        rng = np.random.default_rng(5)
        rm = ~np.array([0, 0, 1, 0, 0, 1, 0], bool)
        cm = ~np.array([0, 0, 1], bool)
        for trial in range(100):
            u = rng.standard_normal(5); v = rng.standard_normal(2)
            A = np.zeros((7, 3)); A[np.ix_(rm, cm)] = np.outer(u, v)
            sig = np.linalg.norm(u) * np.linalg.norm(v)
            with self.subTest(trial=trial):
                _, ss, _ = linalg.pad_safe_svd(A, rm, cm)
                self.assertTrue(np.isclose(ss[0], sig), "largest triplet was misclassified as a pin")

    def test_adversarial_spectra(self):
        """Repeated sigmas and a tiny genuine sigma (1e-8): kept values exact, pads still bitwise 0."""
        rng = np.random.default_rng(6)
        for trial in range(60):
            N, M = 10, 5
            row_pad = rng.random(N) < 0.4
            col_pad = rng.random(M) < 0.4
            n, m = int((~row_pad).sum()), int((~col_pad).sum())
            k = int(rng.integers(0, min(n, m) + 1))
            A = np.zeros((N, M))
            if k:
                sv = np.sort(rng.choice([3.0, 3.0, 1.0, 1e-8], k))[::-1]
                Uo, _ = np.linalg.qr(rng.standard_normal((n, n)))
                Vo, _ = np.linalg.qr(rng.standard_normal((m, m)))
                A[np.ix_(~row_pad, ~col_pad)] = Uo[:, :k] * sv @ Vo[:, :k].T
            with self.subTest(trial=trial, k=k):
                U, ss, Vt = linalg.pad_safe_svd(A, ~row_pad, ~col_pad)
                self.check_contract(A, ~row_pad, ~col_pad, U, ss, Vt)

    def test_warm_start_completion(self):
        """The S1b raison d'etre: a zero-padded warm start (exact zero rows AND columns inside the
        real block) keeps a full orthonormal real block -- the completion is real-supported."""
        rng = np.random.default_rng(7)
        N, M = 9, 4
        rm = ~np.array([0, 0, 1, 0, 0, 0, 1, 0, 0], bool)      # n = 7
        cm = np.ones(M, bool)                                  # m = 4, all structural
        A = np.zeros((N, M))
        G = np.zeros((7, 4))
        G[:5, :2] = rng.standard_normal((5, 2))                # real rank 2 of mask rank 4:
        A[np.ix_(rm, cm)] = G                                  #   2 exact-zero columns (the padding
        U, ss, Vt = linalg.pad_safe_svd(A, rm, cm)             #   of a rank-continuation restart)
        self.check_contract(A, rm, cm, U, ss, Vt)
        Ur = U[rm]                                             # 7 x 4 real block, orthonormal at 4:
        self.assertLess(np.linalg.norm(Ur.T @ Ur - np.eye(4)), 1e-12)
        self.assertLess(np.max(np.abs(ss[2:4])), 1e-13)        # deficient sigmas ~0 (computed)
        self.assertTrue(np.all(ss[4:] == 0.0))                 # beyond q: exact by construction

    def test_deterministic(self):
        """Fixed sketch: the same input gives the same output, bitwise, across calls."""
        rng = np.random.default_rng(8)
        A, rm, cm = random_case(rng, 8, 5)
        U1, s1, Vt1 = linalg.pad_safe_svd(A, rm, cm)
        U2, s2, Vt2 = linalg.pad_safe_svd(A.copy(), rm.copy(), cm.copy())
        self.assertTrue(np.array_equal(U1, U2) and np.array_equal(s1, s2) and np.array_equal(Vt1, Vt2))


def orthonormal_set(rng, C, n, s):
    """C+(n, s) orthonormal columns (s may be 0)."""
    if s == 0:
        return np.zeros(C + (n, 0))
    return np.linalg.qr(rng.standard_normal(C + (n, s)))[0]


def completion_residual(P, Q):
    """|| [P | Q]^T [P | Q] - I ||_F per element: orthonormal AND orthogonal to P in one number."""
    PQ = np.concatenate([P, Q], axis=-1)
    return np.linalg.norm(np.swapaxes(PQ, -2, -1) @ PQ - np.eye(PQ.shape[-1]), axis=(-2, -1))


def projector_distance(A, B):
    """|| A A^T - B B^T ||_F for orthonormal column sets: the gauge-invariant subspace distance."""
    return np.linalg.norm(A @ A.T - B @ B.T)


class TestPinnedCompletion(unittest.TestCase):

    def test_orthonormal_and_orthogonal_for_every_seed_kind(self):
        """Random, rank-deficient (duplicated columns; seeds inside span(pinned)), all-zero and too-few seeds."""
        rng = np.random.default_rng(0)
        for n, s, k in [(6, 2, 3), (8, 0, 5), (7, 3, 4), (5, 4, 1), (9, 2, 7)]:
            P = orthonormal_set(rng, (), n, s)
            g = rng.standard_normal((n, 2))
            seed_kinds = {
                'random':      rng.standard_normal((n, k + 2)),
                'duplicated':  np.concatenate([g, g, g, g], axis=1)[:, :max(k, 1)],
                'in span(P)':  (P @ rng.standard_normal((s, k)) if s else np.zeros((n, k))),
                'half in span': np.concatenate([P @ rng.standard_normal((s, 1)) if s else np.zeros((n, 1)),
                                                rng.standard_normal((n, k))], axis=1),
                'all zero':    np.zeros((n, k)),
                'too few':     rng.standard_normal((n, k // 2)),
                'none':        np.zeros((n, 0)),
            }
            for kind, seeds in seed_kinds.items():
                with self.subTest(n=n, s=s, k=k, seeds=kind):
                    Q = linalg.pinned_completion(P, seeds, k)
                    self.assertEqual(Q.shape, (n, k))
                    self.assertLessEqual(completion_residual(P, Q), 1e-14)

    def test_columns_follow_the_seeds_in_order(self):
        """On generic seeds, column j is seed j orthogonalized against P and the earlier columns (Gram-Schmidt
        order), sign-fixed so its coefficient on seed j is positive; extra seeds beyond k are ignored."""
        rng = np.random.default_rng(1)
        n, s, k = 7, 2, 3
        P = orthonormal_set(rng, (), n, s)
        seeds = rng.standard_normal((n, k + 2))
        Q = linalg.pinned_completion(P, seeds, k)
        basis = P
        for j in range(k):
            v = seeds[:, j] - basis @ (basis.T @ seeds[:, j])
            v /= np.linalg.norm(v)
            self.assertLessEqual(np.linalg.norm(Q[:, j] - v), 1e-14)
            basis = np.concatenate([basis, v[:, None]], axis=1)
        self.assertTrue(np.array_equal(Q, linalg.pinned_completion(P, seeds[:, :k], k)))

    def test_k_zero_is_empty_without_a_factorization(self):
        rng = np.random.default_rng(2)
        P = orthonormal_set(rng, (2,), 5, 2)
        with unittest.mock.patch.object(np.linalg, 'qr', side_effect=AssertionError('factorized')), \
             unittest.mock.patch.object(np.linalg, 'svd', side_effect=AssertionError('factorized')):
            Q = linalg.pinned_completion(P, rng.standard_normal((2, 5, 3)), 0)
            U = linalg.pinned_leading_columns(P, rng.standard_normal((2, 5, 3)), 0)
        self.assertEqual((Q.shape, U.shape), ((2, 5, 0), (2, 5, 0)))

    def test_structural_errors(self):
        rng = np.random.default_rng(3)
        P = orthonormal_set(rng, (), 5, 2)
        for fn, other in ((linalg.pinned_completion, 'seeds'), (linalg.pinned_leading_columns, 'A')):
            name = fn.__name__
            with self.subTest(fn=name):
                with self.assertRaisesRegex(ValueError, r'^%s: s \+ k' % name):
                    fn(P, rng.standard_normal((5, 4)), 4)                        # s + k > n
                with self.assertRaisesRegex(ValueError, r'^%s: k ' % name):
                    fn(P, rng.standard_normal((5, 2)), -1)
                with self.assertRaisesRegex(ValueError, r'^%s: %s and pinned\b' % (name, other)):
                    fn(P, rng.standard_normal((6, 2)), 1)                        # n mismatch
                with self.assertRaisesRegex(ValueError, r'^%s: %s\b' % (name, other)):
                    fn(P, rng.standard_normal((3, 5, 2)), 1)                     # stack mismatch

    def test_float32_in_float32_out(self):
        rng = np.random.default_rng(4)
        P = orthonormal_set(rng, (), 6, 2).astype(np.float32)
        seeds = rng.standard_normal((6, 3)).astype(np.float32)
        Q = linalg.pinned_completion(P, seeds, 3)
        U = linalg.pinned_leading_columns(P, seeds, 3)
        self.assertEqual((Q.dtype, U.dtype), (np.float32, np.float32))
        self.assertLessEqual(completion_residual(P.astype(float), Q.astype(float)), 1e-5)

    def test_s0_with_the_keyed_gaussian_is_the_haar_recipe(self):
        """``pinned_completion`` at ``s = 0`` with the keyed Gaussian seeds is ``_haar_rows`` transposed."""
        for n, N, key, seed in [(3, 7, 0, 0), (5, 5, 2, 0), (1, 4, 1, 17), (4, 9, 3, 2)]:
            with self.subTest(n=n, N=N, key=key, seed=seed):
                G = np.random.RandomState([seed, key]).standard_normal((n, N))
                Q = linalg.pinned_completion(np.zeros((N, 0)), G.T, n)
                self.assertLessEqual(np.max(np.abs(Q - fv_operations._haar_rows(n, N, key, seed).T)), 1e-14)

    def test_stack_equals_per_element(self):
        rng = np.random.default_rng(5)
        n, s, k = 7, 2, 3
        for C in [(2,), (2, 3)]:
            P = orthonormal_set(rng, C, n, s)
            seeds = rng.standard_normal(C + (n, k + 1))
            seeds[(0,) * len(C)][:, 1] = seeds[(0,) * len(C)][:, 0]          # one element rank-deficient
            Q = linalg.pinned_completion(P, seeds, k)
            for idx in np.ndindex(*C):
                with self.subTest(C=C, idx=idx):
                    self.assertLessEqual(np.max(np.abs(Q[idx] - linalg.pinned_completion(P[idx], seeds[idx], k))),
                                         1e-14)


class TestPinnedLeadingColumns(unittest.TestCase):

    def planted(self, rng, C, n, s, t, m, gap=10.0):
        """A = P X + U_t diag(sigma) V_t^T with U_t orthogonal to P and a gap after the first t // 2 values."""
        B = np.linalg.qr(rng.standard_normal(C + (n, s + t)))[0]
        P, Ut = B[..., :s], B[..., s:]
        Vt = np.swapaxes(np.linalg.qr(rng.standard_normal(C + (m, t)))[0], -2, -1)
        sigma = np.concatenate([gap * (1.0 + rng.random(t // 2)), 1.0 + rng.random(t - t // 2)])
        A = P @ (100.0 * rng.standard_normal(C + (s, m))) + (Ut * sigma) @ Vt
        return P, Ut, A

    def test_planted_leading_subspace(self):
        rng = np.random.default_rng(6)
        for n, s, t, m in [(9, 2, 4, 6), (8, 0, 4, 5), (10, 3, 4, 4)]:
            k = t // 2
            P, Ut, A = self.planted(rng, (), n, s, t, m)
            with self.subTest(n=n, s=s, t=t, m=m):
                U = linalg.pinned_leading_columns(P, A, k)
                self.assertEqual(U.shape, (n, k))
                self.assertLess(projector_distance(U, Ut[:, :k]), 1e-12)
                self.assertLessEqual(completion_residual(P, U), 1e-14)

    def test_rank_deficient_content_is_completed(self):
        """Projected content of rank < k (incl. A inside span(P), A = 0, and A with no columns): the result is
        still orthonormal and orthogonal to P, and spans the content's directions it has."""
        rng = np.random.default_rng(7)
        n, s, k = 8, 2, 4
        P, Ut, _ = self.planted(rng, (), n, s, 2, 3)
        cases = {
            'rank 1 off P':  P @ rng.standard_normal((s, 5)) + np.outer(Ut[:, 0], rng.standard_normal(5)),
            'inside span(P)': P @ rng.standard_normal((s, 5)),
            'zero':          np.zeros((n, 5)),
            'no columns':    np.zeros((n, 0)),
            'one column':    rng.standard_normal((n, 1)),
        }
        for kind, A in cases.items():
            with self.subTest(A=kind):
                U = linalg.pinned_leading_columns(P, A, k)
                self.assertEqual(U.shape, (n, k))
                self.assertLessEqual(completion_residual(P, U), 1e-14)
        U = linalg.pinned_leading_columns(P, cases['rank 1 off P'], k)
        self.assertGreater(abs(U[:, 0] @ Ut[:, 0]), 1 - 1e-12)                 # the one direction it has, first

    def test_stack_equals_per_element(self):
        rng = np.random.default_rng(8)
        n, s, t, m = 9, 2, 4, 5
        for C in [(2,), (2, 3)]:
            P, _, A = self.planted(rng, C, n, s, t, m)
            U = linalg.pinned_leading_columns(P, A, 3)
            for idx in np.ndindex(*C):
                with self.subTest(C=C, idx=idx):
                    self.assertLessEqual(np.max(np.abs(U[idx] - linalg.pinned_leading_columns(P[idx], A[idx], 3))),
                                         1e-14)



def padded_completion_case(rng, n, s, m, C=(), pad_rows=2, pad_pins=1, garbage=True):
    """A padded completion problem with interior pads: (pinned, pinned_mask, seeds, row_mask) and the real block
    (P_real, S_real). The real rows and pins sit at random sorted positions; junk entries hold garbage (or zeros)."""
    N, Sw = n + pad_rows, s + pad_pins
    row_mask = np.zeros(N, bool)
    row_mask[np.sort(rng.choice(N, n, replace=False))] = True
    pinned_mask = np.zeros(Sw, bool)
    pinned_mask[np.sort(rng.choice(Sw, s, replace=False))] = True
    P_real = orthonormal_set(rng, C, n, s)
    S_real = rng.standard_normal(C + (n, m))
    junk = (lambda *shape: rng.standard_normal(shape)) if garbage else (lambda *shape: np.zeros(shape))
    pinned, seeds = junk(*(C + (N, Sw))), junk(*(C + (N, m)))
    pinned[..., np.flatnonzero(row_mask)[:, None], np.flatnonzero(pinned_mask)[None, :]] = P_real
    seeds[..., row_mask, :] = S_real
    return pinned, pinned_mask, seeds, row_mask, P_real, S_real


class TestPadSafePinnedCompletion(unittest.TestCase):
    """T7: the padded twin of ``pinned_completion``."""

    def test_the_real_block_is_the_pinned_completion(self):
        """Every seed selected: the real rows equal pinned_completion of the real block to 1e-14; junk rows are
        exactly 0."""
        rng = np.random.default_rng(0)
        for trial, (n, s, m) in enumerate([(6, 2, 3), (7, 0, 4), (5, 3, 2), (9, 4, 5), (4, 1, 3)]):
            with self.subTest(n=n, s=s, m=m):
                pinned, pm, seeds, rm, P, S = padded_completion_case(rng, n, s, m)
                Q = linalg.pad_safe_pinned_completion(pinned, pm, seeds, np.ones(m, bool), rm)
                self.assertEqual(Q.shape, (n + 2, m))
                self.assertTrue(np.all(Q[~rm] == 0.0))
                self.assertLessEqual(np.max(np.abs(Q[rm] - linalg.pinned_completion(P, S, m))), 1e-14)

    def test_a_seed_mask_selects_columns_in_order(self):
        """An offset mask (columns t .. t+k-1) and a scattered one: the selected columns complete in their order,
        against the pins and the earlier SELECTED seeds only; unselected columns are exactly 0."""
        rng = np.random.default_rng(1)
        pinned, pm, seeds, rm, P, S = padded_completion_case(rng, 8, 2, 6)
        for selected in ([2, 3, 4], [0, 3, 5], [5]):
            with self.subTest(selected=selected):
                sm = np.zeros(6, bool)
                sm[selected] = True
                Q = linalg.pad_safe_pinned_completion(pinned, pm, seeds, sm, rm)
                self.assertTrue(np.all(Q[:, ~sm] == 0.0) and np.all(Q[~rm] == 0.0))
                want = linalg.pinned_completion(P, S[:, selected], len(selected))
                self.assertLessEqual(np.max(np.abs(Q[rm][:, selected] - want)), 1e-14)

    def test_per_element_counts_in_a_stack(self):
        """C = (3,): one shared padded layout, a different seed mask per element; each element is its own call."""
        rng = np.random.default_rng(2)
        pinned, pm, seeds, rm, P, S = padded_completion_case(rng, 7, 2, 4, C=(3,))
        sm = np.array([[True, True, False, False], [False, True, True, True], [False, False, False, False]])
        Q = linalg.pad_safe_pinned_completion(pinned, pm, seeds, sm, rm)
        self.assertEqual(Q.shape, (3, 9, 4))
        for e in range(3):
            single = linalg.pad_safe_pinned_completion(pinned[e], pm, seeds[e], sm[e], rm)
            self.assertLessEqual(np.max(np.abs(Q[e] - single)), 1e-14)
            want = linalg.pinned_completion(P[e], S[e][:, sm[e]], int(sm[e].sum()))
            self.assertLessEqual(np.max(np.abs(Q[e][rm][:, sm[e]] - want), initial=0.0), 1e-14)
            self.assertTrue(np.all(Q[e][:, ~sm[e]] == 0.0))

    def test_garbage_changes_nothing(self):
        """The junk entries are masked at entry: garbage there gives the bitwise result of zeros there."""
        for seed in range(4):
            with self.subTest(seed=seed):
                clean = padded_completion_case(np.random.default_rng(seed), 6, 2, 3, garbage=False)
                dirty = padded_completion_case(np.random.default_rng(seed), 6, 2, 3, garbage=True)
                self.assertTrue(np.array_equal(clean[1], dirty[1]) and np.array_equal(clean[3], dirty[3]))
                sm = np.array([True, False, True])
                a = linalg.pad_safe_pinned_completion(clean[0], clean[1], clean[2], sm, clean[3])
                b = linalg.pad_safe_pinned_completion(dirty[0], dirty[1], dirty[2], sm, dirty[3])
                self.assertTrue(np.array_equal(a, b))

    def test_degenerate_seeds_are_completed(self):
        """Seeds in the span of the pins, zero seeds: an orthonormal completion orthogonal to the real pins, real
        rows only."""
        rng = np.random.default_rng(3)
        pinned, pm, seeds, rm, P, S = padded_completion_case(rng, 7, 2, 3)
        for name, S_bad in (('in span(P)', P @ rng.standard_normal((2, 3))), ('zero', np.zeros((7, 3)))):
            with self.subTest(seeds=name):
                seeds_bad = seeds.copy()
                seeds_bad[rm] = S_bad
                Q = linalg.pad_safe_pinned_completion(pinned, pm, seeds_bad, np.ones(3, bool), rm)
                self.assertTrue(np.all(Q[~rm] == 0.0))
                self.assertLessEqual(completion_residual(P, Q[rm]), 1e-14)

    def test_count_rejection(self):
        """More selected seeds than the real rows leave beside the real pins (per element) is structural; one seed
        fewer passes."""
        rng = np.random.default_rng(4)
        pinned, pm, seeds, rm, _, _ = padded_completion_case(rng, 5, 2, 4, pad_rows=3)
        linalg.pad_safe_pinned_completion(pinned, pm, seeds, np.array([True, True, True, False]), rm)
        with self.assertRaisesRegex(ValueError, 'more seeds selected'):
            linalg.pad_safe_pinned_completion(pinned, pm, seeds, np.ones(4, bool), rm)


class TestArguments(unittest.TestCase):
    """What each function parses: a wrong argument is refused by the function's name and the argument's; a damping
    the same over a leading stack, which the mathematics has, is accepted."""

    def test_refusals_name_the_function_and_the_argument(self):
        rng = np.random.default_rng(0)
        G = rng.standard_normal((2, 3, 4, 5))
        M = rng.standard_normal((3, 4, 2))
        rows = [
            ('truncated_svd', 'A', lambda: linalg.truncated_svd(np.ones(4))),
            ('truncated_svd', 'rtol', lambda: linalg.truncated_svd(np.ones((2, 4, 3)), rtol=0.1)),
            ('left_svd', 'G0_i_a_j', lambda: linalg.left_svd(np.ones((4, 3)))),
            ('right_svd', 'G0_i_a_j', lambda: linalg.right_svd(np.ones((4, 3)))),
            ('up_svd', 'G0_i_a_j', lambda: linalg.up_svd(np.ones((4, 3)))),
            ('left_svd_pair', 'G1_j_b_k', lambda: linalg.left_svd_pair(G, rng.standard_normal((2, 4, 6, 7)))),
            ('right_svd_pair', 'G1_j_b_k', lambda: linalg.right_svd_pair(G, rng.standard_normal((3, 5, 6, 7)))),
            ('up_svd_pair', 'B_a_o', lambda: linalg.up_svd_pair(G, rng.standard_normal((2, 3, 6)))),
            ('down_svd_pair', 'B_a_o', lambda: linalg.down_svd_pair(G, rng.standard_normal((4, 6)))),
            ('pad_safe_svd', 'A', lambda: linalg.pad_safe_svd(np.ones(4), np.ones(4, bool), np.ones(1, bool))),
            ('filtered_reciprocal', 'eps', lambda: linalg.filtered_reciprocal(np.ones((3, 2)), np.ones(2))),
            ('damped_pseudo_inverse', 'eps', lambda: linalg.damped_pseudo_inverse(M, np.ones(4))),
            ('pad_safe_pinned_completion', 'seeds', lambda: linalg.pad_safe_pinned_completion(
                np.zeros((5, 2)), np.ones(2, bool), np.zeros((6, 1)), np.ones(1, bool), np.ones(5, bool))),
        ]
        for name, argument, call in rows:
            with self.subTest(function=name, argument=argument):
                with self.assertRaisesRegex(ValueError, r'^%s: .*\b%s\b' % (name, argument)):
                    call()

    def test_xcat_refuses_strings(self):
        """xcat joins two sequences, or two arrays; xcat('ab', 'cd') gave the tuple of characters."""
        for x, y, argument in (('ab', 'cd', 'x'), ((np.ones(2),), 'cd', 'y')):
            with self.subTest(argument=argument):
                with self.assertRaisesRegex(TypeError, '^xcat: %s ' % argument):
                    common.xcat(x, y)

    def test_xcat_refuses_members_with_different_numbers_of_axes(self):
        """Tucker cores join Tucker cores and TT cores join TT cores: a Tucker core beside a TT core is refused, within
        one sequence or across the two; an empty sequence joins any."""
        B, B2, G = np.ones((2, 5)), np.ones((3, 6)), np.ones((1, 2, 3))
        for x, y, argument in (((B,), [G], 'y'), ((B, G), (), 'x'), ((), [G, B], 'y')):
            with self.subTest(argument=argument):
                with self.assertRaisesRegex(ValueError, r'^xcat: .*\b%s\b' % argument):
                    common.xcat(x, y)
        joined = common.xcat((B,), [B2, B])
        self.assertIsInstance(joined, tuple)
        self.assertEqual([id(a) for a in joined], [id(B), id(B2), id(B)])
        np.testing.assert_array_equal(common.xcat(B, 2 * np.ones((1, 5))), [[1] * 5, [1] * 5, [2] * 5])

    def test_a_damping_is_the_same_over_a_leading_stack(self):
        """eps of shape C beside M of shape stack+C, and a number beside any M, equal the per-element calls."""
        rng = np.random.default_rng(1)
        M, eps = rng.standard_normal((2, 3, 4, 3)), rng.uniform(0.1, 1.0, 3)
        Mp, s = linalg.damped_pseudo_inverse(M, eps)
        for i in range(2):
            for j in range(3):
                Mp1, s1 = linalg.damped_pseudo_inverse(M[i, j], eps[j])
                self.assertTrue(np.allclose(Mp[i, j], Mp1) and np.allclose(s[i, j], s1))
                self.assertTrue(np.allclose(Mp1, np.linalg.solve(M[i, j].T @ M[i, j] + eps[j] ** 2 * np.eye(3),
                                                                 M[i, j].T)))
        Mp, _ = linalg.damped_pseudo_inverse(M, 0.5)
        self.assertTrue(np.allclose(Mp[1, 2], linalg.damped_pseudo_inverse(M[1, 2], np.array(0.5))[0]))

    def test_a_damping_with_axes_of_size_1_is_the_same_along_them(self):
        """eps of shape (1,) or (2, 1) beside M of stack (2, 3): the same damping along the axis of size 1, equal to
        the per-element calls; in damped_pseudo_inverse and in filtered_reciprocal. More axes than M's stack is
        refused."""
        rng = np.random.default_rng(2)
        M = rng.standard_normal((2, 3, 4, 3))
        S = np.sort(np.abs(rng.standard_normal((2, 3, 4))), axis=-1)[..., ::-1]
        for eps in (np.array([0.7]), np.array([[0.3], [0.9]])):
            with self.subTest(eps_shape=eps.shape):
                Mp, s = linalg.damped_pseudo_inverse(M, eps)
                f = linalg.filtered_reciprocal(S, eps)
                for i in range(2):
                    for j in range(3):
                        e = np.broadcast_to(eps, (2, 3))[i, j]
                        self.assertTrue(np.allclose(Mp[i, j], linalg.damped_pseudo_inverse(M[i, j], e)[0]))
                        self.assertTrue(np.allclose(f[i, j], linalg.filtered_reciprocal(S[i, j], e)))
        with self.assertRaisesRegex(ValueError, r'^damped_pseudo_inverse: .*\beps\b'):
            linalg.damped_pseudo_inverse(M[0], np.ones((5, 3)))

    def test_a_nested_list_is_still_a_matrix(self):
        A = [[3.0, 0.0], [0.0, 2.0], [0.0, 0.0]]
        U, ss, Vt = linalg.truncated_svd(A)
        self.assertTrue(np.allclose(ss, [3.0, 2.0]))
        new_G, new_B, _ = linalg.down_svd_pair(np.ones((1, 2, 1)).tolist(), A[:2])
        self.assertEqual((new_G.shape, new_B.shape), ((1, 2, 1), (2, 2)))


if __name__ == '__main__':
    unittest.main()
