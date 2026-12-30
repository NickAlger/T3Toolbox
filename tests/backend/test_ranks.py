# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""Tests for the backend rank-policy helpers (``t3toolbox.backend.algebra.ranks``).

Focus: the Section 5.4.1 rank-continuation update ``compute_continuation_ranks`` and the
``edge_condition_numbers`` it is built on. Expected new ranks are worked by hand against
``compute_minimal_ranks`` (removal of useless rank). numpy-only: these are pure host
arithmetic on ranks (structure), never traced under jit."""
import unittest

import numpy as np

import t3toolbox.backend.algebra.ranks as ranks


class TestEdgeConditionNumbers(unittest.TestCase):
    def test_basic_ratio_and_conventions(self):
        # descending singular values per edge; boundary bonds are length-1 -> 1.0
        tucker_sv = [np.array([4.0, 2.0, 1.0]),      # kappa = 4 / 1 = 4
                     np.array([1.0])]                # single value -> 1
        tt_sv     = [np.array([1.0]),                # boundary bond -> 1
                     np.array([10.0, 0.1]),          # kappa = 100
                     np.array([5.0, 5.0]),           # kappa = 1
                     np.array([1.0])]                # boundary bond -> 1
        kappa_tucker, kappa_tt = ranks.edge_condition_numbers(tucker_sv, tt_sv)
        self.assertEqual(kappa_tucker, (4.0, 1.0))
        self.assertEqual(kappa_tt, (1.0, 100.0, 1.0, 1.0))

    def test_degenerate_edge_conventions(self):
        # all-zero edge -> 1.0 (trivial); rank-deficient edge (sigma_1>0, sigma_k~0) -> +inf
        zero_edge = np.array([0.0, 0.0])
        deficient = np.array([1.0, 0.0])
        kappa_tucker, _ = ranks.edge_condition_numbers([zero_edge, deficient], [np.array([1.0])])
        self.assertEqual(kappa_tucker[0], 1.0)
        self.assertTrue(np.isinf(kappa_tucker[1]))


class TestNumericalRank(unittest.TestCase):
    def test_the_least_rank_whose_tail_is_below_the_tolerance(self):
        """``||s[r:]|| < max(atol, rtol ||s||)`` holds at the numerical rank ``r`` and not below it."""
        s = np.array([4.0, 3.0, 0.4, 0.3, 0.01])
        for rtol, atol in ((0.09, None), (0.11, None), (None, 0.45), (None, 0.55), (0.11, 1e-3), (1e-3, 0.55)):
            tol = max((rtol or 0.0) * np.linalg.norm(s), atol or 0.0)
            expected = min(r for r in range(6) if np.linalg.norm(s[r:]) < tol)
            with self.subTest(rtol=rtol, atol=atol):
                self.assertEqual(ranks.numerical_rank(s, rtol=rtol, atol=atol), expected)

    def test_the_floor(self):
        """At least 1, also of zeros and where the tolerance is above everything; without a tolerance, all of them."""
        s = np.array([4.0, 3.0])
        self.assertEqual([ranks.numerical_rank(0 * s, rtol=0.1), ranks.numerical_rank(0 * s, atol=0.1), ranks.numerical_rank(s, atol=9.0),
                          ranks.numerical_rank(s), ranks.numerical_rank(0 * s)], [1, 1, 1, 2, 2])


class TestComputeContinuationRanks(unittest.TestCase):
    def test_selective_growth_by_conditioning(self):
        # mode 1 is ill-conditioned (kappa_max) so it is NOT grown; every other edge is far below
        # kappa_max/tau and IS grown. Large shape -> no useless-rank removal interferes.
        shape = (20, 20, 20)
        tucker_sv = [np.array([1.0, 0.9]),       # n0=2, kappa~1.11  -> grow
                     np.array([1.0, 0.001]),     # n1=2, kappa=1000  -> kappa_max, no grow
                     np.array([1.0, 0.5])]       # n2=2, kappa=2     -> grow
        tt_sv     = [np.array([1.0]),            # r0=1 boundary
                     np.array([1.0, 0.8]),       # r1=2, kappa=1.25  -> grow
                     np.array([1.0, 0.4]),       # r2=2, kappa=2.5   -> grow
                     np.array([1.0])]            # r3=1 boundary
        new_tucker, new_tt = ranks.compute_continuation_ranks(shape, tucker_sv, tt_sv, tau=10.0)
        self.assertEqual(new_tucker, (3, 2, 3))      # boundary bonds untouched, ill edge frozen
        self.assertEqual(new_tt, (1, 3, 3, 1))

    def test_a_boundary_leg_is_not_compared_with(self):
        """A leg never grows, so its conditioning says nothing about which edges should: the ranks are those of the same T3 with legs that are well
        conditioned. An interior edge that is stiff beside the others is held."""
        shape = (20, 20, 20)
        tucker_sv = [np.array([1.0, 0.005]), np.array([1.0, 0.5]), np.array([1.0, 0.5])]            # kappa 200, 2, 2
        inner = [np.array([1.0, 0.004]), np.array([1.0, 0.4])]                                      # kappa 250, 2.5
        for leg in ([1.0, 0.9], [1.0, 1e-4], [1.0, 1e-9], [1.0, 0.0]):
            for left, right in ((leg, [1.0]), ([1.0], leg), (leg, leg)):
                with self.subTest(left=left, right=right):
                    tt_sv = [np.array(left), *inner, np.array(right)]
                    got = ranks.compute_continuation_ranks(shape, tucker_sv, tt_sv, tau=10.0)
                    self.assertEqual(got, ((2, 3, 3), (len(left), 2, 3, len(right))))
                    one = ranks.compute_continuation_ranks(shape, tucker_sv, tt_sv, tau=10.0, max_grow=1)
                    self.assertEqual(sum(one[0]) + sum(one[1]), sum(len(s) for s in tucker_sv + tt_sv) + 1)

    def test_the_boundary_legs_are_not_compared(self):
        """The legs belong to the environment: whatever their spectra, the proposal for the other edges is the same, and the legs keep their sizes."""
        tucker = [np.array([3.0, 1.0]), np.array([5.0, 2.0, 0.5]), np.array([2.0, 1.5])]
        inner = [np.array([4.0, 1.0]), np.array([6.0, 0.2])]
        proposals = set()
        for left, right in [(np.ones(3), np.ones(2)), (np.array([1.0, 1e-20, 0.0]), np.array([7.0, 0.0])), (np.array([1e9, 1.0, 1e-9]), np.array([1.0, 1e-30]))]:
            n, r = ranks.compute_continuation_ranks((6, 7, 5), tucker, [left, *inner, right])
            self.assertEqual((r[0], r[-1]), (3, 2))
            proposals.add((tuple(n), tuple(r)))
        self.assertEqual(len(proposals), 1)

    def test_a_zero_singular_value_makes_the_worst_edge(self):
        """An infinite condition number is the largest, as a huge one is: every other edge grows, also the one of condition number 40, which is the worst of
        those that are finite."""
        shape = (20, 20, 20)
        for last in (0.0, 1e-34):
            for edge in range(5):                                              # the three Tucker edges and the two inner bonds
                sv = [np.array([1.0, 0.5]) for _ in range(5)]
                sv[edge], sv[(edge + 1) % 5] = np.array([1.0, last]), np.array([1.0, 1 / 40])
                expected = [3] * 5
                expected[edge] = 2
                with self.subTest(last=last, edge=edge):
                    got = ranks.compute_continuation_ranks(shape, sv[:3], [np.ones(1), *sv[3:], np.ones(1)], tau=10.0)
                    self.assertEqual(got, ranks.compute_minimal_ranks(shape, tuple(expected[:3]), (1, *expected[3:], 1)))

    def test_a_start_at_ranks_that_are_not_minimal(self):
        """Tucker rank 2 between two bonds of rank 1 is a rank that no tensor can use, so the start is all ones, where every edge grows."""
        one = np.array([1.0])
        for max_grow in (None, 1):
            with self.subTest(max_grow=max_grow):
                got = ranks.compute_continuation_ranks((20, 20, 20), [one, np.array([1.0, 0.1]), one], [one] * 4, tau=1.0, max_grow=max_grow)
                self.assertEqual(got, ((2, 2, 2), (1, 2, 2, 1)))

    def test_n_chunk(self):
        shape = (20, 20, 20)
        tucker_sv = [np.array([1.0, 0.9]), np.array([1.0, 0.001]), np.array([1.0, 0.5])]
        tt_sv     = [np.array([1.0]), np.array([1.0, 0.8]), np.array([1.0, 0.4]), np.array([1.0])]
        new_tucker, new_tt = ranks.compute_continuation_ranks(shape, tucker_sv, tt_sv, tau=10.0, n_chunk=2)
        self.assertEqual(new_tucker, (4, 2, 4))
        self.assertEqual(new_tt, (1, 4, 4, 1))

    def test_uniform_bump_fallback(self):
        # all edges equally conditioned -> nothing passes kappa < kappa_max/tau -> bump every rank,
        # then re-clean. From all-rank-1 this is how continuation gets off the ground.
        shape = (20, 20, 20)
        tucker_sv = [np.array([2.0]), np.array([2.0]), np.array([2.0])]      # all n=1, kappa=1
        tt_sv     = [np.array([1.0]), np.array([1.5]), np.array([1.5]), np.array([1.0])]  # all r=1, kappa=1
        new_tucker, new_tt = ranks.compute_continuation_ranks(shape, tucker_sv, tt_sv, tau=10.0)
        self.assertEqual(new_tucker, (2, 2, 2))
        self.assertEqual(new_tt, (1, 2, 2, 1))

    def test_fallback_from_zero_tensor(self):
        # the zero tensor's edges are all-zero -> kappa=1 everywhere -> uniform-bump fallback (no nan)
        shape = (20, 20, 20)
        z = [np.array([0.0]), np.array([0.0]), np.array([0.0])]
        zt = [np.array([0.0]), np.array([0.0]), np.array([0.0]), np.array([0.0])]
        new_tucker, new_tt = ranks.compute_continuation_ranks(shape, z, zt, tau=10.0)
        self.assertEqual(new_tucker, (2, 2, 2))
        self.assertEqual(new_tt, (1, 2, 2, 1))

    def test_useless_rank_removal_clamps_proposed_growth(self):
        # mode 0 is ill-conditioned (frozen at n0=2); bond 1 is well-conditioned and proposed to grow
        # to 3, but useless-rank removal clamps it back to 2 (a bond cannot exceed r0*n0 = 1*2). Other
        # well-conditioned edges (mode1, mode2, bond2) still grow -> new != old, no fallback.
        shape = (20, 20, 20)
        tucker_sv = [np.array([1.0, 1e-4]),      # n0=2, kappa=1e4 -> kappa_max, frozen
                     np.array([1.0, 0.99]),      # n1=2 -> grow
                     np.array([1.0, 0.99])]      # n2=2 -> grow
        tt_sv     = [np.array([1.0]),            # r0=1 boundary
                     np.array([1.0, 0.99]),      # r1=2 -> proposed 3, clamped back to 2
                     np.array([1.0, 0.99]),      # r2=2 -> grow to 3
                     np.array([1.0])]            # r3=1 boundary
        new_tucker, new_tt = ranks.compute_continuation_ranks(shape, tucker_sv, tt_sv, tau=10.0)
        self.assertEqual(new_tucker, (2, 3, 3))
        self.assertEqual(new_tt, (1, 2, 3, 1))
        # the result is, by construction (compute_minimal_ranks), structurally minimal
        cleaned = ranks.compute_minimal_ranks(shape, new_tucker, new_tt)
        self.assertEqual((tuple(cleaned[0]), tuple(cleaned[1])), (new_tucker, new_tt))

    def test_already_maximal_returns_unchanged(self):
        # a structure already at the shape's caps cannot grow: both the rule and the fallback clamp
        # back, so the function returns it unchanged (the caller's termination test then stops).
        shape = (2, 2, 2)
        tucker_sv = [np.array([1.0, 0.9]), np.array([1.0, 0.9]), np.array([1.0, 0.9])]  # n=2 = cap
        tt_sv     = [np.array([1.0]), np.array([1.0, 0.9]), np.array([1.0, 0.9]), np.array([1.0])]
        new_tucker, new_tt = ranks.compute_continuation_ranks(shape, tucker_sv, tt_sv, tau=10.0)
        self.assertEqual(new_tucker, (2, 2, 2))
        self.assertEqual(new_tt, (1, 2, 2, 1))

    def test_per_edge_guard_freezes_extremely_ill_conditioned_edge(self):
        # mode 0 is catastrophic (kappa_max=1e20 -> threshold 1e19), so the relative rule alone would
        # OK growing mode 1 (kappa 1e15 < 1e19). The absolute guard (1e12) freezes mode 1 anyway. The
        # genuinely well-conditioned mode 2 / bond 2 still grow.
        shape = (20, 20, 20)
        tucker_sv = [np.array([1.0, 1e-20]),     # n0=2, kappa=1e20  -> frozen (kappa_max)
                     np.array([1.0, 1e-15]),     # n1=2, kappa=1e15  -> below threshold but >= guard -> frozen
                     np.array([1.0, 0.5])]       # n2=2, kappa=2     -> grow
        tt_sv     = [np.array([1.0]),
                     np.array([1.0, 1e-15]),     # r1=2, kappa=1e15  -> frozen by guard
                     np.array([1.0, 0.5]),       # r2=2, kappa=2     -> grow
                     np.array([1.0])]
        new_tucker, new_tt = ranks.compute_continuation_ranks(shape, tucker_sv, tt_sv, tau=10.0)
        self.assertEqual(new_tucker, (2, 2, 3))      # mode 1 held at 2 by the guard
        self.assertEqual(new_tt, (1, 2, 3, 1))
        # raising the guard above 1e15 lets the relative rule grow mode 1 / bond 1 again
        nt2, ntt2 = ranks.compute_continuation_ranks(shape, tucker_sv, tt_sv, tau=10.0, kappa_guard=1e16)
        self.assertEqual(nt2, (2, 3, 3))
        self.assertEqual(ntt2, (1, 2, 3, 1))

    def test_global_guard_stops_when_all_edges_too_ill_conditioned(self):
        # every internal edge is extremely ill conditioned (kappa 1e15 >= guard 1e12): the relative rule
        # grows nothing and the fallback bumps nothing -> ranks unchanged -> caller stops. With a guard
        # above 1e15 the (comparably conditioned) edges instead trigger the uniform-bump fallback.
        shape = (20, 20, 20)
        tucker_sv = [np.array([1.0, 1e-15]), np.array([1.0, 1e-15]), np.array([1.0, 1e-15])]
        tt_sv     = [np.array([1.0]), np.array([1.0, 1e-15]), np.array([1.0, 1e-15]), np.array([1.0])]
        stopped = ranks.compute_continuation_ranks(shape, tucker_sv, tt_sv, tau=10.0)
        self.assertEqual(stopped, ((2, 2, 2), (1, 2, 2, 1)))           # unchanged -> stop
        grown = ranks.compute_continuation_ranks(shape, tucker_sv, tt_sv, tau=10.0, kappa_guard=1e16)
        self.assertEqual(grown, ((3, 3, 3), (1, 3, 3, 1)))             # guard lifted -> fallback bumps all

    def _sv(self, kappa, k):
        # k descending singular values with condition number sigma_1/sigma_k = kappa (k>=1 -> 1.0)
        return np.linspace(1.0, 1.0 / kappa, k)

    def test_max_grow_one_grows_single_best_conditioned_edge(self):
        # current ranks tucker (3,4,4,3), tt (1,3,4,3,1): the single-edge-growable interior edges are
        # n1, n2, r2 (the outer ones are structurally capped). mode 0 is the worst edge (frozen).
        shape = (20, 20, 20, 20)
        tucker_sv = [self._sv(1000., 3), self._sv(2.0, 4), self._sv(3.0, 4), self._sv(5.0, 3)]
        tt_sv     = [self._sv(1., 1), self._sv(4.0, 3), self._sv(2.5, 4), self._sv(5.0, 3), self._sv(1., 1)]
        full = ranks.compute_continuation_ranks(shape, tucker_sv, tt_sv, tau=10.0)
        one  = ranks.compute_continuation_ranks(shape, tucker_sv, tt_sv, tau=10.0, max_grow=1)
        # max_grow=1 grows exactly the best-conditioned growable edge: n1 (kappa 2.0)
        self.assertEqual(one, ((3, 5, 4, 3), (1, 3, 4, 3, 1)))
        # the uncapped rule grows several edges -> strictly more than the one-at-a-time result
        self.assertNotEqual(full, one)
        self.assertGreater(sum(full[0]) + sum(full[1]), sum(one[0]) + sum(one[1]))

    def test_max_grow_skips_structurally_capped_edge(self):
        # bond 1 has the smallest condition number but is structurally capped (r1 <= r0*n0 = 3); the
        # greedy must skip it and grow the next-best growable edge, n1 (kappa 2.0).
        shape = (20, 20, 20, 20)
        tucker_sv = [self._sv(1000., 3), self._sv(2.0, 4), self._sv(3.0, 4), self._sv(5.0, 3)]
        tt_sv     = [self._sv(1., 1), self._sv(1.5, 3), self._sv(2.5, 4), self._sv(5.0, 3), self._sv(1., 1)]
        one = ranks.compute_continuation_ranks(shape, tucker_sv, tt_sv, tau=10.0, max_grow=1)
        self.assertEqual(one, ((3, 5, 4, 3), (1, 3, 4, 3, 1)))   # grew n1, not the capped bond 1

    def test_max_grow_two_grows_two_edges(self):
        shape = (20, 20, 20, 20)
        tucker_sv = [self._sv(1000., 3), self._sv(2.0, 4), self._sv(3.0, 4), self._sv(5.0, 3)]
        tt_sv     = [self._sv(1., 1), self._sv(4.0, 3), self._sv(2.5, 4), self._sv(5.0, 3), self._sv(1., 1)]
        two = ranks.compute_continuation_ranks(shape, tucker_sv, tt_sv, tau=10.0, max_grow=2)
        self.assertEqual(two, ((3, 5, 4, 3), (1, 3, 5, 3, 1)))   # grew n1 (kappa 2.0) and r2 (kappa 2.5)

    def test_max_grow_fallback_uniform_escapes_degenerate_start(self):
        # from all-ones no SINGLE edge can grow, so the (uncapped) uniform-bump fallback fires even with
        # max_grow=1 -- otherwise one-at-a-time continuation could never get off the ground.
        shape = (20, 20, 20)
        z  = [self._sv(1., 1), self._sv(1., 1), self._sv(1., 1)]
        zt = [self._sv(1., 1), self._sv(1., 1), self._sv(1., 1), self._sv(1., 1)]
        got = ranks.compute_continuation_ranks(shape, z, zt, tau=1.0, max_grow=1)
        self.assertEqual(got, ((2, 2, 2), (1, 2, 2, 1)))

    def test_all_rank_deficient_stops(self):
        # every edge rank-deficient (kappa = +inf): nothing is below the guard -> ranks unchanged -> stop
        # (the guard prevents the slice-1 behavior of uniformly inflating an already-degenerate tensor).
        shape = (20, 20, 20)
        tucker_sv = [np.array([1.0, 0.0]), np.array([1.0, 0.0]), np.array([1.0, 0.0])]
        tt_sv     = [np.array([1.0]), np.array([1.0, 0.0]), np.array([1.0, 0.0]), np.array([1.0])]
        stopped = ranks.compute_continuation_ranks(shape, tucker_sv, tt_sv, tau=10.0)
        self.assertEqual(stopped, ((2, 2, 2), (1, 2, 2, 1)))


class TestSharedMinimalRanks(unittest.TestCase):
    """Shared (tied-Tucker-factor) minimal ranks: the group ceiling
    ``n_g <= min(N_g, sum_{i in g} min(N_g, rL_i*rR_i))``. Hand-worked cases here; every structure is
    ALSO cross-validated against the dense edge-cut ranks of a random tied T3 in
    tests/test_sharing.py (this file stays pure host arithmetic on ranks)."""

    def test_group_ceiling_keeps_rank_the_per_mode_reduction_clips(self):
        # group {0,1}: per-mode ceiling at mode 0 is rL*rR = 1*2 = 2 < 4, but the ceilings ADD across
        # the group: min(6, min(6,2) + min(6,4)) = 6 >= 4, so the shared rank 4 survives. The unshared
        # reduction clips mode 0 to 2 (and thereby UNTIES the group); mode 2's singleton cap 3 -> 2.
        self.assertEqual(ranks.compute_minimal_ranks((6, 6, 4), (4, 4, 3), (1, 2, 2, 1)),
                         ((2, 4, 2), (1, 2, 2, 1)))
        self.assertEqual(ranks.compute_minimal_ranks((6, 6, 4), (4, 4, 3), (1, 2, 2, 1),
                                                     sharing=(0, 0, 1)),
                         ((4, 4, 2), (1, 2, 2, 1)))

    def test_group_ceiling_sum_binds(self):
        # here the SUM binds before the mode size: min(9, min(9,2) + min(9,4)) = 6 < 9, so n_g: 7 -> 6
        self.assertEqual(ranks.compute_minimal_ranks((9, 9, 4), (7, 7, 2), (1, 2, 2, 1),
                                                     sharing=(0, 0, 1)),
                         ((6, 6, 2), (1, 2, 2, 1)))

    def test_all_modes_one_group(self):
        # ceiling min(7, min(7,2)+min(7,4)+min(7,2)) = 7: nothing clips even though every per-mode
        # ceiling (2, 4, 2) is far below 7
        self.assertEqual(ranks.compute_minimal_ranks((7, 7, 7), (7, 7, 7), (1, 2, 2, 1),
                                                     sharing=(0, 0, 0)),
                         ((7, 7, 7), (1, 2, 2, 1)))

    def test_non_adjacent_group_with_tt_reduction(self):
        # TT proposals 6 reduce (r1 <= n0*r0 = 2, r2 <= n2*r3 = 2); the non-adjacent group {0,2}
        # keeps n_g = 2 (ceiling min(5, 2+2) = 4 >= 2)
        self.assertEqual(ranks.compute_minimal_ranks((5, 4, 5), (2, 3, 2), (1, 6, 6, 1),
                                                     sharing=(0, 1, 0)),
                         ((2, 3, 2), (1, 2, 2, 1)))

    def test_mode_size_cap_applies_group_wide(self):
        # proposal n_g = 5 = N_g at the group, 4 > 3 = rL*rR at the trailing singleton
        self.assertEqual(ranks.compute_minimal_ranks((5, 5, 4), (5, 5, 4), (1, 3, 3, 1),
                                                     sharing=(0, 0, 1)),
                         ((5, 5, 3), (1, 3, 3, 1)))

    def test_a_group_loses_a_rank_to_a_bond_between_its_modes(self):
        # the left-to-right phase lowers bond 2 from 5 to 1*2 after mode 0 was visited: the three tied modes then have
        # 1 + 2 + 1 = 4 columns together, one short of the rank 5 of their factor
        self.assertEqual(ranks.compute_minimal_ranks((5, 6, 5, 5), (5, 2, 5, 5), (1, 1, 5, 1, 1),
                                                     sharing=('a', 'b', 'a', 'a')),
                         ((4, 2, 4, 4), (1, 1, 2, 1, 1)))

    def test_none_and_all_singletons_match_unshared_exactly(self):
        rng = np.random.default_rng(0)
        for trial in range(50):
            d = int(rng.integers(2, 6))
            shape = tuple(int(v) for v in rng.integers(2, 7, size=d))
            tucker = tuple(int(v) for v in rng.integers(1, 9, size=d))
            tt = (1,) + tuple(int(v) for v in rng.integers(1, 9, size=d - 1)) + (1,)
            with self.subTest(shape=shape, tucker=tucker, tt=tt):
                unshared = ranks.compute_minimal_ranks(shape, tucker, tt)
                singletons = ranks.compute_minimal_ranks(shape, tucker, tt,
                                                         sharing=tuple(range(d)))
                self.assertEqual(unshared, singletons)

    def test_single_pass_is_idempotent(self):
        # the single-pass theorem is sensitive to the phase ordering -- assert empirically that a
        # second pass changes nothing, over random proposals x random partitions
        rng = np.random.default_rng(0)
        for trial in range(200):
            d = int(rng.integers(2, 6))
            labels = tuple(int(v) for v in rng.integers(0, min(d, 3), size=d))
            label_size = {lab: int(rng.integers(2, 7)) for lab in set(labels)}
            shape = tuple(label_size[lab] for lab in labels)
            tucker = [0] * d
            for lab in set(labels):
                ng = int(rng.integers(1, 9))
                for ii in range(d):
                    if labels[ii] == lab:
                        tucker[ii] = ng
            tucker = tuple(tucker)
            tt = (1,) + tuple(int(v) for v in rng.integers(1, 9, size=d - 1)) + (1,)
            with self.subTest(shape=shape, tucker=tucker, tt=tt, labels=labels):
                n1, r1 = ranks.compute_minimal_ranks(shape, tucker, tt, sharing=labels)
                n2, r2 = ranks.compute_minimal_ranks(shape, n1, r1, sharing=labels)
                self.assertEqual((n1, r1), (n2, r2))

    def test_unequal_ranks_within_group_raise(self):
        # isolated rejection: equal mode sizes (validate_sharing passes), valid lengths -- ONLY the
        # within-group rank equality fails
        with self.assertRaises(ValueError):
            ranks.compute_minimal_ranks((6, 6, 4), (4, 3, 2), (1, 2, 2, 1), sharing=(0, 0, 1))

    def test_stacked_array_mode_matches_per_element(self):
        # array input with a stack axis: per-element results equal the sequence-mode calls
        shape = (6, 6, 4)
        tucker = np.array([[4, 3], [4, 3], [3, 2]])          # (d,) + stack (2,)
        tt = np.array([[1, 1], [2, 2], [2, 2], [1, 1]])      # (d+1,) + stack (2,)
        n_arr, r_arr = ranks.compute_minimal_ranks(shape, tucker, tt, sharing=(0, 0, 1))
        self.assertEqual(n_arr.shape, (3, 2))
        self.assertEqual(r_arr.shape, (4, 2))
        for kk in range(2):
            n_seq, r_seq = ranks.compute_minimal_ranks(
                shape, tuple(int(v) for v in tucker[:, kk]), tuple(int(v) for v in tt[:, kk]),
                sharing=(0, 0, 1))
            self.assertEqual(tuple(int(v) for v in n_arr[:, kk]), n_seq)
            self.assertEqual(tuple(int(v) for v in r_arr[:, kk]), r_seq)


class TestSharedContinuationRanks(unittest.TestCase):
    """Shared rank continuation: a sharing group's Tucker edges are ONE edge (one kappa_g in the pool,
    one growth decision group-wide, one max_grow candidate), and useless-rank removal is the shared
    one. Group modes must carry the IDENTICAL spectrum (the grouped t3svd assigns one s_g array per
    group)."""

    def _sv(self, kappa, k):
        # k descending singular values with condition number sigma_1/sigma_k = kappa (k>=1 -> 1.0)
        return np.linspace(1.0, 1.0 / kappa, k)

    def test_group_grows_group_wide(self):
        # the group (kappa_g=2) and mode 2 / bond 2 are well below the worst edge (bond 1, kappa=1000)
        # -> the group grows on BOTH its modes; the ill bond is frozen
        shape = (20, 20, 20)
        s_g = self._sv(2.0, 2)
        tucker_sv = [s_g, s_g, self._sv(3.0, 2)]
        tt_sv     = [self._sv(1., 1), self._sv(1000., 2), self._sv(2.5, 2), self._sv(1., 1)]
        got = ranks.compute_continuation_ranks(shape, tucker_sv, tt_sv, tau=10.0, sharing=(0, 0, 1))
        self.assertEqual(got, ((3, 3, 3), (1, 2, 3, 1)))

    def test_group_is_kappa_max_and_freezes(self):
        # the group's kappa_g=1000 is the worst edge -> the group holds on BOTH modes while the others
        # grow. Bond 1's proposed growth is then clipped by the shared removal (r1 <= r0*n0 = 2, with
        # the frozen group holding n0 = 2).
        shape = (20, 20, 20)
        s_g = self._sv(1000., 2)
        tucker_sv = [s_g, s_g, self._sv(2.0, 2)]
        tt_sv     = [self._sv(1., 1), self._sv(4.0, 2), self._sv(2.5, 2), self._sv(1., 1)]
        got = ranks.compute_continuation_ranks(shape, tucker_sv, tt_sv, tau=10.0, sharing=(0, 0, 1))
        self.assertEqual(got, ((2, 2, 3), (1, 2, 3, 1)))

    def test_kappa_guard_applies_to_kappa_g(self):
        # bond 1 is catastrophic (kappa_max=1e20 -> threshold 1e19); the group (kappa_g=1e15) passes
        # the relative rule but the absolute guard (1e12) freezes it; lifting the guard grows it
        shape = (20, 20, 20)
        s_g = self._sv(1e15, 2)
        tucker_sv = [s_g, s_g, self._sv(2.0, 2)]
        tt_sv     = [self._sv(1., 1), self._sv(1e20, 2), self._sv(2.5, 2), self._sv(1., 1)]
        held = ranks.compute_continuation_ranks(shape, tucker_sv, tt_sv, tau=10.0, sharing=(0, 0, 1))
        self.assertEqual(held, ((2, 2, 3), (1, 2, 3, 1)))
        grown = ranks.compute_continuation_ranks(shape, tucker_sv, tt_sv, tau=10.0,
                                                 kappa_guard=1e16, sharing=(0, 0, 1))
        self.assertEqual(grown, ((3, 3, 3), (1, 2, 3, 1)))

    def test_max_grow_counts_group_as_one_candidate(self):
        # the group is the single best-conditioned edge (kappa_g=1.5): max_grow=1 grows BOTH group
        # modes and nothing else -- the group is one candidate, not two
        shape = (20, 20, 20)
        s_g = self._sv(1.5, 2)
        tucker_sv = [s_g, s_g, self._sv(5.0, 2)]
        tt_sv     = [self._sv(1., 1), self._sv(4.0, 2), self._sv(6.0, 2), self._sv(1., 1)]
        got = ranks.compute_continuation_ranks(shape, tucker_sv, tt_sv, tau=1.0, max_grow=1,
                                               sharing=(0, 0, 1))
        self.assertEqual(got, ((3, 3, 2), (1, 2, 2, 1)))

    def test_max_grow_skips_structurally_capped_group(self):
        # the (non-adjacent) group {0,2} has the smallest kappa but sits at its mode-size cap
        # (n_g = 3 = N_g): the greedy must skip it -- trialing the group-wide increment and having the
        # SHARED removal clip it back -- and grow the next-best edge, the middle singleton mode
        shape = (3, 20, 3)
        s_g = self._sv(1.5, 3)
        tucker_sv = [s_g, self._sv(2.0, 4), s_g]
        tt_sv     = [self._sv(1., 1), self._sv(3.0, 3), self._sv(4.0, 3), self._sv(1., 1)]
        got = ranks.compute_continuation_ranks(shape, tucker_sv, tt_sv, tau=1.0, max_grow=1,
                                               sharing=(0, 1, 0))
        self.assertEqual(got, ((3, 5, 3), (1, 3, 3, 1)))

    def test_uniform_bump_fallback_bumps_group_once(self):
        # all edges comparably conditioned -> nothing passes the relative rule -> the fallback bumps
        # every edge by n_chunk; the group modes bump TOGETHER (once each, staying tied)
        shape = (20, 20, 20)
        s_g = self._sv(1.1, 2)
        tucker_sv = [s_g, s_g, self._sv(1.2, 2)]
        tt_sv     = [self._sv(1., 1), self._sv(1.3, 2), self._sv(1.25, 2), self._sv(1., 1)]
        got = ranks.compute_continuation_ranks(shape, tucker_sv, tt_sv, tau=10.0, sharing=(0, 0, 1))
        self.assertEqual(got, ((3, 3, 3), (1, 3, 3, 1)))

    def test_unequal_group_spectra_raise(self):
        # isolated rejection: same lengths and a valid partition -- ONLY the within-group spectrum
        # identity fails (a shared group has ONE spectrum s_g)
        shape = (20, 20, 20)
        tucker_sv = [self._sv(2.0, 2), self._sv(2.5, 2), self._sv(3.0, 2)]
        tt_sv     = [self._sv(1., 1), self._sv(4.0, 2), self._sv(2.5, 2), self._sv(1., 1)]
        with self.assertRaises(ValueError):
            ranks.compute_continuation_ranks(shape, tucker_sv, tt_sv, sharing=(0, 0, 1))

    def test_all_singletons_match_unshared_exactly(self):
        shape = (20, 20, 20)
        tucker_sv = [self._sv(2.0, 2), self._sv(1000., 2), self._sv(3.0, 2)]
        tt_sv     = [self._sv(1., 1), self._sv(4.0, 2), self._sv(2.5, 2), self._sv(1., 1)]
        for kwargs in [dict(tau=10.0), dict(tau=1.5, n_chunk=2), dict(tau=1.0, max_grow=1)]:
            with self.subTest(**kwargs):
                self.assertEqual(
                    ranks.compute_continuation_ranks(shape, tucker_sv, tt_sv, **kwargs),
                    ranks.compute_continuation_ranks(shape, tucker_sv, tt_sv,
                                                     sharing=(0, 1, 2), **kwargs))


class TestSharedManifoldDim(unittest.TestCase):
    """Shared manifold dimension: shared minimal reduction first, TT term unchanged, ONE Stiefel term
    per group. Hand-worked here; validated against dense tied-tangent ranks in tests/test_sharing.py."""

    def test_hand_worked_all_modes_one_group(self):
        # (5,5,5), n=(3,3,3), r=(1,3,3,1), already minimal (shared and unshared):
        # TT term = 1*3*3 + 3*3*3 + 3*3*1 - (3^2 + 3^2) = 45 - 18 = 27
        # Stiefel: unshared 3 * [3*(5-3)] = 18 -> 45; shared ONE term 3*(5-3) = 6 -> 33
        self.assertEqual(ranks.compute_manifold_dim((5, 5, 5), (3, 3, 3), (1, 3, 3, 1)), 45)
        self.assertEqual(ranks.compute_manifold_dim((5, 5, 5), (3, 3, 3), (1, 3, 3, 1),
                                                    sharing=(0, 0, 0)), 33)

    def test_group_ceiling_case_needs_the_shared_reduction(self):
        # n=(4,4,2) is shared-minimal but NOT unshared-minimal (mode 0 clips to 2): the unshared
        # formula applied to this shared structure miscounts (36), the shared one is exact (32 --
        # validated against the dense tied-tangent rank in test_sharing.py):
        # TT term = 1*4*2 + 2*4*2 + 2*2*1 - (2^2 + 2^2) = 28 - 8 = 20
        # Stiefel = 4*(6-4) [group] + 2*(4-2) [singleton] = 12 -> 32
        self.assertEqual(ranks.compute_manifold_dim((6, 6, 4), (4, 4, 2), (1, 2, 2, 1),
                                                    sharing=(0, 0, 1)), 32)
        self.assertEqual(ranks.compute_manifold_dim((6, 6, 4), (4, 4, 2), (1, 2, 2, 1)), 36)

    def test_sharing_none_and_singletons_agree(self):
        s = ((15, 16, 13), (9, 10, 8), (1, 7, 6, 1))
        self.assertEqual(ranks.compute_manifold_dim(*s), 578)                       # the known value
        self.assertEqual(ranks.compute_manifold_dim(*s, sharing=(0, 1, 2)), 578)


class TestSharedFrameHasMinimalRanks(unittest.TestCase):
    def test_shared_vs_unshared_verdicts(self):
        # (4,4,2)/(1,2,2,1) on (6,6,4): shared-minimal for the group {0,1} but NOT unshared-minimal
        shape, n, r = (6, 6, 4), (4, 4, 2), (1, 2, 2, 1)
        args = (shape,) + tuple(ranks.compute_orthogonal_representation_ranks(shape, n, r))      # those of a real frame
        self.assertEqual(args[2], (2, 4, 2))                      # mode 0 alone fills 1 * 2 of the shared rank 4
        self.assertFalse(ranks.frame_has_minimal_ranks(*args))
        self.assertTrue(ranks.frame_has_minimal_ranks(*args, sharing=(0, 0, 1)))

    def test_untied_ranks_are_not_shared_minimal(self):
        # unshared-minimal ranks whose group entries differ: fine unshared, False (not an error) shared
        args = ((6, 6, 4), (2, 4, 2), (2, 4, 2), (1, 2, 2, 1), (1, 2, 2, 1))
        self.assertTrue(ranks.frame_has_minimal_ranks(*args))
        self.assertFalse(ranks.frame_has_minimal_ranks(*args, sharing=(0, 0, 1)))

    def test_stores_are_named_by_side(self):
        """The rank keywords that kept their spelling in 2026.5.0 (plan section 5.2), passed by keyword from the
        physical frames: down = the Tucker factors' rows, up = the TT-shaped cores' middle legs. A frame whose stores
        all differ is not minimal; a minimal one is. (The verdict is symmetric in down/up; the keywords are pinned.)"""
        import t3toolbox.tangent_vectors as bvf
        import t3toolbox.tucker_tensor_train as t3
        np.random.seed(0)
        for structure, minimal in ((((5, 6, 7), (3, 6, 2), (1, 2, 5, 1)), False),
                                   (((5, 6, 7), (3, 5, 3), (1, 3, 3, 1)), True)):
            F = bvf.t3_orthogonal_representations(t3.TuckerTensorTrain.randn(*structure)).frame
            stores = dict(down_ranks=tuple(c.shape[0] for c in F.data[0]),
                          up_ranks=tuple(c.shape[1] for c in F.data[1]),
                          left_ranks=tuple(c.shape[0] for c in F.data[2]) + (1,),
                          right_ranks=(1,) + tuple(c.shape[2] for c in F.data[3]))
            with self.subTest(structure=structure):
                self.assertEqual(stores['down_ranks'], structure[1])            # the Tucker ranks
                self.assertEqual(ranks.frame_has_minimal_ranks(structure[0], **stores), minimal)
                self.assertEqual(ranks.compute_orthogonal_representation_ranks(*structure),
                                 tuple(stores[k] for k in ('down_ranks', 'up_ranks', 'left_ranks', 'right_ranks')))



class TestOrthogonalRepresentationRanks(unittest.TestCase):
    """Review 2026-08-22 (S1a): the recurrence must reproduce the ranks the sweep actually produces, on
    NON-minimal structures too (the old right-then-left order agreed only on minimal ones, and the uniform
    frame masks built from it were too small)."""

    @staticmethod
    def _actual(x):
        import t3toolbox.tangent_vectors as fvf
        fr = fvf.t3_orthogonal_representations(x).frame
        down = tuple(D.shape[-2] for D in fr.down_tucker_cores)
        up = tuple(U.shape[-2] for U in fr.up_tt_cores)
        left = tuple(L.shape[-3] for L in fr.left_tt_cores) + (fr.left_tt_cores[-1].shape[-1],)
        right = tuple(R.shape[-3] for R in fr.right_tt_cores) + (fr.right_tt_cores[-1].shape[-1],)
        return down, up, left, right

    def test_matches_the_sweep_on_random_structures(self):
        import t3toolbox.tucker_tensor_train as t3
        rng = np.random.default_rng(0)
        cases = [((5, 5, 5), (2, 2, 2), (1, 4, 4, 1)), ((5, 7, 6), (2, 3, 2), (1, 2, 3, 1)),
                 ((13, 14, 15, 16), (4, 5, 6, 7), (1, 4, 99, 7, 1))]
        for _ in range(120):
            d = int(rng.integers(1, 5))
            shape = tuple(int(v) for v in rng.integers(2, 7, size=d))
            tk = tuple(int(v) for v in rng.integers(1, 7, size=d))
            tt = (1,) + tuple(int(v) for v in rng.integers(1, 9, size=d - 1)) + (1,)
            cases.append((shape, tk, tt))
        for shape, tk, tt in cases:
            with self.subTest(shape=shape, tucker=tk, tt=tt):
                x = t3.TuckerTensorTrain.randn(shape, tk, tt)
                self.assertEqual(ranks.compute_orthogonal_representation_ranks(shape, tk, tt), self._actual(x))

    def test_stacked_rank_arrays(self):
        # (d,)+stack int arrays in, (d,)+stack arrays out, equal to the per-element sequence answer
        shape = (5, 7, 6)
        tk = np.array([[2, 3], [3, 3], [2, 1]])                     # (d, C=2)
        tt = np.array([[1, 1], [2, 4], [3, 2], [1, 1]])             # (d+1, C=2)
        down, up, left, right = ranks.compute_orthogonal_representation_ranks(shape, tk, tt)
        for c in range(2):
            ref = ranks.compute_orthogonal_representation_ranks(shape, tuple(tk[:, c]), tuple(tt[:, c]))
            self.assertEqual((tuple(down[:, c]), tuple(up[:, c]), tuple(left[:, c]), tuple(right[:, c])), ref)


def random_frame_ranks(rng, shape, orthonormal, stack=()):
    """Random ranks ``D, U, L, R`` for a frame, 1 to 5; ``orthonormal``: drawn within what the cores of an orthonormal frame can fill."""
    d = len(shape)
    D, U, L, R = (rng.integers(1, 6, (edges,) + stack) for edges in (d, d, d + 1, d + 1))
    if orthonormal:
        for i in range(d):
            D[i] = rng.integers(1, np.minimum(D[i], shape[i]) + 1)
        for i in range(d):
            L[i + 1] = rng.integers(1, np.minimum(L[i + 1], L[i] * D[i]) + 1)
        for i in reversed(range(d)):
            R[i] = rng.integers(1, np.minimum(R[i], D[i] * R[i + 1]) + 1)
        for i in range(d):
            U[i] = rng.integers(1, np.minimum(U[i], L[i] * R[i + 1]) + 1)
    return D, U, L, R


def as_tuples(family_of_ranks):
    return tuple(tuple(int(k) for k in family) for family in family_of_ranks)


class TestFrameRankFunctions(unittest.TestCase):
    """The ranks and the dimension that the four families of ranks of a frame give (docs/tangent_space_dimension.md): integers only. What they mean, by
    spans of dense tensors, is tested in tests/test_tangent_vectors.py and tests/uniform/test_frame_ranks.py."""
    # shape, D, U, L, R; then the dimension, the minimal ranks and the manifold dimension there, by hand
    CASES = [(((3, 4), (2, 2), (1, 2), (1, 2, 1), (1, 1, 1)), 9, ((1, 1), (1, 1, 1)), 6),
             (((4, 5, 6), (2, 3, 2), (2, 1, 2), (1, 2, 2, 1), (1, 2, 2, 1)), 26, ((2, 1, 2), (1, 2, 2, 1)), 20),
             (((6, 6, 6), (4, 4, 4), (2, 4, 2), (1, 2, 2, 1), (1, 2, 2, 1)), 40, ((2, 4, 2), (1, 2, 2, 1)), 40)]      # of a T3 with ranks to spare

    def test_by_hand(self):
        for args, dimension, minimal, of_the_manifold in self.CASES:
            with self.subTest(ranks=args):
                self.assertTrue(ranks.frame_has_orthonormal_ranks(*args))
                self.assertEqual(ranks.compute_tangent_space_dim(*args), dimension)
                self.assertEqual(ranks.compute_frame_minimal_ranks(*args), minimal)
                self.assertEqual(ranks.compute_manifold_dim(args[0], *minimal), of_the_manifold)
                self.assertEqual(ranks.frame_has_tangent_space_ranks(*args), dimension == of_the_manifold)

    def test_orthonormal_ranks(self):
        """By hand: D to the mode sizes, L from the left, R from the right, U between them; the legs 1 and 2 stay. Ranks that an orthonormal frame can
        have do not change, and the function applied twice does what it does once."""
        lowered = ((3, 2), (4, 6), (1, 3, 6), (2, 4, 2))
        self.assertEqual(ranks.compute_orthonormal_frame_ranks((3, 4), (5, 2), (4, 9), (1, 4, 9), (2, 7, 2)), lowered)
        rng = np.random.default_rng(0)
        for d in (1, 2, 3, 5):
            shape = tuple(int(N) for N in rng.integers(1, 7, d))
            can = random_frame_ranks(rng, shape, True, (200,))
            self.assertTrue(np.all(ranks.frame_has_orthonormal_ranks(shape, *can)))
            once = ranks.compute_orthonormal_frame_ranks(shape, *random_frame_ranks(rng, shape, False, (200,)))
            self.assertTrue(all(np.array_equal(a, b) for a, b in zip(once, ranks.compute_orthonormal_frame_ranks(shape, *once))))

    def test_dimension_and_minimal_ranks_at_the_frame_of_a_t3(self):
        """They are the dimension of the T3's manifold and its minimal ranks, whatever its ranks and legs, 0 included."""
        rng = np.random.default_rng(1)
        for d in (1, 2, 3, 5):
            shape = tuple(int(N) for N in rng.integers(1, 7, d))
            n, r = rng.integers(0, 8, (d, 200)), rng.integers(0, 8, (d + 1, 200))
            args = (shape,) + ranks.compute_orthogonal_representation_ranks(shape, n, r)
            np.testing.assert_array_equal(ranks.compute_tangent_space_dim(*args), ranks.compute_manifold_dim(shape, n, r))
            for a, b in zip(ranks.compute_frame_minimal_ranks(*args), ranks.compute_minimal_ranks(shape, n, r)):
                np.testing.assert_array_equal(a, b)
            self.assertTrue(np.all(ranks.frame_has_tangent_space_ranks(*args)))

    def test_the_dimension_is_at_least_that_of_the_manifold(self):
        """At ranks that an orthonormal frame can have; both occur, equal and larger."""
        rng = np.random.default_rng(2)
        for d in (1, 2, 3, 4):
            shape = tuple(int(N) for N in rng.integers(2, 7, d))
            args = (shape,) + random_frame_ranks(rng, shape, True, (1000,))
            dimension = ranks.compute_tangent_space_dim(*args)
            of_the_manifold = ranks.compute_manifold_dim(shape, *ranks.compute_frame_minimal_ranks(*args))
            self.assertTrue(np.all(dimension >= of_the_manifold))
            self.assertTrue(np.any(dimension == of_the_manifold) and np.any(dimension > of_the_manifold))
            np.testing.assert_array_equal(ranks.frame_has_tangent_space_ranks(*args), dimension == of_the_manifold)

    def test_a_stack_is_its_elements(self):
        """Arrays ``(d,) + C`` and ``(d+1,) + C`` give for each element what its tuples give."""
        rng, shape = np.random.default_rng(3), (3, 4, 5)
        D, U, L, R = random_frame_ranks(rng, shape, False, (2, 3))
        orthonormal, minimal = ranks.compute_orthonormal_frame_ranks(shape, D, U, L, R), ranks.compute_frame_minimal_ranks(shape, D, U, L, R)
        single = [f(shape, D, U, L, R) for f in (ranks.compute_tangent_space_dim, ranks.frame_has_orthonormal_ranks, ranks.frame_has_tangent_space_ranks)]
        for c in np.ndindex(2, 3):
            args = (shape,) + as_tuples(k[(slice(None),) + c] for k in (D, U, L, R))
            self.assertEqual(as_tuples(k[(slice(None),) + c] for k in orthonormal), ranks.compute_orthonormal_frame_ranks(*args))
            self.assertEqual(as_tuples(k[(slice(None),) + c] for k in minimal), ranks.compute_frame_minimal_ranks(*args))
            self.assertEqual([k[c] for k in single], [f(*args) for f in (ranks.compute_tangent_space_dim, ranks.frame_has_orthonormal_ranks,
                                                                         ranks.frame_has_tangent_space_ranks)])

    def test_sharing_is_limited_to_the_frame_of_a_t3(self):
        """A limitation. At the frame of a T3 the numbers are those of the shared reduction; ``rR[0]`` and ``rL[d]``, on no coordinate, may be anything."""
        shape, sharing = (6, 6, 4), (0, 0, 1)
        D, U, L, R = ranks.compute_orthogonal_representation_ranks(shape, (4, 4, 3), (1, 2, 2, 1))
        for args in [(D, U, L, R), (D, U, L[:-1] + (5,), (5,) + R[1:])]:
            self.assertEqual(ranks.compute_tangent_space_dim(shape, *args, sharing=sharing), 32)               # TestSharedManifoldDim
            self.assertEqual(ranks.compute_frame_minimal_ranks(shape, *args, sharing=sharing), ((4, 4, 2), (1, 2, 2, 1)))
        for args in [(D, (2, 3, 2), L, R), (D, U, (1, 1, 2, 1), R), (D, U, L, (1, 1, 2, 1)), ((7, 7, 3), U, L, R)]:        # U, L, R, D
            for f in (ranks.compute_tangent_space_dim, ranks.compute_frame_minimal_ranks):
                with self.subTest(f.__name__, ranks=args), self.assertRaises(ValueError):
                    f(shape, *args, sharing=sharing)


if __name__ == "__main__":
    unittest.main()
