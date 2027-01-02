# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""Tests for the UNIFORM weighted layer (UT3Weights + absorb / weighted_norm / weighted_inner).

The ragged weighted layer is the oracle: per docs/uniform_equivalence_contract.md, a uniform op is
correct iff ``to_ragged(op_uniform(to_uniform(x), ...)) == op_ragged(x, ...)`` on the REAL (masked)
parts -- garbage padding is don't-care. Per docs/contributor/testing_strategy.md that is necessary but
NOT sufficient (dense/ragged agreement is blind to a too-permissive mask), so each op also gets:

  1. equivalence to ragged, over structures x stacks incl. VARYING RANKS across the stack;
  2. garbage-padded-input robustness (large-FINITE garbage: the layer masks by multiply, so nan would
     poison rather than test);
  3. exact output-mask assertions, derived independently of the implementation;
  4. jax/jit dispatch (masks stay host numpy).

Numerical correctness is checked numpy-only (the backend is backend-agnostic); jax is covered by the
dispatch test at the bottom and by tests/test_dispatch.py.
"""
import unittest
import numpy as np

import t3toolbox.experimental.weights as t3w
import t3toolbox.experimental.weights_backend as t3w_backend
import t3toolbox.tucker_tensor_train as t3
import t3toolbox.uniform as ut3
import t3toolbox.backend.algebra.ut3_conversions as ut3_conversions
import t3toolbox.backend.algebra.ut3_operations as ut3_operations
import t3toolbox.backend.base.common as common

# (shape, tucker_ranks, tt_ranks)
STRUCTURES = [
    ((6, 7, 8), (2, 3, 2), (1, 2, 2, 1)),
    ((5, 6, 7, 5), (2, 3, 3, 2), (1, 2, 3, 2, 1)),
]

# (n, r) padding overrides: None = tight (padding only where ranks differ), else FORCED-LARGER so that
# every edge carries a padded region -- the case that actually exercises the mask.
PADS = [None, (5, 4)]


def rand_ragged_weights(x, rng):
    """A random ragged T3Weights fitting x. Strictly positive, so reciprocal/sqrt are well-defined on the
    REAL slots and any inf/nan can only have come from the padding."""
    return t3w.T3Weights(
        tuple(np.abs(rng.standard_normal(x.stack_shape + (n,))) + 0.5 for n in x.tucker_ranks),
        tuple(np.abs(rng.standard_normal(x.stack_shape + (r,))) + 0.5 for r in x.tt_ranks))


def to_uniform_pair(x, W, pad):
    """(x, W) -> (ux, its masks, uW) padded consistently. The weight must share the train's (n, r)."""
    ux, masks = ut3.from_t3(x) if pad is None else ut3.from_t3(x, n=pad[0], r=pad[1])
    return ux, masks, t3w.UT3Weights.from_t3weights(W, n=ux.n, r=ux.r)


def corrupt(weights, value=1e6):
    """Write large-FINITE garbage into every padded slot of a UT3Weights (the phantom-rank tripwire).
    Large-finite, not nan: the layer masks by multiplication, so nan would poison rather than test."""
    tkm, ttm = weights.masks.data
    return t3w.UT3Weights(np.where(tkm, weights.tucker_weight_supercore, value),
                          np.where(ttm, weights.tt_weight_supercore, value),
                          weights.masks)


class TestUT3WeightsConversion(unittest.TestCase):
    def test_roundtrip_and_masks(self):
        """to_uniform -> to_ragged recovers the ragged weight exactly, and the masks are the independently
        derived prefix masks (NOT read back from the implementation)."""
        rng = np.random.default_rng(0)
        for struct in STRUCTURES:
            for pad in PADS:
                with self.subTest(struct=struct, pad=pad):
                    x = t3.TuckerTensorTrain.randn(*struct)
                    W = rand_ragged_weights(x, rng)
                    ux, masks, uW = to_uniform_pair(x, W, pad)

                    back = uW.to_t3weights()
                    for fam_got, fam_ref in zip(back.data, W.data):
                        for a, b in zip(fam_got, fam_ref):
                            self.assertTrue(np.array_equal(a, b))

                    # Exact masks, derived from the STRUCTURE's ranks, not from uW.
                    n, r = ux.n, ux.r
                    want_tk = np.array([[j < k for j in range(n)] for k in struct[1]])
                    want_tt = np.array([[j < k for j in range(r)] for k in struct[2]])
                    self.assertTrue(np.array_equal(uW.masks.tucker_edge_mask, want_tk))
                    self.assertTrue(np.array_equal(uW.masks.tt_edge_mask, want_tt))
                    self.assertTrue(np.issubdtype(uW.masks.tucker_edge_mask.dtype, np.bool_))

    def test_padded_sizes_below_raise(self):
        """Padding never truncates: n or r below the largest weight length raises, backend and frontend."""
        rng = np.random.default_rng(3)
        for ss in [(), (2,)]:
            x = t3.TuckerTensorTrain.randn((6, 7, 8), (2, 3, 2), (1, 2, 2, 1), stack_shape=ss)
            W = rand_ragged_weights(x, rng)
            for size in [dict(n=2), dict(r=1)]:
                for where, convert in [('backend', lambda: t3w_backend.t3weights_to_ut3weights(W.data, **size)),
                                       ('frontend', lambda: t3w.UT3Weights.from_t3weights(W, **size))]:
                    with self.subTest(stack=ss, size=size, where=where):
                        with self.assertRaisesRegex(ValueError, 'is too small.*>='):
                            convert()

    def test_masks_are_host_numpy(self):
        """Masks are static structure and stay HOST numpy even when the supercores are jax."""
        if not common.jax_available:
            self.skipTest('jax not available')
        import jax.numpy as jnp
        rng = np.random.default_rng(1)
        x = t3.TuckerTensorTrain.randn(*STRUCTURES[0])
        W = rand_ragged_weights(x, rng)
        _, _, uW = to_uniform_pair(x, W, None)
        jW = t3w.UT3Weights(jnp.asarray(uW.tucker_weight_supercore),
                            jnp.asarray(uW.tt_weight_supercore), uW.masks)
        self.assertTrue(common.is_numpy_ndarray(jW.masks.tucker_edge_mask))
        self.assertTrue(common.is_numpy_ndarray(jW.reciprocal().masks.tt_edge_mask))

    def test_varying_ranks_across_stack(self):
        """A varying-rank stack (the determinantal variety) round-trips to a TREE of ragged weights, one
        per element, each with its own ranks."""
        rng = np.random.default_rng(2)
        xs = [t3.TuckerTensorTrain.randn((6, 7, 8), (2, 3, 2), (1, 2, 2, 1)),
              t3.TuckerTensorTrain.randn((6, 7, 8), (1, 2, 3), (1, 1, 2, 1))]
        Ws = [rand_ragged_weights(xi, rng) for xi in xs]
        uWs = [t3w.UT3Weights.from_t3weights(W, n=3, r=2) for W in Ws]
        stacked = t3w.UT3Weights(np.stack([w.tucker_weight_supercore for w in uWs], axis=1),
                                 np.stack([w.tt_weight_supercore for w in uWs], axis=1),
                                 ut3.UT3Masks(
                                     np.stack([w.masks.tucker_edge_mask for w in uWs], axis=1),
                                     np.stack([w.masks.tt_edge_mask for w in uWs], axis=1)))
        self.assertEqual(stacked.stack_shape, (2,))
        tree = stacked.to_t3weights()
        self.assertEqual(len(tree), 2)
        for got, ref in zip(tree, Ws):
            self.assertEqual(got.tucker_ranks, ref.tucker_ranks)
            for fam_got, fam_ref in zip(got.data, ref.data):
                for a, b in zip(fam_got, fam_ref):
                    self.assertTrue(np.allclose(a, b))


class TestUT3AbsorbAndNorm(unittest.TestCase):
    def test_absorb_equals_ragged(self):
        """to_ragged(absorb_u(to_uniform(x), to_uniform(W))) == absorb_ragged(x, W), on the real parts."""
        rng = np.random.default_rng(3)
        for struct in STRUCTURES:
            for pad in PADS:
                with self.subTest(struct=struct, pad=pad):
                    x = t3.TuckerTensorTrain.randn(*struct)
                    W = rand_ragged_weights(x, rng)
                    ux, masks, uW = to_uniform_pair(x, W, pad)

                    got = ut3.to_t3(t3w.ut3_absorb_weights(ux, uW, masks), masks)
                    ref = t3w.t3_absorb_weights(x, W)
                    for fam_got, fam_ref in zip(got.data, ref.data):
                        for a, b in zip(fam_got, fam_ref):
                            self.assertTrue(np.allclose(a, b, atol=1e-12))

    def test_absorb_preserves_masks_and_shape(self):
        """absorb is shape- and width-preserving, and its result is read through the input's masks."""
        rng = np.random.default_rng(4)
        x = t3.TuckerTensorTrain.randn(*STRUCTURES[0])
        ux, masks, uW = to_uniform_pair(x, rand_ragged_weights(x, rng), (5, 4))
        xw = t3w.ut3_absorb_weights(ux, uW, masks)
        self.assertEqual(xw.shape, ux.shape)
        self.assertEqual(xw.tucker_supercore.shape, ux.tucker_supercore.shape)

    def test_weighted_norm_inner_equal_ragged(self):
        """weighted_norm / weighted_inner match the ragged twins."""
        rng = np.random.default_rng(5)
        for struct in STRUCTURES:
            for pad in PADS:
                with self.subTest(struct=struct, pad=pad):
                    xA = t3.TuckerTensorTrain.randn(*struct)
                    xB = t3.TuckerTensorTrain.randn(*struct)
                    WA, WB = rand_ragged_weights(xA, rng), rand_ragged_weights(xB, rng)
                    uxA, mA, uWA = to_uniform_pair(xA, WA, pad)
                    uxB, mB, uWB = to_uniform_pair(xB, WB, pad)

                    ref_n = t3w.t3_weighted_norm(xA, WA)
                    got_n = t3w.ut3_weighted_norm(uxA, uWA, mA)
                    self.assertLess(abs(got_n - ref_n), 1e-9 * (abs(ref_n) + 1))

                    ref_i = t3w.t3_weighted_inner(xA, WA, xB, WB)
                    got_i = t3w.ut3_weighted_inner(uxA, uWA, uxB, uWB, mA, mB)
                    self.assertLess(abs(got_i - ref_i), 1e-9 * (abs(ref_i) + 1))

    def test_garbage_padding_is_inert(self):
        """The contract says padding is don't-care, so large-finite garbage in the WEIGHT's padding must
        not move any real result: absorb (on the real parts), norm, or inner."""
        rng = np.random.default_rng(6)
        for struct in STRUCTURES:
            with self.subTest(struct=struct):
                x = t3.TuckerTensorTrain.randn(*struct)
                W = rand_ragged_weights(x, rng)
                ux, masks, uW = to_uniform_pair(x, W, (5, 4))
                dirty = corrupt(uW)

                clean_cores = ut3.to_t3(t3w.ut3_absorb_weights(ux, uW, masks), masks).data
                dirty_cores = ut3.to_t3(t3w.ut3_absorb_weights(ux, dirty, masks), masks).data
                for fam_c, fam_d in zip(clean_cores, dirty_cores):
                    for a, b in zip(fam_c, fam_d):
                        self.assertTrue(np.array_equal(a, b))   # real parts: bit-identical

                self.assertLess(abs(t3w.ut3_weighted_norm(ux, dirty, masks) - t3w.ut3_weighted_norm(ux, uW, masks)),
                                1e-9 * (t3w.ut3_weighted_norm(ux, uW, masks) + 1))
                self.assertLess(abs(t3w.ut3_weighted_inner(ux, dirty, ux, dirty, masks, masks)
                                    - t3w.ut3_weighted_inner(ux, uW, ux, uW, masks, masks)),
                                1e-8 * (abs(t3w.ut3_weighted_inner(ux, uW, ux, uW, masks, masks)) + 1))


class TestUT3WeightsElementwise(unittest.TestCase):
    def test_reciprocal_sqrt_match_ragged_and_stay_finite(self):
        """reciprocal/sqrt match ragged on the real slots AND keep the padding finite. The padding guard is
        the point: a canonical weight's padding is 0, and a naive 1/w would make it inf -- which then
        poisons every masked reduction (0*inf = nan)."""
        rng = np.random.default_rng(7)
        for struct in STRUCTURES:
            with self.subTest(struct=struct):
                x = t3.TuckerTensorTrain.randn(*struct)
                W = rand_ragged_weights(x, rng)
                _, _, uW = to_uniform_pair(x, W, (5, 4))

                for name in ('reciprocal', 'sqrt'):
                    got = getattr(uW, name)()
                    ref = getattr(W, name)()
                    for fam_got, fam_ref in zip(got.to_t3weights().data, ref.data):
                        for a, b in zip(fam_got, fam_ref):
                            self.assertTrue(np.allclose(a, b))
                    self.assertTrue(np.isfinite(got.tucker_weight_supercore).all())
                    self.assertTrue(np.isfinite(got.tt_weight_supercore).all())
                    self.assertEqual(got.masks, uW.masks)          # elementwise ops preserve the masks
                    tkm, ttm = uW.masks.data                       # ...and leave canonical zero padding
                    self.assertTrue((got.tucker_weight_supercore[~tkm] == 0).all())
                    self.assertTrue((got.tt_weight_supercore[~ttm] == 0).all())

    def test_naive_reciprocal_would_blow_up(self):
        """The hazard the guard exists for is real, not theoretical: dividing the padded supercore
        directly DOES produce inf, and absorbing that gives nan. (If this ever stops being true the guard
        may look unnecessary -- it is not.)"""
        rng = np.random.default_rng(8)
        x = t3.TuckerTensorTrain.randn(*STRUCTURES[0])
        ux, masks, uW = to_uniform_pair(x, rand_ragged_weights(x, rng), (5, 4))

        with np.errstate(divide='ignore'):
            naive = t3w.UT3Weights(1.0 / uW.tucker_weight_supercore,
                                   1.0 / uW.tt_weight_supercore, uW.masks)
        self.assertTrue(np.isinf(naive.tucker_weight_supercore).any())
        self.assertTrue(np.isnan(ut3.to_dense(t3w.ut3_absorb_weights(ux, naive, masks), masks)).any())   # 0 * inf = nan

        guarded = uW.reciprocal()
        self.assertTrue(np.isfinite(guarded.tucker_weight_supercore).all())
        self.assertTrue(np.isfinite(ut3.to_dense(t3w.ut3_absorb_weights(ux, guarded, masks), masks)).all())

    def test_reciprocal_does_not_guard_real_zeros(self):
        """Deliberate asymmetry: a genuinely zero weight in a REAL slot still gives inf, exactly as in the
        ragged layer. It is a real weight, not a padding artifact -- silently clamping it would hide a
        rank-deficient point."""
        rng = np.random.default_rng(9)
        x = t3.TuckerTensorTrain.randn(*STRUCTURES[0])
        _, _, uW = to_uniform_pair(x, rand_ragged_weights(x, rng), (5, 4))
        zeroed = t3w.UT3Weights(np.zeros_like(uW.tucker_weight_supercore),
                                uW.tt_weight_supercore, uW.masks)
        with np.errstate(divide='ignore'):
            out = zeroed.reciprocal()
        self.assertTrue(np.isinf(out.tucker_weight_supercore[uW.masks.tucker_edge_mask]).all())


class TestUT3WeightsPreconditions(unittest.TestCase):
    def test_mask_mismatch_is_rejected(self):
        """The precondition uniform ADDS: a weight declaring different edge masks has the same padded
        shape, so nothing errors naturally -- absorbing it would silently zero a real slot. Every
        (train, weights) op must reject it.

        Perturb EACH mask family in turn: a predicate that checked only one of the two would otherwise
        slip through (it did -- caught by mutation testing)."""
        rng = np.random.default_rng(10)
        x = t3.TuckerTensorTrain.randn(*STRUCTURES[0])
        ux, masks, uW = to_uniform_pair(x, rand_ragged_weights(x, rng), (5, 4))
        t3w.ut3_absorb_weights(ux, uW, masks)                                   # fits: not refused

        def perturbed(family):
            """uW with one extra real slot claimed on the given mask family (shape unchanged)."""
            tkm, ttm = (m.copy() for m in uW.masks.data)
            {'tucker': tkm, 'tt': ttm}[family][0, -1] = True
            return t3w.UT3Weights(uW.tucker_weight_supercore, uW.tt_weight_supercore, ut3.UT3Masks(tkm, ttm))

        for family in ('tucker', 'tt'):
            bad = perturbed(family)
            with self.subTest(family=family):
                # The padded shapes are identical -- only the declared masks differ. Nothing would error.
                self.assertEqual(bad.tucker_weight_supercore.shape, uW.tucker_weight_supercore.shape)
                self.assertEqual(bad.tt_weight_supercore.shape, uW.tt_weight_supercore.shape)
                for name, op in (('absorb_weights', lambda: t3w.ut3_absorb_weights(ux, bad, masks)),
                                 ('weighted_norm', lambda: t3w.ut3_weighted_norm(ux, bad, masks)),
                                 ('weighted_inner', lambda: t3w.ut3_weighted_inner(ux, bad, ux, uW, masks, masks))):
                    with self.subTest(op=name), self.assertRaisesRegex(ValueError, 'weights'):
                        op()

    def test_wrong_pad_is_rejected(self):
        """A weight padded to a different (n, r) than the train does not fit."""
        rng = np.random.default_rng(11)
        x = t3.TuckerTensorTrain.randn(*STRUCTURES[0])
        ux, masks, _ = to_uniform_pair(x, rand_ragged_weights(x, rng), (5, 4))
        mismatched = t3w.UT3Weights.from_t3weights(rand_ragged_weights(x, rng), n=6, r=4)
        with self.assertRaises(ValueError):
            t3w.ut3_absorb_weights(ux, mismatched, masks)

    def test_validate_raises(self):
        """Structural inconsistency raises at construction (mask/supercore shape disagreement)."""
        rng = np.random.default_rng(12)
        x = t3.TuckerTensorTrain.randn(*STRUCTURES[0])
        _, _, uW = to_uniform_pair(x, rand_ragged_weights(x, rng), (5, 4))
        with self.assertRaises(ValueError):
            t3w.UT3Weights(uW.tucker_weight_supercore[..., :-1], uW.tt_weight_supercore, uW.masks)


class TestUT3WeightsCombine(unittest.TestCase):
    """concatenate (the + combine) and kronecker (the Hadamard combine) -- the two rank-changing ops, and
    the only ones whose output masks go GAPPY. Per docs/contributor/testing_strategy.md the exact mask
    pattern is asserted, not just the rank count: a too-permissive mask is invisible to value tests."""

    def test_concatenate_equals_ragged(self):
        rng = np.random.default_rng(20)
        for struct in STRUCTURES:
            for pad in PADS:
                with self.subTest(struct=struct, pad=pad):
                    x = t3.TuckerTensorTrain.randn(*struct)
                    WA, WB = rand_ragged_weights(x, rng), rand_ragged_weights(x, rng)
                    _, _, uA = to_uniform_pair(x, WA, pad)
                    _, _, uB = to_uniform_pair(x, WB, pad)

                    got = uA.concatenate(uB).to_t3weights()
                    ref = WA.concatenate(WB)
                    for fam_got, fam_ref in zip(got.data, ref.data):
                        for a, b in zip(fam_got, fam_ref):
                            self.assertTrue(np.array_equal(a, b))

    def test_kronecker_equals_ragged(self):
        """The A-major ordering must match the ragged twin element-for-element -- a transposed pairing
        would still have the right ranks and the right multiset of values."""
        rng = np.random.default_rng(21)
        for struct in STRUCTURES:
            for pad in PADS:
                with self.subTest(struct=struct, pad=pad):
                    x = t3.TuckerTensorTrain.randn(*struct)
                    WA, WB = rand_ragged_weights(x, rng), rand_ragged_weights(x, rng)
                    _, _, uA = to_uniform_pair(x, WA, pad)
                    _, _, uB = to_uniform_pair(x, WB, pad)

                    got = uA.kronecker(uB).to_t3weights()
                    ref = WA.kronecker(WB)
                    for fam_got, fam_ref in zip(got.data, ref.data):
                        for a, b in zip(fam_got, fam_ref):
                            self.assertTrue(np.allclose(a, b))

    def test_concatenate_mask_is_exactly_the_concatenation(self):
        """Exact output masks, derived from the inputs' masks rather than read back from the impl -- and
        deliberately with SLACK on A, so the concatenation is gappy (a hole between A's real slots and B's
        block). Padded widths add."""
        rng = np.random.default_rng(22)
        x = t3.TuckerTensorTrain.randn(*STRUCTURES[0])
        _, _, uA = to_uniform_pair(x, rand_ragged_weights(x, rng), (5, 4))   # forced pad -> A has slack
        _, _, uB = to_uniform_pair(x, rand_ragged_weights(x, rng), (5, 4))
        z = uA.concatenate(uB)

        self.assertEqual(z.n, uA.n + uB.n)
        self.assertEqual(z.r, uA.r + uB.r)
        want_tk = np.concatenate([uA.masks.tucker_edge_mask, uB.masks.tucker_edge_mask], axis=-1)
        want_tt = np.concatenate([uA.masks.tt_edge_mask, uB.masks.tt_edge_mask], axis=-1)
        self.assertTrue(np.array_equal(z.masks.tucker_edge_mask, want_tk))
        self.assertTrue(np.array_equal(z.masks.tt_edge_mask, want_tt))

        # It really is gappy: A's slack sits between the two real blocks, so the mask is not a prefix.
        row = z.masks.tucker_edge_mask[0]
        self.assertFalse(np.array_equal(row, np.arange(len(row)) < row.sum()))   # NOT a prefix
        self.assertTrue(row[uA.n])                                               # B's block starts at nA

    def test_kronecker_mask_is_the_strided_outer_product(self):
        """The Kronecker mask against a hand-built expectation: real iff mask_A[a] AND mask_B[b] at the
        flattened index a*nB + b -- strided over the PADDED width, so gappy even from prefix inputs. This
        is the worked example in docs/uniform_masks_vs_ranks.md."""
        rng = np.random.default_rng(23)
        x = t3.TuckerTensorTrain.randn(*STRUCTURES[0])
        _, _, uA = to_uniform_pair(x, rand_ragged_weights(x, rng), (5, 4))
        _, _, uB = to_uniform_pair(x, rand_ragged_weights(x, rng), (3, 2))
        z = uA.kronecker(uB)

        self.assertEqual(z.n, uA.n * uB.n)
        self.assertEqual(z.r, uA.r * uB.r)

        # Hand-built from the definition (a double loop), not from the implementation's reshape.
        mA, mB = uA.masks.tucker_edge_mask, uB.masks.tucker_edge_mask
        want = np.zeros((mA.shape[0], uA.n * uB.n), dtype=bool)
        for mode in range(mA.shape[0]):
            for a in range(uA.n):
                for b in range(uB.n):
                    want[mode, a * uB.n + b] = mA[mode, a] and mB[mode, b]
        self.assertTrue(np.array_equal(z.masks.tucker_edge_mask, want))

        # Ranks multiply, and the pattern is strided-with-holes rather than a prefix.
        self.assertTrue(np.array_equal(np.asarray(z.tucker_ranks),
                                       np.asarray(uA.tucker_ranks) * np.asarray(uB.tucker_ranks)))
        row = z.masks.tucker_edge_mask[0]
        self.assertFalse(np.array_equal(row, np.arange(len(row)) < row.sum()))   # NOT a prefix

    def test_combine_masks_stay_host_numpy(self):
        """Masks are structure: they must stay host numpy through the combines even on jax supercores."""
        if not common.jax_available:
            self.skipTest('jax not available')
        import jax.numpy as jnp
        rng = np.random.default_rng(24)
        x = t3.TuckerTensorTrain.randn(*STRUCTURES[0])
        _, _, uA = to_uniform_pair(x, rand_ragged_weights(x, rng), (5, 4))
        jA = t3w.UT3Weights(jnp.asarray(uA.tucker_weight_supercore),
                            jnp.asarray(uA.tt_weight_supercore), uA.masks)
        for name in ('concatenate', 'kronecker'):
            with self.subTest(op=name):
                out = getattr(jA, name)(jA)
                self.assertTrue(common.is_numpy_ndarray(out.masks.tucker_edge_mask))
                self.assertTrue(common.is_numpy_ndarray(out.masks.tt_edge_mask))


class TestUT3WeightsFromSvd(unittest.TestCase):
    def test_from_ut3svd_matches_ragged(self):
        """The uniform singular-value weights equal the ragged ones on the real parts, and pair with the
        t3svd RESULT (which is what carries their masks)."""
        rng = np.random.default_rng(25)
        for struct in STRUCTURES:
            with self.subTest(struct=struct):
                x = t3.TuckerTensorTrain.randn(*struct)
                ux, masks = ut3.from_t3(x)

                W = t3w.UT3Weights.from_ut3svd(ux, masks)
                xs, s_masks, _, _ = ut3.t3svd(ux, masks)
                t3w.ut3_absorb_weights(xs, W, s_masks)                   # pairs with the t3svd result: not refused

                ref = t3w.T3Weights.from_t3svd(x)
                for fam_got, fam_ref in zip(W.to_t3weights().data, ref.data):
                    for a, b in zip(fam_got, fam_ref):
                        self.assertTrue(np.allclose(np.abs(a), np.abs(b), atol=1e-10))

    def test_from_ut3svd_padded_above(self):
        """R10-4: on a train padded ABOVE its minimal ranks (the continuation warm start), the weights
        pair with the train itself, so the headline GK route needs no ragged detour: they have the
        train's widths, by default as with n=/r=. A smaller n or r raises."""
        np.random.seed(0)
        x = t3.TuckerTensorTrain.randn((5, 6, 7), (2, 3, 3), (1, 2, 3, 1))
        ux, masks = ut3.from_t3(x, n=4, r=4)                             # padded above minimal
        W = t3w.UT3Weights.from_ut3svd(ux, masks, n=ux.n, r=ux.r)
        got = float(t3w.ut3_weighted_norm(ux, W, masks))
        detour = t3w.UT3Weights.from_t3weights(                          # the old working route
            t3w.T3Weights.from_t3svd(ut3.to_t3(ux, masks)), n=ux.n, r=ux.r)
        ref = float(t3w.ut3_weighted_norm(ux, detour, masks))
        self.assertLess(abs(got - ref), 1e-9 * (abs(ref) + 1))
        p, f_masks = ut3.orthogonal_representations(ux, masks)           # the headline GK route
        gk = t3w.UT3FrameWeights.from_ut3weights(W).reciprocal()
        v = ut3.MANIFOLD.randn(p.frame, f_masks, entrywise=True)
        self.assertTrue(np.isfinite(float(t3w.weighted_norm(v, gk, f_masks))))
        W0 = t3w.UT3Weights.from_ut3svd(ux, masks)                           # default: the train's widths
        self.assertTrue(bool(W0.allclose(W)))
        xs, s_masks, _, _ = ut3.t3svd(ux, masks)
        t3w.ut3_absorb_weights(xs, W0, s_masks)                                # pairs with the t3svd result
        with self.assertRaises(ValueError):                              # padding only grows
            t3w.UT3Weights.from_ut3svd(ux, masks, n=1)

    def test_from_ut3svd_reciprocal_is_the_gk_metric(self):
        """The headline path end-to-end: sigmas -> reciprocal -> weighted norm, finite and matching
        ragged. This is the composition that motivated the reciprocal padding guard."""
        rng = np.random.default_rng(26)
        x = t3.TuckerTensorTrain.randn(*STRUCTURES[0])
        ux, masks = ut3.from_t3(x)
        xs, s_masks, _, _ = ut3.t3svd(ux, masks)

        gk = t3w.UT3Weights.from_ut3svd(ux, masks).reciprocal()
        self.assertTrue(np.isfinite(gk.tucker_weight_supercore).all())
        got = t3w.ut3_weighted_norm(xs, gk, s_masks)
        self.assertTrue(np.isfinite(got))

        xr = ut3.to_t3(xs, s_masks)
        ref = t3w.t3_weighted_norm(xr, t3w.T3Weights.from_t3svd(x).reciprocal())
        self.assertLess(abs(got - ref), 1e-8 * (abs(ref) + 1))


class TestUT3WeightsDispatch(unittest.TestCase):
    def test_jit_absorb_and_norm(self):
        """jit the weighted ops with the masks closed over and only the supercores traced (the backend
        recipe). A stray np.* on a tracer would raise; a stray jnp.* on a mask would leak a tracer."""
        if not common.jax_available:
            self.skipTest('jax not available')
        import jax
        import jax.numpy as jnp
        import t3toolbox.backend.algebra.ut3_linalg as ut3_linalg

        rng = np.random.default_rng(13)
        x = t3.TuckerTensorTrain.randn(*STRUCTURES[0])
        ux, masks, uW = to_uniform_pair(x, rand_ragged_weights(x, rng), (5, 4))
        ref = t3w.ut3_weighted_norm(ux, uW, masks)

        shape, masks = ux.shape, masks.data
        w_masks = uW.masks.data

        @jax.jit
        def norm(tk, tt, wtk, wtt):     # masks closed over as host constants
            return t3w_backend.ut3_weighted_norm((tk, tt, shape, masks), (wtk, wtt, w_masks))

        got = norm(jnp.asarray(ux.tucker_supercore), jnp.asarray(ux.tt_supercore),
                   jnp.asarray(uW.tucker_weight_supercore), jnp.asarray(uW.tt_weight_supercore))
        self.assertTrue(np.allclose(np.asarray(got), ref, rtol=1e-5))   # jax defaults to float32

    def test_jit_frontend_pytree(self):
        """UT3Weights is a registered pytree: supercores are traced children, the mask holder is static
        value-hashed aux -- so jit over the frontend objects just works, and a rebuilt-but-identical
        weight is the SAME cache key (no recompile)."""
        if not common.jax_available:
            self.skipTest('jax not available')
        import jax

        rng = np.random.default_rng(14)
        x = t3.TuckerTensorTrain.randn(*STRUCTURES[0])
        ux, masks, uW = to_uniform_pair(x, rand_ragged_weights(x, rng), (5, 4))
        ux, uW = ux.to_jax(), t3w.UT3Weights(*[common.to_jax(s) for s in uW.supercores], uW.masks)

        f = jax.jit(lambda a, w: t3w.ut3_weighted_norm(a, w, masks))
        first = np.asarray(f(ux, uW))
        rebuilt = t3w.UT3Weights(uW.tucker_weight_supercore, uW.tt_weight_supercore,
                                 ut3.UT3Masks(*[m.copy() for m in uW.masks.data]))
        self.assertEqual(rebuilt.masks, uW.masks)                       # value-hashed: same key
        self.assertTrue(np.allclose(np.asarray(f(ux, rebuilt)), first))
        self.assertEqual(f._cache_size(), 1)                            # ...so exactly ONE compile



class TestUniformNormGradients(unittest.TestCase):
    """Review 2026-08-22 (S11): jax.grad through the orthogonalized uniform norm / inner (plain and
    weighted) is finite on a padded train and equals the finite-difference directional derivative."""

    def _setup(self):
        import jax, jax.numpy as jnp
        import t3toolbox.backend.algebra.ut3_linalg as ul
        jax.config.update('jax_enable_x64', True)
        np.random.seed(81)
        x = t3.TuckerTensorTrain.randn((5, 6, 7), (2, 3, 2), (1, 2, 3, 1))
        ux, x_masks = ut3.from_t3(x, n=4, r=4)                              # padded above the real ranks
        y = t3.TuckerTensorTrain.randn((5, 6, 7), (3, 2, 2), (1, 3, 2, 1))
        uy, y_masks = ut3.from_t3(y, n=4, r=4)
        W, Wy = (t3w.UT3Weights(0.5 + np.random.rand(3, 4), 0.5 + np.random.rand(4, 4), m) for m in (x_masks, y_masks))
        return jax, jnp, ul, ux.to_jax(), x_masks, uy.to_jax(), y_masks, W, Wy                      # each weight at its train's masks

    def test_grad_is_finite_and_matches_finite_differences(self):
        import t3toolbox.backend.algebra.ut3_masking as um
        jax, jnp, ul, ux, x_masks, uy, y_masks, W, Wy = self._setup()
        (tk, tt), shape, masks = ux.supercores, ux.shape, x_masks.data
        masked = lambda a, b, m: um.ut3_apply_masks((a, b), shape, m)
        funcs = {
            'norm':           lambda a, b: ul.ut3_norm(masked(a, b, masks), shape),
            'inner':          lambda a, b: ul.ut3_inner(masked(a, b, masks), masked(*uy.supercores, y_masks.data), shape),
            'weighted_norm':  lambda a, b: t3w_backend.ut3_weighted_norm((a, b, shape, masks), W.data),
            'weighted_inner': lambda a, b: t3w_backend.ut3_weighted_inner((a, b, shape, masks), W.data, (*uy.supercores, shape, y_masks.data), Wy.data),
            'frontend norm':  lambda a, b: ut3.norm(ut3.UT3Supercores(a, b, shape), x_masks),
        }
        dtk, dtt = jnp.asarray(np.random.randn(*tk.shape)), jnp.asarray(np.random.randn(*tt.shape))
        for name, f in funcs.items():
            with self.subTest(f=name):
                val, d_auto = jax.jvp(f, (tk, tt), (dtk, dtt))
                self.assertTrue(bool(jnp.isfinite(d_auto)), name)
                h = 1e-6
                d_fd = (f(tk + h * dtk, tt + h * dtt) - f(tk - h * dtk, tt - h * dtt)) / (2 * h)
                self.assertLess(abs(float(d_auto) - float(d_fd)) / max(1.0, abs(float(d_fd))), 1e-6, name)
                g = jax.grad(f, argnums=(0, 1))(tk, tt)
                self.assertTrue(bool(jnp.all(jnp.isfinite(g[0])) and jnp.all(jnp.isfinite(g[1]))), name)
        # the value is the precise one (== the ragged norm), unchanged by the custom rule
        norm = float(ut3.norm(ux, x_masks))
        self.assertLess(abs(norm - float(ut3.to_t3(ux, x_masks).norm())) / norm, 1e-12)


def with_junk(x, masks, value=1e6):
    """The supercores of a UT3Supercores with large finite numbers in every slot that is not real."""
    n, r = masks.data
    B, G = x.supercores
    return ut3.UT3Supercores(np.where(n[..., None], B, value),
                                   np.where(r[:-1][..., None, None] & n[..., None, :, None] & r[1:][..., None, None, :], G, value), x.shape)


class TestMasksBesideTheObject(unittest.TestCase):
    """The functions on a T3 or a tangent of ``t3toolbox.uniform``, which takes its masks beside it. The ragged functions are the reference."""

    def setUp(self):
        self.rng = np.random.default_rng(0)
        np.random.seed(0)

    def pair(self, structure, pad=(5, 4)):
        x = t3.TuckerTensorTrain.randn(*structure)
        W = rand_ragged_weights(x, self.rng)
        return x, W, ut3.from_t3(x, n=pad[0], r=pad[1]), t3w.UT3Weights.from_t3weights(W, n=pad[0], r=pad[1])

    def test_absorb_norm_inner_equal_ragged_with_junk_in_the_padding(self):
        for structure in STRUCTURES:
            with self.subTest(structure=structure):
                x, W, (ux, masks), uW = self.pair(structure)
                shape, tucker_ranks, tt_ranks = structure
                y, Wy, (uy, y_masks), uWy = self.pair((shape, tuple(reversed(tucker_ranks)), tuple(reversed(tt_ranks))), pad=(6, 5))
                ux, uy, uW, uWy = with_junk(ux, masks), with_junk(uy, y_masks), corrupt(uW), corrupt(uWy)

                xw = t3w.ut3_absorb_weights(ux, uW, masks)
                self.assertIs(type(xw), ut3.UT3Supercores)
                for got, ref in zip(ut3.to_t3(xw, masks).data, t3w.t3_absorb_weights(x, W).data):
                    for g, f in zip(got, ref):
                        np.testing.assert_allclose(g, f, rtol=1e-13)
                for orth in (True, False):
                    np.testing.assert_allclose(t3w.ut3_weighted_norm(ux, uW, masks, use_orthogonalization=orth), t3w.t3_weighted_norm(x, W), rtol=1e-10)
                    np.testing.assert_allclose(t3w.ut3_weighted_inner(ux, uW, uy, uWy, masks, y_masks, use_orthogonalization=orth),
                                               t3w.t3_weighted_inner(x, W, y, Wy), rtol=1e-8)

    def test_ranks_that_differ_over_the_stack(self):
        parts = [self.pair(((6, 7, 8), n, r)) for n, r in (((2, 3, 2), (1, 2, 2, 1)), ((1, 2, 3), (1, 1, 3, 1)))]
        x = ut3.UT3Supercores.stack(tuple(p[2][0] for p in parts))
        masks = ut3.UT3Masks.stack(tuple(p[2][1] for p in parts))
        W = t3w.UT3Weights.stack([p[3] for p in parts])
        np.testing.assert_allclose(t3w.ut3_weighted_norm(x, W, masks), [t3w.t3_weighted_norm(p[0], p[1]) for p in parts], rtol=1e-10)

    def test_from_ut3svd_equals_ragged(self):
        x, _, (ux, masks), _ = self.pair(((6, 7, 8), (4, 3, 4), (1, 2, 2, 1)), pad=(6, 5))       # not minimal: rank 4 becomes 2 at both ends
        W = t3w.T3Weights.from_t3svd(x)
        uW = t3w.UT3Weights.from_ut3svd(ux, masks, n=7, r=6)
        self.assertEqual((uW.n, uW.r, uW.tucker_ranks.tolist()), (7, 6, [2, 3, 2]))
        self.assertTrue(uW.to_t3weights().allclose(W))
        with self.assertRaisesRegex(ValueError, 'mask'):                                         # weights of the T3-SVD, with the masks of x
            t3w.ut3_weighted_norm(ux, t3w.UT3Weights.from_ut3svd(ux, masks), masks)

    def test_tangents_equal_ragged(self):
        C, K = (2,), (3,)
        x = t3.TuckerTensorTrain.randn((6, 7, 8), (2, 3, 2), (1, 2, 2, 1), stack_shape=C)
        gk = t3w.T3FrameWeights.from_t3weights(t3w.T3Weights.from_t3svd(x)).reciprocal()
        ugk = t3w.UT3FrameWeights.from_ut3weights(t3w.UT3Weights.from_ut3svd(*ut3.from_t3(x, n=4, r=3))).reciprocal()
        p, masks, _, _ = ut3.t3svd_orthogonal_representations(*ut3.from_t3(x, n=4, r=3))
        v, w = (ut3.MANIFOLD.randn(p.frame, masks, K) for _ in range(2))
        norm, inner = t3w.weighted_norm(v, ugk, masks), t3w.weighted_inner(v, w, ugk, masks)
        vw = t3w.absorb_weights(v, ugk, masks)
        self.assertIs(type(vw), ut3.UT3TangentSupercores)
        np.testing.assert_allclose(ut3.tangent_coordinate_norm(vw, masks), norm, rtol=1e-12)
        self.assertEqual(norm.shape, K + C)
        Ws = gk.unstack()
        ragged = [[ut3.to_t3tangent(u, m) for u, m in zip(z.unstack(), masks.unstack())] for z in (v, w)]
        for c in range(C[0]):
            for k in range(K[0]):
                vk, wk = (r[c][k] if isinstance(r[c], tuple) else r[c].unstack_tangents()[k] for r in ragged)
                np.testing.assert_allclose(norm[k, c], t3w.weighted_norm(vk, Ws[c]), rtol=1e-10)
                np.testing.assert_allclose(inner[k, c], t3w.weighted_inner(vk, wk, Ws[c]), rtol=1e-8)
        y = t3.TuckerTensorTrain.randn((6, 7, 8), (2, 3, 2), (1, 2, 2, 1), stack_shape=C)
        q = ut3.orthogonal_representations(*ut3.from_t3(y, n=4, r=3))[0].frame             # another frame with these masks
        with self.assertRaisesRegex(ValueError, 'different frames'):
            t3w.weighted_inner(v, ut3.UT3TangentSupercores(q, w.coordinates), ugk, masks)

    def test_masks_that_do_not_fit_are_refused(self):
        x, _, (ux, masks), W = self.pair(STRUCTURES[0])
        p, f_masks = ut3.orthogonal_representations(ux, masks)
        v = ut3.MANIFOLD.randn(p.frame, f_masks)
        M = t3w.UT3FrameWeights.from_ut3weights(W)
        t3w.weighted_norm(v, M, f_masks)
        other = self.pair(((6, 7, 8), (2, 2, 2), (1, 2, 2, 1)))[2]
        f_other = ut3.orthogonal_representations(*other)[1]
        for name, call in (('absorb', lambda m: t3w.ut3_absorb_weights(ux, W, m)),
                           ('norm', lambda m: t3w.ut3_weighted_norm(ux, W, m)),
                           ('inner', lambda m: t3w.ut3_weighted_inner(ux, W, ux, W, masks, m))):
            for what, m in (('other ranks', other[1]), ('forgotten: every slot real', None)):
                with self.subTest(name=name, masks=what), self.assertRaises(ValueError):
                    call(m)
            with self.subTest(name=name, masks='on jax'), self.assertRaisesRegex(TypeError, 'numpy'):
                call(masks.to_jax())
        for name, call in (('absorb', lambda m: t3w.absorb_weights(v, M, m)), ('norm', lambda m: t3w.weighted_norm(v, M, m)),
                           ('inner', lambda m: t3w.weighted_inner(v, v, M, m))):
            for what, m in (('other ranks', f_other), ('forgotten: every slot real', None)):
                with self.subTest(tangent=name, masks=what), self.assertRaises(ValueError):
                    call(m)
            with self.subTest(tangent=name, masks='on jax'), self.assertRaisesRegex(TypeError, 'numpy'):
                call(f_masks.to_jax())

    def test_an_object_that_holds_its_masks_takes_none_beside_it(self):
        x, W, (_, masks), uW = self.pair(STRUCTURES[0])
        from t3toolbox.uniform_tucker_tensor_train import UniformTuckerTensorTrain
        old = UniformTuckerTensorTrain.from_t3(x, n=5, r=4)
        with self.assertRaisesRegex(TypeError, 'does not hold its masks'):
            t3w.ut3_weighted_norm(old, uW, masks)
        with self.assertRaisesRegex(TypeError, 'does not hold its masks'):
            t3w.UT3Weights.from_ut3svd(old, masks)

    @unittest.skipUnless(common.jax_available, 'needs jax')
    def test_jit_with_the_masks_from_the_enclosing_scope(self):
        import jax
        x, W, (ux, masks), uW = self.pair(STRUCTURES[0])
        jW = t3w.UT3Weights(*(common.to_jax(w) for w in uW.supercores), uW.masks)
        got = jax.jit(lambda x, w: t3w.ut3_weighted_norm(x, w, masks))(ux.to_jax(), jW)
        np.testing.assert_allclose(got, t3w.t3_weighted_norm(x, W), rtol=1e-4)
        p, f_masks = ut3.orthogonal_representations(ux, masks)
        v = ut3.MANIFOLD.randn(p.frame, f_masks)
        ref = t3w.weighted_norm(v, t3w.UT3FrameWeights.from_ut3weights(uW), f_masks)
        got = jax.jit(lambda v, w: t3w.weighted_norm(v, t3w.UT3FrameWeights.from_ut3weights(w), f_masks))(v.to_jax(), jW)
        np.testing.assert_allclose(got, ref, rtol=1e-4)


if __name__ == '__main__':
    unittest.main()


# ---------------------------------------------------------------------------------------------------
# UT3FrameWeights -- the TANGENT metric (S3).
# ---------------------------------------------------------------------------------------------------
import t3toolbox.tangent_vectors as bvf
import t3toolbox.manifold as t3m
import t3toolbox.backend.algebra.ufv_masking as ufv_masking
import t3toolbox.backend.algebra.ufv_operations as ufv_operations
import t3toolbox.backend.algebra.utv_operations as utv_operations
import t3toolbox.backend.algebra.ufv_conversions as ufv_conversions

CK_STACKS = [((), ()), ((), (2,)), ((2,), ()), ((2,), (3,)), ((2,), (2, 3))]   # (C, K)


def make_ragged_tangent(struct, C, K):
    x = t3.TuckerTensorTrain.randn(*struct, stack_shape=C)
    frame = bvf.t3_orthogonal_representations(x).frame
    return t3m.MANIFOLD.randn(frame, tangent_stack_shape=K, entrywise=True)   # coordinates stack = K + C


def rand_ragged_frame_weights(v, rng, stack_shape=None):
    """A random ragged T3FrameWeights at v's frame. FRAME-LIKE: stack C, not the coordinates' K + C."""
    V, H = v.coordinates
    ss = v.frame.stack_shape if stack_shape is None else stack_shape
    d = len(V)
    return t3w.T3FrameWeights(
        tuple(np.abs(rng.standard_normal(ss + (H[i].shape[-2],))) + 0.5 for i in range(d)),   # down <- nD
        tuple(np.abs(rng.standard_normal(ss + (V[i].shape[-2],))) + 0.5 for i in range(d)),   # up   <- nU
        tuple(np.abs(rng.standard_normal(ss + (H[i].shape[-3],))) + 0.5 for i in range(d)),   # left <- rL
        tuple(np.abs(rng.standard_normal(ss + (H[i].shape[-1],))) + 0.5 for i in range(d)))   # right<- rR


def to_uniform_tangent_pair(v, W):
    """(ragged tangent, ragged metric) -> (uniform tangent, the masks of its frame, uniform metric) padded consistently."""
    uv, masks = ut3.from_t3tangent(v)
    frame = uv.frame
    return uv, masks, t3w.UT3FrameWeights.from_t3frameweights(W, nD=frame.nD, nU=frame.nU, rL=frame.rL, rR=frame.rR)


class TestUT3FrameWeights(unittest.TestCase):
    def test_padded_sizes_below_raise(self):
        """Padding never truncates: a size one below the largest it pads raises, for the frame weights
        (backend and frontend) and for the tangent."""
        rng = np.random.default_rng(29)
        for C in [(), (2,)]:
            v = make_ragged_tangent(STRUCTURES[0], C, ())
            W = rand_ragged_frame_weights(v, rng)
            uv, masks, uW = to_uniform_tangent_pair(v, W)
            tight = {name: getattr(uv.frame, name) for name in ('N', 'nD', 'nU', 'rL', 'rR')}
            for name, size in tight.items():
                small = {name: size - 1}
                converters = [('tangent', lambda: ut3.from_t3tangent(v, **small))]
                if name != 'N':
                    converters += [
                        ('weights backend', lambda: t3w_backend.t3frameweights_to_ut3frameweights(W.data, **small)),
                        ('weights frontend', lambda: t3w.UT3FrameWeights.from_t3frameweights(W, **small))]
                for where, convert in converters:
                    with self.subTest(C=C, size=name, where=where):
                        with self.assertRaisesRegex(ValueError, '%s=%d is too small.*>= %d'
                                                    % (name, size - 1, size)):
                            convert()

    def test_weighted_norm_inner_equal_ragged(self):
        """The uniform tangent metric matches the ragged twin over structures x (C, K) stacks -- including
        a multi-axis K, where the C-over-K+C broadcast is easiest to get wrong."""
        rng = np.random.default_rng(30)
        for struct in STRUCTURES:
            for C, K in CK_STACKS:
                with self.subTest(struct=struct, C=C, K=K):
                    v = make_ragged_tangent(struct, C, K)
                    W = rand_ragged_frame_weights(v, rng)
                    uv, masks, uW = to_uniform_tangent_pair(v, W)

                    self.assertEqual(uW.stack_shape, C)          # frame-like: C, never K + C

                    got = np.asarray(t3w.weighted_norm(uv, uW, masks))
                    ref = np.asarray(t3w.weighted_norm(v, W))
                    self.assertEqual(got.shape, K + C)
                    self.assertLess(np.abs(got - ref).max(), 1e-9 * (ref.max() + 1))

                    w2 = t3m.MANIFOLD.randn(v.frame, tangent_stack_shape=K, entrywise=True)
                    uw2 = ut3.UT3TangentSupercores(uv.frame, to_uniform_tangent_pair(w2, W)[0].coordinates)
                    gi = np.asarray(t3w.weighted_inner(uv, uw2, uW, masks))
                    ri = np.asarray(t3w.weighted_inner(v, w2, W))
                    self.assertLess(np.abs(gi - ri).max(), 1e-9 * (np.abs(ri).max() + 1))

    def test_C_weight_equals_K_tiled_weight(self):
        """The S3 design bet: one C-stacked metric shared by the K tangents at that frame gives exactly
        what an explicitly K-tiled metric would -- the leading '...' broadcast IS the tiling. (Reference
        via the backend, which is blind to the frame; the frontend rejects a K+C metric.)"""
        rng = np.random.default_rng(31)
        C, K = (2,), (3,)
        v = make_ragged_tangent(STRUCTURES[0], C, K)
        uv, masks, uW = to_uniform_tangent_pair(v, rand_ragged_frame_weights(v, rng))

        def tile(a):
            return np.broadcast_to(a.reshape(a.shape[:1] + (1,) * len(K) + a.shape[1:]),
                                   a.shape[:1] + K + a.shape[1:]).copy()
        tiled = tuple(tile(a) for a in uW.supercores) + (tuple(tile(m) for m in uW.masks.data),)

        n_stack = len(uv.stack_shape)
        coordinate_masks = tuple(tile(m) for m in ufv_masking.ufv_coordinate_masks(masks.data))
        got = np.asarray(t3w.weighted_norm(uv, uW, masks))
        ref = np.asarray(t3w_backend.ufv_weighted_norm(uv.coordinates, uv.frame.shape, coordinate_masks, tiled,
                                                          n_stack))
        self.assertTrue(np.array_equal(got, ref))    # exactly, not approximately

    def test_all_ones_metric_is_corewise_norm(self):
        """An all-ones metric must recover the plain coordinate norm exactly."""
        rng = np.random.default_rng(32)
        for C, K in [((), ()), ((2,), (3,))]:
            with self.subTest(C=C, K=K):
                v = make_ragged_tangent(STRUCTURES[0], C, K)
                uv, masks, uW = to_uniform_tangent_pair(v, rand_ragged_frame_weights(v, rng))
                ones = t3w.UT3FrameWeights(*[np.ones_like(a) for a in uW.supercores], uW.masks)
                self.assertLess(np.abs(np.asarray(t3w.weighted_norm(uv, ones, masks))
                                       - np.asarray(ut3.tangent_coordinate_norm(uv, masks))).max(), 1e-12)

    def test_absorb_weights_and_gauge(self):
        """absorb_weights returns the weighted tangent at the SAME frame; its coordinate_norm equals
        weighted_norm; and it is NOT gauged (weighting breaks the gauge, as in ragged)."""
        rng = np.random.default_rng(33)
        v = make_ragged_tangent(STRUCTURES[0], (), (2,))
        uv, masks, uW = to_uniform_tangent_pair(v, rand_ragged_frame_weights(v, rng))
        gauged = ut3.gauged(uv, masks)

        vw = t3w.absorb_weights(gauged, uW, masks)
        self.assertIs(vw.frame, gauged.frame)                       # same frame object, untouched
        self.assertLess(np.abs(np.asarray(ut3.tangent_coordinate_norm(vw, masks))
                               - np.asarray(t3w.weighted_norm(gauged, uW, masks))).max(), 1e-12)
        self.assertTrue(np.all(ut3.is_gauged(gauged, masks)))
        self.assertFalse(np.all(ut3.is_gauged(vw, masks)))                    # weighting breaks the gauge

    def test_roundtrip_and_from_ut3weights(self):
        """to_uniform -> to_ragged recovers the ragged metric; from_ut3weights slices base-point weights
        into the four families (down=up=tucker, left=tt[:-1], right=tt[1:])."""
        rng = np.random.default_rng(34)
        v = make_ragged_tangent(STRUCTURES[0], (), ())
        W = rand_ragged_frame_weights(v, rng)
        _, _, uW = to_uniform_tangent_pair(v, W)
        back = uW.to_t3frameweights()
        for fam_got, fam_ref in zip(back.data, W.data):
            for a, b in zip(fam_got, fam_ref):
                self.assertTrue(np.array_equal(a, b))

        x = t3.TuckerTensorTrain.randn(*STRUCTURES[0])
        uWb = t3w.UT3Weights.from_ut3svd(*ut3.from_t3(x))
        fw = t3w.UT3FrameWeights.from_ut3weights(uWb)
        self.assertTrue(np.array_equal(fw.down_weight_supercore, fw.up_weight_supercore))   # down == up
        self.assertTrue(np.array_equal(fw.left_weight_supercore, uWb.tt_weight_supercore[:-1]))
        self.assertTrue(np.array_equal(fw.right_weight_supercore, uWb.tt_weight_supercore[1:]))

        ref = t3w.T3FrameWeights.from_t3weights(t3w.T3Weights.from_t3svd(x))
        for fam_got, fam_ref in zip(fw.to_t3frameweights().data, ref.data):
            for a, b in zip(fam_got, fam_ref):
                self.assertTrue(np.allclose(np.abs(a), np.abs(b), atol=1e-10))

    def test_gk_metric_end_to_end(self):
        """The headline path: sigmas -> frame metric -> reciprocal -> weighted tangent norm. Finite (the
        padding guard) and matching ragged."""
        rng = np.random.default_rng(35)
        x = t3.TuckerTensorTrain.randn(*STRUCTURES[0])
        p, masks = ut3.orthogonal_representations(*ut3.from_t3(x))
        gk = t3w.UT3FrameWeights.from_ut3weights(t3w.UT3Weights.from_ut3svd(*ut3.from_t3(x))).reciprocal()
        self.assertTrue(all(np.isfinite(a).all() for a in gk.supercores))

        v = ut3.MANIFOLD.randn(p.frame, masks, entrywise=True)  # unstacked: to_t3coordinates gives one object
        got = np.asarray(t3w.weighted_norm(v, gk, masks))
        self.assertTrue(np.isfinite(got).all())

        rframe = bvf.t3_orthogonal_representations(x).frame
        rgk = t3w.T3FrameWeights.from_t3weights(t3w.T3Weights.from_t3svd(x)).reciprocal()
        rv = bvf.T3Tangent(rframe, ut3.to_t3tangent(v, masks).coordinates)
        self.assertLess(np.abs(got - np.asarray(t3w.weighted_norm(rv, rgk))).max(), 1e-7 * (got.max() + 1))

    def test_reciprocal_padding_is_guarded(self):
        """Same hazard as the base-point layer, on all four families: naive 1/w on the padding gives inf;
        the guarded op stays finite with canonical zero padding."""
        rng = np.random.default_rng(36)
        v = make_ragged_tangent(STRUCTURES[0], (), ())
        uv, masks, uW = to_uniform_tangent_pair(v, rand_ragged_frame_weights(v, rng))
        # Force padding to exist on every family.
        wide = t3w.UT3FrameWeights(
            *[np.pad(a, ((0, 0),) * (a.ndim - 1) + ((0, 2),)) for a in uW.supercores],
            t3w.UT3FrameWeightsMasks(*[np.pad(m, ((0, 0),) * (m.ndim - 1) + ((0, 2),)) for m in uW.masks.data]))
        with np.errstate(divide='ignore'):
            self.assertTrue(np.isinf(1.0 / wide.down_weight_supercore).any())   # the hazard is real
        out = wide.reciprocal()
        for a, m in zip(out.supercores, wide.masks.data):
            self.assertTrue(np.isfinite(a).all())
            self.assertTrue((a[~m] == 0).all())

    def test_frame_like_precondition(self):
        """The tangent's methods refuse a metric whose stack is not the frame's C -- a K+C metric would weight
        one frame's K tangents with K DIFFERENT metrics. The backend absorption, blind to the frame, accepts it
        (it reads as C_w = K+C), exactly as in the ragged layer."""
        rng = np.random.default_rng(37)
        C, K = (2,), (3,)
        v = make_ragged_tangent(STRUCTURES[0], C, K)
        uv, masks, _ = to_uniform_tangent_pair(v, rand_ragged_frame_weights(v, rng))
        W_bad = rand_ragged_frame_weights(v, rng, stack_shape=K + C)     # NOT frame-like
        _, _, uW_bad = to_uniform_tangent_pair(v, W_bad)

        for name, op in (('weighted_norm', lambda: t3w.weighted_norm(uv, uW_bad, masks)),
                         ('weighted_inner', lambda: t3w.weighted_inner(uv, uv, uW_bad, masks)),
                         ('absorb_weights', lambda: t3w.absorb_weights(uv, uW_bad, masks))):
            with self.subTest(op=name), self.assertRaises(ValueError):
                op()

    def test_mask_mismatch_is_rejected(self):
        """The uniform-only precondition, on each of the four families in turn: a metric declaring a
        different rank mask has the SAME padded shape, so nothing errors naturally -- absorbing it would
        silently zero a real coordinate slot.

        The mismatch must be mask-only: perturb the mask while leaving every supercore untouched, so the
        shape checks all pass and only the mask comparison can reject it. (An earlier version widened the
        supercores too, and so was rejected on shape -- it passed while the mask check was disabled.)"""
        rng = np.random.default_rng(38)
        v = make_ragged_tangent(STRUCTURES[0], (), ())
        uv, masks, uW = to_uniform_tangent_pair(v, rand_ragged_frame_weights(v, rng))
        t3w.absorb_weights(uv, uW, masks)                                            # fits: not refused

        for fam, name in enumerate(('down', 'up', 'left', 'right')):
            w_masks = [m.copy() for m in uW.masks.data]
            last_real = int(w_masks[fam][0].sum()) - 1
            w_masks[fam][0, last_real] = False             # declare a REAL slot to be padding
            bad = t3w.UT3FrameWeights(*uW.supercores, t3w.UT3FrameWeightsMasks(*w_masks))
            with self.subTest(family=name):
                # Every supercore is byte-identical to the good metric -- only the mask differs.
                for a, b in zip(bad.supercores, uW.supercores):
                    self.assertTrue(np.array_equal(a, b))
                for op_name, op in (('weighted_norm', lambda: t3w.weighted_norm(uv, bad, masks)),
                                    ('absorb_weights', lambda: t3w.absorb_weights(uv, bad, masks)),
                                    ('weighted_inner', lambda: t3w.weighted_inner(uv, uv, bad, masks))):
                    with self.subTest(op=op_name), self.assertRaisesRegex(ValueError, 'weights'):
                        op()

    def test_masks_stay_host_numpy(self):
        """Masks are structure: host numpy even on jax supercores, through every op."""
        if not common.jax_available:
            self.skipTest('jax not available')
        import jax.numpy as jnp
        rng = np.random.default_rng(39)
        v = make_ragged_tangent(STRUCTURES[0], (), ())
        _, _, uW = to_uniform_tangent_pair(v, rand_ragged_frame_weights(v, rng))
        jW = t3w.UT3FrameWeights(*[jnp.asarray(a) for a in uW.supercores], uW.masks)
        for name in ('reciprocal', 'sqrt'):
            with self.subTest(op=name):
                self.assertTrue(all(common.is_numpy_ndarray(m) for m in getattr(jW, name)().masks.data))
        for name in ('concatenate', 'kronecker'):
            with self.subTest(op=name):
                self.assertTrue(all(common.is_numpy_ndarray(m) for m in getattr(jW, name)(jW).masks.data))

    def test_stores_are_named_by_side(self):
        """UT3FrameWeights' same-spelling names, from_t3frameweights and the backend packer (plan section 5.2), at a
        frame whose stores and padded widths all differ, the ragged weights built per store from the physical frame
        (``from_t3weights`` copies one Tucker vector into both): the down weights, sized by the Tucker factors' rows,
        go to the down supercore at width nD; the up weights, sized by the TT-shaped cores' middle legs, to width nU."""
        np.random.seed(0)
        F = bvf.t3_orthogonal_representations(t3.TuckerTensorTrain.randn((5, 6, 7), (3, 6, 2), (1, 2, 5, 1))).frame
        W = t3w.T3FrameWeights(*(tuple(np.arange(1.0, c.shape[axis] + 1) for c in cores)
                                 for cores, axis in zip(F.data, (0, 1, 0, 2))))
        down, up = [c.shape[0] for c in F.data[0]], [c.shape[1] for c in F.data[1]]      # [3, 6, 2], [2, 4, 2]
        packed = t3w_backend.t3frameweights_to_ut3frameweights(W.data, nD=7, nU=5, rL=6, rR=3)
        weights = {'positional': t3w.UT3FrameWeights.from_t3frameweights(W, 7, 5, 6, 3),
                   'keywords': t3w.UT3FrameWeights.from_t3frameweights(W, nD=7, nU=5, rL=6, rR=3),
                   'field keywords': t3w.UT3FrameWeights(
                       down_weight_supercore=packed[0], up_weight_supercore=packed[1], left_weight_supercore=packed[2],
                       right_weight_supercore=packed[3], masks=t3w.UT3FrameWeightsMasks(*packed[4]))}
        for name, uW in weights.items():
            with self.subTest(weights=name):
                self.assertEqual((uW.nD, uW.nU), (7, 5))
                self.assertEqual((uW.down_weight_supercore.shape, uW.up_weight_supercore.shape), ((3, 7), (3, 5)))
                for i in range(3):                                              # the ragged vectors, leading slots
                    self.assertTrue(np.array_equal(uW.down_weight_supercore[i][:down[i]], W.data[0][i]))
                    self.assertTrue(np.array_equal(uW.up_weight_supercore[i][:up[i]], W.data[1][i]))
                self.assertEqual((uW.down_ranks.tolist(), uW.up_ranks.tolist()), (down, up))
