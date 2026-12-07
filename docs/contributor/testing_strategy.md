# Testing uniform code: what agreement with ragged cannot see

The aims of a test and the kinds of test are in the project guide (`CLAUDE.md`, "Verification and
testing"). This page adds what uniform code needs beyond dense ground truth and agreement with ragged.

## Agreement with ragged, and its limits

The uniform layer is a faster ragged layer: on the real entries, per stack element, `to_ragged(uniform_op(to_uniform(x)))`
equals `ragged_op(x)` ([`uniform_equivalence_contract.md`](../uniform_equivalence_contract.md)). Together
with dense ground truth this is necessary, and not sufficient: see the blind spot below.

## Comparing across the seam: gauge-invariant quantities

Gauge-carrying operations (orthogonalization, `t3svd`, frames) agree across the seam only up to gauge.
Compare gauge-invariant quantities (dense tensors, norms, matched inner products, projectors), never
gauge-carrying cores entrywise, and start from a numerically full-rank point: at a rank-deficient point
the completion directions are a choice in each layer, and a zero start makes the two layers diverge
([`fitting_and_optimization.md`](../fitting_and_optimization.md) §4.11; the equivalence contract,
"Gauge-carrying operations").

## The blind spot: too-permissive masks (phantom rank)

A uniform object is **supercores + boolean rank masks**. The masks are *structural metadata* — they name
the real rank (which stratum of the determinantal variety the point sits on). Two failure modes for a mask:

- **Too restrictive** (drops real content): the dense is *wrong* → caught by ground-truth comparison.
- **Too permissive** (claims rank where the supercore is zero — *phantom rank*): the dense is *still right*
  (it kept zeros) → **invisible to every dense/numerical test.**

Objects the library builds (`from_t3`, orthogonal representations) usually have zero padding, and on
zero padding a phantom-rank mask is silent. The wrong rank then propagates: a downstream op that *trusts*
the mask (SVD truncation in `retract`, sub-block extraction in `to_t3`, rank-controlled optimization)
silently does the wrong thing.

An example: `utv_to_ut3` built the doubled-rank tensor with `ones` boundary masks (claiming `rR+rL` rank
at a boundary whose supercore is rank-1-and-zeros). Every dense test passed at ~1e-16. Only re-deriving
the construction from the paper (Appendix A.3.1, eqs 49–52) caught it; the fix is the honest `zeros`
boundaries that respect the block structure.

## The two tools that close it

### 1. Exact output-mask assertions (non-circular)

Assert the produced object's masks **exactly equal an independently-derived expected mask** — derived from
a *different source* than the implementation, so the test is not the code checking itself. Examples:

- the doubled-rank masks vs a from-the-frame-ranks construction of the prefix-pair Tucker mask and the
  `[R | L]` honest-boundary TT mask (the paper's rule), not vs the impl's own concatenation;
- `retract`'s ranks vs the **ragged** `retract`'s ranks (the ground truth — note these can drop *below* the
  frame ranks when `frame+tangent` is genuinely lower-rank, which is correct, not a bug);
- gauge output masks `==` input masks (gauge must preserve them); `project` masks `==` the frame gauge masks.

> **The tautology trap.** Corrupting an output's padding using *the object's own mask* and re-densifying
> **always passes** — `to_dense` applies that same mask, so it is testing that `to_dense` applies the mask,
> not that the mask is right. Non-circularity *requires* an independent notion of the true real-region.

### 2. Junk-padded inputs

Padding is don't-care, so **a correct op gives the same real entries on a junk-padded input as on a clean
one**. The shared test helpers put finite junk in the padding by default (`tests/_junk.py`;
`tests/test_uniform_manifold.py` also has its own `_corrupt`). This catches two things at once:

- ops whose real entries depend on input padding;
- for ops that build from raw supercores (`utv_to_ut3` does **not** mask its inputs — it relies on the
  honest output mask), the junk flows into the output's input-derived padding, so a too-permissive output
  mask there **leaks** it → the dirty dense differs from the clean one → caught.

(The phantom *boundary* mask is a constructed-zero region, not input-derived, so input junk alone does
not reach it — that one needs the exact-mask assertion. The two tools are complementary, not redundant.)

Three precisions:

- **Junk means FINITE junk.** Much of the masking acts by multiplication, so a NaN or inf in a padded slot
  can survive as `0·NaN = NaN`; nothing is promised for nan or inf in padding.
  Junk includes **derived containers**, not only the op's direct inputs — the exact Hessian's tests also
  corrupt a hand-built shared companion's padded levels and every edge of the direction `θ̂`, including the
  corewise boundary-bond slots.
- **A bitwise compare of real entries needs equal (C-contiguous) layouts.** numpy orders a reduction's sums
  by stride, so the same masked values in a differently-strided array can move the result by ≤ 4e-16 even
  though every masked kernel input is bitwise equal. Write the junk into a copy of the clean array's own
  layout, and compare the real entries bitwise there.
- **Where a direction's padding meets real slots, the masks are load-bearing.** In a *second* derivative a
  direction's padded slot multiplies into real slots (the two-hole's `θ̂`; an unmasked one corrupted the real
  block by 2.6e3), so the junk test there is a correctness test, not hygiene; pair it with a mutation
  check that removes the mask and must turn the suite red. Take the masks from the object the op is defined
  at — the frame, not a superset of it (a TT-slack frame's masks are a strict subset of its point's).

## The stack matrix

Batching/stacking is the most error-prone part of the library (`batching_and_stacking.md`). The uniform
tests are parametrized over a standard matrix (`_CONFIGS`): the no-stack case, a frame (`C`) stack, a tangent (`K`)
stack, `K+C`, **forced-larger padding** (so *every* core has a padded region, not just the sub-max-rank
ones the default tight pad leaves clean), and **multi-axis** `C=(2,3)` / `K=(2,3)` (where the negative-axis
/ `1+|K|` / suffix bookkeeping hides off-by-ones), plus a **varying-rank-across-`C`** stack (the rank-sweep
case a single ragged object cannot even represent). Each axis targets a category that has bitten before:
stacking, masking, and TT-boundary handling.

## Exercising a mask check is not testing it — isolate it

The two tools above tell you *what* to assert. This is about whether your assertion can actually fail.
Mutation testing has caught tests that looked right, passed, and proved nothing.

The pattern to distrust: a test that constructs a bad object and asserts it is rejected. It passes. But
*which* check rejected it?

- `test_mask_mismatch_is_rejected` perturbed only the **tucker** mask. Deleting the tt-mask
  comparison from `ut3_weights_consistent` entirely — a predicate half-blind — left the suite green.
- The frame-weight version *widened the supercores* as well as perturbing the mask. So the
  **shape** check rejected it, and the mask comparison was never reached: deleting the mask comparison
  left the suite green.

Both were fixed by making the mismatch **mask-only and family-complete**: perturb one mask family at a
time, with every supercore byte-identical to the good object (assert that), so nothing but the mask
comparison can be doing the rejecting. Then each deletion dies.

Two things follow, and they generalize past masks:

1. **A rejection test should isolate the check under test.** If any *earlier* check could also reject your
   bad input, you are testing that earlier check. Make the input good in every respect except the one.
2. **Enumerate the families.** A check over `k` mask families needs `k` mismatches, not one. "It rejects
   a bad mask" is not the claim; "it rejects a bad mask *on each family*" is.

Dense-vs-ragged agreement cannot see any of this. A half-blind predicate computes identical numbers on
every well-formed input — it only misbehaves on the malformed input the test was supposed to construct
and didn't. That is the same blind spot as phantom rank, one level up.

**Mutation testing is a quick way to check that a rejection test can fail:** delete the check, run the
suite; if it stays green, the test is decorative. Worth it when the check is new or subtle.

## What to consider for a new uniform op

1. **dense-vs-ragged** per stack element, over the `_CONFIGS` matrix (incl. forced-pad, multi-axis,
   varying-`C`): the numbers;
2. **exact output-mask** assertions against an independently-derived expectation (or, where the ground truth
   is the ragged op, against *its* ranks): phantom rank;
3. **junk-padded-input** robustness (the same real entries, clean or dirty): reading the padding;
4. **jax dispatch** in `tests/test_dispatch.py`, unless an in-file jit test already covers it: a stray
   `np.*` on a tracer;
5. if the op has a **structural precondition**, a rejection test that **isolates** it (above).

Numbers 2 and 3 are what dense and ragged comparison cannot see.

For a **fitting / Hessian** op, consider adding it to the dense oracle sweeps (`tests/oracle_sweeps/`): the
model and optimizer sweeps for Gauss-Newton quantities, `sweep_exact.py` for the exact Hessian (a dense
extrinsic oracle — the Weingarten form through the parametrization's exact Jacobians — over every kind ×
geometry × representation × sharing). Seed every case (`np.random.seed` and `default_rng`): an unseeded
global stream made one sweep bar flaky, and a per-case seed also keeps a case independent of which cases
ran before it.
