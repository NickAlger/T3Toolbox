> **Archived 2026-12-29.** Superseded by `docs/contributor/test_guidelines.md`, which is the standard for tests. This page was written when the
> uniform layer was defined as the ragged layer on the real entries; that is no longer required, so "The goal", "Comparing across the seam" and
> the checklist do not hold. What was still current went into the new page: stacks, padding and masks, a refusal test that isolates its check,
> seeding, and CI's signature mode. Said here and not there: the pointer to the oracle sweeps (`tests/oracle_sweeps/`), for when the tests of
> fits are looked at; that the jit case of a function lives in `tests/test_dispatch.py`; and `write-findings`. Its links are as they were in `docs/contributor/`.

# Testing uniform code

For someone writing or reviewing tests of a uniform operation. The aims of a test and the kinds of
test are in the project guide (`CLAUDE.md`, "Verification and testing"); this page is about what
uniform code needs beyond them.

## The goal

The uniform layer is a faster ragged layer: on the real entries, per stack element,
`to_ragged(uniform_op(to_uniform(x)))` equals `ragged_op(x)`
([`uniform_equivalence_contract.md`](../uniform_equivalence_contract.md)). So a uniform test checks
that, together with dense ground truth. That is necessary and not sufficient: a uniform object also
carries masks, and a wrong mask can leave every number right. The rest of this page is about what
the numbers cannot see.

## Comparing across the seam

Gauge-carrying operations (orthogonalization, `t3svd`, frames) agree across the seam only up to gauge,
so their cores differ entrywise even when both layers are right. Compare gauge-invariant quantities
instead: dense tensors, norms, matched inner products, projectors (other ways are in the equivalence
contract, "Gauge-carrying operations").

Start from a numerically full-rank point. At a rank-deficient point the completion directions are a
choice each layer makes for itself, and from a zero start the two layers diverge
([`fitting_and_optimization.md`](../fitting_and_optimization.md) §4.11).

## The blind spot: too-permissive masks (phantom rank)

A uniform object is supercores plus boolean rank masks. The masks are structure: they say what the
real ranks are, that is, which stratum of the determinantal variety the point lies on. A mask can be
wrong in two ways:

| The mask | The dense tensor | Caught by dense ground truth |
|---|---|---|
| is too restrictive: drops real content | wrong | yes |
| is too permissive: claims rank where the supercore is zero (**phantom rank**) | still right, since the extra slots hold zeros | no |

Objects the library builds (`from_t3`, orthogonal representations) usually have zero padding, and on
zero padding a phantom-rank mask changes no number. The wrong rank then travels: an operation that
trusts the mask (SVD truncation in `retract`, sub-block extraction in `to_t3`, rank-controlled
optimization) does the wrong thing without any error.

This happened. `utv_to_ut3` built the doubled-rank tensor with `ones` boundary masks, claiming rank
`rR+rL` at a boundary whose supercore is rank one and zeros. Every dense test passed at about 1e-16.
Only re-deriving the construction from the paper (Appendix A.3.1, eqs 49–52) caught it; in the code now
the end masks mark one block of each boundary leg.

## The two tools that close it

### 1. Exact output masks, derived independently

Assert that the output's masks equal an expected mask derived from a different source than the
implementation, so that the test is not the code checking itself. Examples:

- the doubled-rank masks against the paper's rule, built from the frame ranks (the prefix-pair Tucker
  mask and the `[L | R]` TT mask, its R block empty at bond 0 and its L block at bond `d`), not against the implementation's own
  concatenation;
- `retract`'s ranks against the ragged `retract`'s ranks. These can fall below the frame ranks when
  `frame + tangent` really is of lower rank; that is correct;
- a gauge's output masks against its input masks, which a gauge preserves; `project`'s masks against
  the frame's gauge masks.

**The tautology trap.** Corrupting an output's padding using the object's own mask and densifying
again always passes: `to_dense` applies that same mask, so the test only shows that `to_dense` applies
the mask, not that the mask is right. An independent notion of the true real region is what makes
the test able to fail.

### 2. Junk-padded inputs

Padding is don't-care, so a correct operation gives the same real entries on a junk-padded input as
on a clean one. The shared test helpers put finite junk in the padding by default (`tests/_junk.py`;
`tests/test_uniform_manifold.py` has its own `_corrupt`). This catches two things:

- an operation whose real entries depend on the padding of its input;
- a too-permissive output mask over padding that comes from the input. An operation on the
  supercores alone carries the input's junk into that padding (`ut3_direct_sum`, whose masks are
  `ut3_direct_sum_masks`), so a too-permissive mask there lets the junk into the dense, and the
  junk and clean results differ.

The two tools complement each other. Where a phantom rank lies over a region that the operation fills
with zeros itself, not one derived from the input, input junk never reaches it: only the
exact-mask assertion sees it.

What to know when writing junk tests:

- **Use finite junk.** Much of the masking acts by multiplication, and `0·nan = nan`, so nan or inf in
  a padded slot can reach a real one. Nothing is promised for nan or inf in padding.
- **Junk the derived containers too**, not only the operation's direct inputs. The exact Hessian's
  tests also corrupt the padded levels of a hand-built shared companion, and every edge of the
  direction `θ̂`, including the corewise boundary-bond slots.
- **In a second derivative the masks carry the result.** A direction's padded slot multiplies into
  real slots (the two-hole's `θ̂`: an unmasked one changed the real block by 2.6e3), so a junk test
  there checks correctness, not tidiness. To see that it can fail, remove the mask and watch the
  suite go red. Take the masks from the object the operation is defined at: the frame, not a superset
  of it (a TT-slack frame's masks are a strict subset of its point's).

## The stack matrix

Batching and stacking are the most error-prone part of the library
([`batching_and_stacking.md`](../batching_and_stacking.md)). The uniform test files parametrize over
a list of stack configurations (`_CONFIGS` in each file), with varying ranks as separate tests. Each
targets a kind of mistake that has happened:

| Configuration | What it exercises |
|---|---|
| no stack | the base case |
| a frame stack `C`, a tangent stack `K`, and `K + C` | stacking, and telling `C` from `K` |
| forced larger padding | every core has a padded region, not only the cores below the maximum rank, which the default tight padding leaves clean |
| multi-axis `C = (2, 3)`, `K = (2, 3)` | the negative-axis, `1 + len(K)` and suffix bookkeeping, where off-by-ones hide |
| ranks varying across `C` | the rank-sweep case, which a single ragged object cannot represent |

## A rejection test that can fail

A test that builds a bad object and asserts it is rejected passes. The question is which check
rejected it. Mutation testing (delete the check, run the tests) found two such tests that proved
nothing:

- `test_mask_mismatch_is_rejected` perturbed only the Tucker mask. Deleting the TT-mask comparison,
  leaving the check half blind, left the suite green.
- The frame-weight version widened the supercores as well as perturbing the mask, so the shape check
  rejected it and the mask comparison was never reached. Deleting the mask comparison left the suite
  green.

Both now perturb one mask family at a time and keep the good object's supercores, so only the mask
comparison can reject; each deletion now turns the suite red. Two lessons, which hold beyond masks:

1. **Isolate the check under test.** If an earlier check could also reject the bad input, the test
   checks that earlier check. Make the input good in every respect but one.
2. **Cover each family.** A check over `k` mask families needs `k` mismatches. The claim is not "it
   rejects a bad mask" but "it rejects a bad mask on each family".

Agreement with dense or ragged cannot see this: a half-blind predicate gives the same numbers on every
well-formed input, which is the phantom-rank blind spot one level up. Deleting the check and running
the tests is a quick way to see that a rejection test can fail; it is worth doing when the check is
new or subtle.

## For a new uniform op

| Check | What it catches |
|---|---|
| 1. dense and ragged agreement per stack element, over the stack matrix | the numbers |
| 2. exact output masks against an independent expectation (or the ragged op's ranks, where ragged is the ground truth) | phantom rank |
| 3. the same real entries from junk-padded and clean inputs | reading the padding |
| 4. a case in `tests/test_dispatch.py`, unless a jit test in the file already covers it | a stray `np.*` on a tracer |
| 5. for an op with a structural precondition, a rejection test that isolates it | a check that cannot fail |

Checks 2 and 3 are what dense and ragged comparison cannot see.

A fitting or Hessian op can also join the dense oracle sweeps in `tests/oracle_sweeps/`: the model and
optimizer sweeps for Gauss-Newton quantities, and `sweep_exact.py` for the exact Hessian (a dense
extrinsic oracle, the Weingarten form through the parametrization's exact Jacobians, over every kind,
geometry, representation and sharing). Seed each case's global and `default_rng` streams: an unseeded
global stream once made a sweep flaky, and a per-case seed keeps a case independent of which ran
before it.

## Signatures against the suite's values

On the Python 3.11 leg, CI runs the suite in test mode (`T3TOOLBOX_TYPE_TEST_MODE=FOLDER`), which
matches each library function's arguments and returns against the types its signature states (its
`Spec`s), and then
`python tools/signature_comments.py check-findings FOLDER` compares what it found with the committed
list `tests/comment_test_mode_findings.json`. A finding not on the list fails the step, printed with
the stated type, the pattern it was read as and one example. It means one of two things: a return's
stated type is false of a value the suite passes, or a function accepted an input its signature does
not state. Resolve it by correcting the signature or the code; or, for a known finding left for later
work, by adding its printed key to the list (or rewriting the list from a local run with
`write-findings FOLDER`). A listed finding that did not occur is only a note, since which tests
run differs between machines.
