# Corewise `mask=`: handover

Branch `corewise-mask` (from `graded-messages` at `3f5c8783`), uncommitted. Plan: `PLAN.md`, review `PLAN_REVIEW.md`.
Maintainer's rulings: J1 yes (uniform `corewise_equal` compares only the real slots), J2 option B (select, keep the
reduction). Logs are in `records/`.

## What changed, file by file

The counts come from `records/line_split.txt` and are split into code and docstring/comment lines. A signature line
with a trailing shape comment counts as code.

| file | code | doc/comment | what |
|---|---|---|---|
| `t3toolbox/corewise.py` | +73/−31 | +18/−4 | `mask=` on `equal`, `dot`, `stack_dot`, `norm`, `stack_norm`, `err`, `relerr`; two private helpers |
| `t3toolbox/backend/common.py` | +11/−1 | +4/−1 | `_supercore_real_slots` (beside `prefix_mask`); `ExplicitEquality`'s bullet and message |
| `t3toolbox/backend/utv_operations.py` | +5/−2 | +3/−3 | J2: `utv_corewise_inner` selects (host bool masks, `where`) instead of multiplying |
| `t3toolbox/uniform_tucker_tensor_train.py` | +14/−10 | +14/−11 | `corewise_equal` on `PackedVectors`, `UniformTuckerTensorTrain`, `UT3Weights`; `UT3Weights.allclose` |
| `t3toolbox/uniform_frame_variations_format.py` | +16/−15 | +11/−8 | `corewise_equal` on `UT3Frame`, `UT3Variations`, `UT3FrameWeights`; the live `UT3Variations.allclose`; `UT3FrameWeights.allclose` |
| `t3toolbox/uniform_manifold.py` | 0 | +3/−3 | docstrings only (`UT3Tangent.corewise_equal` delegates) |
| `docs/numerical_contracts.md`, `docs/glossary.md` | — | +2/−1 each | the J1 sentence |
| tests: `test_corewise` +98 code / +8 doc, `test_equality_semantics` +93 / +7, `test_dispatch` +20 / +3, `test_junk_coverage` +2, `test_packed_frontend` +7/−4 code, +4/−3 doc | | | |

Library total: +119/−59 code and +53/−30 docstring/comment lines, plus +4/−2 in the two docs pages. In `corewise.py`, about 30 of the +73 code lines are
the seven signatures, rewritten one argument per line with the new keyword and their shape comments.

**The private helpers in `corewise.py`.**
- `_mask_children(X, mask)`: one walk and one structure check, shared by the three recursions (`equal`, `dot`,
  `stack_dot`). Without it each recursion would carry the same five lines. Kept.
- `_selected(x, mask)`: `where(mask, x, 0)` on `x`'s own array module and dtype, with the broadcast check. It is used
  five times; `equal` now uses it as well, comparing `_selected(x)` with `_selected(y)` after checking the shapes.
  Kept.
- `_leaf_mask`: **folded into `_selected` before the gate.**

Per-leaf `None` masks are neither documented nor tested, and no code exists for them. A `None` leaf inside a mask tree
is still accepted silently (no selection on that leaf), because the `None` at the top passes down the same way.
Rejecting it would take one extra check. I did not add it; say if you want it.

**Docstring edits, by need.**
- **Needed by J1** (without the edit the sentence would be false). "Bitwise incl. padding" / "including padding" in:
  - `corewise_equal` and its return comment on `PackedVectors`, `UniformTuckerTensorTrain`, `UT3Weights`,
    `UT3Frame`, `UT3Variations`, `UT3FrameWeights`, `UT3Tangent`;
  - the cross-references in `allclose` of `UT3Frame`, `UT3Weights`, `UT3FrameWeights`, `UT3Tangent`;
  - `ExplicitEquality`'s bullet and `TypeError` message;
  - `docs/numerical_contracts.md:39` and `docs/glossary.md:678`.
- **Needed by J2:** `utv_corewise_inner`, whose docstring named the multiply (`ufv_apply_variations_masks`).
- **Needed by the new argument:** the signature comments, plus one sentence each in `dot`, `stack_dot`, `norm`,
  `stack_norm`, `equal`.
- **Asked for in your brief:** the "to compare the padding too: `corewise.corewise_equal(...)`" sentences.
- **Improvements kept:** the planned `stack_dot` doctest example, and half a sentence in `stack_dot` saying that a
  mask may carry the stack axes.
- **Improvements removed before the gate:** a paragraph in the module docstring of `corewise.py`, and an example in
  `corewise_equal`.

## Departures from the plan

1. **`UT3Variations.allclose` is defined twice** (today's lines 694 and 902). The second definition overrides the
   first: `rtol=1e-9`, reference `||other||`. I wired the live one and left the dead one exactly as it was (your
   ruling). The dead one still says "Bitwise incl. padding", which is now false but cannot be reached.
2. **The live `allclose` still takes the difference with `self - other`**, so its structural check
   (`_check_same_tangent_structure`) is kept. The norms are the masked `corewise_stack_dot(..., 1 + n_stack)`
   summed over `d`.
3. **`UT3FrameWeights.allclose` is one masked `stack_dot` over the tuple**, as the review asked. Only `UT3Weights`
   splits by family, because its families lead with `d` and `d+1`.
4. **J2 uses host masks and `where`, not `_zero_the_padding`.** Measured on a stacked tangent
   (`records/jaxpr_compare.py`):

   | masking | jaxpr equations | compiled HLO lines |
   |---|---|---|
   | today's multiply | 4 | 46 |
   | `_zero_the_padding` | 12 | 53 |
   | host masks + `where` | 2 | 47 |

   Host masks with `where` gives the smallest program. Each operand is selected by its own masks, as the multiply did.
5. **The library diff is larger than the plan's estimate of about 70 lines.** The cause is the seven signatures in
   the project's one-argument-per-line style, the helpers, and the docstrings.

## J2's measurements

`records/j2_measure.py` was run before and after the edit; `records/j2_compare.txt` holds the comparison.
- **Inner products:** 50 random tangent pairs at two shapes, with stacks C ∈ {(), (3,), (2,), (2,2)} and
  K ∈ {(), (2,), (3,)}. The padding of the variations held finite junk. Each pair was run in numpy, eager jax and
  `jax.jit`, at `n_stack` = full and 0.
- **`newton_cg`:** 6 steps each on `UNIFORM_MANIFOLD` and `UNIFORM_COREWISE`, from a clean start and from a start with
  finite junk in its padding. I compared the final supercores and the objective and gradient-norm histories.
- **Result:** 286 arrays, **0 bitwise differences**, after the final code.
- **What tests it:** `nan`/`inf` in the padding now leave `UT3Tangent.corewise_norm`, `corewise_inner` and
  `allclose` bitwise equal to the clean values. These tests failed on the old `utv_corewise_inner` (checked by
  swapping the file back).

## What a 2026.5.0 user sees change (for the release notes)

- **Changed behaviour:** `corewise_equal` on `UniformTuckerTensorTrain`, `UT3Frame`, `UT3Variations`, `UT3Tangent`,
  `UT3Weights`, `UT3FrameWeights` (and the branch-new `PackedVectors`) compares the masks and the shape bitwise, and
  the supercores on the real slots only.
  - Junk in the padding, even `nan`, no longer makes objects unequal; a `nan` object is now equal to itself.
  - A different padded width is still unequal.
  - Bitwise with the padding: `corewise.corewise_equal(a.supercores, b.supercores)`.
- **Fixes:**
  - `allclose` on `UT3Variations`, `UT3Weights`, `UT3FrameWeights` and `UT3Tangent` returned `False` when the padding
    held `nan`/`inf`; it now returns `True`.
  - `UT3Tangent.corewise_norm` and `corewise_inner`, and the uniform geometries' `inner`, returned `nan` when the
    padding held `nan`/`inf`; they now return the clean value.
  - With finite padding nothing changes, bitwise.
- **New:** `mask=` on `corewise.corewise_equal`, `corewise_dot`, `corewise_stack_dot`, `corewise_norm`,
  `corewise_stack_norm`, `corewise_err`, `corewise_relerr`. `mask=None` runs today's code.

## The gate (all green)

| step | command | result |
|---|---|---|
| changed modules' doctests, changed test files alone | `pytest --doctest-modules <6 modules>`; each test file | pass |
| full suite | `pytest tests/ -v -n 2 -p no:cacheprovider` | **2083 passed, 7 skipped, 1 xfailed, 96223 subtests**, 34 min |
| slow tier, serial | `T3TOOLBOX_SLOW_TESTS=1 pytest tests/test_oracle_sweep.py tests/backend/test_uniform_curvature.py tests/test_sampling_uniform.py -q` | **85 passed, 28831 subtests**, 29 min |
| module doctests, quickstart (tree) | `run_gate.sh doctest-modules doctest-quickstart` | 349 passed; 1 file, 0 failures |
| page doctests, Sphinx `-W` | on a copy (`git archive HEAD` + `git diff`), `run_gate.sh doctest-pages sphinx`; the Sphinx output was deleted afterwards | 47 files, 0 failures; 0 warning lines |
| floor (py3.9, numpy 1.22, jax 0.4.30), serial | each changed test file | test_corewise 9, test_equality_semantics 11, test_packed_frontend 44 (+1 skip), test_junk_coverage 7, test_dispatch 115 (+1 skip); the new dispatch test runs there |

**Tally against `k7/partABC_records/suite_v.log.gz`** (`k1/tally.py`; `records/tally.txt`): 11 nodes differ, none
red.
- The 10 new nodes: `TestCorewiseMask` ×5, `TestTheCorewiseMask::test_jit_and_grad`,
  `TestUniformEqualityReadsTheRealSlots` ×4.
- `test_junk_coverage::test_the_frontend` goes from 37 to 41 subtests. Two of these are my new rows
  (`UT3Tangent.corewise_norm`, `UT3Tangent.allclose`). The other two (`fitting.local_model (a user's frame)`,
  `newton_cg` row 2) were already in HEAD: they came with part ABC's later step (decision 186), so the baseline log
  predates them.
- The flipped `test_packed_frontend` assertions sit inside existing nodes, so their counts do not change.

## Notes and what I did not check

- `tests/test_equality_semantics.py:91` (`uf.corewise_equal(uf2)  # deterministic sweep: bitwise too`) now checks
  only the real slots. It is left as it is (review finding 1). `test_packed_frontend.py:459` now compares the arrays.
- `allclose` with `±inf` in the padding emits numpy's "invalid value in subtract" warning (`inf - inf` before the
  selection). The answer is right. Silencing it would add an `errstate` at three sites; not done.
- Not checked: the examples step; the full suite on the floor (only the changed files were run there); jax under the
  floor for the new tests beyond `test_dispatch`.

## After the review (trims, for size)

- The sentence "to compare the padding too: `corewise.corewise_equal(...)`" is removed from the six `corewise_equal` docstrings and now appears only in `docs/numerical_contracts.md`. The two "bitwise route" assertions in `tests/test_packed_frontend.py`, which repeated `test_corewise`, are removed, along with the `cw` import they used and the `test_pickle` docstring clause about them.
- Checks: doctests of the two touched modules (25 passed); `tests/test_packed_frontend.py` alone (45 passed, 474 subtests); doctests of `docs/numerical_contracts.md` (pass). Not run: the suite and Sphinx, as asked.
