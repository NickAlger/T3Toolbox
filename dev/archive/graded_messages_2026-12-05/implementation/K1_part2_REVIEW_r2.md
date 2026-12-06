SIGN OFF

# K1 part 2, build review, round 2

Reviewer 6 (Claude), 2026-12-01. The built part on `k1-wip` (uncommitted, against `HEAD` `e13699e5`), with the
implementer's response to round 1 (`K1_part2_RESPONSE_r1.md`). This round finishes what round 1
(`K1_part2_REVIEW_r1.md`, reviewer 5) left: the battery, the bridge through the oracle, the mutations, the check of
finding 1's change, and a fresh reading of the library diff. Round 1's established points (its §1 to §5, §9 to §11)
stand; I reran its three engine tools myself on the live tree (§1).

Methods traced to orient: `TuckerTensorTrain.probe` -> `probing.t3_probe` -> `sampling_variables` (the checks, the
packing after them, the cast, the uniform masking) -> the whole steps (`_modes`, `_with_K`, `_weighted_sum`,
`w_tilde_step`, `f_step`, `r_block_sumsq_step`, `Jp_norm_sq_step`) -> `jets._metric`; `probe_corewise_transpose` ->
`t3_probe_corewise_transpose` (a held `Jp`, no weight: the `_Jp.w_tilde` row); the oracle's `query` (the bridge).

## 1. Round 1's engine tools, rerun

On the live working tree (`PYTHONPATH=<repo> python -B <tool> --api new`, after the response's edit of `jets.py`):

- `engine_dense_pins.py`: **1,210 checks, 0 failed** (14 s);
- `engine_refusals.py`: **160 rows, 0 failed**;
- `metric_dtype_matrix.py`: **408 checks, 0 failed**.

## 2. The battery

A fresh `old` record from a `git archive` of `282b46a9` (`scratchpad/reviewer6/old282/`), a `part2` record of a copy of
the working tree, then `battery.py --compare bat/old bat/part2 --expect part2`. The output is **identical, line for
line, to the implementer's `k1/battery_old_vs_part2.txt`**:

- engine rows: **2,860 keys, 2,312 bitwise, 548 to rounding** (the "both" rows), 1,032 engine notes equal; PASS;
- other rows: 7,323 keys the same, 1,055 changed, in 27 cases, each a refusal through the bridge (15 oracle probe
  `block` cases, 8 optimizer runs, the display part, the jitted query part).

**How the `part2` form was added, read for a hidden difference.** `compare_part2` (new, `battery.py:463-515`):
- the engine key sets must be equal (a case that raises on one tree only loses its arrays: a mismatch); the engine
  notes must be equal;
- a key is bitwise when dtype, shape and bytes agree; the tolerance applies only to keys containing `/both/` or
  `/both float32`, at `1e-13` (float64) or `1e-6` (float32), with dtype and shape still required equal;
- a part that raises as a whole is recorded as a note on the part's name (`main_record`'s new `try`), which falls in
  the "other" rows, and its engine keys go missing, so an engine part that raised would show as a key mismatch.

One way it could hide something: a case that raises **on both trees** has equal notes and no arrays, and passes. I
checked the records directly: **no engine note is a `raises` on either tree** (and `old` raises only in the seven
`batch/*/check_bad` rows, which are meant to). Of the non-engine rows, **no array present on both trees differs**; 773
arrays are on the old tree only (the refused cases), none on `part2` only. So the 27 changed cases are refusals and
nothing else.

The four `engine_dtype/` rows (new in the `part2` form) are compared against the old tree's one-weight call with the
same values, bitwise: float32 in every row on both trees, as the handover says.

## 3. The bridge through the oracle

With `block_weight=None, full_weight=batch.weight`, a batch either runs with the same numbers or is refused. Two
sources:

- **The battery's oracle rows** (above): no array on both trees differs; every changed case is refused.
- **By hand**: `k1/reviewer_tools/bridge_by_hand.py` (new) records `LeastSquaresOracle().query` on `HEAD` (an archive
  of `e13699e5`, before part 2) and on part 2, for the seven jet cases × manifold, corewise, uniform × `C = ()` and
  `C = (2,)` (with `y`'s `C` of 1 on the stacked model), on the whole batch and on `take([0, 2, 5])`, with `f`, `g`,
  `r`, `r_block_sumsq`, `y_block_sumsq`, `f_resolution` and, off uniform, `Jp`, `Kp`, `JtJp`; the weight is:
  - `blocks_to_weight` of a block table (`btw`);
  - a full weight per entry (`full`);
  - a full weight with `W` and `C` of 1 (`W1`, the new rule's typical weight; `take` keeps it);
  - for apply with jets, a full weight with a jet axis of 1 (`jet1`, legal before, refused now);
  - plus one jitted apply query with a `blocks_to_weight` weight (the battery's only jitted row is probe, refused).

  Result: **91 cases bitwise the same on both trees** (apply and entries `btw`, every `full` and `W1`, every `C = 1`
  `y`, the jitted apply query); **25 refused on part 2 only** (probe `btw`: the edge of 1; apply `jet1`); none raises
  on both; none runs on part 2 only; **none runs with other numbers.**

## 4. Finding 1's change (the response)

Checked by diff and by bytecode. `git diff HEAD -- t3toolbox/backend/jets.py` is `_metric` (new) and one docstring
line of `_omega_squared`. I compiled today's `jets.py` and compared every function's code object (bytecode, names,
constants but the docstring) with `t3toolbox/backend/__pycache__/jets.cpython-311.opt-1.pyc`, written at 00:56 during
the build, before the response: **every function's code is the same; only the docstrings of `_metric` and
`_omega_squared` differ.** No other library file was written after 01:05:46. The new texts are `prose_edits.md` §3.9
as recorded, and they are true of part 2's tree. Finding 1 is resolved in `jets.py`; see finding 2 for the same claim
elsewhere.

## 5. Mutations

`k1/reviewer_tools/part2_review_mutants.py <repo> <scratch> --tests tests/test_engine_data_space.py`. The driver
copies `t3toolbox/` and `tests/`, replaces one exact text (asserted to occur once), and runs the three engine tools
and the test file (`-x -n 2`, `python -B`). I read reviewer 5's twelve mutants and added ten (M13 to M22): the block
weight's check skipped; the modes of a probe `y` not compared; a tuple block weight accepted; `_with_K` placing `K`
before `W`; `Jp_norm_sq_step` dropping the block weight; `r_block_sumsq_step` dropping the full weight; the full
weight's jet axes loose; `y` unmasked on uniform; a ragged `y` on uniform checked against the padded `N`; `f_step`
dropping the full weight. The orchestrator's three examples are M7 (the packing moved before the checks), M5 (the
block weight masked on uniform) and M4 (the full weight left unmasked).

| Mutant | dense pins (failed / checks) | refusals (of 160) | dtype (of 408) | `test_engine_data_space` |
|---|---|---|---|---|
| M1 block row right-aligned | 81 / 907 | 3 | crash | 74 failed |
| M2 block weight after the flip | 174 / 1210 | 0 | 0 | 56 failed |
| M3 full weight's size-1 `W` read as exact | 32 / 866 | 24 | 0 | 60 failed |
| M4 full weight unmasked on uniform | 18 / 1210 | 0 | 0 | 2 failed |
| M5 block weight masked on uniform | 53 / 637 | 29 | 0 | 4 failed |
| M6 `_with_K` skipped | 58 / 752 | 0 | 0 | 144 failed |
| M7 packing before the checks | 0 | 2 | 0 | 4 failed |
| M8 `_metric`'s dtype from `r_X` alone | 0 | 0 | **56** | **passes** |
| M9 every mode reads mode 0's block row | 168 / 1210 | 0 | 0 | 54 failed |
| M10 probe full weight's modes not compared | 0 | 3 | 0 | 2 failed |
| M11 `y` allowed a size-1 `W` | 0 | 16 | 0 | 6 failed |
| M12 `b**2 f` for both | 247 / 1210 | 0 | 105 | 36 failed |
| M13 block weight's check skipped | 0 | 32 | 0 | 14 failed |
| M14 probe `y`'s modes not compared | 0 | 2 | 0 | 1 failed |
| M15 tuple block weight accepted | 0 | 10 | 0 | 6 failed |
| M16 `_with_K` places `K` before `W` | 38 / 884 | 0 | 0 | 72 failed |
| M17 `Jp_norm_sq` drops the block weight | 49 / 1210 | 0 | 0 | 122 failed |
| M18 `r_block_sumsq` drops the full weight | 71 / 1210 | 0 | 0 | **passes** |
| M19 full weight's jet axes loose | 24 / 938 | 21 | 0 | 42 failed |
| M20 `y` unmasked on uniform | 12 / 1210 | 0 | 0 | **passes** |
| M21 ragged `y` on uniform checked against `N` | 0 | 4 | 0 | 2 failed |
| M22 `f_step` drops the full weight | 71 / 1210 | 0 | 0 | 187 failed |

(A smaller check count means the tool stopped a configuration at its first error.)

- **Every value mutant is caught by the dense pins.** Every structural mutant is caught by the refusal table (M7: the
  numbers are unchanged, the message is not). All 22 are caught by at least one of my tools.
- **M8 survives the tests, and that is right on part 2's tree.** The engine casts every input to the common dtype
  before any step, so `_metric`'s own dtype rule cannot change an engine result. Only a direct call sees it (the
  dtype matrix catches it). Part 3's public metrics call `_metric` directly: **their tests must catch M8**. A note
  for part 3's review.
- **M18 and M20 survive the part's own file and are caught by the other engine tests.** Rerun against
  `test_engine_data_space.py`, every `tests/test_sampling_*.py` and `test_block_sums.py`: M18 gives 144 failed, M20
  114 failed. The gaps in the part's anchor file are finding 4.
- **The implementer's eleven**, three rerun with its own driver (`k1/part2_mutations.py`): "the block weight not
  counted for the dtype", "the block weight's shape not checked", "the full weight not masked on the uniform layer".
  Each is CAUGHT, with the same counts as `k1/part2_mutations.txt`, and its targeted tests pass unmutated.

## 6. My fresh reading of the library diff

`git diff HEAD -- t3toolbox`, read as its maintainer would read it.

**The checks are where they belong.**
- `_check_y` / `_check_full_weight` run on the objects as given, against `N_i` (ragged) or `N` (packed), before
  anything is cast and before a ragged probe object is packed on the uniform layout
  (`sampling_variables.py:1962-1975`). `_check_block_weight` runs whenever a block weight is given, whatever is
  wanted, as the other two do.
- The masking: `y` and the full weight always on the uniform probe layer (`:1999-2007`); the block weight never (no
  `_UNIFORM_MASKS` entry). The jax decision reads both weights (`:1981`); the dtype counts a weight only where a row
  reads it, as before.
- The steps: every weight product goes through `jets._metric`. `_with_K` applies to the full weight only. The block
  row is left-aligned by the reshape in `_metric`, so `K` (after `W`) needs no placement. In `w_tilde_step` the
  weights are applied before the flip.

**Nothing computed that is not needed.** A block weight or full weight that no row reads is neither cast nor masked,
as before. `_metric` forms `block**2 * full**2` only when both are given. One cost that is not new: the checkers read
each mode's array (`value[i]`) when only its shape is needed. On an eager jax packed `y` that is `d` slices per
checker per call; under jit they are dead code. It was so in `_check_data_space` too, and K3 replaces the checkers. A
note, not a finding.

**Simpler, as the design allows (minor, taste; not a finding):** the four `setting.box if setting.kind != 'entries'
else ()` (and `... else 0`) in `_data_space_arrays`, `_check_y`, `_check_full_weight`, `_check_block_weight` are dead
branches. `setting.box` is `tuple(n + 1 for n in order)` (`:1091`), and the engine refuses entries with an order other
than `()` (`:1600`), so `box` is already `()` for entries.

**Texts.** All read against the code. Two are not true of part 2's tree (findings 2 and 3 below). One more is loose
but not false: the steps' comment says a data-space object has each axis "z's size or, on a stack axis, 1", which is
looser than `y`'s rule (no `W` of 1). It is a summary of all four objects, and the parenthesis points at the checks.

## 7. Findings

- **Finding 1 (minor, round 1): resolved** in `jets.py` (§4).
- **Finding 2 (minor): `_weighted_sum`'s docstring makes the same "one place" claim** (`sampling_steps.py:968-969`):
  "``M = block_weight**2 * full_weight**2``, formed by ``jets._metric``, the library's one place for it." On part
  2's tree, and by design for good, the dense reference forms the same `b**2 f**2` itself
  (`sampling_definitions._weight_squared`, `:725-746`), so that its errors cannot correlate with the engine's. The
  response missed this line, and ruling 45 ("a docstring describes the tree of its own part") covers it. To resolve:
  "the engine's one place for it", or drop the clause. The steps' comment ("Every product of a weight is
  jets._metric's", `:915`) is true of the steps module and can stay.
- **Finding 3 (minor): the engine's `block_weight` annotation is narrower than what it accepts and documents.**
  `sampling_variables(..., block_weight: typ.Optional[NDArray] = None, ...)` (`sampling_variables.py`, the
  signature; also `computed_names`) is the note's §4.2 signature. But the engine accepts a Python number for entries
  (the refusal table's row "block a Python float": ok), and its docstring says "one array (a number for entries)".
  Ruling 43 asked for `typ.Optional[typ.Union[NDArray, float]]`. `_check_block_weight` and `_metric` carry that
  type; the public parameter does not. The steps' `Optional[NDArray]` is right (they get the cast array). To resolve:
  annotate the engine's and `computed_names`' `block_weight` as `typ.Optional[typ.Union[NDArray, float]]` (the
  comment column may need a continuation line, as in the steps), or record why not. A signature change, so it is the
  orchestrator's to allow in this part or carry to part 3, which writes `entries_data_metric` with that type.

- **Finding 4 (minor): two gaps in the part's anchor file, `tests/test_engine_data_space.py`.** The suite covers
  both (§5), so nothing is unprotected.
  - (a) `TestAgainstTheReference` compares `f`, `r`, `w_tilde`, `g` and the `K` variables, but not `r_block_sumsq`.
    That is one of the four weighted steps whose arithmetic part 2 rewrote, and the reference has it
    (`sdef.r_block_sumsq`). Mutant M18 (the full weight dropped there) passes the file. To resolve: add
    `'r_block_sumsq'` to `PLAIN` (`:120`).
  - (b) `y`'s uniform mask is not tested alone. `test_finite_junk_in_the_padding_of_y_and_the_full_weight` always
    passes a masked full weight, which zeroes `M r` on the padding and hides junk in `y`'s padding. So M20 (`y`
    unmasked) passes the file. To resolve: one subtest with the packed junk `y` and no full weight (or
    the block weight only).

No blocking or should-fix finding.

## 8. What I ran

All in `scratchpad/reviewer6/`, `python -B`, the `t3toolbox` environment, one heavy run at a time. Nothing in the
repository was written but this file, `k1/reviewer_tools/bridge_by_hand.py` (new), ten mutants appended to
`k1/reviewer_tools/part2_review_mutants.py`, and my section of `K_REVIEWER_CARRYOVER.md`.

- the three engine tools on the live tree (§1);
- `battery.py` `old` on `git archive 282b46a9` (13 s), `part2` on a copy of the working tree, `--compare --expect
  part2`, and a direct read of both records (§2);
- `bridge_by_hand.py` on `git archive e13699e5` and on the copy, and its comparison (§3);
- the bytecode comparison of `jets.py` (§4);
- the 22 mutants against the tools and `test_engine_data_space.py`; M18 and M20 against the engine test files; three
  of the implementer's mutations with its driver (§5).

No suite run: the part's test files changed in no way since round 1's tally and validity check, which stand. Nothing
is left running.

## Verdict

**SIGN OFF.** The battery, the bridge, the mutations and round 1's checks all hold. Findings 2 to 4 are minor:
- 2 and 3 are text and annotation. Finding 3 is a signature, the orchestrator's call;
- 4 is two test additions to the anchor file, whose cases the suite already covers.

They can be made in this part or carried to part 3 at the orchestrator's choice.
