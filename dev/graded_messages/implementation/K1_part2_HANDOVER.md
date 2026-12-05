# K1 part 2 handover: the engine and its steps on the two weights

Implementer (the fourth), 2026-11-30 23:50 to 2026-12-01, on the local branch `k1-wip` (head `a68a8989`, parts 0 and 1
committed), uncommitted. Part 2 of `K1_DESIGN_NOTE.md` (§2.2 part 2, §4.2, §4.3, §6.1 to §6.4, §7) with
`k1/prose_edits.md` §3's texts (signed off, `K1_part2_PROSE_REVIEW_r2.md`, A and B folded), rulings 26, 38 to 40, and
the orchestrator's three points of the build (check before packing; the block weight's annotation; red outside the
suite recorded by a run).

**Status:** complete (2026-12-01 01:40 CT). The branch is red by design in 172 test nodes, every one recorded by a run
and classified by cause (§3); nothing is red for a reason not named. Nothing is left running.

**Methods traced first** (the maintainer's instruction): `TuckerTensorTrain.probe` (`tucker_tensor_train.py:3660`) →
`jets.check_sample` → `probing.t3_probe` (`backend/probing.py:46`) → `sampling_variables.sampling_variables` (the
setting, `_check_stacks`, the uniform packing and masking, `_run`) → the whole steps; `probe_corewise_transpose`
(`:3817` → `t3_probe_corewise_transpose`, `probing.py:260`: the engine with a held `Jp`, the `_Jp.w_tilde` route with no
weight); `__add__` (`:1949` → `t3_linalg.t3_add`). Then whole, for part 2: `backend/sampling_variables.py` (the module
docstring and its tables, `_closure_facts`, `computed_names`, `_check_data_space`, `_check_stacks`, `_cast`, `_leaves`,
`_masked`, `_UNIFORM_MASKS`, `_ARGUMENTS`, `HeldVariables`); `backend/sampling_steps.py:905-1112` (`_modes`, `_with_K`,
`_weighted_sum`, the four steps, `r_step`); `backend/jets.py` (`_lowest_precision_dtype`, `_omega_squared`,
`_check_pair`, `data_metric`, `blocks_to_weight`, `_flipped`); `backend/fitting.py` (`LeastSquaresOracle.query`);
`ut3_operations.pack_vectors`, `pack_if_ragged`, `_pack_data_space`.

## 1. What changed

### Library (4 modules)

- **`backend/jets.py`: `_metric(r_X, block_X, full_X, gamma, xnp)`** (new, private, after `_check_pair`): the one place
  `block**2 * full**2` is formed. Its docstring is `prose_edits.md` §3.9 verbatim (with round 2's re-fill B). The
  dtype rule as the definition: the lowest floating precision of `r_X` and every weight given
  (`_lowest_precision_dtype`, so the default float when none is floating and jax's own float as the cap), `r_X` and
  each given weight cast to it, each square formed in it, `(b*b)` reshaped left-aligned onto `r_X`'s leading axes,
  `(b*b) * (f*f)` only when both are given, then `* r_X`, `gamma` last, cast. No checks. **`data_metric` is not
  changed** (decision 1, §4).
- **`backend/sampling_steps.py`:** the whole steps' comment (§3.6); `_modes` (a docstring added; yields `(array, its
  block row, its full weight's array, edge axes)`); `_with_K` on the full weight only; `_weighted_sum`; the four steps
  `Jp_norm_sq_step`, `w_tilde_step`, `f_step`, `r_block_sumsq_step` take `(value, block_weight, full_weight, *, ...)`,
  every product of a weight through `jets._metric`; `r_step`'s `y` comment and docstring (§3.8). The per-mode
  structure is kept (K5's).
- **`backend/sampling_variables.py`:**
  - the signature (`block_weight`, `full_weight` in `weight`'s place; note §4.2 verbatim) and `computed_names`'
    (both "not read"); the docstring texts of §3.1 to §3.3;
  - the checks: `_check_data_space` becomes `_data_space_arrays` (the reader), `_check_y`, `_check_full_weight`,
    `_check_block_weight` (§3.5's docstrings): `y` exact but each `C` axis 1 or full; the full weight exact but each
    `W` and `C` axis 1 or full; the `d` arrays of a probe `y` (full weight) with one pattern of size-1 `C` (`W` and
    `C`) axes, refused naming `np.broadcast_to`; the block weight of the block shape exactly, a tuple or a list a
    `TypeError`. They run before anything is cast, and **before the packing** of a ragged `y` / full weight on the
    uniform layout (moved after the checks; the orchestrator's point 1), which is now `pack_if_ragged(value, N)`
    (`_pack_data_space` is no longer called);
  - uniform masking: `y` and the full weight always masked (the edge-of-1 branch gone), the block weight never (no
    `_UNIFORM_MASKS` entry); `_ARGUMENTS` with both names; the dtype count and the cast read both weights (they are
    inputs where a row reads them, as `weight` was);
  - the four `Rule` rows in the table's overflow form (§3.4, exactly; no other row moves: `git diff` shows only them);
  - the module docstring: `reads`, the five table rows (`_Jp.w_tilde` twice), the held-`Jp` and uniform paragraphs,
    `HeldVariables`' and `_check_stacks`' paragraphs (§3.4).
- **`backend/fitting.py`:** the bridge in `LeastSquaresOracle.query` (§3.10, with its two-line comment):
  `block_weight=None, full_weight=batch.weight`. Nothing else in the fitting layer.

### Tests (15 files)

- `tests/test_engine_data_space.py` (rewritten per the note's §6.2; module docstring updated):
  - `TestAgainstTheReference`: the engine gets the reference's pair `(block_weight, full_weight)` (no old form); a
    fourth problem **`coinciding`** (`N = (3, 3, 3)`, `W = (3,)`, the curve `F = (3,)`, `d = n + 1`), where a weight
    on a wrong axis cannot fail by shape (§2: the right-aligned mutant ran and was wrong by value only there for
    probe);
  - `TestTheCheck`: `test_other_forms_raise` re-ruled cell by cell for `y` and the full weight on a stack `C = (2,)`,
    three kinds; new `test_the_modes_of_a_probe_object_agree_in_everything_but_the_edge` (ruling 39) and
    `test_the_block_weight_has_the_block_shape_exactly` (E3b included); `test_a_packed_object_has_an_edge_of_1_or_N`
    renamed **`test_a_packed_object_has_the_edge_N`** (an edge of 1 now refused, `y` and the full weight);
  - `TestAZeroWeightDeletesASample`: M2's per-sample weight written out on the jet axes and the edge (same values);
  - new **`TestAZeroBlockDeletesTheBlock`** (note §6.3 part 2);
  - `TestStackedDataAreSeparateFits`: a block weight added (one table for every element of `C`);
  - `TestTheUniformEdgeOfOne`: its first three tests are refusals (both layouts; the third asserts the message names
    `np.broadcast_to` on the uniform layout too, so the check comes before the packing); the fourth (`1e200`) kept;
    new `test_finite_junk_in_the_padding_of_y_and_the_full_weight` (both weights, packed with junk or ragged);
  - `TestTheLaws`: `full_weight=`.
- The engine tests of the note's list: the block weight from `problem.blocks(kind, case)` (the blocks; the engine
  took `blocks_to_weight` of them through `problem.data` before) in `test_sampling_variables`, `_corewise`, `_apply`,
  `_entries`, `_identities`, `test_sampling_graph`; the blocks themselves in `test_dispatch`'s five engine rows; the
  identities' expectations keep reading the placed weight of `problem.data`.
- `test_sampling_stacks` and `test_sampling_uniform`: their `Case`s gain a `block_weight` drawn **last** (so every
  earlier draw is M2's), passed beside the per-entry full weight on both layouts and to the reference anchor.
- `test_sampling_variables.TestResultDtype`: two rows, a float32 block weight and a float32 full weight against
  float64 data give float32 (the prose review's dtype check, as a test).
- `test_block_sums`: the engine half of `test_engine_and_oracle` gets `y` and the full weight written out but on the
  stack axes (`written_out`) and the per-block weight as the block weight (`engine_weight`); `TestNoWeight`'s "blocks
  of ones" is `block_weight=` ones. The oracle half is unchanged (part 4's).
- `test_least_squares_oracle`: its engine and `computed_names` calls pass `full_weight=b.weight` (the bridge's form,
  the note's "the keyword").
- `test_contractions_sharding`, `test_sampling_typed`: the keyword (§3.11 item 5).
- `test_sampling_graph.test_the_direction_operands_and_their_masks`: `_ARGUMENTS` minus both names.
- `test_sampling_definitions.Problem.data` (ruling 38): the blocks placed by a loop of the file's own, no
  `jets.blocks_to_weight` (the same values and shape).

### Records (`k1/`)

`battery.py` (the form `part2`, the dtype rows, `--expect part2`, a part that raises recorded),
`battery_old_vs_part2.txt`;
`diff_audit.py` (BTW-REASON), `part2_reasons.py`, `full_weight_reasons_part2.tsv`, `part2_audit.txt`;
`part2_mutations.py`, `part2_mutations.txt`; `part2_kept_text.txt`; `signatures_after_part2.md`; `tally.py --part=2`,
`tally_part1_vs_part2.txt`; `part2_suite_v.log.gz`; `part2_EXPECTED_RED.txt`; `part2_outside_suite.txt`.

## 2. The tests added or rewritten, and what each establishes

The oracles (note §6): the reference (part 1, pinned against brute force), the laws, the ragged layer for the uniform
one, refusals; never the engine against itself or a helper that calls it, except where a test's subject is a
self-consistency (the stacked call against the unstacked one; the identities), as before.

- **`TestAgainstTheReference.test_the_engine_is_the_reference`** (the anchor): the engine and the reference get the
  same `(block_weight, full_weight)` over M2's seven patterns, `K = (2,)` element by element (`Jp`, `Jp_norm_sq`,
  `JtJp`, `Kp` with block weights: the block weight is left-aligned with `K` behind it, untouched by `_with_K`),
  three kinds, four jet cases, four problems: `small` (`F = W = N_1` at the curve), `tails` (`W = (2, 2)`), `W = ()`,
  and the new `coinciding` (every size 3 at the curve, `d = n + 1`). The block tables are drawn at random (no two
  slots equal on any jet axis). 252 subtests.
- **The refusals, cell by cell of the note's §4.2 table** (`TestTheCheck`): for `y` (three kinds on `C = (2,)`)
  exact and `C` of 1 pass; `W` of 1, `W` and `C` of 1, a stack `K`, a jet axis of 1, an edge of 1, `d - 1` arrays, a
  packed mode axis of 1, a tuple for apply / entries refused. For the full weight: exact, `W` of 1, `C` of 1, both of
  1 pass; `K`, an axis neither 1 nor its size, a jet axis of 1, an edge of 1, `d - 1`, a packed mode axis of 1, a
  tuple for apply / entries refused. The modes' agreement: a `y` with `C` of 1 in one mode, a full weight with `W` of
  1 (or `C` of 1) in one mode: refused, the message naming `np.broadcast_to`; each pattern in every mode passes
  (ruling 39: not against the reference, which reads mode by mode). The block weight: the block shape passes; the old
  placed form, one axis more, one slot more, the E3b `(d,)` table and a row `F` (probe) refused; a tuple and a list a
  `TypeError`; a Python number passes for entries; the E3b `(d,)` table is legal for apply. A packed `y` or full
  weight: the edge `N` passes, 1 and `N - 1` refused.
- **`TestAZeroBlockDeletesTheBlock`** (new, note §6.3): a block weight of 0 at one block (probe mode 1 at its last
  slot on the first jet axis; apply that slot; entries the one block) gives the reference's `f`, `g`, `Jp_norm_sq`,
  `JtJp` with a full weight of 0 on that block's entries and the block weight elsewhere, and `f` = half the
  reference's unweighted block sums of the other blocks times their block weights squared; the block's deletion is
  visible (nonzero block weight changes `f`). On `small` (coinciding sizes) and `tails`, three jet cases.
- **`TestAZeroWeightDeletesASample`** (kept): the per-sample full weight written out (same values), so the law holds
  with the new rule; ragged and uniform.
- **`TestStackedDataAreSeparateFits`**: with a block weight beside the per-entry full weight, element by element of
  `C`.
- **The uniform layout**: `test_finite_junk_in_the_padding_of_y_and_the_full_weight` (packed `y` and full weight
  with junk `1e3 * N(0, 1)` in the padding, a random block table: the ragged values; and ragged in); the `1e200`
  test (the full weight masked always: its mutant is caught); `test_sampling_uniform`'s matrix now carries a block
  weight on both layouts with its garbage-padded `y` and full weight (finite garbage, M2's).
- **The dtype** (`TestResultDtype`): a float32 block weight, or a float32 full weight, with float64 data gives
  float32 (prose review r1, finding 1, as a test; the battery's dtype rows too).
- The other engine tests keep their assertions; their block weight is the blocks the engine used to get placed.

## 3. The gate (part 2's)

Times from `date`; logs kept in `k1/` (or named in scratch, `scratchpad/implementer4/`).

- **`jets._metric`** before anything called it: `scratchpad/implementer4/metric_check.py` (bitwise and dtype against
  `data_metric` over `r` float32/64, a weight float32/64/int64, `gamma` None/float/float32, as full and as block
  weight; two weights' dtype the lowest of the three; an index loop on a packed probe `r` with `K`; each mode bitwise
  the packed one; entries with a number) and `k1/part2_metric_dtype.py`: all pass.
- **Targeted run** of the 15 changed test files and four more engine files (`-n 2`, 18 min): 148 failed counting
  subtests, 368 passed, 24,133 subtests; every red section the new rule (or a consequence). It found nothing
  missed by the scripted edits.
- **The suite, `-v`, `-n 2`, on the final tree** (`k1/part2_suite_v.log.gz`; started 01:05:55, after the last
  library edit at 01:05:48): `645 failed, 1795 passed, 5 skipped, 1 xfailed, 1 warning, 89625 subtests passed in
  1532.74s (0:25:32)` (pytest counts failed subtests in "failed"). An earlier run on the tree before the rename of
  §4 item 10 had 646 failed: the one more was `test_jets...test_no_backend_module_calls_a_checker`, mine, fixed.
- **The expected red** (`k1/part2_EXPECTED_RED.txt`, written by `k1/part2_red.py` from the log, per subtest, each with
  the cause read off its own traceback): 172 nodes; 461 subtests or nodes `[1/2]` (a probe full weight with an edge of
  1: `blocks_to_weight`'s output, from a per-mode weight, the translation, `_fits.fit`, or the `k!` table of
  `prepare_derivative_data` for every probe derivative fit), 173 `[3]` (a `y` with a size-1 `W` or edge reaching the
  engine through the oracle: `test_block_sums`' oracle half, `test_oracle_data_space.TestFResolution` and
  `TestUnbiasedOverEverySubset`), 6 `[4]` (an apply full weight with a jet axis of 1, hand-built), 5 `[C]`
  consequences (a test's final assertion reads what its red subtests fill: `test_block_sums`' subtest count,
  `test_sigma_min_...`, `test_the_records`, `test_retract_...` with M2's same three); **0 unexplained**. By file:
  `backend/test_curvature` 34, `backend/test_optimizers` 30, `backend/test_uniform_curvature` 24, `test_fitting` 21,
  `test_dispatch` 19, `test_optimizers_frontend` 15, `backend/test_optimizer_display` 7, `test_least_squares_oracle`
  6, `test_oracle_data_space` 4, `test_oracle_sweep` 3, `backend/test_padded_start` 3, `test_block_sums` 2,
  `backend/test_zero_reference` 2, `test_jax_absent` 1, `backend/test_uniform_fitting` 1 (172 node lines).
  - **Checked against prose §3.11 both ways:** every red node is one of its items. **Predicted red and green:**
    `test_block_sums.TestSharedData` (item 3): it wants `y_block_sumsq` only, which the oracle sums from the batch
    with no engine call (`backend/fitting.py`, `if engine_want:`), so its `y` never meets the new check; it changes
    with part 4's batch check. And item 3's "directly at the engine, nothing else": the one direct engine call red is
    `test_least_squares_oracle...test_computed_names_is_what_the_engine_runs` (§4 item 6).
  - Part 4's green run is the first check of part 2's engine on the cases these red nodes hide (note §2.2).
- **Tally** against part 1's log (`k1/tally_part1_vs_part2.txt`, `tally.py --part=2`): 1,896 → 1,900 nodes; 183
  differ = the 172 red ones and 11 green: the new `TestAZeroBlockDeletesTheBlock`, `test_the_block_weight_has_the_
  block_shape_exactly`, `test_the_modes_of_a_probe_object_agree_in_everything_but_the_edge`,
  `test_finite_junk_in_the_padding_of_y_and_the_full_weight`; other subtest counts in `TestAgainstTheReference` (189 →
  252: `coinciding`), `test_other_forms_raise` (7 → 50), `test_a_packed_object_has_the_edge_N` (renamed, 3 → 6),
  `test_mixed_edges` (2 → 8), `test_modes_with_different_size_1_axes` (3 → 4), `test_y_and_the_weight_constant_over_
  the_edge` (8 → 12), `TestResultDtype.test_float32_anywhere_read_gives_float32` (4 → 6). No node lost.
- **Outside the suite** (the orchestrator's point 3; `k1/part2_outside_suite.txt`, by a run of the gate's four steps
  after the suite): module doctests **321 passed**; quickstart pass; pages: `docs/fitting_and_optimization.md` 35
  failed examples, 5 refusals (items 1 and 2) and 30 NameErrors downstream of them; examples: 4 of 14 exit 1 on the
  refusal: `fit_hilbert_uniform_probe_derivatives_newton_cg.py`, `fit_probe_display.py`,
  `fit_shared_factors_jetted_probes.py` (item 2, the reviewer's three) and `fit_per_mode_weight_probes.py` (item 1:
  a per-mode `weight=` in the old call form). Lowest MemAvailable in those steps 9.5 GB; the suite's not measured.
- **The battery** (`k1/battery_old_vs_part2.txt`; old record regenerated on `git archive 282b46a9`, the `part2` one
  on the final tree): **engine rows PASS**, 2,860 keys: 2,312 bitwise (every single-weight row, dtype included),
  548 "both" rows to rounding (1e-13; the float32 "both" dtype row to 1e-6); the four dtype rows float32 on both
  trees (a float32 block weight, a float32 full weight, float32 data, both weights float32, against float64 data).
  Other rows: 7,323 keys the same; 27 cases changed, each a refusal through the bridge of a probe block weight or a
  probe derivative fit (`oracle/probe.../block` 15, the display, the jitted query, 8 optimizer runs), as §3.11 says.
- **Audit (c)** (`k1/part2_audit.txt`, `diff_audit.py HEAD --part 2 --reasons k1/full_weight_reasons_part2.tsv`):
  **PASS**. W-BLOCK 34, W-FULL 19, W-GONE 10 (the re-ruled refusal tests, the `test_block_sums` engine calls now by
  `**engine_weight(...)`, `TestAgainstTheReference`'s `**reference`: read by hand), BTW-OK 7, B-PAIRED 6, B-REASON 42,
  F-REASON 39, BTW-REASON 2. Blind spots met: `**reference` and `**{key: form(value)}` (a string key) in
  `test_engine_data_space`, `**engine_weight(...)` and `**weights` in `test_block_sums` (the dicts they unpack are
  seen where built). Audit (a): no tolerance changed; the removed assertions are in the tests §6.2 re-rules and the
  `_ARGUMENTS` pin of `test_sampling_graph`.
- **Mutations** (`k1/part2_mutations.txt`, `k1/part2_mutations.py`, a scratch copy, `python -B`): **11, all CAUGHT**:
  the block weight unsquared in `_metric`; the block row right-aligned (on `coinciding` it runs and is wrong by
  value, checked directly for probe and apply); `_with_K` skipped for the full weight; `y` allowed a size-1 `W`; a
  full weight's size-1 `W` read as exact; the full weight not masked on the uniform layer; the block weight applied
  after the flip in `w_tilde_step`; the modes of a probe full weight not compared; the block weight's shape not
  checked; the block weight not counted for the dtype; every mode reading mode 0's block row.
- **Kept text** (`k1/part2_kept_text.txt`): `fitting` 2 changed (`LeastSquaresOracle` and its `query`: the bridge);
  `jets` 1 added (`_metric`); `sampling_steps` 8 changed (`_modes`, `_with_K`, `_weighted_sum`, the four steps,
  `r_step`); `sampling_variables` 10 changed (the module docstring, `_RESIDUAL_ROWS`, `_DOT_SUM_ROWS`, `_ARGUMENTS`,
  `HeldVariables` and its docstring, `_check_stacks` (docstring only), `_UNIFORM_MASKS`, `computed_names`,
  `sampling_variables`), 4 added (the reader and the three checkers), 1 removed (`_check_data_space`). Every other
  statement byte for byte. The `Rule` table: only the four rows (the diff shows nothing else).
- **Module doctests** of the changed modules: in the 321 above (19 for `sampling_variables`, `sampling_steps`,
  `jets` alone, run at step 3).

## 4. Departures from the note and the prose, and choices

1. **`data_metric` is not routed through `_metric`** (the note's §4.3 says `_metric` "replaces `_omega_squared` and
   the inner loop of `data_metric`"). In part 2 `data_metric` is the old metric that the battery and
   `k1/part2_metric_dtype.py` compare `_metric` with, and `_omega_squared` still serves `dual_jet_to_jet` (part 3
   removes it). So `_metric`'s docstring, "the only place in the library where the weights are squared and
   multiplied", is true of the two weights now, and of every weight once `data_metric`'s callers move (parts 3 to 5).
   Part 3, which writes the public metrics on `_metric`, may route `data_metric` through it too.
2. **Precise types where the note said `typ.Any`** (the `typ.Any` rule; the orchestrator's point 2): `_metric`'s
   `block_X` `Optional[Union[NDArray, float]]`, `full_X` `Optional[NDArray]`, `gamma` `Optional[Union[float,
   NDArray]]`; the steps' (and `_modes`', `_weighted_sum`'s) `block_weight` `Optional[NDArray]`, narrower than the
   orchestrator's `Optional[Union[NDArray, float]]` and true: the steps get it from the engine after its cast to an
   array (a 0-d array for entries); `_check_block_weight`'s `Union[NDArray, float]`. So the comment columns of those
   headers moved (`_metric` 60, the steps 48), and their comments are shortened where the parameter's name says what
   the note's comment said.
3. **Line layouts beyond the signed-off prose** (each forced, each minimal): the module docstring's `reads` bullet
   re-filled from its changed line to its end (the prose's after-line ends "its first" and drops "read is the TT
   store it", which had to go on); `computed_names`' "the two weights" line was 122 columns (re-filled with the next
   one); `Jp_norm_sq_step`'s third docstring line was 121 (split before "not."); the over-long shape comments of
   `_modes` (`value`), `_with_K` and `w_tilde_step` (`r`) wrapped onto a continuation line (their headers change
   anyway); `_ARGUMENTS`' comment's first fragment moved to its own line (the frozenset no longer leaves room; its
   three other lines byte for byte). The held-`Jp` paragraph keeps the prose's short line "vector itself). The
   transposes".
4. **The checks before the packing** (the orchestrator's point 1, and the carry-over): the engine packs a ragged
   probe `y` / full weight on the uniform layout only after `_check_y` / `_check_full_weight`, so a disagreement of
   the modes is refused by the engine's own message (`TestTheUniformEdgeOfOne.test_modes_with_different_size_1_axes`
   asserts `np.broadcast_to` on the uniform layout).
5. **Tests beyond the note's list:** `TestAZeroBlockDeletesTheBlock`'s reduced problem is the reference with a full
   weight of 0 on the block (not a reduced `d`, which probe cannot have) plus the sum of the other blocks; a
   `coinciding` problem in `TestAgainstTheReference` (the right-aligned block row did not fail by value on the
   existing problems for probe: `N_0 = 4` failed it by shape); block weights added to `TestStackedDataAreSeparateFits`
   and to the `Case`s of `test_sampling_stacks` / `_uniform` (drawn last: M2's draws unchanged); two dtype rows.
6. **`test_least_squares_oracle`'s engine rows** take the bridge's form (`full_weight=b.weight`, the note's "the
   keyword"), so for probe they are refused as the oracle is (red until part 4). Prose §3.11 item 3 says "directly at
   the engine, nothing else after part 2's own rewrites": this row (`test_computed_names_is_what_the_engine_runs`) is
   the one direct engine call red, by the bridge's form it mirrors on purpose.
7. **The battery's `part2` form** (the carry-over's "extend `_Api` with an intermediate form"): the engine rows in the
   two-weight form, the batch still `part0`'s; `--expect part2` judges the engine rows only and lists every other
   changed case with what it became.
8. **`diff_audit.py` learned BTW-REASON**: a `blocks_to_weight` removed with no `block_weight=` of its value passes
   only with a reason line (two sites, §3).
9. The packed-edge test renamed (`test_a_packed_object_has_the_edge_N`); `tally.py --part=2` maps it.
10. **The engine's loop variable over its two checkers is `checker`**, not `check` (§5 item 1: a structural test
    forbids a backend call named `check`); `_data_space_arrays`' return element typed `NDArray`. Made after the first
    suite run; the suite and the other steps were run again after it.

## 4b. `typ.Any`s left in the signatures part 2 touched

Counted lines with `typ.Any` (`grep -c`, against `HEAD`): `sampling_variables` 28 → 31, `sampling_steps` 23 → 23,
`jets` 47 → 47 (`_metric` has none), `backend/fitting` 26 → 26. Left in the signatures part 2 touched, each with its
reason:

- **A per-mode object in two forms** (a tuple or a list of `d` arrays ragged, one packed array; one array for apply and
  entries; K2's `PerSite` is the type): `sampling_variables`' `y` and `full_weight`; `computed_names`' `y` and
  `full_weight` (it takes the engine's arguments); the steps' `value`, `r`, `Jp`, `full_weight` (seven headers);
  `_modes`' and `_with_K`'s return; `w_tilde_step`'s return; `r_step`'s `z`, `y` (its comment only changed);
  `_check_y`'s and `_check_full_weight`'s `value` and `_data_space_arrays`' `value`.
- **`sampling_variables`' `sample`** (input jets in two forms, or the entries index) and its return (variables of
  several types, aligned with `want`): unchanged by part 2.

The new `typ.Any` lines in `sampling_variables` are the three checkers' `value` (the reader's return element is
`NDArray`: the array of a mode), which replace `_check_data_space`'s one; `full_weight`'s `typ.Optional[typ.Any]`
replaces `weight`'s.

## 5. For the orchestrator, and outside the part

1. **A finding of mine, fixed:** `tests/test_jets.py::TestCheckers::test_no_backend_module_calls_a_checker` forbids
   any backend call of a function named `check` (a batch's check); the engine's loop over the two checkers called a
   local `check`. Renamed `checker` (no behaviour change); the suite and the four other steps were then run again on
   the final tree (§3). Not in §3.11's account: it was mine to name, and I could.
2. **§3.11 was wrong once** (`TestSharedData`, §3): worth knowing for part 4, whose batch check is the first to refuse
   that `y`.
3. **`_metric`'s "the only place"** holds of every weight once `data_metric` is routed through it or goes (§4 item 1):
   for part 3, which writes the public metrics on `_metric`.
4. **The K5 note** (a float64 full weight with `1e200` in its padding on a float32 frame casts to `inf` before it is
   masked): no text of part 2 promises otherwise; the uniform paragraph says the full weight is masked, the engine
   casts before it masks, and the `1e200` test is float64.
5. **The battery's other rows** stay unjudged until part 4 (the batch is one-weight): `battery.py --expect part2`
   lists them; the full `old` vs `new` comparison is part 5's.
6. **For the reviewer:** the `[1/2]` tag of the red record does not separate item 1 from item 2 (both are an edge of
   1 reaching the engine; the traceback does not say where the weight was built); the route column says through
   what (the translation, the harness, the frontend, a backend optimizer, the oracle).
7. The examples and the pages that are red are P17's and P19's otherwise; part 4 turns them green (the translation
   and the batch's two fields), part 5 runs them in its gate.
8. Context: about 60% used at the end of this part.
