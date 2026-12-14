NOT YET

# K1 part 5: review of the prose (`k1/prose_edits.md` §9) and the plan (`K1_part5_PLAN.md`), round 1

Reviewer 10 (Claude), 2026-12-01. On `k1-wip` at `166edc35` (library, tests and docs as at `ff31188e`). Read: §9
whole, the plan whole, the scan `k1/part5_sites.py` and its record, `k1/any_table_ff31188e.txt`, decisions 76 and 77.
Static checks only: no suite run.

## What I checked, and how

- **Every "Before" of §9 against the file** (a script over §9): the 11 blocks of §9.1, §9.2 and §9.5 are verbatim at
  their stated lines; the 22 lines of §9.3 are verbatim at their lines, each "After" with the metric of its
  function's kind (8 probe, 11 apply counting the two split second lines, 3 entries), each shorter than before,
  none over 120 columns. Every After line of §9 is within 120 columns (the wide lines of the section are Before lines
  and the note's own prose).
- **The scan** rerun on the tree: the same 233 sites and verdicts as `k1/part5_sites_ff31188e.txt`, exit 1 as
  expected. What it cannot see, looked for by hand: `getattr(jets, ...)` with built names (`tests/test_dispatch.py:522-538`
  builds only new names, `label + '_data_metric'`, `'prepare_%s_derivative_data'`); `test_jets.py:1001-1004` loops over
  `jets.__all__` (shrinks with it); no dict of functions, no parametrization by an old name, no cross-reference role
  to the four in `docs/*.rst` or the pages (my grep). The three KEEPs are history in test texts (a docstring's
  "before", a subTest label of a refused old form, P3-5's history): right to keep.
- **The re-based tests' oracles** against my `r10_old_name_users.py` (51 scopes; the 7 that use an old and a new
  name are `test_data_metric:259`, `test_dispatch:494`, `:680`, `test_jets:600`, `:866`, `test_type_laws:74`, `:175`):
  every one is in the plan's §2 table, and the scan's REBASE and TESTDEL scopes match it (11 test functions deleted:
  6 + 2 + 3).
- **Each deleted test's property**, by reading the deleted test and the tests that stay, and one mutation (finding 2).
- **`_taylor_block_weight` folded** (§9.1.5): the arithmetic is the old one (the table's rank is `lead + m`, so the
  old trailing reshape is empty; the dtype is the copy's); the old `ValueError` is unreachable from both callers
  (both check the table's shape first: `derivative_block_weight_to_taylor`, `jets.py:1811-1815`; `_read_block_weight`
  in `_prepare_derivative_data`). The comment column of the new header is aligned.
- **`signature_style.md`'s new exemplar** quoted against `backend/probing.py:260-270`: verbatim.
- **Whether the four names were ever released:** `git show v2026.5.0` has no `backend/jets.py`, no
  `LeastSquaresBatch`, no `LeastSquaresOracle`; it has `flat_draw` (finding 4 g).

## Findings

1. **Should fix (the orchestrator's ruling on my F9): the library still refers to a later slice.**
   `t3toolbox/backend/fitting.py:384` (in `_y_metric_y_terms`' docstring) says "(``pack_if_ragged``, as the engine
   does; a later slice ends it)". §9 does not change it, and §9.4 says part 5 changes nothing in `backend/fitting.py`.
   Add to §9 (and correct §9.4's sentence):

   Before (`t3toolbox/backend/fitting.py:384`):
   ```text
       (``pack_if_ragged``, as the engine does; a later slice ends it), then both are masked by selection on the last
   ```
   After (the line shortens; nothing re-filled):
   ```text
       (``pack_if_ragged``, as the engine does), then both are masked by selection on the last
   ```
   I found no other text in `t3toolbox/` or `docs/` that K1 added and that names a part or a slice.

2. **Should fix: one property of a deleted test is not carried, and nothing catches its loss.**
   `test_data_metric.TestStructure.test_a_weight_never_grows_r` pins that a weight larger than `r` on an axis where
   `r` has 1 is refused (broadcasting would return more samples than `r` has: "an `r` of one sample and a weight of
   four"). The plan (§2, `TestStructure` row) says each refusal that still holds is a row of
   `TestTheThreeMetrics.test_the_refusals`. This one still holds for the three metrics (`jets._read_full_weight`,
   `jets.py:439-441`: an axis that differs must be 1 in the weight), but no row of `test_the_refusals` pins it. The
   table's rows of another size (`'entries: a full weight of another size'`, 3 against 4) do not separate it.
   **Evidence:** in a scratch copy of `ff31188e` I mutated `_read_full_weight` so that an axis may differ when either
   side is 1 (`... or (a != 1 and b != 1)`). `tests/test_data_metric.py`, `tests/test_type_laws.py` and
   `tests/test_jets.py`, with `TestStructure` excluded (the tree after part 5), then give **65 passed, 902 subtests
   passed: the mutant survives**.
   To resolve: add rows to `test_the_refusals` for each of the three metrics: an `r` whose `W` axis is 1 against a full
   weight with that axis 4; an `r` whose `C` axis is 1 against a weight with `C` 2; probe ragged, the refusal naming
   the mode. Then show the mutant is caught. Alternatively, re-base the test itself onto the three metrics. Add the
   mutant to `part5_mutations.py`.
   The other five deleted `TestStructure` tests are carried:
   - the rank: rows "of another rank";
   - the mode count: "another mode count" and the packed/ragged rows;
   - the packed `r` with a ragged weight: a row;
   - the scale: the two scale rows;
   - the result's structure: `assertIsInstance(got, tuple)` in `test_probe_ragged_and_packed_against_loops`, and
     `test_with_nothing_to_apply_the_result_is_r_itself`.

3. **Should fix: the plan's `typ.Any` table (§5) predates decision 77.**
   - **The table contradicts the ruling.** Its row "the jet shape as given, before it is read: `_probe_pairs`,
     `_apply_pair`, `_prepare_derivative_data` `order` (3), none needed" contradicts the ruling (`order` is
     `typ.Tuple[int, ...]`, as on every public function that reads it the same way), and its count "83 → 82" does
     too.
   - **Precise today** (reading `any_table_ff31188e.txt`; annotations only):
     - `jets._read_jet_axes` `array`: `NDArray`;
     - `_read_full_weight` `r_X`, `full_X`: `NDArray`;
     - `_turned_back` `dual_X`: `NDArray`; its `block_X`: `typ.Optional[typ.Union[NDArray, float]]`, as `_metric`'s;
       its `full_X`: `typ.Optional[NDArray]`;
     - `_apply_pair` `r`: `NDArray`, one array, a sequence refused;
     - the three `order`s;
     - the element of `_probe_pairs`' return list:
       `typ.Tuple[NDArray, typ.Optional[NDArray], typ.Optional[NDArray]]`;
     - `sampling_steps._modes`' return, its third element: `typ.Optional[NDArray]`, like the second.
   - **For the orchestrator to place:** `_prepare_derivative_data`'s `y`, `validation` and the return's first and
     third elements. Their two forms are by kind, not by layout (probe a sequence, apply one array; a single probe
     array is refused). So `typ.Union[typ.Sequence[NDArray], NDArray]` is exact today and is not waiting for
     `RaggedOrPacked`.
   - **Classed right, as I read them:** the rest stay in the three classes of decision 77:
     - in two forms: the batch's fields, the metric's `r`, the engine's `y` and `full_weight`, the steps, the
       checkers' `value`;
     - duck-typed: the backend `mc_sgd`, `adam` and `flat_draw` protocol arguments;
     - pre-K1: the frontend `regularizer`, `val_batch`, `start_frame`, `frame`, whose comments only changed;
     - and the engine's return, by the engine's exemption.
   - **To resolve:** rewrite §5 with decision 77 applied and the new count from `any_table.py` rerun on the built
     tree.

4. **Should fix: the final list of what K1 leaves (§4) misses items deferred by the parts.** Compared with my list
   (`k1/REVIEWER10_PLAN.md` §4):
   - (a) The K2/K3/K5 row on the rule stated twice names `y` and the full weight only (ruling 64). The block weight's
     rule is stated twice too, both new in K1: `sampling_variables._check_block_weight` (`:1261`) and
     `jets._read_block_weight` (`jets.py:388`). Name both pairs.
   - (b) Ruling 53: one exception type for a wrong container (a tuple given as apply or entries data is a `ValueError`
     in the engine and `_check_against_z`, a `TypeError` in the metrics). For K3 or K7; absent from the table.
   - (c) K2: the eight texts naming `ut3_operations.unpack_vectors` move with the function to `backend/packing`.
     These are the six in `jets.py`, two of them refusal messages showing `(packed, mode_sizes)`, and the
     translation's two calls (`t3toolbox/optimizers.py:222`, `:243`).
   - (d) K4: `pack_batch` does not refuse a packed member whose width differs from `N` (P4-8: K4's frontend compares
     `N`).
   - (e) K3: the checkers read each mode's array (`value[i]`) where its shape suffices (part 2's review r2).
   - (f) The P19 row names "the frontend's undefined `ω`" (`t3toolbox/fitting.py:7`, `:466`). §9.4 also lists
     `backend/geometry.py:492`, `:497`, `:641`, `:1058`. P4-6 left `t3toolbox/optimizers.py:626`'s `ω` expression to
     P19 as well. Name them all.
   - (g) The P19 row's upgrade note lists "the four deleted names, the batch's fields and constructor,
     `LeastSquaresOracle()` with no fields". None of these was released: 2026.5.0 has no `jets`, no batch and no
     oracle. An upgrade note is against the release, so of this list only `flat_draw` belongs: it shipped in 2026.5.0
     taking the problem, and is now `flat_draw(batch, batch_size)`. Reword so that P19 does not document names no
     user ever had.
   - (h) Optional, not K1's own: ruling 11 (K5 adds the apply and entries cases of `TestKpAtTTSlack` first) and ruling
     18 (K5's call-site floor) are K0's carry-forwards. If §4 is "the" final list for the slices after K1, carry them
     too, or say where they live.

5. **Minor: a transitional word left in `jets.py`'s module docstring.** `jets.py:19` says "the other functions that
   depend on it still take ``kind`` (below)". "Still" describes K6's coming split; the text should describe its own
   tree. Drop "still" (the line shortens; nothing moves). Read whole as it will stand, the module docstring is
   otherwise a good description for a user who never saw the old functions:
   - the five groups;
   - the two weights;
   - Taylor coordinates;
   - examples of the new functions only.

6. **Minor: §9.1.6's re-fill attaches "whose divisor is ``_metric`` of ones" to the metrics too.** "(the engine on
   entry; the metrics and the dual-jet converters of this module, whose divisor is ``_metric`` of ones, the diagonal
   of ``M``; ...)". The metrics divide by nothing. For example: "(the engine on entry; the metrics and the dual-jet
   converters of this module, the converters' divisor being ``_metric`` of ones, the diagonal of ``M``; the oracle's
   two sums of the data)". Within 120 columns when re-filled from `:961`, as §9.1.6 already re-fills.

7. **Minor: the build order (plan §1) puts `TestFrontendReach`'s flip in step 1.** The step's own promise is "each
   re-based test runs against the library before anything is deleted", and this test, which asserts that
   `t3toolbox.fitting` lacks the four names, cannot pass there. Move that edit to step 2, with `t3toolbox/fitting.py`.

8. **Minor: the scan's reason for the two `signature_style.md` sites is stale.**
   `part5_sites.py` prints "the exemplar of the sampling signatures becomes apply_data_metric's (§9.5)". §9.5 takes
   `probing.t3_probe_corewise_transpose`'s (P5-1's ruling). Fix the reason string; the verdict is right.

9. **Minor, the page (§9.5).**
   - The new exemplar is a good one. It shows:
     - one argument per line, in three aligned columns;
     - role names (`the point:`, `input jets:`, `Tucker-core blocks:`);
     - `X`, `X*`, `P_in_i⊗V_i`, `P*⊗V_i`, and groups in brackets (`[W]+[K]`);
     - the `len=d, elm_shape=` grammar;
     - an expanded return tuple, with a continuation line.

     It shows no `Optional` and no split into comment groups. The page teaches both elsewhere, with their own
     examples, and the sentence that points at it is about the type vocabulary, so it serves.
   - Two sentences near it should agree with it:
     - "The point of a corewise call is `X` (`# the point: X, (B, G), ...`)": the exemplar writes
       `(tucker_cores, tt_cores)`. Quote the exemplar's form, or keep `(B, G)` and accept the difference.
     - The new clause "a weight is not an element of `Y` or `Y*`: `gamma * block_weight**2 * full_weight**2` is the
       diagonal of `M`": `gamma` is the scale, not a weight. Say "the diagonal of `M` is `gamma * ...`", which is
       what it means.
   - **Not a finding:** the page's "identifiers stay ASCII (`omega`, `gamma` ...)" names an identifier the library no
     longer has (`omega`). That is P19's notation pass.

10. **Minor, a test oracle that could be fully independent (§2, `test_sampling_typed` rows).**
    `test_the_block_weight_converter_and_the_prepare_functions` and `test_block_norms_equalizing_and_the_recipe`
    compute the misfit on derivatives and on Taylor coefficients both "through the kind's metric". The identity is
    sensitive: a metric that dropped the block weight or did not square it breaks it. Still, the metric is library
    code on both sides. Writing the misfit by hand, `0.5 * np.sum((b[..., None] * r) ** 2)` as `jets.py`'s module
    doctest does, would make the test share no code with what it checks. Suggested, not required.

## My preparation's findings F1 to F10, against §9 and the plan

| | fate |
|---|---|
| F1 (orphaned helpers; `_taylor_weight`) | handled: the three helpers deleted (§9.1.7, computed by the scan's fixpoint); `_taylor_weight` folded (P5-2), checked above |
| F2 (the 22 transposes' lines, per kind) | handled differently, and rightly: P5-1 names the batch's method first and the kind's metric by name. Each line has its own Before and After with the right kind (checked by script) |
| F3 (texts naming the four) | handled: §9.1.1 to §9.1.3, §9.1.6, §9.2, §9.5 |
| F4 (`TestFrontendReach`) | handled (§9.6, plan §2); its place in the build order is finding 7 |
| F5 (re-bases) | handled: every scope of mine is in the plan's table, and each new oracle is independent (`metric_loop` / `two_weight_loop`, `factorials` written out, `_old_block_weighting` written out, laws with their controls). Exceptions: finding 2 (a property lost) and finding 10 (an oracle sharing the metric) |
| F6 (the block weight's rule twice) | missed from the final list: finding 4 (a) |
| F7 (two exception types) | missed from the final list: finding 4 (b) |
| F8 (`unpack_vectors(packed, mode_sizes)`) | missed from the final list: finding 4 (c). Your question, whether any of the eight is wrong for a user today: two are user-visible messages (`jets.py:466-467`, the `TypeError` of the probe metric and its converters; `:562-564`, `prepare_probe_derivative_data`'s), both reading "unpack it with ut3_operations.unpack_vectors(packed, mode_sizes)". The module path is right today, and the call is right positionally; only a call by keyword `mode_sizes=` would fail, since the parameter is `unpacking_shape` (`ut3_operations.py:181`). K2 gives the function the plan's parameter name, so the text becomes exact then. I would leave the eight to K2 |
| F9 ("a later slice ends it") | missed: finding 1 (ruled) |
| F10 (`take` keeps a `y` with `W` of 1) | recorded in my plan; not for part 5 |

## The end-of-K1 evidence (plan §3)

It is enough, with two additions I make myself and ask to be named in the handover:
- **the public surface** (`r10_surface.py`): against `ff31188e` only the four names removed (from `jets` and
  `t3toolbox.fitting`); against `282b46a9` exactly the plan's surface plus `flat_draw`'s ruled signature;
- **`r10_record_ext.py` and `r10_rule_table.py`** on the built tree: the oracle with `K`, uniform corewise, `d = 2`
  and `4`, jax; the rule across its five places.

The rest is sound:
- the battery `old`/`new` with `PART4`/`NEW` all bitwise (part 5 changes no number);
- the tally against K0's log composing the parts' renames. Part 3 has no entry in `RENAMED_BY_PART`. Say in the
  handover that part 3 renamed no node, if that is so (its tally shows additions);
- the diff audit over K1, with its blind spot named;
- the gate with the pages one by one, the examples against `282b46a9`'s outputs and Sphinx `-W`;
- the slow tier;
- the floor. My trial on `ff31188e`: 9 files and 207 tests pass on `tttt`; every module imports.

Nothing left running. Context: about 70% used.
