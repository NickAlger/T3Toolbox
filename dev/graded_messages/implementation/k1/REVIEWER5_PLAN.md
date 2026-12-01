# K1 part 2: the fifth reviewer's plan

Reviewer 5 (Claude), 2026-12-01, written before part 2's handover, from the committed tree `a68a8989` only (a
`git archive` in `scratchpad/reviewer5/tree/`); the working tree was not reviewed (it is being built). No test was run.

**Read:** `K_BRIEF.md`, `BRIEF.md`, `CLAUDE.md`, `PACKING_PLAN.md` §1, §2, §3.2, §6, §7 K1, §8; the note §0, §2, §3,
§4.2, §4.3, §5.4, §6, §7, §9 to §12; `prose_edits.md` §3; the prose reviews r1 and r2; the prenotes; rulings 22 to 41;
`K1_part1_REVIEW_r1.md`; `REVIEWER4_PLAN.md`. **Traced:** `TuckerTensorTrain.probe` -> `probing.t3_probe` ->
`sampling_variables` (`_closure_facts`, the uniform packing at `:1863-1873`, `_read_setting`, `_check_stacks`,
`_check_data_space`, the dtype count and `_cast`, the uniform masking `:1910-1920`, `_run`, the exit mask) -> the whole
steps (`_modes`, `_with_K`, `_weighted_sum`, `r_step`, `f_step`, `w_tilde_step`, `r_block_sumsq_step`,
`Jp_norm_sq_step`) -> `jets.data_metric` (`_check_pair`, `_omega_squared`, `_lowest_precision_dtype`);
`blocks_to_weight`; `ut3_operations.pack_vectors` / `pack_if_ragged`; `_masked`, `_families`; the oracle's `query`
(`backend/fitting.py:526-591`, the line the bridge replaces, and `_y_metric_y`, `_y_block_metric_y` which keep the old
metric until part 4); `probe_corewise_transpose` (the held-`Jp` route, `JtJp` with no weight); the uniform test harness
`tests/test_sampling_uniform.py` (`UniformCase`), and the heads of `test_engine_data_space.py`,
`test_sampling_variables.py`, `test_block_sums.py`, `test_sampling_stacks.py`.

## 1. My tools (`k1/reviewer_tools/`), and what each showed on `a68a8989`

| Tool | What it does | On `a68a8989` |
|---|---|---|
| `engine_dense_pins.py --api old\|new` | **The engine** against my own dense model (no library code; extends reviewer 4's): `r`, `w_tilde`, `f`, `r_block_sumsq`, `Jp_norm_sq`, `g`, `JtJp`, `Kp` (every entry of every block; `Kp` as `sum M r d2z[p, e]` over pairs of distinct cores). 7 configurations: the three kinds; manifold and corewise; `()`, `(2,)`, `(2, 1)`; `K = C = (2,)`; `y` with `C` of 1; `sum_over_samples` both. Ragged and uniform: one more slot on every padded axis, junk `1e3 * randn` in every padded slot of every core and direction, the sample's edge, `y`'s and the full weight's; every output's padding must be exactly 0. Weights: none, block, full, full `W` of 1, one `W` axis of 1, full `C` of 1, both, both with `W` and `C` of 1, an entries block as a Python float, and (probe uniform) **`1e200` in the full weight's padding** (only a mask applied before the square keeps it out). Sizes coincide: `d = 3 = n + 1`, `F = W = (3,)` or `(3, 2)`, every `N_i = 3`. `old` passes `blocks_to_weight(b)` / the full weight / the product written out by loops as `weight=`; `new` passes `block_weight=`, `full_weight=`. | **1,210 checks, 0 failed (15 s).** Six mutants of today's engine in a scratch copy each fail it: the weight unsquared (701), applied after the turn (330), `y` not masked (12), the weight not masked (18, the `1e200` rows), `_with_K` skipped (66), the weight cut to one sample (106): the harness can fail. |
| `engine_refusals.py --api new\|old` | The refusal table: 160 rows (116 without the block rows) (`y`, the full weight, the block weight; probe, apply, entries; ragged and uniform; packed and ragged forms on uniform; `(2,)` and `(2, 1)`): each cell of note §4.2 refused (`ValueError`, `TypeError` for a tuple/list block), each legal shape accepted; disagreeing probe modes must name `np.broadcast_to`. Each row also run with `want=('z',)` (is the check on entry when nothing reads the object?). | `--api old` (informational): every row the new rule accepts is accepted today; the 39 rows that differ are exactly the cells the rule tightens (a size-1 `W` in `y`, a jet axis or edge of 1, disagreeing modes, the old `blocks_to_weight` form). Today the check runs whatever is wanted. |
| `metric_dtype_matrix.py --api new\|old` | My model of the signed-off dtype rule of `jets._metric` (§3.9) against today's `data_metric` on every single-weight pairing (`r` int64/f32/f64 x each weight int64/f32/f64/none x `gamma` none/Python/f64/f32 0-d): **bitwise** and same dtype. `new` adds `jets._metric` itself on all 192 pairings, both weights included, bitwise against the model's order of operations; the engine's result dtype (apply, entries; cores f32/f64; each weight in four dtypes); jax: a jax block weight with numpy everything else gives jax out, and `jax.jit` over the block weight runs (it must be among the inputs the backend is read off). | **143 checks, 0 failed**: the model is today's metric bitwise on every single-weight pairing, integers and the scale included. |
| `part2_textcheck.py units\|rules\|prose\|files` | `units`: the four modules unit by unit against `a68a8989` (CHANGED / OUTSIDE the note's list, signature `#` columns before/after, new lines over 120). `rules`: every `Rule(...)` by `ast`, identical but for `'weight'` -> the two names; every other Rule line byte for byte; the four overflow rows' columns (60 / 91 / 110); `_ARGUMENTS`, `_UNIFORM_MASKS`; the docstring table row by row. `prose`: the 41 blocks of `prose_edits.md` §3 (26 After must be FOUND, 15 Before ABSENT). `files`: part1_textcheck's REFLOW/COMMENTS/CODE for the tests. | Self-run against the base: 0 changed units; the 4 rule rows and 6 table rows are the only ones the substitution would touch; prose: 15 Before blocks found (so the parser and the regexes work on real text), 26 After missing; every block's regex matches its own text. |
| `red_scan.py` (a pytest plugin) + `red_compare.py` | **predict** (on `a68a8989`, my turn to run, `-n 2`): every engine call checked against my own reading of the new rule, the oracle's weight read as the bridge will pass it; records node, open subtests, route (through `LeastSquaresOracle.query` or direct), violations; direct calls with `weight=`; nothing changes the outcome. **repair** (on part 2's tree, the red nodes only): a call through the oracle refused for `y` or the full weight is retried with the same values written out (`np.broadcast_to`; a mode-leading array split per mode): every red node must go green but the refusal tests; whatever stays red is an assertion the red hid. `red_compare.py` sorts the recorded red into EXPLAINED / DIRECT / UNEXPLAINED / NOT RED. | `red_scan.py --self-test`: the plugin's rule agrees with the refusal table on all 160 rows; the write-out keeps the values and is legal (ragged and packed). The plugin itself is not yet run (a suite run). |

Reviewer 4's tools still hold: `ref_dense_pins.py --api new` (the reference; unchanged by part 2), `dense_checks.py`
(imports the old `jets`; run before part 5), `part1_textcheck.py` (imported by mine).

## 2. What part 2's review must establish

From the carry-over and the end of the prose review's round 1 (items 1 to 6), and from my own reading (7 to 14).

1. **The dtype.** `metric_dtype_matrix.py --api new`: `_metric` bitwise against the model on every pairing (a float32
   block with float64 data gives float32); `data_metric`, which keeps existing until part 5, still today's bitwise (if
   it now calls `_metric`, the matrix's `model vs data_metric` rows show it); the engine's dtype with both weights.
2. **The engine against dense truth**, not only against the reference: `engine_dense_pins.py --api new`, every case.
   Then the part's own engine-vs-reference tests: each passes the pair to both sides, never a weight derived by a helper
   that calls the engine; `K` with coinciding sizes, the block weight left-aligned against `Jp` (`_with_K` must not
   touch it).
3. **The refusals, cell by cell:** `engine_refusals.py --api new`, 0 failed; the part's tests hold each cell, the modes'
   `W` pattern as a refusal of its own (ruling 39).
4. **Junk in the padding** (finite; the mask is still a product): in the harness, plus the `1e200` row that pins "the
   full weight masked always, before any square".
5. **`test_block_sums.py::TestAgainstDenseSums::test_engine_and_oracle`**: its engine half rewritten and asserted first
   in each subtest; the oracle half red until part 4, per subtest in the record.
6. **The `Rule` rows** in the overflow form, A and B of review r2 as written: `part2_textcheck.py rules` and `prose`.
7. **The red is what §3.11 says, and nothing hides behind it.** `red_scan` predict on `a68a8989` (my turn), then
   `red_compare.py` against `part2_EXPECTED_RED.txt` and the `-v` log: no UNEXPLAINED node, no NOT RED, no DIRECT node
   outside the files part 2 rewrites; per subtest for the mixed nodes. Then `red_scan` repair on the red nodes: all
   green but the refusal tests. This is also the first look at the cases behind a red node that the note leaves to
   part 4's green run.
8. **The bridge:** one line plus its comment (`block_weight=None, full_weight=batch.weight`), the same `args` passed to
   `computed_names`; `_y_metric_y` and `_y_block_metric_y` untouched (part 4's).
9. **Dispatch:** the engine reads numpy-or-jax off both weights (`tree_contains_jax` over its inputs, and the dtype
   count); the matrix's jit row. `test_dispatch.py`'s engine rows moved to the keywords.
10. **Mutations of my own** (scratch copy, `python -B`), the note's §6.4 part-2 rows against my harness and the part's
    tests: `_metric` unsquared block; block right-aligned; `_with_K` skipped; `y` allowed a size-1 `W`; full weight
    not masked; block applied after the flip in `w_tilde_step`; plus mine: the block weight given `K` by `_with_K`; the
    agreement check removed; the check of the block shape by prefix (`shape[:len] == ...`) instead of equality.
11. **The tests part 2 rewrites** (note §6.1 rows 2, §6.2, §6.3 part 2): `test_engine_data_space.py` per §6.2 (the
    edge-of-1 class becomes refusals, the `1e200` test kept); "a zero block deletes the block" computed by the reference
    on the reduced problem (not the engine); asymmetric block tables (r1-9), never the `k!` table at `(1,)`; the
    keyword-only edits of `test_contractions_sharding.py` and `test_sampling_graph.py` (§3.11 item 5); no assertion or
    tolerance changed (`part2_textcheck.py files`, the audit (a)).
12. **The text:** `part2_textcheck.py units` (no OUTSIDE unit; the four steps' headers re-aligned in one column, each
    as the house form), `prose` (26 FOUND, 15 ABSENT), the module docstring table's `Type` column kept; the blank line
    before every `>>>` after an edited paragraph; no prose re-flowed incidentally (ruling 33).
13. **`typ.Any`:** the handover's list for the signatures part 2 touched, each with its reason (see Q2).
14. **The run's validity:** the mtimes of the changed files against the `-v` log's start.

## 3. Questions on the approved design and prose of part 2

- **Q1 (minor): check before packing on the uniform layer.** Today the engine packs a ragged probe `y` and weight
  (`sampling_variables.py:1871-1873`) before it checks them (`:1879-1887`, on the values as given). Part 2 keeps the
  order and packs with `pack_if_ragged` -> `pack_vectors`, which raises its own message when the modes' stack axes
  differ (`ut3_operations.py`, "every vector must have the stack shape of the first ..."). So a ragged full weight
  whose modes disagree in their size-1 `W` pattern, handed to a uniform frame, would be refused by `pack_vectors`'
  message, not by the engine's naming `np.broadcast_to` (note §4: "the probe-mode refusals of the agreement name
  `np.broadcast_to`"). Loud either way, not a wrong number. Resolve: run the three checks on the values as given before
  the packing (they already read the given values). My refusal table has the two rows that show it.
- **Q2 (minor, the `typ.Any` rule): the block weight's annotation in the steps and in `_metric`.** The engine annotates
  it `typ.Optional[NDArray]` (with a Python number accepted for entries); the note's steps annotate it `typ.Any` and
  `_metric` `typ.Optional[typ.Any]`. Python can express it: `typ.Optional[typ.Union[NDArray, float]]` (ruling 34 lets
  the implementer tighten). Worth taking in part 2, or listing with its reason.
- **Q3 (informational, for K5): finite padding is finite in the result dtype.** The engine casts every counted input to
  the result dtype before masking (`:1907`, then `:1918`). A float64 full weight with `1e200` in its padding on a
  float32 frame is cast to `inf` there, and the product mask makes `nan`: `f = [nan nan]` today (one weight, measured on
  `a68a8989`; float64 cores give a finite `f`). Pre-existing, and K5's selection removes it; but K1's texts promise
  "finite padding" for the full weight, which holds only in the result dtype.
- **Q4 (for the handover): the red outside the suite.** The note records part 2's red from the suite only and runs the
  examples and pages at part 5. At part 2's end these reach the engine through the oracle with a refused weight and are
  red until part 4: `docs/fitting_and_optimization.md` (its `probe_derivatives` fits, `:569-572`, `:672-692`,
  `:984-995`), and the examples `fit_hilbert_uniform_probe_derivatives_newton_cg.py`, `fit_probe_display.py`,
  `fit_shared_factors_jetted_probes.py` (by grep; not run). No module doctest of the library reaches the engine with a
  refused weight (by grep). The handover should say so, so that part 4's gate is known to be their first green.
- Nothing else in part 2's design looks wrong to me. The rule only narrows, the bridge sends `block_weight=None`, and
  every single-weight path keeps today's arithmetic (my dtype matrix agrees bitwise), so no path between parts 2 and 4
  runs with other numbers: it runs as before or raises.

## 4. Order of my review (when the handover arrives)

1. `git diff --stat a68a8989` (four library modules, the listed tests), `part2_textcheck.py units --diff` and read the
   engine's entry, the three checkers, `_metric`, the steps, the bridge.
2. `engine_dense_pins.py --api new`, `engine_refusals.py --api new`, `metric_dtype_matrix.py --api new` on the working
   tree; `ref_dense_pins.py --api new` (the reference unchanged).
3. `part2_textcheck.py rules`, `prose`, `files <changed tests>`.
4. On my turn to run tests: `red_scan` predict on a `git archive` of `a68a8989` (`-n 2`), `red_compare.py`, then
   `red_scan` repair on the red nodes; the part's tests; my mutations (`-x -n 2`).
5. The audit (a) rerun; the tally; the log's validity. Then `K1_part2_REVIEW_r1.md`.
