# K4, fifth reviewer: the plan for part R's review (and K4's as a whole)

Reviewer 5 of K4 (Claude), 2026-12-03. Prepared on my own copy of part R: `git archive 6af185e5` (part T's commit) plus
`stepR1 R2 R3 R4 R_tests R_new_tests R5` by `remake.sh` (scratch `scratchpad/k4_reviewer5/R/`; part T's tree is
`T/` = `git archive HEAD`; `v265/` = `git archive v2026.5.0`; `out/k3/` = K3's `13439805` library). The working tree
did not yet hold part R when I prepared. **First step of the review: the working tree equals my copy** (`diff -r` of
`t3toolbox/ tests/ docs/ examples/`); any difference is read before anything else.

**Library methods traced** (at `HEAD`, part T's tree, then on the copy): `UniformTuckerTensorTrain.probe` →
`_require_packed` (U1 to U5) → `ut3_sampling.ut3_probe` → the engine `sampling_variables` (uniform: `pack_if_ragged`,
`_check_stacks`' `N`) → wrapped `PackedVectors(z, self.shape)`; the 12 sampling methods and `unscale_coordinates`
(`_require_packed`, `_require_index_array`, `_require_no_edge`, the order of the checks in each); `UT3Tangent`'s 6;
`_check_sample`, `_accept_packed`, `_as_index` (gone in R); `fitting.prepare_batch` (E1, user type, E5, E2, E3, E4,
`check`), `LocalModel.batch` / `residual` / `jacobian` / `_per_mode`; `optimizers._setup`, `_frontend_draw`,
`newton_cg`'s validation batch, the translation (`_old_sample_ragged`, `_old_given`, `_old_fit`, `_old_draw`,
`_translate`), `adam`'s warning; `backend/packing._ragged_refusal_end` and its four callers; the engine's ragged entry
(held per-mode variables, `_per`, `_check_form`).

## 1. What the tools show on my copy (before the handover)

| tool | result on part R (copy) |
|---|---|
| `k4_refusals.py` (219) | 216 PASS, 3 FAIL, each by a ruling since it was written: its `t3.entries PackedVectors` fixture is malformed (round 1's); the ragged `unscale_coordinates` keeps its `ValueError` (O7, K6's); P4 refuses an array of mode sizes (the design). Brought to the rulings: these 3 are expected |
| **`r5_refusals.py`** (mine, 295 rows from prose §0) | **295 PASS** (part T's tree: 104 / 191 FAIL, so it discriminates); floor env `tttt` 295 PASS |
| `k4_released_rows.py` v265 / T / R | R: 0 WRONG (v265 and T: 8, the G1 cases closed). v265 → R: 60 changed, every one a uniform method's released form now refused with U1/U2/I1 (§3.12's design), the old `newton_cg` rows SAME, `packedN+2` now T1's words; `entries tuple/lists` in the old form run (K3's, known) |
| `r2_old_pins.py` vs `r2_pins_v265.npz` | every row that ran in 2026.5.0 SAME (< 1e-14) but the three adam rows (DIFF 6.7e-4, decision 123: expected); refused rows refused (T1, T2 words) |
| `r2_fresh.py` | 38 ok; the one FAIL is the per-leaf `in_axes` (refused by design, P-4); §F LocalModel 4/4 |
| `k4_frontend_check.py --mode k4 --junk finite` / `k4_jit_cache.py --mode k4` | 21/21; 7/7 |
| **`r5_scope.py`** (mine; the allowlist from the note and the prose, before reading the diff line by line) | 52 NAMED, 8 MAYBE (the new private helpers `_old_given`, `_old_sample_ragged`, `LocalModel._per_mode`; O5's `_check_data`, `_check_against_z`, `_require_input_jets`, `probing._require_per_mode`, the engine's `_require_ragged_engine_sample`: all read, all O5's), 5 UNNAMED (blank lines between units, read), 1 MISSING (`_require_packed` unchanged: right) |
| `r3_surface.py` K3 → R | ADDED `PackedVectors`; the frontend `LeastSquaresBatch` (home `t3toolbox.fitting`, `data`/`pack`/`unpack`); the 9 + 4 uniform methods' signatures `PackedVectors`; `adam` doc. Privates: `_is_packed`, `_as_index`, `_check_sample` gone; `_accept_packed` never in K3, gone. Imports: no new violation (two new edges, both allowed) |
| prose `scan_after.py` (the closer's) | 21 DOC equal; 28 PAIR new found (4 "old still" are additive PAIRs: read) |
| `r5_witness.py` (mine: r4's plugin + more raise sites, a node map, a `raised` comparison) | validated: my run of part T's tree on 2 files = reviewer 4's R1 records (28 nodes SAME); T → R on those files: the 6 DIFFER nodes are exactly part R's converted nodes |
| `r5_mutants.py` (mine, 41: 28 DROP at every refusal site, 13 fixed) | runner validated on one (`DROP-I UT3Tangent.entries_transpose`: KILLED by `TestTheRefusals`, NAMED; 75 s) |

## 2. The order of the review (one heavy run at a time; detached; nothing beside Sphinx)

1. **Identity** of the working tree with my copy; then `git diff HEAD --stat` read against `r5_scope.py`'s allowlist.
2. **The suite `-v -n 2` with the witness** on a scratch copy of the working tree (`R4W=.../wit/R5`, `-p r5_witness`;
   the copy checked identical after). Then:
   - the tally by label (`k3/reviewer_tools/r2_tally.py`) against `r4_R1_partT_suite_v.log.gz`, the R-D9 renames
     applied to the old log first (`r5_node_map.txt`, by `sed`); expected: SAME everywhere but part R's 13 left
     nodes (converted) and the new classes (NEW);
   - **values**: `r5_witness.py compare R1 R5 --map r5_node_map.txt`: SAME on every node part R does not change; the
     translation's nodes SAME (packed by the translation at `x0.N` = what the frontend packed before); the left nodes
     read one by one;
   - **raised**: the same command's `RAISED` list: only the left nodes and the new tests (the M3 rule, R-D6);
   - **forms**: `r5_witness.py refused R5`: every node whose test code still hands the uniform frontend a refused form
     is a refusal test, answered by its row.
3. **The gate without its suite** (`run_gate.sh --detach -n 2 -l ... doctest-modules doctest-quickstart doctest-pages
   examples sphinx`), then the built HTML read: the uniform entries passage, `PackedVectors`' and both batches'
   pages, the four references part A left unlinked (R-D2), the adam texts.
4. **Mutants**: `r5_mutants.py run` (41, `-n 2`), then the builder's `k4/mutants_R.py` (17) once on the working tree's
   copy, and reviewer 4's `R-PREPARE-PACK-N`, `R-MIRROR-UNPACK` (their sites are gone: NOT-FOUND expected). Each kill
   must be by the named class; a survivor is a finding (expected candidates: `OLD-DRAW-N-NONE`, `OLD-VAL-N-NONE`, a
   padded start only on the main batch: part T's minor 3).
5. **The slow tier serially** with the witness (`sweep_optimizers`' full matrix runs the translation): compare with
   reviewer 4's `S1` where the node is common.
6. **The floor** (`tttt`), serially: the files part R changes and the harness users (part T's list in
   `partT_slow_and_floor.txt`), the touched modules' doctests. (On my copy: `test_packed_frontend` 40 passed,
   1 skipped; `r5_refusals.py` 295 PASS.)

## 3. The bar, and how each part is checked

- **The table is the contract** (`r5_refusals.py`): every row of prose §0 at every site, type and whole message; the
  order rows (U4 before U5, the container before the order and the count, `ww` before `c`, E1 before a draw's or a
  validation batch's kind, E3 before E4, T2 before T3); **the FIX rows** (each fix the message names, run, value
  checked). Nothing refused that §3.12 keeps running (`k4_released_rows.py`, `r2_old_pins.py`), nothing still
  accepted that the table refuses (the witness's `refused`, my scan).
- **New rows that had no reviewer** (O5a to O5d, T2 to T4, B7n, U7, the R-rows): words read against the layer's rule
  (decision 85(c)), and the engine change of O5 (held per-mode variables read on entry; decision 134 (b)) checked for
  a reordering that a test's expected exception would see (the witness's `raised` on `test_held_variables`,
  `test_sampling_variables*`).
- **What a user of 2026.5.0 meets**: §3.12 row by row on three trees; a silent reinterpretation is looked for by
  `k4_released_rows.py`'s WRONG rows (0 on R) and by the pins.
- **The docs as built**: the uniform passage against the ragged one (every way the ragged passage shows has its
  uniform counterpart or a reason; it teaches in order: one entry, the multi-index packed, grids, numpy's makers, the
  refusals, a stack, a tangent, a fit).

## 4. What I would question already (to be confirmed on the handover's tree)

- **Q1 (should fix, small): the old call form's structural errors on a uniform start now come in the words of a
  method the user never called.** The translation packs before it checks: a ragged sample of other widths gets
  `newton_cg: the batch has the mode sizes (4, 5, 5), where the point has the shape (4, 5, 6)` (a "batch" the user
  never built), a mode wider than `N` gets `t3toolbox.fitting.LeastSquaresBatch.pack: N = 6 is below the largest mode
  size of the sample, 7`, a `y` of other widths `t3toolbox.fitting.LeastSquaresBatch.pack: y (mode 2) has the mode
  size 5, ...`. On part T's tree each was the checker's own words (`vectors[2] has the mode size 5; expected N_2 =
  6`; the data checker's). Same exception type (`ValueError`) on all three trees; in 2026.5.0 the first ran silently
  (the G1 case) and the second was `index can't contain negative values`. Not a released call that stops running,
  but decision 88(a)'s concern (D4 rewrote `pack`'s prefixes for exactly this). Repair: `_translate` checks the
  ragged batch (`batch.check(shape, stack_shape=stack)`) before `batch.pack(N=N)`, as part T's tree did through
  `prepare_batch`. Reproduction: `reviewer_tools/r5_q1_repro.py` on each tree.
- **Q2 (minor): the order of the checks differs between the Hessians**: `probe_corewise_hessian` reads `c` before
  the directions, `apply_corewise_hessian` and `entries_corewise_hessian` the directions before `c` (U7). No row of
  the table depends on it; one order would be simpler to state.
- **Q3 (minor, signature columns)**: `_old_fit`'s new `N` line has its comment one column right of `stack_shape`'s;
  `_require_no_edge`'s first argument's comment is in another column than the rest (`r5_scope.py`).
- **Q4 (minor, page)**: `docs/uniform_equivalence_contract.md` §"The vector I/O boundary — packedness mirror" still
  opens with "the uniform ops infer the input's packedness and mirror it" and "ragged in → ragged out ...
  `op_uniform(ragged) == op_ragged`"; part R's sentence at its end corrects it for the frontend. A reader of the first
  paragraph is misled; the narrative is P19's, the definitional line is K4's (prose §4.8): read in the built page.
- **Q5 (to measure)**: no test runs an old draw or a validation batch on a start padded wider than its largest mode
  (the translation's `N` on the main batch only): the mutants `OLD-DRAW-N-NONE`, `OLD-VAL-N-NONE` will say.
- **Q6 (for the record)**: U7's "its .array is the packed array" names no fix that works (the packed array is not
  an apply or entries `c`); it describes. In the table since the design; I would leave it.

## 5. K4 as a whole: the questions for the end

- **The rule in one sentence**: "the uniform frontend takes a `PackedVectors` of its object's mode sizes and `N`
  wherever a per-mode object is due, one integer array `(d,)+W` for an index, and a packed frontend batch; the ragged
  frontend takes tuples and lists; each refuses the other's form and names the conversion" — true on the copy, with
  one sanctioned exception: the 2026.5.0 call form, which the translation packs for the user until P17.
- **Half-way**: the backend still mirrors (`ut3_probe` unpacks a ragged sample; `pack_if_ragged`): K5's. The frontend
  shows no mirroring sentence (scan: none in the four frontend modules).
- **Left to K5, K6, P17, P19, Part 3** (to check the handover's list against decisions 116 to 135): K5 the uniform
  backend packed-only, `pack_batch`'s `IndexError`, O6, `inf`/`nan` junk, the no-edge `PackedVectors` on the ragged
  apply/entries `c` and the old form's entries index (134), the raw-backend refusals not naming `.unpack()` (134); K6
  O7; P17 the translation and the examples' packing line; P19 the adam upgrade line (125), the floor `vmap` sentence
  (128), decision 112's bool reading, the packing narrative of the pages (Q4); Part 3 the `vmap` repair (129);
  backlog `test_same_frame_guard` unseeded (135).
