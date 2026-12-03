NOT YET (review unfinished: the long runs are not done; no finding against the build so far)

# K4 part R: review, round 1 (incomplete)

Reviewer 5 of K4 (Claude), 2026-12-03. Under review: the working tree on `k4-wip` (part R uncommitted on part T's
`6af185e5`), as built by `k4/steps/remake.sh R1 R2 R3 R4 R_tests R_new_tests R5 R6 R7`. Plan: `k4/REVIEWER5_PLAN.md`.
**I was made to stop before the long runs finished, so this is not a verdict on the build.** Nothing I checked is
wrong. A successor takes round 2 from §3.

## 1. What is checked, with results

| check | result |
|---|---|
| reproduction: the remake vs the working tree (`diff -r t3toolbox tests docs examples`) | identical, apart from `docs/make.bat`, whose line endings `git archive` changes (`git diff` shows the file unchanged), and the untracked Sphinx output |
| `r5_refusals.py` (295 rows from prose §0, every site; the FIX rows run the fix each message names) | **295 PASS** on the final tree. It discriminates: on part T's tree, 191 FAIL |
| `k4_refusals.py` (219) | 216 PASS. The 3 FAILs are covered by rulings: the tool's malformed fixture, O7 (K6's), P4 |
| `k4_released_rows.py` | 0 WRONG rows; the same 89 rows as on my pre-R6 copy. From v2026.5.0 to R, every change is §3.12's designed refusal |
| `r2_old_pins.py` against v2026.5.0's record | 25 SAME (< 1e-14). Every other row is expected: the 3 adam-on-manifold rows (DIFF 6.7e-4, decision 123); 5 rows that both trees refuse, in T1 and T2's words where part R's; the entries tuple, which runs since K3 |
| Q1 to Q5 of my preparation (R6) | **Q1 resolved**: `r5_q1_repro.py` gives the checker's words, as on part T's tree. Q2: the apply and entries Hessians now read `c` before the directions. Q4: the page's opening is now true. Q3: one signature column is still off by one column (`_old_fit`'s comment column, 43 vs 50 in `r5_scope.py`); cosmetic, left. Q5: rows added; my mutants `OLD-DRAW-N-NONE` and `OLD-VAL-N-NONE` have not been run |
| the old call form's double check (R6 checks before packing, then `prepare_batch` checks at entry) | **acceptable**: structural only, two passes over shapes per fit, in a translation P17 deletes. No finding |
| scope, `r5_scope.py` T → R | 53 NAMED, 8 MAYBE (all new private helpers of O5 or the translation, read), 6 UNNAMED (blank lines; `LeastSquaresBatch.unpack` is R7's reference rewrite), 0 MISSING |
| texts: every DOC and PAIR of prose §4 and §6 against the tree | equal, once R7's reference syntax is normalized (`:py:class:`~.PackedVectors`` and the like). Before normalizing, 10 DOCs and 2 PAIRs differ only in that syntax |
| adam texts (decision 125) | the warning, both docstrings, and the page and glossary PAIRs match prose §6. The warning is attributed to the caller's line in both call forms (checked before R6; R6 and R7 do not touch it) |
| uniform entries passage (`docs/entries_apply_probe.md`) | read. Every way the ragged passage shows has a uniform counterpart or is shown refused: one entry, multi-index via `pack_index` and `np.stack`, a meshgrid grid, `unravel_index`, `nonzero`, `ix_` broadcast, a negative coordinate, tuple and list refused, the bool mix, the bool dtype refused, a stack, a tangent, a fit's batch. It teaches in a sensible order. Its doctests pass (the builder's run; I have not run it) |
| `uniform_equivalence_contract.md` and the glossary's "packed vectors" | true of K4's tree |
| public surface K3 → R, and the import graph | measured on my pre-R6 copy (R6 and R7 change no signature): as designed; no new import violation |
| `r2_fresh.py`, `k4_frontend_check.py`, `k4_jit_cache.py` | measured on my pre-R6 copy: 38 ok (one FAIL, by design); 21/21; 7/7 |

## 2. Findings so far

No blocking or should-fix finding. Minor: the Q3 column (above).

## 3. Not done (a successor's round 2, in this order)

1. **The suite `-v -n 2` with `r5_witness`**. I started it on my remade copy and killed it at about 40% when I had
   to stop; its partial records under `scratchpad/k4_reviewer5/runs/R5.*` are not usable. Run it again, then:
   - the tally against `runs/R1_mapped_v.log` (reviewer 4's R1 log with the R-D9 renames mapped);
   - `r5_witness.py compare <k4_reviewer4/runs/R1> <new> --map r5_node_map.txt`;
   - `r5_witness.py refused <new>`.
2. The gate without its suite, then read the built HTML (R7's links).
3. `r5_mutants.py run` (41) and the builder's `k4/mutants_R.py` (28).
4. The slow tier, serially.
5. The floor (`tttt`). On my pre-R6 copy, `test_packed_frontend` gave 40 passed and 1 skipped, and `r5_refusals` 295 PASS.
6. K4 as a whole (plan §5). The handover's §6 and §7 list everything my plan lists for K5, K6, P17, P19 and Part 3,
   so that check is done. "Can a user state the rule in a sentence": yes, as the plan's §5 states it.
