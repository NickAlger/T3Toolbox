NOT YET (unfinished: the slow tier and the floor are not run; one should-fix finding, a missing test, no defect in the build)

# K4 part R: review, round 2

Reviewer 6 of K4 (Claude), 2026-12-03. **I was made to hand back before the slow tier finished (stopped at about 10 of 23 minutes, no result) and before the floor; I do not sign off on them.** Under review: the working tree on `k4-wip` (part R uncommitted on part T's
`6af185e5`), built by `k4/steps/remake.sh R1 R2 R3 R4 R_tests R_new_tests R5 R6 R7`. **Round 1
(`K4_partR_REVIEW_r1.md`, reviewer 5) did the static half on the final tree; I take it as done** and repeated two of
its checks on the final tree (below). This round makes the long runs its §3 owed, with the existing tools. Scratch:
`scratchpad/k4_reviewer6/` (`R/` my remade copy; `runs/R6.gw*` the witness's records; `out/` the reports).

## 1. What I ran, with its numbers

| check | command | result |
|---|---|---|
| reproduction | `TREE=.../k4_reviewer6/R ./remake.sh R1 R2 R3 R4 R_tests R_new_tests R5 R6 R7`; `diff -rq` of `t3toolbox/ tests/ docs/ examples/` against the working tree, before and after the suite | identical, apart from `docs/make.bat` (line endings only: `git archive`; equal with `\r` stripped) and untracked local folders under `docs/` (`_static` empty, `_build` old) |
| **the suite with the witness** | `R4W=runs/R6 PYTHONPATH=R:reviewer_tools python -B -m pytest tests -v -n 2 -p no:cacheprovider -p r5_witness` (py3.11, numpy 2.x, jax 0.10) | **1,991 passed, 5 skipped, 1 xfailed, 92,293 subtests passed** (33:33): the handover's final numbers exactly. Log kept: `k4/reviewer_tools/r6_partR_suite_v.log.gz` |
| the tally by node and subtest label | `k3/reviewer_tools/r2_tally.py` against reviewer 4's R1 log with the R-D9 renames mapped (`k4_reviewer5/runs/R1_mapped_v.log`; checked: it differs from `r4_R1_partT_suite_v.log.gz` only in the five renamed node ids) | 1,970 SAME; 20 NEW (the handover's 20); 3 MORE (2 -> 6, 64 -> 68, 4 -> 7: the handover's 3); 0 FEWER, 0 OUTCOME, 0 GONE; **4 CASES-DIFFER**, which a count-based tally (the handover's `k1/tally.py`) cannot see, each explained in §2 |
| **the values on the real modes** | `r5_witness.py compare k4_reviewer4/runs/R1 runs/R6 --map r5_node_map.txt` | 1,977 common nodes: **1,965 SAME** (757,198 hashes), **0 PADDING-ONLY**, 12 DIFFER; 20 only in R (the new nodes). The 12 in §2: 10 of part R's 13 converted nodes, and the 2 nodes R-D6 changes |
| the exceptions each node raises | the same command's RAISED report | changed on 10 common nodes, all converted nodes, each now raising its row (U1/U2, I1, U4/U5/U6 for scales, E1/E2, the engine's words for a malformation in the uniform form, `unpack_index`'s words at entry for a bad dtype). No other node's raised set changed: R-D6's two nodes raise as before (§2) |
| the forms | `r5_witness.py refused runs/R6` | 14 nodes hand the uniform frontend a form part R refuses, **all refusal tests** (9 converted nodes: the 3 replaced mirror nodes, the scales node, `test_the_uniform_classes`, `test_a_malformed_sample_raises`, `test_entries_takes_no_order...`, `test_the_batch_is_checked_where_it_enters`, `test_the_frontend_takes_one_array`; and 5 new: `TestTheRefusals`' four that hand a form, `TestWhereABatchEnters::test_the_rows`), each answered by its row's checker (`_require_packed`, `_require_index_array`, `_require_no_edge`, `prepare_batch`). None outside a refusal test |
| the gate without its suite | `run_gate.sh --detach -n 2 -l .../gate doctest-modules doctest-quickstart doctest-pages examples sphinx` (on the working tree) | module doctests 342 passed; quickstart 0 failures; pages 47 files, 0 failures; examples 14, 0 failed; Sphinx `-W` 0 warnings (866 s). Sphinx output deleted after reading |
| the built HTML: R7's three kinds of reference | `k4/reviewer_tools/r6_links.py <sphinx_html>` (new: every `xref` naming `PackedVectors`, `LeastSquaresBatch`, `pack`, `unpack` on the autoapi pages, LINKED with its target or UNLINKED) | `PackedVectors`: 23 linked, **0 unlinked**, every one to `t3toolbox.uniform_tucker_tensor_train.PackedVectors`, on the 13 uniform method pages that name it (17 places, the source's 17: probe, apply, unscale_coordinates twice each, the corewise tangents, transposes and Hessians, entries; `UT3Tangent`'s four) and the batch's pages. `pack()` on the frontend batch's pages (its own, `take`, `unpack`, `local_model`, the module pages): all to `t3toolbox.fitting.LeastSquaresBatch.pack`; `PackedVectors.pack` only from `PackedVectors`' page. `LeastSquaresBatch`: `LocalModel`'s page, `local_model`'s, `fitting`'s and `optimizers`' module pages and `PackedVectors`' to `t3toolbox.fitting.LeastSquaresBatch`; the backend pages to `t3toolbox.backend.fitting.LeastSquaresBatch`; each batch's page names the other by its full path: **the two classes are not confused**. One unlinked: `LeastSquaresBatch` on the backend `LeastSquaresOracle`'s page (the handover lists it, not K4's) |
| the pages read as built | the uniform entries passage of `entries_apply_probe.html`; `PackedVectors.html`; `LeastSquaresBatch.unpack.html` | the passage renders with 0 unlinked references, reads in order (one entry, `pack_index` and `np.stack`, a grid, `unravel_index`, `nonzero`, `ix_`, a negative coordinate, the tuple and list refused, the bool mix and the bool dtype, a stack, a tangent, a fit's batch); `PackedVectors`' page 14 of 14 references linked, true of the tree; `unpack`'s `pack()` goes to the frontend batch's `pack` and its member `unpack()` to `PackedVectors.unpack` (right) |
| **mutants, reviewer 5's** | `k4/reviewer_tools/r5_mutants.py run R <scratch> -n 2` (41; clean target sets green first) | **40 KILLED, 1 SURVIVED** (`ORDER-VAL-KIND-FIRST`: finding 1). 39 killed by the named class; `E4-MAX` by `TestAFitAtAPaddedWidth` and `test_a_start_padded_wider_and_the_refusals` (the padded-width fits, its subject; the tool's guess of the class was `TestWhereABatchEnters`). Round 1's Q5 is closed: `OLD-DRAW-N-NONE` and `OLD-VAL-N-NONE` are killed by R6's `test_an_old_draw_and_a_validation_batch_on_a_start_padded_wider` |
| **mutants, the builder's** | `python3 k4/mutants_R.py R <scratch> <py3.11>` (28) | **28 of 28 killed** (any `FAILED` / `SUBFAILED` line, the named class only) |
| the slow tier | `T3TOOLBOX_SLOW_TESTS=1 ... -m pytest tests/test_oracle_sweep.py tests/backend/test_uniform_curvature.py -q -p no:cacheprovider`, serially, on my copy | **NOT RUN to the end** (stopped when I had to hand back; no failure seen before) |
| the floor | `tttt` (py3.9, numpy 1.22.4, jax 0.4.30), serially, each file alone: the test files part R changed, the backend files R5 touches, `test_oracle_sweep`; the four changed pages' doctests; `r5_refusals.py` | **NOT RUN** (script ready: `scratchpad/k4_reviewer6/floor.sh`, on the copy `R/`, which I deleted: remake it first) |
| repeated static checks (round 1's copy predated R6/R7) | `r5_refusals.py` on the final tree; `python -m doctest -v docs/entries_apply_probe.md` | **295 PASS, 0 FAIL**; the page 70 examples, 0 failed, every one of the uniform passage's 35 `>>>` lines among those run |

## 2. The differences, node by node

**The four CASES-DIFFER** (same subtest count, other labels):
- `test_ragged_sequences::TestTheUniformLayer::test_the_frontend_takes_one_array` (renamed): the `'one array (d,)+W'`
  subtest became the node's first line (`ux.entries(np.stack(idx))` against the dense tensor, still checked); `()`
  became a subtest, refused with I1's words. The handover's row says so.
- `::test_a_dtype_that_is_not_an_integer_one_is_refused`: the label "(not checked by the frontend)" became "(checked
  where it enters)"; the handover's row ("label changed").
- `test_frontend_sampling::TestTheChecks::test_entries_takes_no_order_and_converts_a_nested_list`: the uniform pairs
  10 to 12 became I1's refusal rows of the nested list (labels by method); the handover's row.
- `backend/test_optimizers::TestOracleSeam::test_want_is_a_literal_at_every_query`: its label is a source line number
  of `backend/optimizers.py` (1873 -> 1875); R2 adds two lines to `adam`'s docstring above it (the diff's only hunk,
  at 1305). Not a change of the test.

**The 12 DIFFER nodes (values):**
- 10 of the 13 nodes part T left (`k4/partT_LEFT_FOR_PART_R.txt`), each as the handover's §2 says: the three replaced
  mirror nodes of `backend/test_uniform_fitting` (now a `PackedVectors` in, compared with the ragged layer on the
  ragged operands; read), `test_the_methods_raise_on_scales_of_the_wrong_form`, `test_the_uniform_classes`,
  `test_a_malformed_sample_raises` (8 new engine calls: the malformation in the uniform form reaching the engine),
  `test_entries_takes_no_order...` (12 engine calls gone: the uniform nested-list pairs refused before work),
  `test_the_batch_is_checked_where_it_enters` (replaced, R-D4), and the two `TestTheUniformLayer` nodes above. The
  other 3 left nodes (`test_a_user_batch_without_a_draw`, `test_frame_on_a_corewise_geometry_raises_structurally`, the
  O2 sweep) are SAME: their conversion changes what is read or refused, not a value computed.
- **2 nodes not on the list, both R-D6 (decision 133):** `test_optimizers_frontend::TestOneKindAndOrderPerFit::
  test_a_drawn_batch_of_another_kind_or_order` (`prepare-out` 16 -> 20 calls) and
  `::test_a_validation_batch_of_another_kind_or_order` (2 -> 4): the draw and the validation batch now go through
  `prepare_batch` before the kind check, so each wrong-kind batch is prepared once (4 subtests, 2) before
  `_same_kind_and_order` raises. Nothing only in R1 (0 hashes), the RAISED sets unchanged, the tests' expected
  words ("... is of kind") unchanged and passing: the expected exception is still answered by the kind check, the
  test's subject. **This is the reordering the brief asked about; the order itself has a test at the draw but not at
  the validation batch: finding 1.**

## 3. Findings

1. **Should fix (a test missing; the build is right): the order row "E1 before a validation batch's kind" has no test.**
   Place: `t3toolbox/optimizers.py:949-950` (`newton_cg`: `prepare_batch` then `_same_kind_and_order`, R-D6, decision
   133; prose §0 lists the order). Evidence: mutant `ORDER-VAL-KIND-FIRST` (the two lines swapped) **survives**
   `test_packed_frontend`, `test_optimizers_frontend` and `test_fitting`; on the mutated copy `r5_refusals.py` fails
   exactly its row `ORDER val: E1 before the kind` (`newton_cg(..., val_batch=<a backend batch of another order>)` gets
   the kind's `ValueError` in place of E1's `TypeError`), so the mutant is not equivalent. The draw's twin has its row
   (`TestWhereABatchEnters::test_the_rows`, `'E1 before the kind and order of a draw'`; the builder's mutant "the draw:
   the kind before the type" is killed by it). Resolve: one row in `test_the_rows`, e.g. `('E1 before the kind and
   order of the validation batch', TypeError, E1_WORDS % ('newton_cg', 'the validation batch'), lambda:
   topt.newton_cg(t3m.MANIFOLD, o, rg, x, val_batch=other_order, max_newton=1))`; then the mutant run once more.
2. **Minor (from round 1, stands for the fixer):** `_old_fit`'s signature: the comment column of the new `N` line is
   one column right of `stack_shape`'s (round 1's Q3).

Nothing else found: the values, the raised sets, the forms, the gate, the pages and 68 of 69 mutants are as the
handover says.

## 4. Can part R be committed and K4 squashed

**Not yet, on two counts.** (a) Finding 1 is a one-row test addition (with its mutant rerun); the fixer can do it with
the minor. (b) **The slow tier and the floor are owed** (the handover reports both green on R1 to R6, with R7
docstrings only; I have not reproduced them). A successor's round 3, in this order: remake part R
(`TREE=.../k4_reviewer6/R ./remake.sh R1 R2 R3 R4 R_tests R_new_tests R5 R6 R7`, plus the fix), then (1) the slow tier
serially (handover: 52 passed, 13,076 subtests, about 23 minutes); (2) the floor, `scratchpad/k4_reviewer6/floor.sh`
(the handover's file list, plus the four pages' doctests and `r5_refusals.py` on `tttt`; `test_packed_frontend`
expects one designed skip); (3) after the fix, `test_packed_frontend.py` and `r5_mutants.py run ... --only
ORDER-VAL-KIND-FIRST`. If those are green and the fix is the one row, I see nothing else between part R and its
commit, or K4's squash.
