SIGN OFF

# K4 part T: review, round 1

Reviewer 4 of K4 (Claude), 2026-12-03. Under review: the uncommitted diff of `tests/` on `k4-wip` (`HEAD` `7d54200f`,
whose `t3toolbox/`, `tests/`, `docs/`, `examples/` are part A's `b5be7453`: `git diff b5be7453 HEAD --stat` on them is
empty). The diff covers 18 files, with 243 lines added and 122 removed; `git diff HEAD -- tests` has md5 `91357373...`,
the same before R1 and after it. `git diff HEAD -- t3toolbox docs examples` is empty. Plan: `k4/REVIEWER4_PLAN.md`.

**Reproduction, checked first.** `TREE=<dir> ./remake.sh T_derivative_data ... T_jax_absent` from `b5be7453` gives the
working tree's `tests/` (`diff -r`: identical) and its `t3toolbox/`. The only difference in `t3toolbox/` is an untracked
`t3toolbox/backend/.claude/settings.local.json` of June, which is not the slice's. The two trees I ran:
- `base/` is `git archive HEAD`;
- `T/` is `HEAD`'s library plus a copy of the working tree's `tests/`, checked identical after the run.

**Verdict: SIGN OFF.** Part T can be committed as it stands, and part R built on it. The checks below show four things:
- every node keeps its outcome and its labelled subtests;
- every value the tests make the library compute is the same on the real modes, apart from one node that differs by
  design;
- no mutant lost a kill on a path part R keeps;
- no unit lost an assertion, a case or an exception type.

Nothing the tests still hand the uniform frontend in a form part R refuses is missing from the 13-node list. There is
no blocking and no should-fix finding; four minors (§6).

## 1. The two suite runs, the tally

Both at `-n 2`, detached, one after the other, each with my witness (`-p r4_witness`; the global RNGs seeded by node
id, the same on both sides):

| run | tree | result | time |
|---|---|---|---|
| R0 | part A's tests | **1,971 passed, 5 skipped, 1 xfailed, 92,043 subtests**; 1,977 nodes recorded, no hook error | 38:57 |
| R1 | part T's tests (the tree after the handover's last change) | **1,971 passed, 5 skipped, 1 xfailed, 92,043 subtests**; 1,977 nodes recorded, no hook error | 33:34 |

- **The tally by node and subtest label** (`k3/reviewer_tools/r2_tally.py`, which compares labels, not counts):
  - R0 against R1: **1,977 SAME**; no OUTCOME, FEWER, CASES-DIFFER, GONE, RELABELLED, MORE or NEW.
  - R0 against part A's own after-review log (`k4/partA/partA_after_review_suite_v.log.gz`): 1,977 SAME. So the witness
    and its seeding change no outcome.
- R1 is the suite after the handover's last change (`test_frontend_sampling`'s restored case): the closer's full run
  predates that change.
- Logs kept: `k4/reviewer_tools/r4_R0_partA_suite_v.log.gz`, `r4_R1_partT_suite_v.log.gz`.

## 2. The values, node by node, on the real modes

`r4_witness.py compare R0 R1` covers **758,000 hashes** at these sites:
- the engine (input, unmasked input, output, frame, other arguments: 127,361 calls on R1);
- the 19 uniform frontend methods (10,728 calls);
- `prepare_batch`'s return, the backend batch handed over (3,146);
- the oracle's `query` (97,519);
- the dense reference (71,532);
- the unscale function (48).

How the witness reads a value:
- A per-mode object is read as the packed array the engine works on: a `PackedVectors` by `.array`, a ragged one packed
  at the object's `N` exactly as the engine's `pack_if_ragged` does. Its padding is zeroed by the mode sizes, and the
  unmasked array is hashed beside it.
- An index is read as one int64 `(d,)+W` array.
- A probe-type result is read as its d real modes.
- The validation (plan §2): eleven nodes are SAME between base and T, and four wrong conversions that still pass come
  out DIFFER three times and PADDING-ONLY once.

**Result: 1,977 nodes common; SAME 1,976, PADDING-ONLY 0, DIFFER 1.**

The one DIFFER is `test_frontend_sampling::TestTheChecks::test_an_integer_order_raises_a_type_error`: the masked node
(F14), different by design.
- On part A's tests, `xu.probe(ragged_ww, 2)` was refused before the engine. The `TypeError` came from the ragged
  checker, so the test never reached its subject on the uniform layer.
- On part T's, the `PackedVectors` reaches the engine. The witness records one more engine call and its raise: `raised
  sampling_variables TypeError "sampling_variables: order is the jet shape, a tuple of maximum orders, ..."`.
- So the node now tests what its name says.

**No PADDING-ONLY.** No conversion made a garbage-padded sample clean, or the reverse.

**Exceptions** (the M3 rule): the witness records every exception that the engine, `prepare_batch`, `_require_packed`
and the unscale function raise, node by node. Between R0 and R1 the set changed on that one node only. So no converted
`assertRaises(ValueError)` is now answered by U4, U5, E3 or E4 instead of its subject.

**What the values cannot see, and how it was covered:**
- 1,717 hashes are of traced values, the same count on both sides. These are `test_dispatch`'s jit nodes. Their five
  CALL-U nodes compare by forms: before, ragged traced members (`ragged-traced`); after, a `PackedVectors`. The same
  methods were called, and I read the AST.
- The engine's own ragged-under-jit path (the backend's, K5's) is still traced by one `test_dispatch` node on R1. Before
  part T, five nodes traced it.
- What a test asserts is (c)'s (§4).

## 3. The slow node

`T3TOOLBOX_SLOW_TESTS=1`, serially, with the witness, on both trees:
`test_oracle_sweep.py::TestExactHessianOracleSweep::test_seeds_layouts_and_order_three_slow`.
- It is the only slow node that reaches a converted line: `build_exact_model`'s `frontend_batch`, with `W = (3, 4)` and
  order 3.
- A: 1 passed (13:20). T: 1 passed (13:15). **SAME, 231,600 hashes.**
- What reached `prepare_batch`: on A, 4,000 backend batches on each layer; on T, 4,000 ragged frontend batches and
  4,000 packed ones (3,840 per-mode, 160 entries index arrays).

The rest of the slow tier reaches no converted line, and the closer ran it whole (52 passed).

## 4. The diff, unit by unit

`r4_astdiff.py base T` (K3's AST diff with K4's containers normalized) gives **1,261 EQUAL, 32 MECHANICAL, 29 OTHER,
10 NEW, 0 GONE**:
- No `assertRaises` type or regex changed.
- No count of assertions, `subTest`s or literal cases fell. The one FEWER of my preparation build is gone: the handover's
  §1 restored `test_the_uniform_classes`' `ragged` case.
- The 10 NEW are the harness helpers (`_packed`, `_ragged`, `frontend_batch`, the typed tests' `_pv`, `_ragged`) and
  four imports.

I read the 29 OTHER units and the whole diff:
- Almost all of the 29 bind a new local (`pw = ut3.PackedVectors.pack(ww, N=...)`) used only at the uniform calls.
- Every probe result is read `.unpack()` and compared on the real modes with the same reference as before.
- The uniform `apply` and `entries` results are compared as before.
- Every `N=` is the object's own (`x.N`, `v.frame.N`, `U.N`, `6`, `max(SHAPE)` for `_uframe`/`_upoint`).
- No comparison moved to `.array`, no conversion compares a thing with itself, and no `subTest` label changed.

Each harness and fixture, read for K3's class of error (a fixture converted where it is made, which also serves another
layer):
- `_derivative_data.py`: packs only at a uniform object's call. A bare packed array is passed through, so the mirroring
  test stays a test of the old form.
- `_fits.frontend_batch`:
  - It carries all 8 fields of the backend batch and packs only for a uniform point with a ragged sample.
  - Its callers hand it only to frontend entries, and the backend twins (`_pair`'s `_backend_model`, `_twin`) keep the
    backend batch, so nothing is compared with itself.
  - The backend's own batch tests (`test_least_squares_oracle`, `test_oracle_data_space`, `test_block_sums`) are not in
    the diff.
  - Its output reaches the backend identical to what part A's frontend built from the backend batch: `prepare-out` is
    SAME on every node.
- `TestFrontendSwitchNewton.setUp`'s `self.batch` (converted where made): every use is a ragged frontend call.
- `TestOneKindAndOrderPerFit`: packs `batch` and `other` per layer. The draw takes from the packed batch, and the
  witness shows the same values.
- `o1_uniform.py`: `pw`, `pzt` and `pztk` feed only uniform calls; the ragged and dense oracles keep `ww`.

**`test_jax_absent.py`'s scripts, read by hand:**
- `_SCRIPT`: the frontend `local_model` gets `fitting.LeastSquaresBatch(kind, order, sample, y)`. The backend batch there
  has only those four fields, so nothing is dropped. Its 2026.5.0 `newton_cg` call is unchanged.
- `_JETS_SCRIPT`: `ux.unscale_coordinates(PackedVectors.pack(scales, N=ux.N))`, twice; `ut3` is imported in the script.
  The checks (numpy in, numpy out; equal to the ragged method) are unchanged.
- Both scripts run in R1 (`test_jax_absent`: 5 passed).

## 5. The left list against what part R refuses

`r4_witness.py forms R1 --left k4/partT_LEFT_FOR_PART_R.txt` lists the nodes whose test code (not the translation, not
the library) hands the uniform frontend a form part R refuses:
- a ragged or bare per-mode argument, or a sequence index, to a uniform method;
- a backend batch to `prepare_batch`;
- a ragged frontend batch on a uniform point.

**R1: 11 such nodes, all 11 on the list; none unlisted.** (R0: 115.) The two listed nodes the forms cannot show, each
for its reason:
- **`TestO2ModelOracleSweep::test_full_sweep`**: its reader of the model's `jacobian`. **Confirmed by a run**: with
  `LocalModel.jacobian` wrapped as part R wraps it (a scratch patch), the node fails on all 208 uniform probe rows
  (`IndexError`); unpatched, it passes.
- **`test_frame_on_a_corewise_geometry_raises_structurally`**: `local_model` raises on `frame=` before `prepare_batch` is
  reached.

The closer's shim over the whole suite (its log, read: 11 red nodes, the same 11) agrees. Each of the 13 reasons reads
right. None of them could have been converted on part A's library without becoming a test of something else (the
mirroring and refusal rows assert that today's forms run; the O2 reader gets a bare array on part A).

## 6. Mutants on the identical library

`r4_mutants.py`, 15 mutants run by K3's `r5_mutants.py` runner, which counts SUBFAILED:
- Each mutant ran on the nodes the witness saw reach its site, on A's tests and on T's, over one library copy.
- `test_dispatch` and `test_oracle_sweep` were left out: jit, and their values are covered in §2 and §3.
- Every clean run was green.

| mutant | path | killed A | killed T | lost | gained |
|---|---|---|---|---|---|
| method passes `ww` as `c` (`UniformTuckerTensorTrain.probe_corewise_transpose`) | common | 8 | 8 | 0 | 0 |
| the same in `UT3Tangent.probe_transpose` | common | 11 | 11 | 0 | 0 |
| the engine's packed `N` check dropped | common | 1 | 1 | 0 | 0 |
| the engine's sample reversed on its last lead axis | common | 86 | 86 | 0 | 0 |
| the engine's masking of `w` dropped | common | 1 | 1 | 0 | 0 |
| `ut3_probe`'s result off by 1e-7 | common | 3 | 3 | 0 | 0 |
| the unscale's scales reversed by mode | common | 2 | 2 | 0 | 0 |
| `_accept_packed` not checking the sizes | new | 1 | 1 | 0 | 0 |
| `PackedVectors.pack` padding with 7 | new | 0 | 0 | 0 | 0 |
| `unpack` one width too wide | new | 3 | 21 | 0 | 18 |
| the batch's `pack` ignoring `N` | new | 1 | 1 | 0 | 0 |
| `prepare_batch` not checking a packed batch | new | 1 | 1 | 0 | 0 |
| `probe` wrapping its result with `N` for every mode | new | 3 | 8 | 0 | 5 |
| `prepare_batch` packing a ragged batch at `None` | removed | 0 | 0 | 0 | 0 |
| the mirror's way out unpacks wrongly | removed | 7 | 4 | 3 | 0 |

**No lost kill on a common or new path.** The kill sets are equal node by node. The three expected losses are on the
mirror's way out, which the frontend tests no longer take; four backend-path nodes still kill it. They are:
- `test_uniform_tucker_tensor_train::test_apply_and_probe` and `test_uniform_probing::TestUniformT3PlainDerivatives::
  test_probe`, both converted;
- `backend/test_uniform_fitting::...::test_probe_derivatives_mirrors_and_agrees`, a left node (minor 2).

## 7. Findings (all minor)

1. **Minor, outside the slice: tests that draw unseeded.**
   - `test_fitting::TestUniformLayerLocalModel::test_same_frame_guard` draws its points from numpy's global RNG with no
     seed of its own. Its values changed with the tests run before it in the process (measured while validating the
     witness).
   - Its assertion does not depend on the numbers, so it is not flaky, but it is not "per-test seeded" as `CLAUDE.md`
     says the suite is.
   - For the backlog; part T neither caused nor needs to change it. My witness seeds by node id, so R0 and R1 compare
     whatever xdist's scheduling.
2. **Minor, a record.** `backend/test_uniform_fitting::TestUniformSamplingMirror::test_probe_derivatives_mirrors_and_agrees`
   is on the left list, but between T and R it already no longer tests a ragged sample at the uniform probe.
   - Through the converted harness, its ragged half is now a `PackedVectors`; only its bare-array half is the old form.
   - Its values are the same (SAME), and part R rewrites it. The mutant table shows the cost: one fewer killer of the
     mirror's way out, a path part R deletes from the frontend.
   - The handover says this in the node's reason. Nothing to change.
3. **Minor, coverage that predates part T: a uniform fit at a padded width.** `prepare_batch` packing a ragged batch at
   the wrong `N`, and the frontend batch's `pack` ignoring `N`, are killed by at most one node, the same on both sides.
   - No fitting test through the frontend uses a uniform point padded wider than its largest mode
     (`UniformTuckerTensorTrain.from_t3(x, N=...)`), except part A's `test_where_it_enters_packed`.
   - Part T keeps it as it was. Part R's tests of the final `prepare_batch` (E4) and of the translation's packing at
     `x0.N` are where a padded fit would bite. For part R's review.
4. **Minor, for information.** Junk in `PackedVectors.pack`'s padding is killed by none of the 47 nodes that reach the
   uniform methods, on either side: the engine masks the sample on entry. The zero padding `pack` promises is pinned
   only by part A's class tests (`TestPackedVectors`, which killed this mutant in part A's review). That is the right
   place; nothing for part T.

## 8. What part R's review should check first

Part R is the step scripts `k4/steps/stepR1.py` to `stepR4.py`, `stepR_tests.py`, `stepR_new_tests.py`, with
`K4_partR_BUILD_NOTES.md` and `k4/partR_progress.md`. In order:
1. **Its own red-then-green record against the 13 left nodes.** The build notes list the 10. `partR_progress.md` says
   `stepR_tests.py` covers the 3 added (the O2 sweep's reader, `test_the_uniform_classes`' ragged case, the
   corewise-frame test's batch): check each against the reason in the list. The O2 sweep must be green after part R by
   reading a `PackedVectors`, not by dropping the padding check its line made.
2. **The renamed and replaced nodes (R-D9).** The tally against R1 must map them:
   - `TestUniformSamplingMirror`'s three become `TestUniformSamplingTakesPackedVectors`;
   - `test_the_frontend_takes_either_form` becomes `test_the_frontend_takes_one_array`;
   - `test_the_batch_is_checked_unless_packed_for_a_uniform_point` becomes `test_the_batch_is_checked_where_it_enters`.

   Every other node keeps its labels.
3. **Values: R's tests on R's library against R1** (part T's tests on part A's library), with `r4_witness.py`. Expect
   SAME on every node R does not change, apart from the translation's nodes, whose batches are now packed by the
   translation at `x0.N`.
4. **R-D6 (`_frontend_draw` and `newton_cg`'s validation batch read the type and form before the kind and order)**: a
   change of check order is where a test's expected exception can be answered by another check (the M3 rule). Use the
   witness's `raised` records, R1 against R.
5. **The refusal rows:** `k4/reviewer_tools/k4_refusals.py`'s 219, the integer-`order` row (`ux.probe(ragged, 2)`, part
   A's minor 8), and U7 with `_require_no_edge` (R-D1, a private name the prose did not have).
6. **The translation's pins** (`r2_old_pins.py` against `r2_pins_v265.npz`: only adam's three rows may differ). Also
   **the slow tier in full**: `sweep_optimizers`' full matrix uses the 2026.5.0 call form, so it runs the translation.
7. My mutants `R-PREPARE-PACK-N` and `R-MIRROR-UNPACK` lose their sites in part R. The note's §5.3 mutants of R's own
   code (E1, E2, the residual and jacobian wrapping, the translation's `N`, `_require_index_array` accepting a tuple),
   plus a padded-`N` fit (minor 3).

## 9. What I ran

- R0 and R1, the suite with the witness (§1).
- The 15 mutants on both trees (about 50 min).
- The slow node on both trees (§3).
- The O2 node twice, with and without the wrapping patch (§5).
- Static: the reproduction, the AST diff, the shim log's red set.

All in `scratchpad/k4_reviewer4/` (`runs/`, `mut/A`, `mut/T`, `out/`). Nothing is left running. The working tree is as I
found it, apart from this file, my plan, my tools and the two logs in `k4/reviewer_tools/`.
