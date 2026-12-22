# Reviewer 9: the plan of part 4's build review

Written 2026-12-01 by the ninth reviewer (Claude), before part 4 is handed over. Read with `K_REVIEWER_CARRYOVER.md`
(the section "Ninth reviewer: prepared for part 4").

## 0. What I read and traced

The briefs, `CLAUDE.md`, `docs/batching_and_stacking.md` ("Start here"), `docs/contributor/testing_strategy.md`; the
plan's §1, §2, §3.1, §4.3, §4.4, §6, §7 K1, §8; the note §0, §2.2 (parts 4, 5), §3, §4.6 to §4.11, §6, §7, §11;
`prose_edits.md` §8 whole; the prose note, the build plan, the prose review r1; rulings 22 to 68; the red records.
Traced: `TuckerTensorTrain.probe` and `probe_corewise_transpose` -> `probing.t3_probe`,
`t3_probe_corewise_transpose` -> `sampling_variables` (the entry, `_check_y`, `_check_full_weight`,
`_check_block_weight`, the packing of a ragged `y` on a uniform frame, the product mask) -> `jets._metric`; the
oracle's `query` with the bridge and the four helpers of today's sums; `uniform_fitting` and the packers of
`ut3_operations`; `backend/optimizers` (`flat_draw`, `_require_draw`, `LocalModel`, `_objective_resolution`'s
`f_resolution`); the display's `y_block_sumsq` queries (`optimizer_display.py:640`, `:643`); `t3toolbox/fitting.py`
(`_canonical_weight`, `prepare_batch`); the translation (`_old_fit`, `_old_draw`, `_translate`); `tests/_fits.py`;
`TestTheTranslation`; `k1/battery.py`, `k1/part4_sites.py`, `k1/part4_check_math.py`.

## 1. My tools (`k1/reviewer_tools/r9_*.py`) and what each showed before the build

Scratch: `scratchpad/reviewer9/` (`old282/` = `git archive 282b46a9` with `examples/` and the two pages; `part3tree/`
= `914ee32d`, part 3; `rec/` the records; `ex_old/` the examples' output on 282b46a9).

| tool | what | shown now |
|---|---|---|
| `r9_record.py` | my record of what every fit computed before K1 (13,246 arrays, 3,898 notes): the oracle on every weight form the battery lacks (`W`-of-1 full weight, `C` full with `y` separate, an old size-1 structural axis written out, both with a `W`-of-1 weight, uniform stacked), the sums-only queries, `take` with `W = (3, 4)` and full weights `(3,1)`, `(1,4)`, `(1,1)`, `pack_batch` with a full weight, the drawn `data_metric`, the harness's patterns through the backend `newton_cg` / `mc_sgd` / `adam` / `gradient_descent` (derivative fits of the three kinds with and without a block weight, uniform, corewise, exact, full weights per sample and per coordinate, both), the stacked local model, the frontend in the 2026.5.0 call form with every old weight form (incl. `d = n + 1`, a packed probe dataset on a uniform `x0`, validation records, `mc_sgd` / `adam`, a stacked `x0`), the new form with a full weight. `--compare` classes: bitwise; rounding (`both*`, uniform `y_block_sumsq` / `f_resolution`, `full_struct1`); optimizer rows on the loss history and the dense tensor to 1e-10, counts and stop reasons exact. `--self-test` checks the classes against real keys. `--pairs` checks the P4-5 rows. | `old` on 282b46a9 in 20 s. A dry run of the plumbing on part 3 (`part3` form): every array present on both trees bitwise (11,167), the rest the expected refusals. A dry run of the `new` adapter on a snapshot of the in-progress build (not reviewed, only to debug the tool): PASS, 10,565 bitwise, 2,673 rounding (worst 8.8e-16), 8 optimizer rows to 1.9e-14 (all `both`), pairs bitwise |
| `r9_data_sums.py` | the oracle's two sums by `np.ndindex` loops (`<y, M y>` per `C`, `y_block_sumsq` per block, `f`, `r_block_sumsq`, `f_resolution`) over z from `to_dense` + einsum: 5 kind/order cases, `C` = `()`, `(2,)` shared and separate, 5 weight forms, a scale, ragged manifold / corewise / uniform (`N = 8`); packed `y` and full weight with `1e3`, `1e300`, `inf`, `-inf`, `nan` in the padding, sample ragged and packed; float32 `y` beside a float64 full weight with `1e200` padding; and the refusals of the helper through `('y_block_sumsq',)` alone and `('f_resolution',)` alone, each beside its good input (y with `W`, edge, jet axis of 1, `C` of 3, no `C`; the full weight with edge, jet, packed mode axis of 1, rank + 1, two `W` patterns; the block weight of another shape incl. the `(n+1,)` table at `d = n + 1`, with a trailing 1, a tuple; a ragged `y` / full weight whose mode 0 is wider than `N_0` but within `N`, beside a ragged and a packed sample; a packed `y` of another `N`) | `--api old`: 1,680 / 0 on 282b46a9 (the loops are the old oracle's numbers, single weights). On the snapshot: 2,666 / 0, and it fails on three mutants of the helper (no check: 83 failures; no block check: 68; no broadcast to `z`: 16) |
| `r9_batch_methods.py` | `take` against index loops (`W = (3, 4)`, full weight patterns, probe ragged and mode-leading, the block weight the same object, scale, indices, the too-few-axes raise, a take of a take); `check`'s table (every legal form, each refusal isolated, `TypeError` for a tuple/list block weight); `data_metric` against loops, `r` with `K`; `pack_batch` against loops and its refusals (incl. the message naming `np.broadcast_to`), a packed member kept, untouched members the same objects; the pytree (leaves, aux, round trip) and one trace across draws / a new trace for another order; the six re-exports | 627 / 0 on the snapshot (tool debugged; mutation sensitivity to be run on the build) |
| `r9_red_textdiff.py` | for the 172 red nodes (or every test of given files, `--files`): the outcome in part 4's `-v` log, and the test's text (the test, its `setUp`, the class methods and same-file helpers it calls, the module names it reads) against 282b46a9 and against part 3, `ast`-normalized for K1's intended renames; verdict SAME / CONVERTED / CHANGED (flags ASSERT, LITERAL, CASES, RAISES, GONE, NEW), with an EXPECTED list (§6.2's refusal tests) | 282b46a9 against part 3: 167 SAME, 2 expected (`test_block_sums`), 3 to read (all parts 0-3's, reviewed then). Follows helpers in the same file only: `tests/_fits.py`, `_derivative_data.py`, `oracle_sweeps/*` are read by diff |
| `r9_sites_scan.py` | what `part4_sites.py` can miss: every `weight=` with its file and scope; `**kwargs` dicts holding a weight; positional weights (`LeastSquaresBatch` > 4, `fit` > 5, `derivative_fit` > 6, and every call of a function whose part-3 definition had a `weight` parameter at or past it); computed `getattr`/`hasattr`/`setattr` names; `.weight` in any context; a `full_weight=`/`block_weight=` fed by `blocks_to_weight`/`prepare_derivative_data`/`derivative_weight_to_taylor_weight`/`_canonical_weight` (PLACED); every text line naming a deleted name (comments, prose, examples); notebooks | runs in 5 s on part 3 (22 `**` sites: the oracle's own, `test_least_squares_oracle`'s `args`, the sweeps' old-form `kw`, all legitimate today) |
| `r9_keep_check.py` | `part4_sites.py` keeps a site by its callee's bare name in any file: lists KEEP sites outside the file their reason names | part 3: 4, all calls of the harness's `old_vocabulary` from `test_optimizers_frontend.py` (legitimate) |
| `r9_examples_compare.py` | each example's printed output, 282b46a9 against part 4, line by line (timing lines aside) | the 14 outputs of 282b46a9 recorded in `scratchpad/reviewer9/ex_old/` (copied to `k1/reviewer_tools/r9_examples_282b46a9/`) |

## 2. What part 4's review must establish, in the order I will check it

**Long runs first, detached, at the start** (one heavy run at a time; `K_BRIEF.md` §5):

1. **The gate:** `PATH=.../t3toolbox/bin:$PATH run_gate.sh --detach -n 2 -l scratch/r9gate`, then `run_gate.sh wait`. The
   suite `-v` (0 failed), the module doctests, the quickstart, **each page on its own** (both red pages green), the 14
   examples (exit 0; their logs kept for 2.3), Sphinx `-W`. The log's validity: no file of the part edited after the
   run started (mtimes against the log's start).
2. **The slow tier, serially, after the gate** (`T3TOOLBOX_SLOW_TESTS=1 ... tests/test_oracle_sweep.py
   tests/backend/test_uniform_curvature.py -q -p no:cacheprovider`): the first run since part 1 of the weighted and
   derivative fits through the engine with a block weight.
3. **The examples' numbers:** `r9_examples_compare.py ex_old <gate>/examples` (the gate's per-example logs), every
   example IDENTICAL or NUMBERS EQUAL; an optimizer path that differs is read on what it promises.

**While they run (static, light):**

4. **Every fit gives the numbers it gave before K1:** `r9_record.py` on an archive of the built tree (`new`),
   `--compare rec/old rec/new` PASS and `--pairs rec/new` bitwise; the implementer's battery (`--expect new`, the
   tags fixed) read by its per-class counts; the 19 pins of `TestTheTranslation` unchanged in text (the text tool).
5. **No red test turned green by an easier input:** `r9_red_textdiff.py --red k1/part3_EXPECTED_RED.txt --log
   <gate suite log> --before old282 --part3 part3tree --new <archive> --detail`: all 172 PASSED (subtests too); every
   `CHANGED (READ)` read; every `CHANGED (expected)` keeps its data (the same values written out on `W`, a jet axis
   or the edge) and its assertions, and adds the refusal of the old form. Then `--files` over every test file part 4
   touches (green tests too). The diffs of `tests/_fits.py`, `_derivative_data.py`, `oracle_sweeps/*` by hand
   (`fit`/`derivative_fit` by keyword; `shared_over`/`at_element` leave the block weight alone; `old_vocabulary` maps
   to the block weight independently of the translation). The tally (`k0/reviewer2_tools/tally2.py`) part 3's log
   against part 4's: every node mapped. Audit (a): no tolerance changed.
6. **The batch and the oracle's helper:** `r9_batch_methods.py`, `r9_data_sums.py --api new`, both 0 failed; then
   their sensitivity (and the part's own tests') to mutants in a scratch copy, `python -B`, the part's test files at
   `-n 2` after the long runs: §6.4's part-4 rows; §8.11 (c)'s six (no check of `y` in the sums; the full weight
   unmasked; the block weight dropped from the engine call; `take` gathering the block weight; no block check in the
   sums; packing before checking); mine: selection replaced by a product; `_BATCH_LEAVES` without `full_weight`;
   `data_metric` with the apply metric for probe; `pack_batch` without the pattern check (must fail on the message
   naming `np.broadcast_to`); the terms computed twice (no failure expected: it is a cost, read it in the code);
   the dispatch of `f_resolution` reading `y` only (a jax full weight beside numpy `y`).
7. **The sites:** `python3 k1/part4_sites.py` exits 0; `r9_keep_check.py` on its `--detail` output; `r9_sites_scan.py
   <archive> --part3 part3tree`: PLACED none; every KW** and POS read; TEXT only P19's prose
   (`docs/naming_conventions.md:220`, `pack_data`). The weights audit (`k1/diff_audit.py --part 4`): every removed
   `blocks_to_weight` paired; every new `full_weight=` with a reason, apply and entries read one by one.
8. **The texts:** each After block of §8 found verbatim (whitespace-normalized paragraph search, as reviewer 3 did);
   unchanged lines byte for byte; 120 columns; the aligned comment columns of the batch's two field groups and of
   every changed signature; the blank line before every `>>>` block after an edited paragraph; doctest outputs
   pasted from a run (the module doctests of the five modules run by me).
9. **The order "check, pack, mask, multiply"** read in `_y_metric_y_terms`; the zero of the array's dtype; host
   numpy masks; no loop over the modes on the uniform path; the reductions locating `C` from the end; the terms
   computed once when both sums are wanted; a jitted uniform `y_block_sumsq` query with both weights
   (`test_dispatch`).
10. **The translation:** `_old_fit` (§8.7's three bullets; no `blocks_to_weight` / `prepare_derivative_data` left),
    the validation batch with no weight getting the `k!` table for a derivative kind, `_old_draw`.
11. `typ.Any`: the handover's list against the signatures part 4 touched (§8.11 (c)'s last bullet). Python 3.9:
    `ast.parse(..., feature_version=(3, 9))` of every changed file. The re-exports and `TestFrontendReach`.

## 3. The M arc's tests of size-1 structural axes that become refusal tests (changes of assertion that are meant)

From note §6.2 and prose §8.11 (a) 2, 3 and (b): `test_block_sums.TestAgainstDenseSums.test_engine_and_oracle` (the
oracle half: `y` written out; a `y` with a `W`, edge or jet axis of 1 refused), `TestSharedData` (shared by the samples:
the refusal of `y` with `W` of 1, the count kept for a full weight with `W` of 1), `TestTheScale` (a full weight with a
jet axis of 1: written out, or a block weight), `TestNoWeight` (blocks of ones as `block_weight=`);
`test_oracle_data_space.TestFResolution`, `TestUnbiasedOverEverySubset` (`y` written out), `TestTake.
test_a_mode_leading_weight_is_drawn_after_its_mode_axis` (a packed full weight), `TestPacking` (`pack_data` gone:
`pack_batch`), `TestCheckBatch` (both weights); `test_data_metric.TestBatchMethod.
test_a_batch_with_a_weight_per_block_raises_by_rank` (becomes the refusal of a block weight of another shape);
`test_jets.TestCheckers`' `check_weight` rows and `test_check_weight_cannot_see_a_transposed_square_weight` (moved to
the batch's `check`); `test_data_preparation.py:94-106` (`check_weight` becomes the batch's `check`). Every other
change of an assertion, a tolerance, a literal or a case list is a finding to read.

## 4. What I would question in §8 and the build plan (none blocking)

1. **P4-5 changes behaviour against the tree before K1, which the texts do not say.** On 282b46a9 an old-form probe
   dataset given packed on a uniform `x0` *raises* (`prepare_batch` checks the packed array against `N_i`: "the data y
   of the probe kind (mode 0) has shape (30, 6) ... (30, 4)"; my record's `fe/old/uniform/probe/packed` and
   `.../probe_derivatives/packed`). Part 4's unpacking makes it run. That is right (2026.5.0 took packed data, the
   prose note says), but it is a raise turned into a run, not "the numbers do not change"; the handover should say
   so, and a test should pin it against the ragged call (none of the 19 pins has a packed dataset). My `--pairs`
   check shows the packed run equal to the ragged one, bitwise (on the snapshot).
2. **`f_resolution` with `inf` / `nan` in a packed full weight's padding cannot be finite through `query` in part 4.**
   §8.11 (b) asks for "`f_resolution`'s `<y, M y>` with `inf` and `nan` in the padding of a packed `y` and full
   weight, finite and the ragged's". The oracle's helper masks by selection, but `f_resolution` also reads the
   engine's `f`, which reads the full weight masked by a product until K5 (`0 * inf = nan`), held `r` or not. My first
   draft of that check failed exactly there (12 cells) on the snapshot; through `query` it holds with junk in `y`
   alone and `f` from a held `r`, or on the private helper. I will read which the test does, and that no text claims
   more (the note's §4.8 and §9 say it waits for K5).
3. **An old full-form weight with a size-1 structural axis, written out, is not bitwise everywhere.** On apply at
   `(2,)`, `Jp_norm_sq` differs by 1e-16 relative between the old weight with a jet axis of 1 and the same values
   written out (the engine's reduction regroups); the note's §7.2 expects bitwise for "every case but both". The
   engine is not part 4's; the battery has no such row; I class these rows as rounding. A test that compares such an
   output bitwise with an old constant would fail on it.
4. **`part4_sites.py` keeps a site by its callee's bare name, globally** (`run`, `query`, `function`, `loop`,
   `objective`, `dict`, ... in any file). On part 3 this keeps nothing it should not (`r9_keep_check.py`: 4 sites, the
   harness called from another file); it must be rerun on the built tree, where new `weight=` sites could hide
   behind a common name.
5. The build plan's own risk list holds; nothing in §8 looked wrong otherwise. My mathematics of the texts agrees
   with the eighth reviewer's (`r9_data_sums.py --api old`: the loops are the old oracle's sums on single weights).
