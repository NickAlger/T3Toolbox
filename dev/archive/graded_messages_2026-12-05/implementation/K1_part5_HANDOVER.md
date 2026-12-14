# K1 part 5: handover (the tenth implementer), and K1 as a whole

Built on `k1-wip` at `ff31188e` (`HEAD` `2473a470`, dev records only above it), by `K1_part5_PLAN.md` and
`K1_part5_BUILD_NOTES.md` (§5: the orchestrator's rulings), with the prose review's findings folded first
(`k1/prose_edits.md` §9.11; `K1_part5_PROSE_RESPONSE_r1.md`). Nothing committed. Scratch:
`scratchpad/implementer10/`. Step-by-step state: `K_IMPLEMENTER_CARRYOVER.md`, "Part 5: the build".

## 1. What changed

**Library** (`git diff ff31188e -- t3toolbox docs`):
- `backend/jets.py`: deleted `data_metric`, `blocks_to_weight`, `derivative_weight_to_taylor_weight`,
  `prepare_derivative_data` and the helpers only they used (`_check_pair`, `_mode_weights`, `_taylor_weights`), each
  span cut by `ast` with its trailing blank lines; `_taylor_weight` folded into `_taylor_block_weight` (P5-2: bitwise,
  286 cases, `scratchpad/implementer10/p52_fold_check.py`); `__all__` (four entries); the module docstring (§9.1.1 to
  §9.1.3 and "still", §9.11); `_metric`'s callers sentence (§9.11); the `typ.Any`s of §5 below.
- `t3toolbox/fitting.py`: the four re-exports out of the import, `__all__` and the module docstring's list (§9.2).
- `backend/fitting.py:384`: "; a later slice ends it" removed (§9.11).
- `backend/sampling_steps.py`: `_modes`' return expanded one element per line, its third element `typ.Optional[NDArray]`.
- The 22 transpose lines of `apply`, `entries`, `probing`, `manifold`, `tucker_tensor_train` (§9.3, by
  `scratchpad/implementer9/subs.py --apply`).
- `docs/contributor/signature_style.md`: the exemplar is `probing.t3_probe_corewise_transpose` (verbatim from the
  library, checked by `diff`); the sentences around it per §9.11 (`(tucker_cores, tt_cores)`; `gamma` the scale).

**The public surface** (`k1/reviewer_tools/r10_surface.py`): against `ff31188e`, exactly the four names removed from
`t3toolbox.backend.jets` and from `t3toolbox.fitting`, nothing else (`k1/surface_part4_vs_part5.txt`). Against
`282b46a9`: `k1/surface_282b46a9_vs_k1.txt` (§7 below).

**Tests**: §2. **Dev tools**: `k1/part5_witness.py` (new), `k1/tally_chain.py` (new), `k1/part5_mutations.py` (new),
`k1/tally.py` (part 5's renames), `k1/part5_sites.py` (two KEEP rules for the built tree, the stale reason string).

## 2. The tests

Re-based while the old functions existed (step 1), each witnessed against the old function on its own inputs
(`k1/part5_rebase_witness.txt`, the plugin `k1/part5_witness.py`; its run log `k1/part5_witness_run.log.gz`, ignored
by git: add with `-f`). Witness totals: 592 bitwise, 43 rounding (both weights), 5 dtype, 0 differs, 0 old refused.
The 5 dtype rows are part 3's documented change (decision 48): the block weight is now a new floating array (an
integer table gave an integer weight before; a probe `y` whose modes differ in precision gave mode 0's).
Planted check of the plugin: a pairing fault (block rows swapped) is reported `differs` (scratch `planted/`).

| test | verdict | its oracle | witness class |
|---|---|---|---|
| `test_data_metric.TestValues` (3) | re-based | `metric_loop`; full weights the rule allows; the mode-leading array refused | bitwise (36+36, 24, 6) |
| `TestStructure` (7) | 6 deleted with `data_metric`; one moved, `TestTheThreeMetrics.test_every_argument_is_required` | signatures | not witnessable (signature only) |
| `TestPrecision` | re-based (`apply_data_metric`, a full weight `F+(1,)`) | written-out dtypes | bitwise (20) |
| `TestBlocksToWeight` → `TestTheBlockWeighting` | the placement and wrong-blocks tests deleted; the bitwise test kept | `_old_block_weighting` written out | bitwise (24+12+4) |
| `TestTheThreeMetrics.test_the_refusals` | 7 rows added: a weight never grows `r` (`W` of 1, `C` of 1; apply, entries, probe ragged naming its mode, probe packed) | refusals | — |
| `test_jets.TestDerivativeData` | 3 deleted with their subject; `test_no_weight_returns_the_factorials` re-based (the data against factorials by a loop, ruling 2); `test_the_dtype_is_kept...` re-based | factorials by loop; written-out dtypes | bitwise (block, y, validation) |
| `test_jets.TestCheckers` "from its blocks" | placed by the test (reshape) | unchanged | the placement = `blocks_to_weight`, 28/28 (`--placements`) |
| `test_jets.TestFrontendReach` | step 2: "Fourteen"; the four in the absent list | `hasattr` | not witnessable (identity of objects) |
| `test_type_laws` (4) | re-based (`probe/apply_data_metric`, full weights legal); `test_the_batch_method` renamed | the laws | bitwise |
| `test_sampling_typed` (2) | re-based, one renamed; one side of each misfit by hand (`misfit_by_hand`, ruling 2) | laws + hand sums | bitwise |
| `test_block_sums.weight_forms` | 'per block' placed by the test | `oracle.py`'s dense sums | placement 28/28 |
| `test_dispatch` | `_data_metric_cases` on the three metrics with both weights (`test_jit_the_three_data_metrics`); old rows gone | numpy vs jax | bitwise / rounding (both) |
| `test_jax_absent` | old lines gone; the kind's metric with both weights from `t3toolbox.fitting` | reach | not witnessable (subprocess) |
| PREP texts | `_fits.py`, `test_fitting.py` (2), `test_curvature.py`, `test_optimizers.py`, `test_dispatch.py` | — | — |

## 3. The gate and K1's evidence

In the order run (fail-fast first; the long runs chained and detached, one at a time, `-n 2`; MemAvailable sampled
every 30 s, lowest 3.2 GB).

| step | result | record |
|---|---|---|
| scans | `part5_sites.py` exit 0 (8 KEEPs: the three of §9.6, `jets.py:41`'s batch method, the four of `TestFrontendReach`'s absent list); `part4_sites.py` and `k0_inventory.py --check` exit 0; `any_table.py` 67 | `k1/part5_sites_built.txt`, `k1/any_table_part5.txt` |
| battery `old` (`282b46a9`) vs `new` | PASS: 9,588 keys, 7,968 bitwise, 1,620 rounding (each with its reason; part 4's classes exactly), the one expected change (decision 73) | `k1/battery_old_vs_new.txt` |
| battery `ff31188e` vs `new` | PASS, **every key bitwise** (9,594): part 5 moves no number | `k1/battery_part4_vs_part5.txt` |
| `r9_record.py` old vs part 5 | PASS: 13,246 keys (10,565 bitwise, 2,673 rounding ≤ 8.8e-16, 8 optimizer-tol ≤ 1.9e-14); `--pairs` bitwise | `k1/r9_old_vs_part5.txt` |
| `r10_record_ext.py` old vs part 5 | PASS: numpy 4,320 keys (worst 8.6e-16); jax 510 keys (worst 3.4e-16) | `k1/r10_old_vs_part5.txt`, `k1/r10_old_vs_part5_jax.txt` |
| public surface | vs `ff31188e`: the four names removed from `jets` and `t3toolbox.fitting`, nothing else; vs `282b46a9`: the plan's | `k1/surface_part4_vs_part5.txt`, `k1/surface_282b46a9_vs_k1.txt` |
| `-v` suite | **1,898 passed, 5 skipped, 1 xfailed, 90,624 subtests, 0 failed** (33 min) | `k1/part5_suite_v.log.gz` |
| module doctests, quickstart, pages (one by one) | 323 passed; pass; 47 pages, 0 failures | scratch `gate/` |
| examples | 14 pass; against `282b46a9`: 7 identical, 6 numbers equal (timings), `fit_probe_display` differs only in its wall-time column (0.02s / 0.03s, which the compare tool does not know as timing) | `k1/part5_examples_compare.txt` |
| Sphinx `-W` | 0 warnings (output deleted) | scratch `gate/sphinx.log` |
| slow tier, serial | 52 passed, 13,076 subtests | `k1/part5_slow.log.gz` |
| tally, part 4 → part 5 | 25 nodes differ, each accounted for in §2 (11 deleted, 5 renamed, the changed subtest counts of the re-based tests and of `test_every_public_function_has_a_doctest`, −4); one node absent from part 4's log, `test_curvature::TestExactLocalModel::test_stacked_with_a_full_weight_equals_per_element`, was added by part 4's review response after that log | `k1/tally_part4_vs_part5.txt` |
| tally, the whole of K1 (`tally_chain.py`, planted check first) | K0's 1,888 nodes: 1,845 kept under their name, 18 renamed (each step listed), 25 deleted with their subject (8 + 3 + 2 at part 5 shown above; 12 `TestDualJet` and one `check_data` test at part 3; one at part 0), 42 added; nothing failing at the end. **Part 3 renamed no test**: it rewrote `TestDualJet` (12 deleted, new ones added under new names). K0's log has 2 failing nodes (the sharding floor, decision 19, rerun green at K0) | `k1/tally_k0_to_k1_chain.txt` |
| audits | (b) the kind and the order over the whole of K1 (`--part 0` against `282b46a9`): FAIL (8) (corrected after review r1, finding 2: these are not part 0's entries, whose audit was a PASS with no COUNT entry; all eight are COUNT entries from later parts' rewrites, and the reviewer read every new batch construction among them: each takes its kind and order from literals that match its data or from its scope's loop variables); (a)+(c) part 5 alone against `ff31188e`: 22 BTW-UNPAIRED + 1 B-NOREASON, all explained by hand: 14 removed with their subject (the deleted functions' doctests, the two deleted `blocks_to_weight` tests, the old rows of `test_dispatch`, `test_type_laws`' `blocks_to_weight` subtest), 7 block weights now passed **positionally** to the kind's metric (blind spot 1), 1 placed by reshape (`test_block_sums`); B-NOREASON is `test_the_batch_method`'s unchanged `block_weight=b` under its new name. **Not done:** the positional binding in `diff_audit.py` and the whole-K1 weights audit with merged reasons (§8) | `k1/k1_audit_part0_whole.txt`, `k1/part5_audit.txt` |
| floor | every `.py` K1 changed (57) parses on `tttt` (Python 3.9) and with `feature_version=(3, 9)`. **Not done:** the test files on `tttt` (§8) | `k1/part5_floor_syntax.txt` |
| mutations | 9/9 caught: R1 metric = r; R2 the block weight not squared (and R2b against the hand misfit); R3 factors on the leading axes; R4 factors in float64; R5 an old name re-exported; R6 a new name dropped; R7 the review's (a weight grows `r`); R8 the prepared data multiplied | `k1/part5_mutations.txt` |
| kept text | every change in the nine library modules is a listed text, annotation or deletion | `k1/part5_kept_text.txt` |


## 4. Departures, and choices left to me

- `_turned_back`'s `block_X` is `typ.Optional[NDArray]` (what its callers pass), not the review's suggested
  `typ.Optional[typ.Union[NDArray, float]]` (the converters have no entries kind).
- `test_data_metric.TestValues.test_probe_ragged_with_a_tuple_and_with_an_array_weight` keeps its name; its array-weight
  case now asserts the refusal (`TypeError`). `test_probe_packed`'s mode-axis-of-1 case likewise (`ValueError`).
- `_modes`' return written one element per line (the precise type made the one-line form 131 columns).
- `part5_sites.py` gains two KEEP rules for the built tree (the batch's method named in `jets.py:41`; the four names in
  `TestFrontendReach`'s absent list), keyed on `BUILT` (read off `jets.py`), so the scan still reports the original
  233 sites on `ff31188e`.

## 5. The `typ.Any`s K1 leaves (for the maintainer's audit)

`k1/any_table.py`: 83 on `ff31188e`, **67** on this tree (`k1/any_table_part5.txt`). Tightened (decision 77): 16, listed
in `K1_part5_PLAN.md` §5. The 67 by class: *two forms* (a tuple of `d` arrays ragged, one array packed; removed by
K2's `RaggedOrPacked` where the form is returned, by the open union alias where it is held): the batch's fields and
`__init__` `sample`/`y`/`full_weight`, `probe_data_metric` `r`/`full_weight`/return, `_probe_pairs` `r`/`full_weight`,
the private checkers' `value`, the engine's and `computed_names`' `full_weight`, the steps' `full_weight`; *duck-typed
by design* (none planned): `_require_draw` `batch`; *predates K1* (the audit after K7): the rest.

## 6. What K1 leaves to the later slices

`K1_part5_PLAN.md` §4 (final), with the review's additions (a) to (h).

## 7. K1 as a whole (for the squashed commit)

**What K1 is.** The one weight "of the type of `z`" (each axis 1 or `z`'s size) of a least-squares fit becomes two
named weights that multiply, `M = gamma * block_weight**2 * full_weight**2`: `block_weight`, one number per block,
exactly `(d,)+F` (probe), `F` (apply), `()` (entries), the same array on both layouts; `full_weight`, `z`'s shape, a
size of 1 only on the stack axes `W` and `C`. `y` is exactly `z`'s shape (only `C` may be 1). The public metric is
split by kind. The kind and the jet shape move from the oracle into the batch.

**The public surface, before and after** (`k1/surface_282b46a9_vs_k1.txt`):
- `LeastSquaresBatch(sample, y, weight, minibatch_scale, drawn_indices)` → `LeastSquaresBatch(kind, order, sample,
  y=None, *, block_weight=None, full_weight=None, minibatch_scale=None, drawn_indices=None)`, with the methods
  `data_metric(r)`, `take(indices)`, `check(shape, stack_shape=())`, `n_measurements`; `LeastSquaresOracle(kind,
  order)` → `LeastSquaresOracle()` (its `check_batch`, `take`, `n_measurements` are the batch's).
- `backend/jets.py` and `t3toolbox.fitting`: removed `data_metric`, `blocks_to_weight`,
  `derivative_weight_to_taylor_weight`, `prepare_derivative_data` (and, in `jets`, `jet_to_dual_jet`,
  `dual_jet_to_jet`, `check_weight`); added `probe_data_metric`, `apply_data_metric`, `entries_data_metric`,
  `derivative_block_weight_to_taylor`, `prepare_probe_derivative_data`, `prepare_apply_derivative_data` (re-exported
  by `t3toolbox.fitting`) and, backend only, `probe_jet_to_dual_jet`, `apply_jet_to_dual_jet`,
  `probe_dual_jet_to_jet`, `apply_dual_jet_to_jet`.
- `uniform_fitting.pack_data` removed; `pack_batch(batch, N=None)` reads the kind off the batch;
  `optimizers.flat_draw(batch, batch_size)` (released 2026.5.0 as `flat_draw(problem, batch)`).
- The engine (`sampling_variables`, `computed_names`): `weight` → `block_weight`, `full_weight`.
- Of all this only `flat_draw` and the old call form were in a release: 2026.5.0 had no `jets`, no batch, no oracle.

**Behaviour changes, each with its reason:**
- a weight with a size-1 structural axis (mode, jet slot, edge) is refused, and so is a `y` with a `W` of 1: a size of
  1 on a structural axis was the one place the library let broadcasting carry meaning, and it met every seam
  differently (plan §2.1);
- the block weight is checked exactly against the kind's block shape: a kind-free metric could not tell a per-slot
  table `(n+1,)` from a per-mode one at `d = n + 1` (the E3b coincidence);
- the probe converters and preparation functions refuse a packed array (they divide by per-mode quantities, `0/0` in
  the padding);
- the oracle's own sums of the data mask by selection, so `inf`/`nan` in a packed `y`'s padding are read by nothing
  there (the engine's `f` keeps its product mask until K5);
- the Taylor block weight is always a new floating array (decision 48); a packed old-form probe dataset on a uniform
  `x0` runs again through the translation, as in 2026.5.0 (decision 73);
- the display refuses a validation batch of another kind or jet shape (corrected after review r1, finding 3: not
  "or block shape"; `make_newton_display` compares the kind and the order only).

**The numbers that moved, and by how much** (the batteries; the reviewers' records): every single-weight result is
bitwise what `282b46a9` computed, optimizer paths included; with both weights the product is regrouped
(`b² f²` against `(b f)²`), relative ≤ 4.5e-16 per entry, ≤ 8.8e-16 on the recorded outputs, optimizer losses ≤
1.9e-14; on the uniform layout the oracle's `y_block_sumsq` and `f_resolution` sum over the padded array (rounding).
The 14 examples print the same numbers.

**Tests:** K0's 1,888 nodes → 1,904 (1,845 kept, 18 renamed, 25 deleted with their subject, 42 added); subtests
90,361 → 90,624.

## 8. For the orchestrator

- **Not done (context), in this order for whoever continues:** (1) the positional-binding extension of
  `diff_audit.py` (an old→new callee map; positional arguments bound by `inspect.signature`), tested on a planted
  positional case, then the whole-K1 weights audit with the reasons of parts 1 to 4 merged
  (`k1/full_weight_reasons_k1.tsv`); part 5's own 23 entries are explained by hand in §3; (2) the whole-K1 audit (b)'s
  8 FAIL entries compared with part 0's own `k1/part0_audit.txt` (expected the same helpers and subclasses);
  (3) the K1-changed test files on `tttt`, one at a time (CI's floor leg after the push covers Python 3.9 / numpy 1.26).
- `k1/part5_witness_run.log.gz` (and possibly other `.gz` records) are ignored by git: `git add -f`.
- Nothing is running; scratch `scratchpad/implementer10/` holds the battery and record trees (about 70 MB), deletable.
