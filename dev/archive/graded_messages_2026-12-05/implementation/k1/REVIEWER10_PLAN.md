# Reviewer 10: the plan of part 5's review and of K1 as one change

Written 2026-12-01 by the tenth reviewer (Claude), before part 5's prose and plan exist. Read with
`K_REVIEWER_CARRYOVER.md` (the section "Tenth reviewer: prepared for part 5 and for K1 whole"). Tree at writing:
`k1-wip` at `ff31188e` (parts 0 to 4); `file:line` below are at that commit.

## 0. What I read and traced

The briefs (`K_BRIEF.md`, `BRIEF.md`), `CLAUDE.md`, the plan whole, the notes §3d and §7 to §9, the design note
whole, `prose_edits.md` §5 and §7, the part handovers' departures and later-slice sections, the part reviews' limits,
`K_ARC_DECISIONS.md` whole, the carry-over. Traced: `TuckerTensorTrain.probe` and `probe_corewise_transpose` ->
`probing.t3_probe` / `t3_probe_corewise_transpose` -> `sampling_variables` (the entry: `_check_y`,
`_check_full_weight`, `_check_block_weight`, `pack_if_ragged` of a ragged `y` on a uniform frame, the product mask)
-> `jets._metric`; the transposes' docstrings in `tucker_tensor_train`, `manifold`, `probing`, `apply`, `entries`;
`LeastSquaresBatch` (`check`, `take`, `data_metric`, the pytree), the oracle's `_y_metric_y_terms` and
`_check_data_space` -> `jets._check_against_z`; `pack_batch`; the frontend's `prepare_batch`, `_frontend_draw`,
`_same_kind_and_order`, the translation (`_old_fit`, `_old_draw`, `_translate`); `jets` whole (the deleted four and
the private helpers around them).

## 1. My tools (`k1/reviewer_tools/r10_*.py`) and what each showed on `ff31188e`

Scratch: `scratchpad/reviewer10/` (`old282/` = `git archive 282b46a9 t3toolbox tests examples`, `k1head/` = the same
of `ff31188e`, `rec/` the records).

| tool | what | on `ff31188e` |
|---|---|---|
| `r9_record.py` (the ninth's) | the numbers before K1: oracle, take, pack, backend and frontend fits, the old call form | rerun by me: 13,246 keys, 10,565 bitwise, 2,673 rounding (worst 8.8e-16), 8 optimizer rows to 1.9e-14 (all `both`); pairs bitwise; self-test PASS. Its `new` adapter calls none of the four old names (only the `old` branches do) |
| `r10_record_ext.py` | r9's gaps: a stack of directions `K = (2,)` at the oracle (manifold and corewise, `C` = `()`, `(2,)`); a uniform corewise point at the oracle (`K` = `()`, `(2,)`); `d = 2` and `d = 4` (ragged and uniform frames); jax with x64, an eager and a jitted query. Reuses r9's adapter | numpy rows 4,320 keys: PASS, 3,695 bitwise, 625 to rounding (worst 8.6e-16, all `both` or uniform sums); jax rows 510 keys: PASS, 452 bitwise, 58 within tolerance (3.4e-16). 7 s and 6 s per tree |
| `r10_surface.py` | every public name of the modules K1 touches (and `t3toolbox`, `t3toolbox.fitting`), signature and first docstring line, recorded per tree and diffed | `282b46a9` vs `ff31188e` in `scratchpad/reviewer10/rec/surface_diff_ff31188e.txt`: §2 below |
| `r10_rule_table.py` | one table of cases for "a size of 1 only on a stack axis" (y, full weight, block weight; probe `()`, `(1,)`, `(2,)`, apply `(2,)`, `(1, 1)`, entries; `C` = `()`, `(2,)`), run through the engine (ragged and uniform frames), `check_data`, the batch's `check`, the oracle's sums-only path (ragged and uniform) and the dense reference | 1,308 verdicts, every place agrees with the table and with each other, the exception type included |
| `r10_old_name_users.py` | every test scope naming one of the four, and the new names it uses too (a scope using both may use an old function as the oracle of a new one) | 51 scopes; 7 use both (§3, F6) |

Floor trial (`tttt`: Python 3.9.19, numpy 1.22.4, jax 0.4.30, serial): every library module imports (58);
every K1-changed file compiles; `tests/test_jets.py`, `test_data_metric.py`, `test_least_squares_oracle.py` 81 passed
(14 s); `test_type_laws.py`, `test_oracle_data_space.py`, `test_block_sums.py`, `test_engine_data_space.py`,
`test_sampling_definitions.py`, `test_dense_oracle.py` 126 passed (301 s).

## 2. K1's public surface against the plan (`r10_surface.py`, `282b46a9` -> `ff31188e`)

- `jets`: added exactly the plan's ten (§2.3, §5): the three metrics with the plan's argument order
  (`order, r, block_weight, full_weight, minibatch_scale`; entries without `order`), the four converters
  (`order, jet|dual_jet, block_weight, full_weight`), `derivative_block_weight_to_taylor(order, block_weight)`,
  `prepare_{probe,apply}_derivative_data(order, y, block_weight=None, validation=None)`. Removed: `check_weight`,
  `jet_to_dual_jet`, `dual_jet_to_jet` (plan K1). Still there, part 5's: `data_metric`, `blocks_to_weight`,
  `derivative_weight_to_taylor_weight`, `prepare_derivative_data`.
- `backend/fitting`: `LeastSquaresBatch(kind, order, sample, y=None, *, block_weight, full_weight, minibatch_scale,
  drawn_indices)` with `check`, `take`, `n_measurements` (a property), `data_metric`; `LeastSquaresOracle()` with no
  fields; `check_batch`, `take`, `n_measurements` gone from the oracle (plan §4.3, §14.6-7).
- `uniform_fitting`: `pack_batch(batch, N=None)`; `pack_data` removed (plan K1). `backend/optimizers`:
  `flat_draw(batch, batch_size)` (ruling 22, a name the plan left open). `sampling_variables`: the engine and
  `computed_names` with `block_weight`, `full_weight` in `weight`'s place (§2.4). `optimizer_display`,
  `t3toolbox.optimizers`: no public signature changed.
- `t3toolbox.fitting`: the six two-weight names added (D4, ruling 25, 58); the four old ones still re-exported (23 names
  in `__all__`; 19 after part 5). `t3toolbox`: no change of names.
- Nothing public that the plan does not have, but `flat_draw`'s signature (ruled). Nothing gone that should stay.
- After part 5, rerun: `jets` and `t3toolbox.fitting` must show the four REMOVED, nothing else changed against
  `ff31188e`'s record (`rec/surface_k1head.json`).

## 3. K1 read as one change: findings for part 5 (or a later slice, by name)

- **F1 (part 5, should fix): private helpers left with no caller when the four go.** `jets._mode_weights`
  (`jets.py:348`), `jets._check_pair` (`:923`), `jets._taylor_weights` (`:1648`): their only callers are the deleted
  functions (an `ast` scan of every module-level reference, transitive). `jets._taylor_weight` (`:307`) keeps one
  caller, `_taylor_block_weight` (`:338`), but its `ValueError` names `derivative_weight_to_taylor_weight`
  (`:318-320`) and its comments describe "a weight of the type of z ... a size-1 jet axis comes back full"; that check
  is unreachable from its remaining callers (both check the table's shape first). Fold it into
  `_taylor_block_weight`, or reword it for a block table.
- **F2 (part 5, should fix): the transposes' one-line references are per kind, not one substitution.** 20 lines name
  `data_metric(r, weight, minibatch_scale)`: probe 8 (`tucker_tensor_train.py:3837`, `:3839`, `:4148`;
  `manifold.py:766`, `:772`; `backend/probing.py:125`, `:276`, `:336`), apply 9 (`tucker_tensor_train.py:3904`,
  `:4007`, `:4010`; `manifold.py:923`, `:926`; `backend/apply.py:76`, `:165`, `:250`, `:293`), entries 3
  (`backend/entries.py:128`, `:211`, `:253`). `prose_edits.md` §5 gives one "fixed substitution" naming
  `probe_data_metric(order, r, block_weight, full_weight, minibatch_scale)`; the apply sites need
  `apply_data_metric(order, r, ...)`, the entries sites `entries_data_metric(r, ...)`. Three sites have no "(or
  `batch.data_metric(r)`)" (`tucker_tensor_train.py:3904`, `:4148`, `apply.py:76`): not one text either.
- **F3 (part 5): texts that name the four or describe them.** `jets.py` module docstring `:27-29` (the list keeps
  `prepare_derivative_data`), `:42`, `:85-90`; `_metric`'s callers sentence `:962-963`; `__all__` `:200-201`,
  `:213-214`; `t3toolbox/fitting.py` module docstring `:39-40`, `:47-50`, imports `:88-89`, `:93-94`, `__all__`
  `:111-113`; `docs/contributor/signature_style.md:103-114` (the exemplar is `data_metric`'s signature, and the
  sentence on "the weight `omega`" before it: ruling 49). Nothing in `docs/*.rst` or the pages' doctests names them.
- **F4 (part 5, minor): `TestFrontendReach`** (`tests/test_jets.py:1009`): its docstring's "Eighteen" becomes fourteen;
  the four old names belong in its list of names absent from `t3toolbox.fitting` (`:1033-1037`), as `check_weight`
  already is. `test_no_backend_module_calls_a_checker`'s set (`:960`) still names the deleted `check_weight`
  (harmless).
- **F5 (part 5): tests that use an old function as the reference or the fault of a new one** (they stay, and must be
  re-based, not deleted): `test_type_laws.TestDataMetric.test_blocks_to_weight_and_the_batch_method` (`:74`),
  `TestTheLawsCatch.test_the_jet_law_catches_...` (`:175`, `no_flip` built from `data_metric(blocks_to_weight(...))`),
  `test_the_input_law_catches_c_read_as_a_measurement` (`:192`), `TestDataMetric.test_the_jet_law` / `_input_law`
  (`:49`, `:63`); `test_jets.TestCheckers.test_the_batch_check_passes_each_good_weight_and_none` (`:866`, a
  `blocks_to_weight` placement as a candidate full weight), `TestDerivativeData.test_no_weight_returns_the_factorials`
  (`:600`, `blocks_to_weight` of the new table compared with the old function); `test_dispatch` (`:494`, `:581`,
  `:621`, `:680`); `test_data_metric.TestBlocksToWeight.test_through_the_metric_..._bitwise` (`:259`: the note §6.2
  keeps its bridge as a `probe_data_metric` test against the formula written out); `test_sampling_typed` (`:231`,
  `:253`); `test_block_sums.weight_forms` (`:125`). Full list: `r10_old_name_users.py`.
- **F6 (K2/K3/K5, by name; extends ruling 64): the rule is stated three times in library code.** `y` and the full
  weight: the engine's `_check_y`, `_check_full_weight` (`sampling_variables.py:1202`, `:1231`) and
  `jets._check_against_z` (`jets.py:2348`), ruling 64. **Not in ruling 64: the block weight, also twice:** the engine's
  `_check_block_weight` (`sampling_variables.py:1261`) and `jets._read_block_weight` (`jets.py:388`), both new in
  K1. They agree today on every case of the table (`r10_rule_table.py`), messages apart. The slice that removes the
  duplicate removes both pairs.
- **F7 (K3 or K7; ruling 53, confirmed): one mistake, two exception types.** A tuple given as apply or entries data:
  `ValueError` in the engine (`sampling_variables.py:1191`) and in `_check_against_z`, `TypeError` in the metrics
  (`jets._apply_pair`, `jets.py:513-515`).
- **F8 (K2, by name): the refusals name `ut3_operations.unpack_vectors(packed, mode_sizes)`** (`jets.py:22`, `:467`,
  `:563-564`, `:624`, `:806`, `:1858`) and the translation calls it (`t3toolbox/optimizers.py:222`, `:243`); its
  parameter is `unpacking_shape` today (`ut3_operations.py:181`). When K2 adds `backend/packing.unpack_vectors(packed,
  mode_sizes)` these eight sites move with it.
- **F9 (minor, no action asked): `_y_metric_y_terms`' "a later slice ends it"** (`backend/fitting.py:384`): name K5
  or drop the clause; the library's texts otherwise describe their own tree.
- **F10 (minor, observation): `take` does not refuse a `y` with a `W` of 1** (`backend/fitting.py:476-477`, `_take_W`
  keeps it as one axis of 1, though `take`'s text says `y` is exact on `W` and gathered); such a `y` is refused by
  the engine and by the oracle's sums at the next query, loudly, and `check` refuses it. A checker, not a guarantee:
  consistent with the house rule; recorded.
- Checked and clean: no slice or part name added to `t3toolbox/` or `docs/` by K1 but the pre-existing O-numbers; no
  "until part", "transitional" or "the batch's one weight" left in the library outside the four functions' own
  texts and `jets`' paragraph `:85-90`; no import left unused by K1 in the modules it touched (`ut3_operations` in
  `t3toolbox/optimizers.py` is used by the translation; `itertools` in `jets` by `affine_jet`); `typ.Any` lines:
  `jets` 47 -> 58 (part 5 removes some with the four), `backend/fitting` 24 -> 19, `sampling_variables` 28 -> 31,
  `uniform_fitting` 6 -> 4, the others unchanged; no promised type left as `typ.Any` (the handovers' promises were
  "until K2's `PerSite`", now `RaggedOrPacked`).

## 4. What K1 leaves to later slices (my list, to compare with part 5's)

- **K2:** `RaggedOrPacked` for the `typ.Any`s of the two forms (the batch's `sample`, `y`, `full_weight`,
  `data_metric`; the probe metric's `r`, `full_weight`, return; the engine's and the steps' `y`, `full_weight`;
  `check_data`'s `y`; the private helpers of `jets`); the open question to the maintainer of a plain alias for
  objects holding either form (decisions, "Open with the maintainer"); the public full-weight checker (O2, ruling 29,
  now Claude's to decide); `frame_stack_shape` public (`backend/fitting._stack_of_frame`, `:346`); F8.
- **K3:** the ragged layer takes sequences only (the engine's mode-leading array on a ragged frame, the oracle's
  helper reads one too, `fitting.py:407`); `check_sample` and `check_data` replaced (the latter edited twice, plan
  §5); the checkers read `value[i]` where a shape suffices (part 2's review); F7 (or K7).
- **K4:** the frontend batch of `PackedVectors`; `_frontend_draw` rewritten keeping the comparison of kind and order
  (part 0, ruling 23); `prepare_batch`; `pack_batch` does not refuse a packed member whose width differs from `N`
  (P4-8: the frontend compares `N`).
- **K5:** the engine's masking by selection (the product until then: `inf`/`nan` in a full weight's padding reach
  `f`, `f_resolution`); the cast before the mask (ruling 43); the data-space steps' per-mode loops; `pack_if_ragged`,
  `pack_sample`, `is_packed` deleted; the engine's checkers onto one rule core (ruling 64 and F6); the apply and
  entries cases of `TestKpAtTTSlack` first (ruling 11); the call-site floor (ruling 18).
- **K6:** `derivatives_to_taylor`, `taylor_to_derivatives`, `data_block_norms`, `rescale_direction`,
  `rescale_coordinates` keep `kind`; `jets.py`'s module doctest and `TestDerivativeData` hold K1's functions beside
  them (touched twice).
- **P17:** the translation and its `chunk_size`; `sum_over_probes` (ruling 10); the old-form regression unseen by the
  19 pins (ruling 73); the examples' weighted old-form calls.
- **P19:** the pages' prose (`docs/naming_conventions.md:220` `pack_data`; `fitting_and_optimization.md` §4.6,
  `:417`; the glossary's residual weight); the `ω` notation of `t3toolbox/optimizers.py:626` (P4-6); the API
  reference for the new names.
- **After the arc:** the `typ.Any` audit; CI's pages step stops at the first failing page (ruling 57).

## 5. The review of part 5, and K1's gate

**Long runs first, detached, one at a time** (13 GB; the implementer runs nothing meanwhile; ask the orchestrator):

1. The suite `-v` at `-n 2` (35 to 40 min): `PYTEST_ADDOPTS=-vv PATH=<env>/bin:$PATH run_gate.sh --detach -n 2 -l
   <scratch>/gate suite` (`-vv` against the step's `-q` gives `-v`), then `run_gate.sh wait`. Check the log's start
   against the mtimes of the changed files (part 0's lesson). Tally against part 4's `k1/part4_suite_v.log.gz`: only
   the tests of the deleted functions go, each named; and against `282b46a9`'s record for K1 whole.
2. The gate's other steps on the same tree: `doctest-modules doctest-quickstart doctest-pages examples sphinx`
   (the pages one by one, ruling 57; Sphinx with `-W`, then delete its output).
3. The slow tier serially (`run_gate.sh ... slow`).
4. The examples' outputs against `r9_examples_282b46a9/` (`r9_examples_compare.py`; copy each
   `examples/<name>.log` to `<name>.out`; mask the display's per-row seconds).

**While they run (static, seconds each):**

- `r9_record.py` on the built tree, `--compare` with `rec/old` (must still PASS bitwise where it did), `--pairs`;
  `r10_record_ext.py` both parts, `--compare`; `r10_surface.py` and the diff against `rec/surface_k1head.json` (only
  the four removed); `r10_rule_table.py`; `r10_old_name_users.py` (no scope left but strings in deleted-test
  rationale, read); the implementer's `part5_sites.py` and `k1_sites.py` exit 0; `r9_batch_methods.py` (its re-export
  check, the four gone).
- F1 to F5 checked in the diff; the prose against `prose_edits.md` §5 and part 5's round; the blank line before every
  doctest after an edited paragraph; comment columns of every changed signature line.
- The ten deleted-function tests: each deleted with its subject, none of them the oracle of a test that stays (F5);
  no tolerance changed (`diff_audit.py`).
- Mutations in a scratch copy (`python -B`): a re-based law test (F5) must still catch its fault; `TestFrontendReach`
  must fail if one old name is re-exported again.
- Python 3.9: compile every file K1 changed with the `tttt` Python, import every module there, and run K1's changed
  test files on `tttt` serially as far as time allows (the light ones in minutes; the optimizer files are long).
- The squash: `git diff 282b46a9 <part 5 tree> --stat` is what the maintainer sees; read it once more for a
  transitional sentence that outlived its part.

Nothing is left running at the end of a turn.
