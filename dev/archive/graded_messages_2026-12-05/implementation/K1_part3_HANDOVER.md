# K1 part 3: handover (steps 0 to 2 complete; step 3's evidence partly produced)

The fifth implementer, 2026-12-01, 03:28 to 03:58 CT, on `k1-wip` at `367f3e3e` (part 2 committed as `a6167bdb`).
Uncommitted. **The evidence of step 3 is not complete**: what exists and what a successor runs next are in section 3.

## 1. What changed

- **`t3toolbox/backend/jets.py`** (by `scratchpad/implementer5/gen_jets.py`: every text read from
  `k1/prose_edits.md` §2 as signed off, the code bodies in the script; then three long lines wrapped, the five refusal
  examples' messages pasted from a real run, and the orchestrator's four points of the reviewer's preparation):
  - added: `probe_data_metric`, `apply_data_metric`, `entries_data_metric`; `probe_jet_to_dual_jet`,
    `apply_jet_to_dual_jet`, `probe_dual_jet_to_jet`, `apply_dual_jet_to_jet`; `derivative_block_weight_to_taylor`;
    `prepare_probe_derivative_data`, `prepare_apply_derivative_data`; private `_read_scale`, `_read_block_weight`,
    `_read_jet_axes`, `_read_full_weight`, `_probe_pairs`, `_apply_pair`, `_turned_back`, `_prepare_derivative_data`
    (no function named `check_*`);
  - removed: `jet_to_dual_jet`, `dual_jet_to_jet`, `_omega_squared` (P3-1);
  - changed: `data_metric`'s loop calls `_metric` (P3-1); `_metric`'s header comment and texts (§2.0);
    `check_data` exact on `y` through `_check_of_type_of_z(..., exact=True)` (one `C` pattern across probe modes,
    the refusal naming `np.broadcast_to`); the module docstring; `check_sample`'s, `check_weight`'s, `check_data`'s,
    `derivatives_to_taylor`'s, `taylor_to_derivatives`' and `prepare_derivative_data`'s sentences of §2.5 and §2.6;
    `__all__`.
- **Review r1's fixes** (the sixth implementer, `K1_part3_RESPONSE_r1.md`): `jets._taylor_block_weight` (new, private):
  the block weight returned by `derivative_block_weight_to_taylor` and `prepare_*` is a new array in its floating
  precision, also at `order = ()` (finding 1); one sentence in each of the three metrics, the four converters and the
  two `prepare_*`: with nothing to apply the result is the input itself or a view of it, copy before writing into it
  (the orchestrator's ruling on the class); the entries kind's refusal messages name no jets (finding 2); `jets.py:1784`
  re-split (finding 3). Tests: two in `test_jets.py`, one in `test_data_metric.py`, one in `test_dispatch.py`; the
  module docstring of `test_jets.py` (finding 4); four over-wide lines of `test_dispatch.py` wrapped (finding 3);
  `k1/full_weight_reasons_part3.tsv` (finding 5).
- **`t3toolbox/backend/fitting.py`**: §2.7's two texts (the class docstring's `y` bullet, `check`'s docstring).
- **`t3toolbox/backend/sampling_variables.py`**: ruling 50's annotation, `block_weight:
  typ.Optional[typ.Union[NDArray, float]]` in `sampling_variables` and `computed_names` (the signature's overflow
  column).
- **`k1/prose_edits.md`**: the reviewer's round-2 nit (`prepare_apply_derivative_data`'s first paragraph re-filled
  without splitting ``F + W + C``), and the module docstring's one-weight paragraph re-filled likewise (its words
  unchanged).

## 2. The tests

- `tests/test_engine_data_space.py` (ruling 50): `r_block_sumsq` compared in `TestAgainstTheReference`; a packed `y`
  alone, junk in its padding, no full weight beside it. The reviewer's M18 and M20 are caught by this file alone
  (`k1/part3_file_mutants.py`).
- `tests/test_data_metric.py`: `TestBlocksToWeight`'s seed check onto the converters; new `TestTheThreeMetrics`
  (index loops, `two_weight_loop`, no broadcasting in the oracle: both weights, either, neither; probe ragged and
  packed with zero padding out; apply; entries; `K` and `C`; distinct and coinciding sizes; random block tables; a
  zero block; the §4.4 refusals cell by cell, 26; the dtype rule, which catches the reviewer's M8).
- `tests/test_jets.py`: `TestDualJet` rewritten onto the four converters (`dual_by_loops`; the pairing; the round
  trip; no weight is the turn; a zero and an underflowing weight with warnings as errors; §4.5's refusals, the packed
  probe jet naming `unpack_vectors`; the dtype, an integer jet with no weight giving the default float; 0-d input);
  new `TestTheDerivativeBlockWeight` (factorials written out at `(2, 1)`, `(3,)`, `()`; the refusals, `None`
  included; the objective on derivatives reproduced with a full weight passed as it is; P3-4 a fresh writable
  table; P3-5 a ragged `y` whose modes differ in precision gives float32; forms and validation); the old `:773`
  row rewritten to the exact rule (`C` of 1 good; `W`, jet, edge of 1 and disagreeing modes refused);
  `TestFrontendReach` names the four converters.
- `tests/test_type_laws.py`: `TestConverters` and `TestTheLawsCatch` on the converters with a block weight.
- `tests/test_jax_absent.py`: the new functions in the subprocess of the green node
  `test_jets_the_checkers_and_data_preparation_run_without_jax`.
- `tests/test_dispatch.py`: in the green node holding the case table, the pair's rows become the converters, the
  metrics, `derivative_block_weight_to_taylor` and `prepare_*`, each with the block weight an argument of its own
  (so the numpy-argument loop covers it); in the mixed-input test a jax block weight beside numpy data for each new
  function; the x64-off test on the converters.

## 3. The evidence

Done:
- **The targeted run** of the six changed files (`k1/part3_targeted_v.log.gz`; 25 failed counting subtests, 180
  passed, 2,147 subtests, 12 min): the red nodes are part 2's 20 in these files (19 `test_dispatch`, 1
  `test_jax_absent`), **none new and none newly green**. Run before the last edits to `tests/test_jets.py` and
  `test_data_metric.py` (the `None` refusal, the integer dtype pin, the packed jet-axis refusal); both files rerun
  green after them (58 passed then 21 passed).
- **Module doctests**: `jets`, `fitting`, `sampling_variables`, 32 passed; `jets` again after the last edit, 22.
- **Mutations** (`k1/part3_mutations.py`, `k1/part3_mutations.txt`): note §6.4's three part-3 rows, M8 and five
  more, nine in all, **all caught**; P8 (a packed full weight's jet axis loose) survived at first and is caught after
  a refusal cell was added (both runs are in the file).
- **P3-1**: `k1/reviewer_tools/metric_dtype_matrix.py --api new`, 408 checks, 0 failed
  (`k1/part3_metric_dtype_matrix.txt`); `k1/part3_data_metric_old_vs_new.py` (part 2's `jets.py` from git against
  the tree), 144 arrays bitwise with dtypes (`k1/part3_data_metric_old_vs_new.txt`).

**Not done (a successor runs these next, in this order, one heavy run at a time):**
1. The `-v` suite at `-n 2`, detached (about 26 min), gzipped into `k1/part3_suite_v.log.gz`; the expected red by
   `k1/part2_red.py`'s method into `k1/part3_EXPECTED_RED.txt` (expected: part 2's 172 nodes, nothing new); the tally
   against `k1/part2_suite_v.log.gz` (`k1/tally.py`; the new and renamed nodes: `TestDualJet`'s, the
   `check_data` row's rename to `test_check_data_passes_size_1_C_axes_and_refuses_every_other_size_1_axis`,
   `TestTheThreeMetrics`, `TestTheDerivativeBlockWeight`).
2. The pages' doctests and the examples (expected: the same red as `k1/part2_outside_suite.txt`).
3. **Sphinx with `-W`** (the orchestrator's point 4; 12 min; delete the output once read).
4. The weights audit on part 3's diff (`k1/diff_audit.py a6167bdb --part 3`), the kept-text check
   (`k1/kept_text_check.py a6167bdb`).
5. The battery's rows, if any are added for the metrics (the battery has no direct `data_metric` or `prepare_*` row;
   P3-1 is shown by the two files above).

## 4. Departures and decisions

- P3-1 to P3-7 as accepted (`K1_part3_PROSE_NOTE.md`).
- **P3-4**: `prepare_probe_derivative_data` with no block weight returns a fresh writable table (the old function
  returned a read-only `broadcast_to` view placed by `blocks_to_weight`).
- **P3-5 (a recorded change)**: its precision is the lowest of `y`'s arrays; the old function read mode 0's. A ragged
  `y` whose modes differ in precision now gives the lower one (tested).
- **The converters' dtype for integer input** (ruling 1 of the preparation): the forward and the inverse converters
  follow the metric's rule, so an integer jet or dual jet with no weight gives the default float; the old pair kept
  the integer for the inverse. Tested.
- **`derivative_block_weight_to_taylor(order, None)`** refuses `None` with a `TypeError` naming the `prepare_*`
  functions (ruling 2). Tested.
- **Review r1** (`K1_part3_RESPONSE_r1.md`): the block weight returned is always a new floating array (finding 1, a
  fix of the code to its text); the aliases of the data with nothing to apply stay and are documented (the
  orchestrator's ruling: copying unchanged data costs memory for nothing).
- `_turned_back` wraps its quotient in `xnp.asarray` (a 0-d quotient was a numpy scalar; found by the 0-d test).
- `test_dispatch.py`'s new table rows exceed 120 columns, as the rows they replace did (the table's own layout).

## 5. The `typ.Any`s left in the signatures part 3 touched

- `probe_data_metric`: `r`, `full_weight` (`Optional[Any]`) and the return: a per-mode object in two forms (a tuple or
  a list, or one packed array), until K2's `PerSite`.
- `check_data`'s `y` (its comment changed, its annotation not): the same reason.
- The private helpers `_probe_pairs`, `_apply_pair`, `_read_jet_axes`, `_read_full_weight`, `_turned_back`,
  `_prepare_derivative_data`: their array arguments are the public functions' objects in either form (the same reason)
  or a single array of one (`typ.Any` where the caller's element may be a Python number, as `_metric`'s callers).
- Every other new signature is fully typed (the converters and the derivative functions are ragged only).
