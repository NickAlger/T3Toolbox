# K4 part R: progress (kept current after every step)

The part R implementer, from 2026-12-03. Scratch: `scratchpad/k4_partR_build/` (`tree` = `remake.sh T_*` (part T's 15
steps on `b5be7453`) + the R steps, with a local git in `tree/` recording one commit per step for diffs; `run.sh LOG
ARGS` one light pytest run on `tree`, logs in `logs/`; `longlines.py STEP TREE` lists the new lines over 120 columns a
step would write, writing nothing; `scan_blocks.py`, `scan6.py` check the prose's blocks against a tree).

Remake: `TREE=<dir> ./remake.sh T_derivative_data T_uniform_probing T_frontend_sampling T_data_preparation T_typed
T_uniform_tucker_tensor_train T_fits T_fitting T_oracle_sweeps T_optimizers_frontend T_dispatch T_ragged_sequences
T_sharing T_aligned_padded_frame_frontend T_jax_absent R1 R2 R3 R4 [R_tests ...]`.

| step | stands on the copy | light runs |
|---|---|---|
| `R1` translation | yes | `k4/released_fits.py`: the 14 rows equal the base's record (`released_fits_records_r1.txt`, `=== base`), the `N + 2` row now T1's words; `TestTheTranslation` 6 passed, 26 subtests |
| `R2` entries, LocalModel, texts | yes | doctests of `fitting`, `optimizers`, `backend/optimizers`, `backend/fitting`: 16 passed; `test_optimizers_frontend`, `test_fitting`, `test_packed_frontend`, `test_ragged_sequences`, `test_least_squares_oracle`, `test_aligned_padded_frame_frontend`, `test_sharing`: red exactly the 3 predicted nodes (`test_the_batch_is_checked_unless_packed_for_a_uniform_point`, `test_a_user_batch_without_a_draw`, `test_a_dtype_that_is_not_an_integer_one_is_refused`'s frontend subtests), 262 passed |
| `R3` uniform methods | yes | doctests of `uniform_tucker_tensor_train`, `uniform_manifold`, `tucker_tensor_train`: 101 passed |
| `R4` pages | yes | `python -m doctest` on `entries_apply_probe.md`, `glossary.md`, `uniform_equivalence_contract.md`, `fitting_and_optimization.md`: all pass |
| `R_tests` | yes | the 10 left nodes and the 3 the coordinator added (the sweep's reader, `test_the_uniform_classes`' ragged case, the corewise-frame test's batch); `test_frontend_sampling`, `test_data_preparation`, `backend/test_uniform_fitting`, `test_ragged_sequences`, `test_optimizers_frontend`: green after one fix of a regex (the run before it: 147 passed, 3 subtests of the regex) |
| `R_new_tests` | yes | `test_packed_frontend.py`: 38 passed, 419 subtests (after three fixes: the draw's type before its kind, R2; an entries batch built ragged; the source check's own word) |

**The tree to use is `tree2`** (remade with part T's revised `stepT_frontend_sampling.py` of 04:39 and every R step;
`tree` is the older copy the first runs used, identical but for that file).

Decisions beyond the build notes: R-D5 (the page passage's four long lines re-wrapped by decision 126's rule);
`_require_packed`'s and `prepare_batch`'s return lines kept as part A built them (prose §1's `prepare_batch` return
comment would pass 120 columns); the index comment and `probe_corewise_tangent`'s return comment wrapped.

**Final light runs on `tree2` (the full chain, after the last change to any step):** the 8 touched modules' doctests
117 passed; the 4 changed pages pass `python -m doctest`; one file at a time at `-n 2` (`logs/final_files.txt`):
`test_packed_frontend` 38 passed / 419 subtests, `test_frontend_sampling` 12 / 146, `test_data_preparation` 29 / 147,
`backend/test_uniform_fitting` 19 / 16, `test_ragged_sequences` 20 / 914, `test_optimizers_frontend` 67 / 156,
`test_fitting` 43 / 238, `test_sharing` 78 / 151, `test_aligned_padded_frame_frontend` 12 / 20,
`test_least_squares_oracle` 19 / 293, `test_jax_absent` 5, `test_uniform_probing` 35 / 418,
`test_uniform_tucker_tensor_train` 61 / 401, `test_sampling_typed` 14 / 559, `test_transposes_typed` 5 / 150,
`test_uniform_manifold` 103 / 320, `test_import_graph` 9 / 50, `test_oracle_sweep` 5 passed, 2 skipped / 12,790: all
green. Mutants (`k4/mutants_R.py`): 12 of 12 killed (a 13th, a padding selection, survived because the selection was
dead code; it was removed from R2, build notes R-D7). `k4/released_fits.py` after R1: the 14 rows equal the base's.
**Not run (waiting for the orchestrator's word):** the full suite, `test_dispatch` (unchanged by part R; ~18 min), the
slow tier, the floor, the examples, Sphinx `-W`, the whole package's module doctests.

**The closer (2026-12-03), on `scratchpad/k4_partR_close/tree`** (`T_*` then `R1 R2 R3 R4 R_tests R_new_tests R5`;
`R3` with the blank-line fix C1). Through `R_new_tests` the chain is identical to `tree2`, and the light runs repeat the
builder's exactly (`logs/files1.txt`: the 18 files with the same passed and subtest counts; the 8 modules' doctests 131
with `backend/packing.py`; the 4 pages pass; `released_fits.py` equals the base's record but the `N + 2` row, T1's
words). `R5` (O5): see `logs/files2.txt` (the 11 modules' doctests; every test file R5 can reach) and the mutants.
Results with `R5`: the 11 modules' doctests (the 8, `backend/packing`, `backend/sampling_variables`, `backend/probing`,
`manifold`) 157 passed; `test_packed_frontend` 41 passed / 459 subtests (38 / 419 + the O5 class's 3 / 40); 23 more
files one at a time, every one green with part T's suite counts where part R does not touch it (`test_packing` 40 / 533,
`test_held_variables` 7, `test_sampling_variables` 15 / 2,349, `_graph` 26 / 737, `_stacks` 11 / 2,519, `_uniform`
15 / 2,619, `_apply` 13 / 3,990, `_entries` 12 / 721, `_corewise` 8 / 2,160, `_functions` 22 / 318, `_identities`
9 / 322, `_definitions` 72 / 5,841, `test_jets` 24 / 178, `test_least_squares_oracle` 19 / 293, `test_oracle_data_space`
15 / 349, `test_transposes_typed` 5 / 150, `test_sampling_typed` 14 / 559, `backend/test_curvature` 76 / 668) and the
builder's where it does (`test_ragged_sequences` 20 / 914, `test_frontend_sampling` 12 / 146, `test_data_preparation`
29 / 147, `test_fitting` 43 / 238, `test_optimizers_frontend` 67 / 156): no existing expectation changed.
`k4/mutants_R.py` (17 rows, the builder's 12 and O5's 5): 17 killed (`logs/mutants_R.txt`). Nothing running.
