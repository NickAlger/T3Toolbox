# K5 part S: build notes (the part S implementer, 2026-12-03)

On `graded-messages` at `3e1aef06` (the library and tests K4's `614676f9`). Builds part S of `K5_DESIGN_NOTE.md`
(revision 1) §7.1: the selection, the single operations, the shape reads. Step scripts in `k5/steps/` (`stepS1.py`,
`stepS2.py`, `stepS3_tests.py`), helpers `k5/steps/_edit.py` (part T's, shared), progress `k5/partS_progress.md`.
Scratch: `scratchpad/k5_partS_build/` (`base` = `git archive HEAD`; `tree` = base + the S steps; `logs/`).

## 1. Can part S be built as written? Yes, with four seams (decided here, each small; none needs a ruling)

Traced: `UniformTuckerTensorTrain.probe` (`uniform_tucker_tensor_train.py:835`) → `_require_packed` →
`ut3_sampling.ut3_probe` (`:67`, `is_packed`, the engine, `unpack_vectors`) → `sampling_variables.sampling_variables`
(`:1885`: the uniform entry `:2110-2118`, `_read_setting` `:1078`, `_check_stacks` `:1122`, `_check_y` /
`_check_full_weight` through `_data_space_arrays` `:1205`, `pack_if_ragged` of `y` and the full weight `:2135-2137`, the
cast `:2158` then the products `:2162-2172` through `_masked` `:1570` / `_mask_variable` `:1592`, `_run`'s start values
`:1496-1498`, the exit `:2184-2187`); the steps `sampling_steps.py:848-1128`; `fitting._y_metric_y_terms` `:419` and
`_selected` `:510` (the model: selection since K1); `data_preparation.ut3_unscale_coordinates` `:566`;
`jets._metric` `:877`; `ut3_masking.ut3_apply_masks` (the masks' axes on the two supercores).

- **S-1. One test S turns red, not R** (`tests/test_data_preparation.py::...::test_packed_scales_are_the_ragged_ones`,
  `:605-623`): it pins "within each `Ni` every entry, rank padding included, is the input's times the scale", which
  the selection of the Tucker supercore (note §3.6, part S by §7.1) makes false. The note lists it in R (§5.2). Built:
  its conversion moves to S (step S1), as §5.2 words it (the real block the input's times the scale, the rank padding
  zero); R's rows S1 to S3 stay R's.
- **S-2. No message changes in S** (§7.1), but §3.3's whole-supercore `_check_stacks` names `U has shape ...` (E11),
  which `test_a_size_1_C_on_one_supercore` (`U\[0\] has shape`, part R by §5.2) matches. Built: S reads whole
  supercores and words a failure as today, of the slice `[0]` (`U[0] has shape <shape[1:]>`: every slice of a supercore
  has the same shape, so slice 0 is the first bad one, as today); likewise `_read_K` (`V[0] has shape`) and the
  packed sample's rank (`w[0] has shape`, which keeps `test_frontend_sampling`'s "too few axes" row green: E14 is R's
  words). R swaps in E11's words with its test.
- **S-3. The jaxpr count needs the data rule's per-mode slices gone** (D11): `_data_space_arrays` (`:1229`) slices
  `value[i]` per mode of a packed `y` and full weight, a traced equation per mode; D5 (R) deletes it. Built in S: it
  returns each mode's **shape** (`np.shape(value)[1:]` for a packed array, read once), and `_check_y` /
  `_check_full_weight` read shapes; words unchanged. R deletes all three as designed.
- **S-4. Entries' one-hot `'w'` on exit** (§3.1 "masked as any output"): `_mask_variable` passes every `'w'` through
  today (`:1603`). Built: `'w'` is selected on `N` by `_mask_variable` for every kind (the echo of probe and apply, the
  sample as read and not cast, D2; entries' row, zero there already, so bitwise unchanged).

Smaller choices: `C` by `frame_stack_shape(frame)` passed into `_read_setting` (both layouts); the unused import of
`packing` in `sampling_steps` goes with `unpack_index`'s one use; `ut3_unscale_coordinates` selects with a private
helper of its own module (it does not import the engine), each array on its own module and in its own dtype, before
the cast, as D1; the steps' `typ.Any` → `RaggedOrPacked` of prose §1 stays with the engine's signatures (R).

## 2. The steps (each leaves the tree importable and the values the same)

| step | what | its evidence (light runs) |
|---|---|---|
| S1 | `_masked` by selection (prose §3); the entry selection before the dtype and the cast, the held variables too; the exit by `_mask_variable` for every output, `'w'` included (S-4); `ut3_unscale_coordinates` selects the scales, the Tucker supercore (down, `N`) and the TT supercore (left lo, down, left hi), before the cast (F3); texts: the module's masking sentences (prose §3 "Junk ..."), the engine's `'w'` and `held` sentences, `_masked`, `jets._metric`, `LeastSquaresOracle`'s first half, `ut3_unscale_coordinates`' padding paragraph and return comments, the frontend's six "any finite value" (prose §4); S-1's test | the battery vs base: every key bitwise or signed zero (no rounding yet); `battery.py junk`; `cast.py`; module doctests of the touched modules; `test_sampling_uniform`, `test_data_preparation` |
| S2 | the single operations: `_modes` (5th element `lead`), `_weighted_sum`, `w_tilde_step`, `r_block_sumsq_step`, `w_one_hot_step` (one comparison); the shape reads: `_read_setting`, `_read_K`, `_check_stacks` on whole supercores (S-2), `C` by `frame_stack_shape`, `_data_space_arrays` by shapes (S-3); texts: the steps' comment and docstrings, "The stacks." | the gate, both counts, `d = 3, 5, 8`; the battery vs base: exactly the listed rounding keys move; the engine's test files |
| S3 | the tests: §5.1 items 1 (junk `'finite'` / `'hostile'` always-on, value by value slow), 2 (`TestJunkIsNeverRead`), 3 (the cast), 4 (`jax.grad`), 6 (controls' docstrings: finite junk), 11 (the gate in `test_dispatch.py`), 13 (the dense reference), and `ut3_unscale_coordinates`' junk and zero padding (item 8's S half) | the new tests on S; each run on the base must fail where it tests S (junk `inf`/`nan`, the echo, the cast, the gate) |

Part T's test steps (`stepT_*`) touch `tests/test_sampling_uniform.py` (the `pack_if_ragged` lines of `UniformCase`):
S3's spans avoid those lines, so S applies on base and on base + T (checked when T's steps are final).

## 3. Found while building (for the orchestrator)

- **F-S1. Selection makes the order "select, then cast" a matter of warnings, not of values** (D1's reason was measured
  with the product): a selection after the cast discards the `inf` that `1e200` becomes in float32, so `f`, `g`, `JtJp`
  are the same numbers either way (mutant M2 survived a values-only test). Built as the note says (before the cast:
  the junk is never cast), and pinned by `TestTheCast` failing on numpy's "overflow encountered in cast". D1's text
  ("what decision 43 measured failing") is true of the product only; worth a word in R's texts or the handover.
- **F-S2. A second test S turns red** (with S-1): `test_equal_to_ragged_on_real_parts_with_exact_masks_and_garbage_in_
  the_padding` asserted `out[1] is given[1]`; F3 (round 1, after the record run) makes the TT supercore a selection.
  Converted in S1 (its real slots as given, its padding zero). The note's §5.2 does not list it (the r2 prototype was
  not run through the suite).
- **The coordinator's per-input point** is built as `TestJunkIsNeverRead::test_each_input_alone` (always on: each of
  the 12 inputs alone hostile, every other input's padding zero, bitwise the zero-padded call, on the six kind and
  call pairs) and checked by mutants (each input's entry selection dropped alone: 12 of 12 killed by that test).
