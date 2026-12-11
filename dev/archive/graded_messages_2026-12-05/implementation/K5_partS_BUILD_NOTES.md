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
| S1 | `_masked` by selection (prose §3); the entry selection before the dtype and the cast, the held variables too; the exit by `_mask_variable` for every output, `'w'` included (S-4); `ut3_unscale_coordinates` selects the scales, the Tucker supercore (down, `N`) and the TT supercore (left lo, down, left hi), before the cast (F3); texts: the module's masking sentences (prose §3 "Junk ..."), the engine's `'w'` and `held` sentences, `_masked`, `jets._metric`, `LeastSquaresOracle`'s first half, `ut3_unscale_coordinates`' padding paragraph and return comments (the frontend's six "any finite value" sentences are part R's, `stepR3.py`, build notes R-2: the closer's correction of this row); S-1's test | the battery vs base: every key bitwise or signed zero (no rounding yet); `battery.py junk`; `cast.py`; module doctests of the touched modules; `test_sampling_uniform`, `test_data_preparation` |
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

## 4. The closer's reading (the part S closer, 2026-12-03 evening; job 1 on a scratch copy, nothing on the working tree)

Copy: `scratchpad/k5_partS_close/` (`treeT` = `remake.sh` + part T's 20 steps on `HEAD`, `diff -r` identical to the
working tree's `tests/` and `t3toolbox/`; `tree` = the same + `S1 S2 S3_tests`; `logs/`; the tools `sigscan.py`,
`refscan.py`, `runfiles.sh`, `battery_oracle.py`, `floatmask.py`, `tupledirs.py`).

**Fixed in the steps (each a slip; part R's five steps still apply after them, checked by a remake):**

- **C-1. The red test of decision 148** (`test_sampling_variables::TestDeclaredJetSizes::test_the_shapes_are_those_of_
  the_table`): its positional call of `_read_setting` gets `sv.frame_stack_shape(problem.frame)` as the third argument
  (S2's new `C`), the assertions unchanged; in `stepS3_tests.py` (its docstring says so).
- **C-2. A float mask ran under the product and raised under the selection.** `_masked` ANDs the families (`&`), and
  numpy has no `&` for floats: a frame whose masks are 0/1 floats ran on part T's tree and raised numpy's `TypeError`
  ("ufunc 'bitwise_and' not supported") with S (`floatmask.py`; int masks ran on both). The masks are documented bool
  (`dtype=bool` in the uniform signatures, and `ut3_conversions` indexes by them), so this is outside the contract,
  but part S refuses nothing that ran. Fixed in `stepS1.py`: `mask = np.asarray(masks[family], dtype=bool)` (host;
  no copy for a bool array; `ut3_unscale_coordinates`' own helper already read its masks so).
  **Wording for the handover (decision 149):** the masks are documented as boolean; reading them as bool on the
  host is what keeps a 0/1 float or integer mask running as before. It is a host conversion of static structure,
  not a place to trace (masks stay `np`, never `xnp`).
- **C-3. A message changed: a ragged direction on a uniform frame.** `_core_shapes` read every operand of the uniform
  layout whole, so `(V, H)` given as tuples of cores of their ragged sizes met numpy's `ValueError` ("setting an array
  element with a sequence. ... inhomogeneous shape") in place of the engine's ("every direction must have the core
  sizes of the frame: V[0] has shape ..."), the type the same (`tupledirs.py`). Fixed in `stepS2.py`: a tuple or a
  list is read core by core on either layout; a supercore is read whole, as built. (Part R refuses a sequence
  before the reader, F5, E8/E9: the branch is then reached by nothing but costs nothing; R may simplify it.)

**Found, not fixed (transient, closed by part R; for the orchestrator to know):** a frontend `PackedVectors` object
handed to the engine as the sample (R's E1 row) or as a held `Jp` (E5) raised Python's `TypeError` ("not iterable",
"not subscriptable") on part T's tree and raises the engine's `ValueError` with S ("w[0] has shape ()", "the held Jp
has shape ()"): `np.shape` of an object that is not an array is `()`, where the per-mode loop iterated it. Not a
library message changed, and R's reader refuses both first with "got a PackedVectors (its .array is the packed
array)"; fixing it in S would be R's E1/E5 (`r2check.py` on both trees: these two rows and F3's, by design, differ;
the other eight identical).

**Records:** the build notes' S1 row named the frontend's six "any finite value" sentences as S1's; they are R's
(`stepR3.py`, R-2): row corrected. The design's mutant M8 (the engine's wrap of a negative index removed; with the
one-hot by comparison a negative index would give a zero row) was not in `mutants_S.py`: added, killed by
`TestTheIndex`. `mutants_S.py` now calls a mutant KILLED only when pytest reports a failure (a FAILED node or a
SUBFAILED subtest: the summary says "failed"), ERROR for a non-zero exit with none (the record's first M2 and M6
rows, "1 error", were such; their reruns failed properly).

**The reading** (`diff -ru treeT tree`, 5 library files, 4 test files). Every input is selected before the dtype is
counted and before the cast (`inputs[name] = _masked(...)`, the held ones by `_mask_variable`), with its table's
masks (`_UNIFORM_MASKS`: `D_dot`, `L_dot` with the frame's `D` and `L` families; `V`, `H`, `Vc` with the variation
masks; the sample, probe's `y` and full weight on `N` only; apply's and entries' data and the block weight skipped);
the zero `xnp.zeros((), dtype=x.dtype)` on `x`'s own module (`is_jax_ndarray`, a tracer included); the masks host
numpy throughout (`np.asarray`, `.reshape`, `&`; `prefix_mask` for `N`); no boolean indexing in the library (`where`
only; the tests index by masks, on host arrays). Every output is selected on exit by `_mask_variable`, the `'w'` echo
of the sample as read (not cast) included. `w_one_hot_step` is one comparison against `arange(N)`, the index wrapped
by `_uniform_index` for numpy and jax alike. The single operations: `_modes`' fifth element `lead`; the block table
left-aligned against `(d,) + F + ...` by `jets._metric` (pinned with coinciding sizes by
`TestAgainstTheDenseReference`); the flip after `lead`; one reduction keeping `[K] + C` or `(d,) + F`. The shape
reads: the supercores' `[-3]`, `[-2]`, `[-1]` axes, `W` and `F_in` off the packed sample, `C` by
`frame_stack_shape`. No message changed (the `_check_stacks` words keep "read off D[0]" and "U[0] has shape": R's
E11). The texts are the prose's (§3 "Junk in the padding is never read", `_masked`, the engine's `'w'` and `held`
sentences, the steps' block comment, `_modes`, `w_one_hot_step`; §4 `jets._metric`, `LeastSquaresOracle`'s first
half, `ut3_unscale_coordinates`), with one placement of S's own: "the sizes are read off the supercores' own shapes and
the packed sample's, not slice by slice", which the prose puts in R's paragraph "The uniform layout takes the packed
form only", is in S's paragraph (R's steps were built on it). The `typ.Any` count of the three modules is unchanged
(28, 22, 17); S adds none (`_core_shapes`' `cores` is the written union).

**Re-proved on part T's final tree** (`tree` = part T's 20 steps + `S1 S2 S3_tests` as fixed; light runs, one process
each, `logs/`):

- **The scan** (`sigscan.py treeT tree`, `ast`, every function at any depth): S changes the signatures of
  `_read_setting` (`C` third) and `_read_K` (`uniform=False` last) and adds `_core_shapes` and `data_preparation._selected`
  (`fitting._selected` is another function, unchanged). Their callers in the library, the tests and the examples: the
  engine's own (`_read_setting` once, `_read_K` once, `_core_shapes` five times) and the one test of C-1; nothing in
  `docs/`. The helpers whose return changed (`_modes`' fifth element, `_data_space_arrays`' shapes, `w_one_hot_step`)
  and `_masked` / `_mask_variable` / `_UNIFORM_MASKS` (`refscan.py`): no caller outside the two modules but the
  negative controls' `mock.patch` targets (`test_sampling_uniform` `TestKpAtTTSlack`, `test_uniform_probing`
  `_assert_needs_the_masks`), which patch whole objects and still bite (their files green); `tests/oracle_sweeps/
  oracle.py`'s `_modes` is its own function.
- **Every test file that names `sampling_variables` or `sampling_steps`** (28, each alone, `runfiles.sh`): 27 green on
  the final tree (`logs/summary.txt`; `test_sampling_variables` 15 passed, 2,349 subtests: C-1's node green;
  `test_sampling_uniform` 27 passed, 2 skipped (the slow tier), 5,357 subtests), and `test_dispatch` (see the closer's
  progress line in `k5/partS_progress.md`). Module doctests of the five touched modules: 34 passed.
- **The battery against part T's tree** (`battery.py save` on each, `compare`, then the predecessor's
  `rounding_keys.py`): 1,384 arrays, 1,320 bitwise, 48 signed zeros (asserted: only where both values are zero), 16
  rounding, 0 differ; the 16 exactly the probe kind's `f` (8) and `Jp_norm_sq` (8), worst 3.81e-16. Part T's tree
  gives bitwise the predecessor's base `battery_base.npz` (the library unchanged by T). **Extended to the oracle's
  query and six twins** (`battery_oracle.py`, the note §2.5's last sentence, which the build had not done): 380
  arrays, 355 bitwise, 25 rounding, 0 differ; the 25 exactly the oracle's `f` (10), `f_resolution` (10) and
  `Jp_norm_sq` (5) of the probe kind, worst 3.74e-16; `g`, `JtJp`, `y_block_sumsq`, `r_block_sumsq` and the twins
  `ut3_probe`/`apply`/`entries`, `utv_probe`/`apply`/`entries` bitwise.
- **The junk matrix** (`battery.py junk`): 5,056 runs, 0 not finite or not bitwise the clean run. **`cast.py`:** `f`
  float32, finite, equal to the clean, with `-W error::RuntimeWarning` (part T's tree: not finite). **The gate**
  (`gate_program_size.py --d 3 5 8`, and `--jaxpr`): 0 of 16 cases grow, both counts; the numbers the build's record's
  (`f` 444 / 108, entries `w` 21 / 16).
- **Released rows** (`released_rows.py`) identical on part T's tree and S's; `r2check.py` as in "Found, not fixed".
