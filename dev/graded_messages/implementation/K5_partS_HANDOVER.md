# K5 part S: handover (the closer; the steps by the part S builder before)

2026-12-04, on `k5-wip` (`HEAD` `32406a99`, dev records only since part T; the library and tests there are part T's commit `31bd509d`, checked: `git
diff 31bd509d HEAD --stat -- t3toolbox tests docs examples` is empty). Part S is in the working tree, uncommitted: **9
files changed under `t3toolbox/` and `tests/` (573 lines added, 141 removed), no new file.** Built by the signed-off
texts: `K5_DESIGN_NOTE.md` revision 1 (§3.1, §3.3, §3.6, §5.1, §7.1's part S), `k5/prose_edits.md` (§1, §3, §4: part
S's sentences), `K5_partS_BUILD_NOTES.md` (the builder's §1 to §3, the closer's §4); rulings `K_ARC_DECISIONS.md` 142,
143, 147, 148, 149, 151. Scratch: `scratchpad/k5_partS_close/` (`job2/` for this run's logs).

**How part S is made, and how to make it again.** Every change is a script in `k5/steps/`, each taking a tree's root
and asserting each replacement exactly once; a script writes nothing unless every assertion passed and every new line
is within 120 columns. From part T's commit:

    cd dev/graded_messages/implementation/k5/steps
    BASE=31bd509d TREE=<dir> ./remake.sh S1 S2 S3_tests      # git archive 31bd509d -> <dir>, then the three steps

On the working tree they were run in that order with the repository's root (`python3 -B stepN.py ROOT`). The remake
gives `t3toolbox/` and `tests/` identical to the working tree (`diff -r`, checked 2026-12-04). `remake.sh`'s comment
gained one line saying so; no other part's line changed.

## 1. What was built, step by step (against the note and the prose)

- **S1, the selection** (`backend/sampling_variables.py`, `backend/data_preparation.py`; texts in `jets.py`,
  `fitting.py`):
  - `_masked` is `where(mask, x, 0)`: the masks of its spec placed on their axes and ANDed on the host, **read as
    host bool** (`np.asarray(masks[family], dtype=bool)`, the closer's C-2), the zero `xnp.zeros((), dtype=x.dtype)`
    on `x`'s own array module (`is_jax_ndarray`, a tracer included). Nothing is promoted or moved; nothing of the
    padding enters arithmetic. The masks are documented as boolean; reading them as bool on the host is what keeps a
    0/1 float or integer mask running as before (the AND has no float form). It is a host conversion of static
    structure, not a place to trace: masks stay `np`, never `xnp` (decision 149).
  - The engine's entry: every floating input that a row reads is selected **before** the dtype is counted and the
    cast (`inputs[name] = _masked(inputs[name], _UNIFORM_MASKS[name], masks)`), the held variables by
    `_mask_variable` likewise; apply's and entries' `y` and full weight (no edge), the block weight (no table entry)
    and `None` are skipped. The table `_UNIFORM_MASKS` and `_mask_variable` stay the two places the masks are stated
    (the negative controls patch exactly those).
  - The exit: every output by `_mask_variable`, **the `'w'` of probe and apply included** (the sample as the engine
    read it, selected on `N`, in its own dtype, not cast: build notes S-4); entries' one-hot `'w'` likewise.
  - `ut3_unscale_coordinates`: the scales (mode mask), the Tucker supercore (down mask and mode mask) and the TT
    supercore (left bonds and down mask) selected by a private `_selected` of the module (it does not import the
    engine), each on its own module and dtype, before the cast; the output's padding is exactly zero, the TT
    supercore's real slots as given (F3, decision 142 (a)). Scales are still taken in both forms (part R refuses the
    ragged one).
  - Texts: the engine module's paragraph "**Junk in the padding is never read.**" (prose §3), the engine docstring's
    `'w'` and `held` sentences, `_masked`, `_mask_variable`; `jets._metric` and `LeastSquaresOracle`'s first half
    (prose §4); `ut3_unscale_coordinates`' padding paragraph, its third paragraph and return comments.
  - Tests (build notes S-1, F-S2): `test_data_preparation`'s `test_packed_scales_are_the_ragged_ones` (the real block
    the input's times the scale, the rank padding zero; note §5.2 had it in R) and
    `test_equal_to_ragged_on_real_parts_with_exact_masks_and_garbage_in_the_padding` (`out[1] is given[1]` became
    "its real slots as given, its padding zero").
- **S2, the single operations and the shape reads** (`backend/sampling_steps.py`, `backend/sampling_variables.py`):
  - `_modes` returns a fifth element `lead` (1 for a packed probe object, else 0) and one entry for a packed probe
    object, the whole block table with it; `_weighted_sum` sums the `lead` axis with the others (one product by
    `jets._metric`, one sum keeping `[K] + C`); `w_tilde_step` flips the jet axes after `lead` (packed in, packed out,
    no `stack`); `r_block_sumsq_step` one reduction to `(d,) + F`; `w_one_hot_step` on the uniform layout one
    comparison `index[..., None] == arange(N)` in `D`'s dtype (the index already checked and wrapped by
    `_uniform_index`, numpy and jax alike); `sampling_steps` no longer imports `packing`.
  - The shape reads: `_read_setting` takes `C` (third, by `frame_stack_shape(frame)`) and on the uniform layout reads
    `d`, the sizes, `W` and `F_in` off the supercores' and the packed sample's own shapes; `_read_K` and
    `_check_stacks` read each supercore whole through the new `_core_shapes`, which reads a tuple or a list **core by
    core on either layout** (the closer's C-3); `_data_space_arrays` returns shapes (a packed array read once:
    build notes S-3), `_check_y` / `_check_full_weight` read them. Every message keeps today's words (S-2: a failure
    is named on slice 0, `U[0] has shape ...`).
  - Texts: the steps' block comment, `_modes`, `w_one_hot_step` (prose §3), "**The stacks.**", `_read_K`,
    `_check_stacks`, `_data_space_arrays`, `_core_shapes`.
- **S3_tests**: the new tests (§2) and C-1, decision 148's node.

## 2. The tests

**New** (12 nodes, 2 of them the slow tier; 2,710 subtests always on, and 74 more on two existing nodes: 2,784 in all; the oracles independent of what they test):
- `test_sampling_uniform.py`: `junk_like` and `UniformCase(junk=, junk_in=)` (default `'finite'`, today's draws:
  the stream after a draw does not depend on the junk, so two cases of one seed differ only in their padding).
  - `TestEquivalence.test_the_covering_design_with_hostile_junk` (2,577 subtests): the covering design with `+inf`,
    `-inf` and `nan` in different padded slots of every input, against the ragged engine element by element, every
    padded slot of every output exactly `0` (note §5.1 item 1).
  - `test_the_covering_design_value_by_value` (slow tier): `0`, `1e3`, `inf`, `nan` each alone (O3).
  - The `'w'` echo joins the names of probe and apply: `test_the_covering_design` +72 subtests,
    `test_the_maximal_case_of_each_kind` +2 (existing nodes).
  - `TestHeld.test_held_variables_with_hostile_padding` (3).
  - `TestJunkIsNeverRead` (item 2): `test_each_input_alone` (47: each of the 12 inputs alone hostile, every other
    padding zero, bitwise the zero-padded call; the coordinator's point), `test_every_input_at_once` (27),
    `test_every_input_at_once_value_by_value` (slow tier: `inf`, `nan`).
  - `TestTheCast` (item 3): float64 `1e200` in a float32 frame's data padding, with warnings as errors: never cast.
  - `TestAgainstTheDenseReference` (item 13; 6 and 4): the packed data-space steps against `sampling_definitions`, sizes
    that coincide (`d = F = W = K = 3`) and sizes that differ by mode and axis.
  - `TestKpAtTTSlack`'s docstring: its controls keep finite junk (F8; K7's hostile default must leave them that).
- `test_data_preparation.py`: `TestUniformUnscaleCoordinates.test_junk_in_every_padding_reaches_nothing` (28: item
  8's selection half, `inf`/`nan` in the scales', the Tucker supercore's and the TT supercore's padding, each and all).
- `test_dispatch.py`: `TestTheProgramIsTheSameInD` (item 11, 16 cases, both counts at `d = 3` and `5`) and
  `TestTheGradientThroughTheSelection` (item 4: `jax.grad` of `f` w.r.t. a packed `y` and full weight with `inf` in
  their padding, finite, zero in the padding, the real block the ragged engine's `jax.grad`).

**Which run on numpy and which on jax** (decision 151, 3: under jax the tree before did not leak junk from the stores
or the directions through its product masking, only from `w`, `y` and the full weight, so a hostile test of the stores
pins the selection on numpy only): every hostile test of `test_sampling_uniform` and `test_data_preparation` runs on
**numpy**. On **jax**: `TestTheGradientThroughTheSelection` (`y` and the full weight, the inputs that did leak under
jax) and `TestTheProgramIsTheSameInD` (counts, no junk). The closer's `k5/jit_f32_grad.py` (§3) covers jax with junk in
every input, as evidence, not a permanent test.

**Converted** (3 nodes; each keeps its outcome and its subtest count, so the tally does not list them): S-1's two
(above) and C-1, `test_sampling_variables::TestDeclaredJetSizes::test_the_shapes_are_those_of_the_table` (its positional
call of `_read_setting` passes `sv.frame_stack_shape(problem.frame)` as `C`; assertions unchanged).

## 3. The evidence

Environment: Python 3.11, numpy 2.4, jax 0.10.2 (`t3toolbox`); floor `tttt`: Python 3.9, numpy 1.22.4, jax 0.4.30.
Records in `k5/` (`partS_evidence_record.txt` holds the battery, oracle battery, junk, cast, jit, gate, floor-gate and slow-tier outputs; `partS_suite_v.log.gz`, `partS_tally_T_vs_S.txt`, `mutants_S_record.txt`); tools in `k5/` (`battery.py`, `battery_oracle.py`, `cast.py`, `jit_f32_grad.py`, `gate_program_size.py`, `mutants_S.py`, `released_rows.py`) and `scratchpad/k5_partS_close/`; logs in `scratchpad/k5_partS_close/job2/`.

| check | command | result |
|---|---|---|
| the base | `git diff 31bd509d HEAD --stat -- t3toolbox tests docs examples` | empty: part T's last suite log (`k5/partT_suite_v.log.gz`) is this part's base |
| the touched modules' doctests | `pytest --doctest-modules` on the five touched modules | 34 passed |
| **the suite** | `pytest tests/ -v -n 2 -p no:cacheprovider` | **2,006 passed, 7 skipped, 1 xfailed, 95,078 subtests, 0 failed** (36:12; `k5/partS_suite_v.log.gz`); the one warning part T's (adam on a manifold, in the oracle sweep) |
| the tally against part T | `python3 k1/tally.py <part T log> <part S log>` (`k5/partS_tally_T_vs_S.txt`) | 2,002 nodes -> 2,014; **14 differ, every one listed in §2:** 12 new (2 of them the skipped slow tier) and the two covering nodes gaining the `'w'` echo (+72, +2). 92,294 + 2,784 = 95,078. Every node of part T present and green with its count; `test_dispatch.py` whole green here, its first full run on part S |
| the gate's other steps | `run_gate.sh --detach -n 2 -l <dir> doctest-modules doctest-quickstart doctest-pages examples sphinx` | modules 342 passed; quickstart PASS; 47 pages one by one, 0 failed; 14 examples, 0 failed; **Sphinx `-W`: 0 warning/error lines** (13:16); lowest MemAvailable 9.9 GB. The rendered engine module page links `frame_stack_shape` from part S's "The stacks." sentence; Sphinx output deleted after reading |
| the examples against the tree before | the 7 examples that use the uniform layer (`fit_hilbert_uniform_newton_cg`, `fit_hilbert_uniform_probe_derivatives_newton_cg`, `fit_hilbert_regularized`, `fit_hilbert_from_entries_lbfgs`, `fit_hilbert_from_apply_derivatives_flat`, `fit_shared_factors_jetted_probes`, `fit_varied_rank_tensor_newton_cg`) on part T's tree, diffed with the gate's logs | every line the same but two "total fit time" lines (15 to 45 lines each) |
| the battery against part T's tree | `battery.py save` on each, `compare`; `rounding_keys.py` | 1,384 arrays: 1,320 bitwise, 48 signed zeros (asserted: only where both values are zero), **16 rounding: exactly the probe kind's `f` (8) and `Jp_norm_sq` (8)**, worst 3.81e-16; 0 differ. Part T's tree gives bitwise the builder's base (`614676f9`'s library) |
| the battery of the oracle and the twins | `k5/battery_oracle.py` (note §2.5's last sentence, not done by the build) | 380 arrays: 355 bitwise, **25 rounding: exactly the oracle's `f` (10), `f_resolution` (10) and `Jp_norm_sq` (5) of the probe kind**, worst 3.74e-16; 0 differ; `g`, `JtJp`, `y_block_sumsq`, `r_block_sumsq` and the six twins `ut3_`/`utv_probe`, `apply`, `entries` bitwise |
| the junk matrix | `battery.py junk` | 5,056 runs: 0 not finite or not bitwise the clean run (part T's tree: every `inf` and `nan` run, note §2.6) |
| the cast | `cast.py` with `-W error::RuntimeWarning` | `f` float32, finite, equal to the clean (part T's tree: not finite) |
| under `jit`, in float32, through `jax.grad` | `cd ROOT && python -B k5/jit_f32_grad.py` | three kinds x two calls, hostile junk in every input, float32 jax arrays: every output under `jit` (30 to 40 per case) float32, finite and **bitwise the zero-padded call**; `jax.grad` of `f` w.r.t. every floating input (4 to 13 leaves) finite and bitwise the zero-padded call's; 0 of 12 checks fail. On part T's library: 10 of 12 fail (only entries' gradients pass) |
| the program-size gate | `gate_program_size.py --d 3 5 8`, and `--jaxpr` | **0 of 16 cases grow**, compiled and traced (`f` 444 / 108, entries `w` 21 / 16; the note's §2.4 prototype numbers but entries `w`, the exit selection of S-4); in the suite, `TestTheProgramIsTheSameInD` green |
| **the slow tier, serially** (decision 151: three files) | `T3TOOLBOX_SLOW_TESTS=1 pytest FILE -v` for each, one after the other | `tests/test_sampling_uniform.py`: **29 passed, 15,719 subtests** (2:12; the always-on 27 nodes and 5,357 subtests, plus `test_the_covering_design_value_by_value` (4 x 2,577) and `test_every_input_at_once_value_by_value` (2 x 27): **part S's slow rows, the junk matrix value by value, are in this file**); `tests/test_oracle_sweep.py`: 7 passed, 12,790 subtests (22:30); `tests/backend/test_uniform_curvature.py`: 45 passed, 286 subtests (1:16). The last two are part T's slow tier exactly (52 passed, 13,076 subtests) |
| **the floor** (`tttt`), serially | the four changed test files, each alone; the five modules' doctests | `test_data_preparation` 30 passed; `test_sampling_variables` 15 passed; `test_sampling_uniform` 27 passed, 2 skipped; **`test_dispatch` 110 passed, 1 skipped** (26:20; part T's 108 and part S's two classes, the program-size gate among them, on jax 0.4.30); doctests 6, 8, 15, 5 passed (`sampling_steps` has none). The floor's pytest counts no subtests |
| **the program-size gate on the floor's jax** | `gate_program_size.py --d 3 5 8`, and `--jaxpr`, with `tttt` | **0 of 16 cases grow**, both counts (compiled: `f` 431, entries `w` 19, the oracle's probe query 1,469 at every `d`; the numbers differ from jax 0.10's, their sameness in `d` does not) |
| the mutants | `python3 -B k5/mutants_S.py <copy> PYTHON` (`k5/mutants_S_record.txt`, last block; KILLED only by a failure, a FAILED node or a SUBFAILED subtest) | **26 of 26 killed**: M1 to M9 of the note (M5 per input, 12 rows; M8 added by the closer), M12a-c (`ut3_unscale_coordinates`, each array), M13 (held variables), M14 (`V` with a wrong family): the script's M13 and M14 are its own, not the note's (the note's M10, M11, M13 to M15 are on part R's code). M2 (selection after the cast) equals in values and is killed by `TestTheCast`'s overflow warning (F-S2, decision 147) |
| the public surface | `k4/partA/surface.py` on part T's tree and the working tree, `--diff` | **nothing**: no name added or removed, no signature or first docstring line changed (the records differ only in object addresses) |
| the import graph | `k4/partA/import_graph.py` | 367 -> 366 edges: removed `backend.sampling_steps -> backend.packing` (`unpack_index`'s one use went with the one-hot comparison); none added |
| the kept-text check | `python3 k1/kept_text_check.py 31bd509d` (`job2/kept_text.txt`) | every changed statement is part S's: `ut3_unscale_coordinates`, `_selected` (new); `LeastSquaresOracle`'s docstring; `jets._metric`; `w_one_hot_step`, `_modes`, `_weighted_sum`, `w_tilde_step`, `r_block_sumsq_step`, the `packing` import (removed); the engine module docstring, `_read_K`, `_read_setting`, `_check_stacks`, `_data_space_arrays`, `_check_y`, `_check_full_weight`, `_masked`, `_mask_variable`, `sampling_variables`, `_core_shapes` (new) |
| the `typ.Any`s | `python3 k1/any_table.py . --base 31bd509d` (`job2/any_table.txt`) | 4 in the signatures part S touched, **none written by part S**: `_modes`' `value` and `full_weight` (a per-mode object in two forms: the steps' annotations are prose §1's, part R's R6), `_read_setting`'s `held_Jp` (two forms), `_data_space_arrays`' `value` (deleted by part R). `_core_shapes`' `cores` is the written union |
| released rows | `k5/released_rows.py` on part T's tree and part S's | identical (23 lines) |
| the reproduction | `BASE=31bd509d TREE=<dir> ./remake.sh S1 S2 S3_tests`, `diff -r` with the working tree's `t3toolbox/` and `tests/` | identical |

## 4. Readings, departures and choices

From the builder (`K5_partS_BUILD_NOTES.md` §1 to §3), accepted in decision 147:
- **S-1:** `test_packed_scales_are_the_ragged_ones` is converted in S (the note had it in R): the selection of the
  Tucker supercore makes its old statement false.
- **S-2:** part S changes no message: the whole-supercore reads word a failure as today, named on slice 0 (`U[0] has
  shape ...`, `V[0]`, `w[0]`); part R swaps in E11's and E14's words with their tests.
- **S-3:** `_data_space_arrays` returns shapes, a packed array read once (the traced count needs the per-mode slices
  gone); part R deletes it, `_check_y` and `_check_full_weight` (D5).
- **S-4:** `'w'` is selected on exit for every kind (the echo of probe and apply: the sample as read, not cast).
- Smaller: `C` by `frame_stack_shape(frame)` passed into `_read_setting`; `ut3_unscale_coordinates` selects with a
  helper of its own module.
- **F-S1** (decision 147): with selection, selecting after the cast gives the same numbers (the selection discards the
  `inf` the cast makes), so "select, then cast" is pinned by numpy's overflow warning in the cast, which `TestTheCast`
  turns into a failure, not by values. Part R's texts carry the corrected reason.
- **F-S2:** `out[1] is given[1]` converted in S (F3 makes the TT supercore a selection).

Mine (the closer, build notes §4; accepted in decision 149):
- **C-1:** decision 148's red node (above).
- **C-2:** a 0/1 float mask ran under the product and raised numpy's `TypeError` under the AND: the masks are read as
  host bool (§1's wording).
- **C-3:** a ragged `(V, H)` on a uniform frame met numpy's "inhomogeneous shape" in place of the engine's "V[0] has
  shape ..." (the same type): `_core_shapes` reads a sequence core by core.
- Records: the build notes' S1 row credited the frontend's six "any finite value" sentences to S1 (they are R's,
  `stepR3.py`); the design's mutant M8 added; `mutants_S.py` calls a mutant KILLED only by a failure (ERROR for a
  non-zero exit with none).
- **One placement:** "the sizes are read off the supercores' own shapes and the packed sample's, not slice by slice",
  which the prose puts in R's paragraph "The uniform layout takes the packed form only", stands in S's paragraph
  (the builder's; part R's steps are built on it).

**Outcomes of the tree before that part S changes (each accepted; none a released result):**
- **A frontend `PackedVectors`** given to the engine as the sample (R's row E1) or a held `Jp` (E5): Python's
  `TypeError` ("not iterable", "not subscriptable") before, the engine's `ValueError` ("w[0] has shape ()", "the held
  Jp has shape ()") now (`np.shape` of an object that is not an array is `()`, where the per-mode loop iterated it).
  Part R's reader refuses both first, with "got a PackedVectors" (decision 149).
- **A 0-d array or a Python float** given as the sample, a held `Jp` or a direction (`V`, `D_dot`, `Vc`): Python's
  `TypeError` or numpy's `IndexError` before, the engine's own `ValueError` on its shape now (`w[0] has shape ()` and
  the like). A wrong shape is a `ValueError` by the layer's rule, in the library's words: accepted, not repaired
  (decision 151 (a); part R's reader refuses sequences and does not come first for a 0-d array; the reviewer's 195
  malformed calls).
- **`ut3_unscale_coordinates`** given masks of the wrong shape or a TT supercore of the wrong rank ran before (its
  masks were never read; the TT supercore came back as given) and now raises numpy's broadcast `ValueError`; a TT
  supercore given as a tuple comes back as an array; masks holding 0.5 select where they scaled. Accepted as
  refusals of structurally invalid objects (decision 151 (b)); the library's own words are owed in part R (§5).
- numpy's own words for malformed masks or scales change (the order of the shapes in a broadcast error; a list of
  masks now fails on `reshape`) (decision 151 (c)).

**For part S's reviewer** (from part T's review): three `test_dispatch.py` `jit` nodes pack outside the trace since part
T (`TestDispatch::test_jit_plain_kind_two_holes`, `TestJetDtypeUnderX64::test_float32_in_float32_out`,
`TestDispatch::test_jit_the_sampling_functions`), so a value witness sees concrete hashes there where it saw traced
ones on the tree before part T: nothing to do; read those nodes the same way.

## 5. What part S leaves to part R, by name

- **The messages:** every refusal of prose §0 (E1 to E14, T1, S1 to S3, B1, B2, O1, O2, W1, F1), `_check_form`'s
  `TypeError`s; the words S keeps on purpose (`_check_stacks`' "read off D[0]" and "U[0] has shape" for E11, the
  packed sample's "w[0] has shape" for E14).
- **`_data_space_arrays`' deletion** with `_check_y` and `_check_full_weight` (D5), and `_core_shapes`' sequence branch
  (C-3), which R's reader makes unreachable: R may simplify it.
- **The design's corrected reason for "select, then cast"** (F-S1, decision 147) in R's texts.
- **`ut3_unscale_coordinates`' shape check before the selection** (decision 151 (b)): the library's words for masks of
  the wrong shape, a TT supercore of the wrong rank or given as a tuple; with R's S1 to S3.
- The frontend's six "any finite value" sentences and `PackedVectors`' (R-2, `stepR3.py`); prose §1's annotations of
  the steps (R's R6).

**For P19** (decision 151, 1): the project guide's slow-tier release command names `tests/test_oracle_sweep.py` and
`tests/backend/test_uniform_curvature.py` only; it must gain `tests/test_sampling_uniform.py`, which holds part S's
slow rows (the junk matrix value by value). `run_gate.sh`'s slow step already runs all three.
