SIGN OFF

# K5 part S: review, round 1

Reviewer 3 of K5 (Claude), 2026-12-04. Under review: the uncommitted diff of `t3toolbox/` and `tests/` on `k5-wip`
(`HEAD` `32406a99`, whose library and tests are part T's commit `31bd509d`): 9 files, nothing under `docs/` or
`examples/`. Plan: `k5/REVIEWER3_PLAN.md`. Scratch: `scratchpad/k5_reviewer3/` (`S2/` the remake, `T/` part T's
tree, `Tpkg/` part T's library frozen as `t3toolbox_T`, `runs/` and `out/` the records).

**Reproduction, checked first.** `BASE=31bd509d TREE=S2 remake.sh S1 S2 S3_tests` gives the working tree's
`t3toolbox/` and `tests/` exactly (`diff -r -x __pycache__`). The copy my preparation's tools ran on (`S/`, made
before the handover) is identical to it too.

**Verdict: SIGN OFF.** Part S can be committed as it stands, and part R built on it. The checks below show the
following:
- nothing moved that the design does not name: the suite's outcomes, its labels and its values are the same, except
  part S's new nodes, the `'w'` echo's subtests and the listed rounding;
- junk in any padding reaches no output, eagerly, under `jit`, in float32 and through `jax.grad`;
- the program does not grow with `d`, on both jax generations, and the permanent test fails on the tree before.

There is no blocking and no should-fix finding. There are five minors (§7): three test gaps that my mutants found,
none of them a defect of the code; two corrections to the records.

## 1. The suite and the tally

| run | tree | result | time |
|---|---|---|---|
| R1 (K5 reviewer 2) | part T | 1,996 passed, 5 skipped, 1 xfailed, 92,294 subtests | 37:58 |
| **R2** | part S (`S2/`), `-v -n 2 -p r2_witness -p k5_ragged_witness`, as R1 | **2,006 passed, 7 skipped, 1 xfailed, 95,078 subtests**, 0 failed; the one warning is part T's (adam on a manifold) | 39:23 |

This is the handover's count exactly.

**The tally by node and subtest label** (`k3/reviewer_tools/r2_tally.py`, R1's log against R2's): 1,998 SAME, 12
NEW, 2 MORE, 2 CASES-DIFFER; no OUTCOME, FEWER, GONE or RELABELLED.
- **NEW (12):** the handover's §2 list exactly. The two slow-tier nodes are skipped in R2.
- **MORE (2):** `test_the_covering_design` goes from 2,505 to 2,577 subtests and `test_the_maximal_case_of_each_kind`
  from 101 to 103.
  - The 74 labels these runs gain all have `name='w'`, 37 of the probe kind and 37 of apply. No label is lost.
  - This is S-4 and nothing else: `UniformCase.names()` stops dropping `'w'` for probe and apply. The labels of the
    existing subtests are unchanged, because the new `junk=` label is added only when the junk is not `'finite'`.
- **CASES-DIFFER (2):** two nodes of `test_contractions_interpreter` whose subtest labels carry a call site's
  `file:line`. The same three literal call sites are now named one line higher (`sampling_steps.py:101` became `:100`,
  `117` became `116`, `132` became `131`), because part S removed the `packing` import. Their outcome and their count
  are the same. The handover's tally (`k1/tally.py`, which compares counts) does not show them (minor 4).

## 2. The values: nothing moved but the listed rounding

**On the real modes, node by node** (`r2_witness.py compare R1 R2`):
- 2,002 nodes common: SAME 1,893, PADDING-ONLY 0, DIFFER 109; 12 only in R2 (the new nodes).
- **The RAISED sets did not change on any node**, so no test is now answered by another check.

Hashes cannot tell a signed zero or a 1e-16 from a real difference, so I explained the 109 by a second run, D2.

**D2, the dual-engine witness** (`r3_dual.py`, 40 test files that reach the engine or `ut3_unscale_coordinates`,
`-n 2`; 1,247 passed, 7 skipped, 65,507 subtests, the same outcomes):
- **How it works.** Every numpy call that the suite makes to the engine or to `ut3_unscale_coordinates` is made
  again, with the same arguments, on a frozen copy of part T's library. Each output is classed by the name wanted.
- **The calls:** 357,974 replayed, 1,820 skipped as traced or jax.
- **The classes:**
  - BIT 346,101;
  - SZ (signed zeros only) 3,235;
  - **RND 3,433: exactly the uniform probe kind's `f` (2,555) and `Jp_norm_sq` (878)**;
  - ZEROED 289: junk the tree before let through, now `0`. It falls on the `'w'` echo of probe and apply (84 each),
    on outputs of calls whose inputs held junk, and on unscale's Tucker and TT padding;
  - NFFIX 4,081: non-finite before and finite now, on calls with non-finite junk;
  - RAISE-SAME 540: the same exception type and the same words.
- **Nothing in the other classes:** no S-RAISE-ONLY, T-RAISE-ONLY or RAISE-DIFF; no DTYPE or SHAPE.
- **Every ragged call is BIT.** Part S changed lines that the ragged path also runs (`_modes`, `_read_setting`,
  `w_tilde_step`, `_core_shapes`).
- **The 275 DIFF are all one artifact of the witness.** They occur in the negative controls that `mock.patch` part S's
  `_UNIFORM_MASKS` or `_mask_variable`: `TestKpAtTTSlack`'s three classes and `test_uniform_probing`'s
  `TestTransposeOutputHygiene`. There the subject is patched and the frozen copy is not.
- The three NFFIX on clean inputs are `TestTheCast`'s `1e200`: finite in float64, `inf` once the tree before cast it.

**Each of R2's 109 DIFFER nodes is accounted for by D2:**
- 93 have only SZ, RND in the listed keys, or ZEROED calls (the optimizer paths take the rounding of `f` downstream);
- 4 are the patched controls;
- 12 are `test_dispatch` nodes whose calls were traced or on jax. I reran those 12 with the eager jax calls replayed
  (`R3D_JAX=1`): 2,025 BIT and 309 RND, the RND again exactly the probe kind's `f` and `Jp_norm_sq`. Their traced
  calls are covered by §4.

**The clean-input record.** `k5_values.py`, part S against part T, 550 arrays:
- 530 bitwise;
- 12 signed zeros only (apply's and entries' `nu_tilde` and `nu_L_tilde`, both seeds);
- 8 rounding: exactly the probe kind's `f` and the oracle's `f` and `f_resolution`, at most 2.2e-16;
- 0 different.

Part T is bitwise the b7f54141 record. This agrees with the builder's battery (1,320 / 48 / 16 rounding, only probe
`f` and `Jp_norm_sq`) and with the closer's oracle battery.

## 3. No verdict and no message changed, but those accepted

- `k5_refusals.py` gives the same 65 verdicts on both trees, with the same words, except E16, the accepted
  `PackedVectors` transient.
- `r3_verdicts.py` makes 195 malformed or edge calls on both trees (the engine on a uniform frame and point; unscale):
  108 SAME-RAISE, 61 run on both, 25 CHANGE. **Every one of the 25 is in the handover's §4 list** (decision 151):
  - **(a) the engine's own `ValueError` on a shape, 13 rows:** a 0-d array, a Python float or a `PackedVectors` as
    the sample; a 0-d or `PackedVectors` held `Jp`; a 0-d `V`, `D_dot` or `Vc`;
  - **(b) unscale's new refusals, 3 rows:** a mask one slot too wide or too short; a TT supercore one axis short;
  - **(c) numpy's own words, 9 rows:** the broadcast error's shapes in another order, for masks of the wrong width
    in the engine and for scales of the wrong `d` or `N` in unscale; `reshape` in place of `.shape` for masks given
    as lists.

  The rows that run on both trees and change their result are the two the handover lists: unscale's TT supercore
  given as a tuple comes back as an array, and 0.5-valued masks select where they scaled. The rounding rows are
  probe `f` and `Jp_norm_sq` only. §5's text for part R owes the library's words for (b), as it says.

## 4. Junk reaches no output

- **The junk matrix** (`k5_junk_matrix.py`, 1,857 rows, on part S): every block 100% clean. The only exception is
  the cast block's four `'w'` rows (`CHG/z: w`): the `1e200` the test puts in the sample's padding is selected away,
  and the echo keeps the sample's float64 dtype by S-4's decision, so it does not equal the float32 run. On part T,
  the same matrix has 150 / 148 / 292 / 28 / 3 / 0 clean rows.
- **The always-on hostile tests** pass in R2, and the slow tier's junk matrix value by value passes too:
  `T3TOOLBOX_SLOW_TESTS=1 pytest tests/test_sampling_uniform.py`, serial, gives 29 passed and 15,719 subtests (2:47).
- **`test_each_input_alone` is what it says.** It covers 12 inputs on the manifold frame (the four stores, `Vc`, `V`,
  `H`, `D_dot`, `L_dot`, `w`, `y`, the full weight) and 7 on the corewise point, over the six kind and call pairs, at
  one stack configuration. Each input is hostile on its own (`junk_in=(name,)`), every other padding is zero, and the
  result must be bitwise the zero-padded call. It kills the builder's twelve M5 rows (§6).
- **The held variables:**
  - The permanent test covers three (`mu`, `r`, `z`).
  - The junk matrix's held block covers all of them: 444 of 444 rows clean.
  - My X6 (the held `r` alone left unselected) is killed by `TestHeld`.
- **`jit`, float32, `jax.grad`** (`r3_grad.py`):
  - Setup: the gradient of a scalar of the engine's outputs, with respect to each of 17 packed inputs. The inputs
    are `D`, `U`, `L`, `R`, `B`, `G`, `w`, a probe `y`, the full weight, `V`, `H`, `Vc`, `D_dot`, `L_dot`, a held
    `Jp` and a held `r`, plus apply's `w`. Each holds `inf`, `-inf`, `nan` or `1e30` in its padding.
  - Result: **0 bad cells** in four settings: plain float64, under `jit`, float32, and float32 under `jit`. In each
    the gradient is finite, its padding is exactly `0`, and its real block is **bitwise** the gradient with zero
    padding.
  - On part T, 13 cells are bad.
  - So the gradient trap does not arise: the selection is the first operation on every input, and nothing is
    computed on the junk before it.
- **The cast:** `TestTheCast` passes.
- **The covering design** checks every output's padding to be exactly `0` (`check_real_and_zero`), and `'w'` is
  among those outputs.

## 5. The program does not grow with `d`

- On the t3toolbox env (jax 0.10.2): `TestTheProgramIsTheSameInD` passes in R2 (16 subtests, both counts at
  `d = 3` and `5`), and `k5_program_size.py --ds 3,5,8` shows no case growing (`runs/psize.txt`).
- **On the floor** (`tttt`: Python 3.9, numpy 1.22.4, jax 0.4.30):
  - the gate's class, the gradient class, `test_sampling_uniform` and `test_data_preparation`: **59 passed,
    2 skipped** (the slow tier);
  - `k5_program_size.py --ds 3,5,8`: **0 of 19 paths grow in `d`** (on the t3toolbox env too). The `W` column grows
    on jax 0.10 and not on 0.4.30; that is not the gate, as the second reviewer recorded.
- **The permanent test bites.** Part S's `test_dispatch.py` on part T's library fails 16 of 16 gate subtests (and
  the gradient test's 2); on part S it passes.
- My mutants that bring the per-slice shape reads back (X13: `_core_shapes` iterating the supercore; X14:
  `_data_space_arrays` slicing per mode) are both killed by the gate test. Those reads are invisible in the
  optimized program, so it is the traced count, recursive over sub-jaxprs, that pins them.

## 6. The diff read as code

- **The entry** (`sampling_variables.py`, the block before the dtype count):
  - Every floating input that a row reads is selected before `_lowest_precision_dtype` and before `_cast`. The held
    variables are selected by `_mask_variable` before their cast.
  - Each input is selected with its own table entry. `D_dot` and `L_dot` take the frame's `D` and `L` families,
    never the point's. The sample, probe's `y` and the full weight take `N` only.
  - Apply's and entries' `y` and full weight, the block weight, and `None` are skipped.
  - `_masked`:
    - the zero is `xnp.zeros((), dtype=x.dtype)` on `x`'s own module (`is_jax_ndarray`, so a tracer too);
    - `where` only, with no boolean indexing in the library;
    - the masks are read by `np.asarray(..., dtype=bool)`, reshaped and ANDed on the host (C-2). `_families` has
      already refused a traced mask (`require_concrete_masks`), so nothing of the masks is traced.
- **The exit:** every output goes through `_mask_variable`. Its new first branch selects `'w'` on `N`: the echo of
  probe and apply (not cast) and entries' one-hot.
- **The single operations:**
  - `_modes` returns `lead`;
  - `_weighted_sum` sums `range(lead + n_sum)` and the edge axes, keeping `[K] + C`;
  - `w_tilde_step` replaces `jets._flipped` with the same slice placed after `lead`. On ragged this is identical,
    since `lead = 0` there and `_flipped` is exactly `[::-1] * m`;
  - `r_block_sumsq_step` sums from `lead + m`;
  - `w_one_hot_step` is one comparison against `arange(N)`, the index already wrapped by `_uniform_index` for numpy
    and jax.
  - `jets._metric` left-aligns the whole `(d,) + F` table against the packed array, by the code it already had.
  - `TestAgainstTheDenseReference` checks all of this against `sampling_definitions` at coinciding sizes
    (`d = F = W = K = 3`) and at sizes that differ. My X7 (the table's axes swapped) and X8 (mode 0's row used for
    every mode) are killed there.
- **The shape reads:**
  - `_read_setting` takes `C` by `frame_stack_shape`, and on the uniform layout reads `d`, the sizes, `W` and `F_in`
    off the supercores and the packed sample. Each read is equal to the per-slice `_bonds`, `np.shape(B)[-2]` and so
    on of the tree before.
  - `_read_K` and `_check_stacks` go through `_core_shapes` and name slice 0 in their words, as before (S-2).
  - `_data_space_arrays` returns shapes (S-3).
- **C-3 costs the gate nothing.** `_core_shapes` decides by a Python `isinstance` at trace time, and a supercore,
  which is what every call of the gate passes, is read whole: one `np.shape`, no equation.
- **`ut3_unscale_coordinates`.** Its own `_selected` (same contract as `_masked`) selects three things before the
  dtype is counted and the cast:
  - the scales, with the mode mask;
  - the Tucker supercore, with `down & mode`;
  - the TT supercore, with `left[:-1] & down & left[1:]`, on axes I checked against the supercore's
    `(d,) + C + (rL, n, rR)`.

  My X15 (the TT mask's `lo` and `hi` swapped) is killed.
- **Unchanged lines:** the closer's kept-text check lists only part S's statements, and my reading of `git diff HEAD`
  agrees: no hunk outside them.
- **The tests' oracles** are independent of what they test:
  - the ragged engine, element by element;
  - `sampling_definitions` for the data-space steps;
  - the zero-padded call, bitwise, for the selection;
  - the ragged unscale for `ut3_unscale_coordinates`.

## 7. Minor findings (no action required for the sign-off)

1. **minor: `rL` and `rR` read off the other store survive the tests** (my X12). The uniform test cases pad the left
   and right bonds to the same width. A frame with unequal padded `rL` and `rR` is easy to build
   (`t3frame_to_ut3frame(..., rL=4, rR=5)`, checked: the engine runs on it and its held `mu` and `nu` round-trip).
   With such a frame the swap would wrongly refuse a valid `H` or held variable, since the sizes drive only the
   structural checks: never a silent value. A case with `rL != rR` in the covering design's `force_pad`
   configuration would pin it. Part R or K7.
2. **minor: the uniform one-hot `'w'`'s dtype is not pinned** (my X16: the one-hot returned as bool survives 117 test
   nodes, `test_dispatch` whole among them). The code is right: `D`'s dtype, D2 BIT. A dtype assertion in
   `compare`'s `'w'` branch would pin it.
3. **minor: the closer's two repairs are not pinned by a test** (Q17: the masks not read as bool; Q18: a tuple of
   directions read whole). Both survive the files that name the engine. Both are checked by my `r3_verdicts.py`:
   0/1 float and int masks run with values unchanged, and ragged directions get the engine's words.
   - C-3's branch becomes unreachable once part R's reader refuses sequences, so it needs no test.
   - C-2 keeps a 0/1 float mask running. It is outside the documented bool contract; if that is a promise, one row
     in part R's refusal and acceptance tests would hold it.
4. **minor (records): the tally misses the two CASES-DIFFER nodes** of §1 (labels carrying a moved `file:line`). The
   handover's "14 differ" is 16 by label. Nothing changed but the line numbers.
5. **minor (records): the builder's mutants are 25, not 26.** `mutants_S.py` lists M1 to M4, M6 to M9, M12a-c, M13,
   M14 (13 rows) and M5 once per input (12 rows). Its record's last block has 25 KILLED. The handover's §3 and
   decision 149 say 26 of 26. I reran all 25 on a copy of `S2/`: 25 killed, the copy restored.

## 8. Mutants, and the coordinator's question on the exit selection

- **The builder's `mutants_S.py`** on a copy of `S2/`: **25 of 25 killed** by test failures.
- **Mine, `r3_mutants.py`** (18):
  - X2 to X11, X13 to X15: killed (wrong families U, H, R; D_dot without N; the held `r`; the block table misplaced
    two ways; the flip on the mode axis or missing; `r_block_sumsq` one axis too many; the shape reads per slice
    twice; unscale's TT mask). X12 and X16 survive (minors 1, 2). Q17 and Q18 survive (minor 3).
  - **Q1, the exit selection kept only for `'w'`: killed.** The killer is
    `TestKpAtTTSlack::test_without_the_sample_and_exit_masks_the_padding_is_not_zero` and its apply twin, at their
    first `self.check()`. With the sample's entry selection removed, "the exit mask alone suffices" fails: the
    sample's junk reaches `Kp`'s padding. So a test can tell the exit from none, exactly in the case it guards (one
    input's entry selection broken).
- **Should more tests pin the exit?** I think not.
  - It is pinned for one input and one output.
  - A broken entry selection with `inf` or `nan` junk is caught directly by `test_each_input_alone`, which compares
    bitwise and requires finite outputs, whether or not the exit is there.
  - With finite junk, the exit alone keeps the padding zero, and the real slots are right anyway (a padded slot of
    an input meets a zero of another operand).
  - So the exit adds only the canonical zero under finite junk, which the layered test already demonstrates.
  - A wider layered test (each input's entry removed in turn, finite junk, every output's padding zero) would
    generalize it. It would be cheap, but it would test the same mechanism; K7's coverage meta-test is its natural
    home if wanted.

## 9. Outside the suite

- **Module doctests:** `pytest --doctest-modules t3toolbox`, 342 passed.
- **The slow tier** (serial):
  - `test_sampling_uniform.py`: 29 passed, 15,719 subtests (§4);
  - `test_oracle_sweep.py` and `backend/test_uniform_curvature.py`: **52 passed, 13,076 subtests** (23:38). These
    are part T's slow-tier counts exactly; the two warnings are adam on a manifold.
- **Not rerun by me:** the pages, the quickstart, the examples and Sphinx `-W`. Part S changes no page and no
  example. The closer's run of them is green (Sphinx 0 warnings), and my reading of the docstrings found no role to
  a missing name.

## 10. What I ran, and what is left running

What I ran, one heavy run at a time:
- R2, the suite with the witness (39:23);
- D2, the dual run (41:29);
- the 12 jax nodes with jax replay (6:31);
- the slow tier, all three files, serially;
- the module doctests;
- the builder's 25 mutants and my 18, on a copy (removed afterwards);
- on the floor, the files and the program size;
- the program size on t3toolbox;
- the preparation's tools: the junk matrix, the values, the refusals, the released rows (identical on both trees),
  the verdicts, the gradient.

Records are in `scratchpad/k5_reviewer3/runs/` and `out/`. My tools are in `k5/reviewer_tools/r3_*`. **Nothing is
left running.** The working tree is as I found it, apart from this file, `k5/REVIEWER3_PLAN.md`, my tools and my
carryover section.
