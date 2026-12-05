# K5 part S: progress (the part S implementer, 2026-12-03)

Scripts on a scratch copy only; nothing on the working tree. Base: `HEAD` (library and tests K4's `614676f9`).
Scratch `scratchpad/k5_partS_build/`: `base` (`git archive HEAD`), `tree` (`TREE=... k5/steps/remake.sh S1 ...`),
`run.sh TREE LOG ARGS` (pytest there, `python -B`), `logs/` (`battery_base.npz` = `battery.py save` on the base).
Build notes: `../K5_partS_BUILD_NOTES.md`.

**Steps, in order:** `S1 S2 S3_tests` (after part T's `T_*` steps, or alone on `HEAD`).

| step | state | light runs on the copy |
|---|---|---|
| S1 the selection | built | battery vs base: 1,384 arrays, 1,336 bitwise, 48 signed zeros, 0 rounding, 0 differ; `battery.py junk`: 5,056 runs, 0 not finite or not bitwise the clean run; `cast.py`: `f` float32, finite, equal to the clean; `test_sampling_uniform`, `test_data_preparation`, `test_uniform_probing`, `backend/test_uniform_fitting` + module doctests of `sampling_variables`, `data_preparation`, `jets`, `fitting`, `sampling_steps`: 132 passed, 3,200 subtests (two tests of `test_data_preparation` converted: build notes S-1) |
| S2 the single operations, the shape reads | built | battery vs base (S1 S2): 1,384 arrays, 1,320 bitwise, 48 signed zeros (asserted: only where both values are zero), 16 rounding, 0 differ; the rounding keys exactly the probe kind's `f` (8) and `Jp_norm_sq` (8), worst 3.81e-16 (`scratchpad/.../rounding_keys.py`); gate `--d 3 5 8`: 0 of 16 grow, optimized and jaxpr (recursive) counts (`logs/gate_S2*.txt`), the note's §2.4 prototype numbers but entries `w` 21 / 16 (the exit selection of S-4); junk matrix 5,056 runs, 0 bad; `cast.py` finite and equal; `test_sampling_uniform`, `test_data_preparation`, `test_uniform_probing`, `backend/test_uniform_fitting`, `test_engine_data_space`, `test_sampling_apply`, `test_sampling_graph`, `test_ragged_sequences`, `test_frontend_sampling` + the five modules' doctests: 219 passed, 9,393 subtests |
| S3 the tests | built | on S1 S2 S3: `test_sampling_uniform`, `test_data_preparation`, the two new `test_dispatch` classes: 54 passed, 2 skipped (the slow tier), 5,550 subtests; the same set on the base library + S3 only: every new test fails where it tests S (`logs/S3_on_base.log`: the hostile covering design 2,568 subtests, the `'w'` echo 72 + 2, each input alone 45 of 47 (Vc on apply and entries is read by nothing), every input at once 27, held 3, the cast, the gate 16, the gradient 2, unscale 28). **On part T's 20 steps + S1 S2 S3** (`tree_T`): `test_sampling_uniform`, `test_data_preparation`, `test_uniform_probing`, `backend/test_uniform_fitting`, `backend/test_uniform_curvature` (no slow tier), the two dispatch classes + the five modules' doctests: 190 passed, 4 skipped, 6,270 subtests. Mutants (`k5/mutants_S.py`, record `mutants_S_record.txt`): 25 of 25 killed, M5 for each of the 12 inputs alone by `TestJunkIsNeverRead::test_each_input_alone`; M2 (the selection moved after the cast) is equal in values (the selection discards the `inf` the cast makes) and is killed by `TestTheCast`'s check that nothing overflows in a cast |

**The closer (2026-12-03 evening; build notes §4).** Steps fixed: `stepS3_tests.py` (C-1: decision 148's red node,
`_read_setting`'s `C` passed by position), `stepS1.py` (C-2: `_masked` reads its masks as host bool; a 0/1 float mask
ran before and raised numpy's `TypeError` under `&`), `stepS2.py` (C-3: `_core_shapes` reads a tuple or list core by
core on either layout; a ragged direction on a uniform frame had met numpy's message in place of the engine's).
`mutants_S.py`: M8 added; KILLED only by a failure. On part T's final tree + S (scratch `k5_partS_close/tree`): 27
of the 28 test files that name the engine green, each alone; `test_dispatch.py` whole NOT run on the final tree
(started twice, stopped both times at 4 GB with the reviewer's `-n 2` suite on the machine and 1 GB free; its two
part S classes: 2 passed, 18 subtests; the rest of the file is part T's, unchanged by S, and runs in job 2's suite);
module doctests 34 passed; the battery 1,320 / 48 / 16 (exactly probe `f`, `Jp_norm_sq`) / 0; the oracle and twins
battery 355 / 0 / 25 (exactly probe `f`, `f_resolution`, `Jp_norm_sq`) / 0; junk 5,056 runs clean; `cast.py` finite and
equal; gate 0 of 16 grow at `d = 3, 5, 8`, both counts; mutants 26 of 26 killed by failures (`mutants_S_record.txt`,
last block); released rows identical; part R's five steps still apply on the fixed S.

**Job 2 (the closer, 2026-12-04): part S on the working tree** (from `31bd509d` by `S1 S2 S3_tests`; `remake.sh`
reproduces it). Suite `-v -n 2`: 2,006 passed, 7 skipped, 1 xfailed, 95,078 subtests, 0 failed; tally against part T:
14 nodes differ, all part S's (12 new, the `'w'` echo +72, +2). Gate without its suite: all PASS, Sphinx `-W` 0 lines;
the 7 uniform-using examples identical to part T's but times. Slow tier (three files): 29 / 15,719; 7 / 12,790; 45 /
286. Floor: the four changed files and the doctests green, the program-size gate flat on jax 0.4.30. Evidence:
`K5_partS_HANDOVER.md` §3, `k5/partS_evidence_record.txt`. Nothing left running.
