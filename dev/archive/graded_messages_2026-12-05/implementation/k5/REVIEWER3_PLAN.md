# K5 part S: the third reviewer's plan (Claude, 2026-12-04)

Part S's build review (then part R's as far as my context goes). Scratch: `scratchpad/k5_reviewer3/` (`T/` =
`git archive HEAD`, part T's commit `31bd509d`; `S/` = `BASE=HEAD remake.sh S1 S2 S3_tests`, checked identical to the
working tree's `t3toolbox/` and `tests/` at 2026-12-03 23:55; `Tpkg/t3toolbox_T` = `T`'s library renamed by
`r3_mkT.sh`; `out/` the records; `runs/` the long runs). Every run `python -B`, the t3toolbox env,
`PYTHONPATH=<tree>:k5/reviewer_tools`. Reference for "nothing moved": `scratchpad/k5_reviewer2/runs/R1.gw*` (part T's
suite with `r2_witness`) and `k5/reviewer_tools/r2_R1_partT_suite_v.log.gz`.

## When the handover comes: the order (one heavy run at a time, detached, waited on by PID or file)

1. **Start at once** (before reading): remake `S2/` from the handover's base, `diff -r` against the working tree;
   remake `Tpkg` from part T's commit; then **R2: the suite `-v -n 2 -p r2_witness`** on `S2/` (`R4W=runs/R2`), as R1
   was run (about 40 min).
2. **D2: the dual-engine run** (`r3_dual.py`, `R3D=runs/D2`, `R3D_T=Tpkg`) on the test files that reach the engine or
   `ut3_unscale_coordinates`, `-n 2` (separate from R2: two libraries per worker beside the suite's 10 GB peak is too
   tight on 13 GB).
3. The gate without its suite (`run_gate.sh --detach -l ... doctest-modules doctest-quickstart doctest-pages examples
   sphinx`), on the working tree.
4. **The slow tier, serially, with `tests/test_sampling_uniform.py` added** (see "questions" 1), and the slow tier as
   `run_gate.sh slow` defines it.
5. The floor (`tttt`): the changed test files, `TestTheProgramIsTheSameInD`, `k5_program_size.py --ds 3,5,8`.
6. Mutants: the builder's `k5/mutants_S.py` (rerun on a copy of `S2/`), mine `r3_mutants.py`, K5r2's `r2_mutants.py`
   (no kill lost on a kept path).
7. While they run: the static checks and the diff read as code.

## The three bars, each with its check

| bar | check | tool | pass |
|---|---|---|---|
| (1) nothing moved that the design does not name | tally by node and subtest label | `k3/.../r2_tally.py` R1 log vs R2 log | SAME, new nodes only (S3's) |
| | values on the real modes, node by node | `r2_witness.py compare R1 R2` | SAME, or DIFFER only on nodes whose every engine call D2 classes BIT/SZ/RND-in-listed-keys/ZEROED-of-junk (downstream of a listed rounding key) |
| | the engine and unscale, call by call, on the suite's own inputs | `r3_dual.py report runs/D2` | no S-RAISE-ONLY, T-RAISE-ONLY, RAISE-DIFF, DIFF; RND only in the uniform probe's `f`, `Jp_norm_sq`; ragged calls BIT only; ZEROED only for `'w'`, junk inputs, unscale |
| | values record | `k5_values.py` S vs `records_b7f54141/values_b7f54141.npz` | 530 / 12 SZ / 8 RND (`f`, query `f`, `f_resolution`) / 0 |
| | no verdict, no message | `k5_refusals.py` both trees; `r3_verdicts.py` (195 malformed calls, both trees) | identical but the known transients, each listed |
| (2) junk reaches no output | the junk matrix | `k5_junk_matrix.py` | every block clean; cast: the four `'w'` rows (S-4: the echo keeps its dtype) |
| | the covering design hostile, and `inf` / `nan` alone | the built tests; `GARBAGE` sed in a copy | green |
| | each input alone | read `TestJunkIsNeverRead::test_each_input_alone`: 12 inputs × kinds × calls | what it says |
| | jit, float32, grad | `r3_grad.py` (17 inputs × inf/-inf/nan/1e30) plain, `--jit`, `--f32` | finite, padding exactly 0, real block bitwise the zero-padded gradient |
| (3) the program does not grow with `d` | the gate | `k5_program_size.py --ds 3,5,8`; `TestTheProgramIsTheSameInD`, both envs | no count grows; the test fails on part T's library (S3's tests on `T/`) |

## The diff read as code

Every input selected before the dtype count and the cast, by its own table entry, a zero of its own dtype on its own
module (`_masked`, `data_preparation._selected`); no boolean indexing; masks host `np` (`np.asarray(..., bool)`, `&`,
reshape), never `xnp`; every output selected on exit (`_mask_variable`, `'w'` included); the single operations
(`_modes`' `lead`, `_weighted_sum`'s axes, the flip after `lead`, `r_block_sumsq`'s axes, the one-hot comparison)
against the dense reference at coinciding and differing sizes (`TestAgainstTheDenseReference`); the shape reads
(`_read_setting`, `_read_K`, `_check_stacks`, `_core_shapes`, `_data_space_arrays`) against today's per slice; the
lines part S leaves byte for byte (`git diff` hunks only where the design says).

## Mutants of my own (`r3_mutants.py`; X = expected kill, Q = a question)

Q1 the exit selection only for `'w'` (equivalent by the note's induction? then no test can pin the exit); X2-X5 a
wrong family or part (U with down, H with up, R's lo/hi swapped, D_dot without N); X6 the held `r` alone not selected;
X7-X8 the block table on the wrong axis / mode 0's row for all; X9-X10 the flip on the mode axis / no flip when packed;
X11 `r_block_sumsq` one axis too many; X12 rL/rR read off the other store; X13-X14 the shape reads slice by slice
again (the gate's traced count); X15 unscale's TT mask lo/hi swapped; X16 the one-hot in bool; Q17 C-2 undone (is the
float-mask repair pinned?); Q18 C-3 undone (is the ragged-direction message pinned?). Plus the builder's 26.

## Questions found while preparing (to confirm on the built tree)

1. **The slow tier's junk rows are outside the release gate's command.** `test_sampling_uniform.py`'s two
   `skipUnless(SLOW)` nodes say "required at release", but `run_gate.sh slow` and `CLAUDE.md`'s release command run
   only `test_oracle_sweep.py` and `backend/test_uniform_curvature.py`.
2. **More message changes of the C-3 / E16 kind** (`r3_verdicts.py`): a 0-d array or a Python float as the sample, a
   0-d held `Jp`, a 0-d `V`, `D_dot` or `Vc`: Python's `TypeError` / numpy's `IndexError` before, the engine's own
   `ValueError` now (a better message, the layer's rule; but part R's reader refuses only sequences, so for a 0-d
   array the change is not transient).
3. **New refusals in `ut3_unscale_coordinates`:** masks of the wrong width, or a TT supercore of the wrong rank, ran
   before (masks unread, the TT supercore returned as given) and now raise numpy's broadcast `ValueError`
   (structurally invalid objects: a hard error is the house rule; the words are numpy's). A TT supercore given as a
   tuple now comes back as an array; 0.5-valued masks (outside the bool contract) now select.
4. **Under jax, the tree before's product masking does not leak junk of the stores** (`r3_grad.py` on part T's tree:
   `inf` / `nan` in the padding of D, U, L, R, B, G, V, H, Vc, D_dot, L_dot or a held variable gives a finite `f` and
   gradient eagerly on jax, but `nan` on numpy; only w, y and the full weight leak on jax). So a jax-only hostile test
   of the stores would pass on the tree before: the hostile tests that pin the selection must be numpy (part S's are;
   `TestTheGradientThroughTheSelection` rightly takes `y` and the full weight).

## Measured while preparing (scratch copies; nothing heavy)

- Inherited tools reproduce: junk matrix part T 150/148/292/28/3/0 clean, part S every block clean but the four cast
  `'w'` rows; values part S vs part T 530 / 12 SZ / 8 RND (exactly probe `f`, query `f`, `f_resolution`); part T
  bitwise the b7f54141 record; refusals 11 of 65 on both, one row's words differ (E16, the known transient); released
  rows identical.
- `r3_grad.py` on part S: 17 inputs x 4 junk values, plain, `--jit`, `--f32`, `--f32 --jit`: 0 bad cells; part T 13.
- The gate's permanent test with part S's `test_dispatch.py` on part T's library: 16 of 16 subtests fail (and the
  gradient test's 2); on part S green.
- `r3_dual.py` validated: on part S with mutant X8 it reports DIFF in `f`, `g`, `Jp_norm_sq`.
