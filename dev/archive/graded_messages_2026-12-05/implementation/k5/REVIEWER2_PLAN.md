# K5 build reviews: the second reviewer's plan (Claude, 2026-12-03)

Part T first, then part S as far as my context goes. Scratch: `scratchpad/k5_reviewer2/` (`base/` = `git archive HEAD`,
the library and tests before K5; `proto2/` = `remake_proto.sh DIR r2`; `T/` = the part T steps as of my preparation;
`out/` the tools' records; `wit/` the witness validation; `val/` its hand conversions; `mutval/` the runner's check).
Tools: `k5/reviewer_tools/r2_*` (mine) beside the predecessor's `k5_*`. All runs `python -B`, the t3toolbox env,
`PYTHONPATH=<tree>:k5/reviewer_tools`.

## Part T: no test weakened, on the unchanged library

**First, before reading the handover** (one heavy run at a time, detached, waited on by PID or file):

1. **R0**: the base's suite, `-v -n 2 -p r2_witness -p k5_ragged_witness` (`R4W=runs/R0`, `K5W=runs/K0`) on `base/`.
2. **R1**: the same on part T's tree (remade by `k5/steps/remake.sh` from `HEAD`, checked identical to the working
   tree's `tests/`, library diff empty). About 35 to 40 minutes each.

Then, while nothing else runs:

| check | tool | the bar |
|---|---|---|
| reproduction | `remake.sh` + `diff -r` | the working tree's `tests/` exactly; `git diff HEAD -- t3toolbox docs examples` empty |
| witness and plugins change no outcome | `k3/.../r2_tally.py` R0 against `k4/partR_records/partR_final_suite_v.log.gz` | all SAME |
| the tally | `r2_tally.py` R0 against R1, by node and subtest label | SAME, but the new `TestKpAtTTSlack` nodes (NEW) and anything the handover names, each read |
| values on the real modes | `r2_witness.py compare R0 R1` | SAME on every common node; PADDING-ONLY and DIFFER each read; the RAISED sets unchanged (a converted `assertRaises` answered by the packer put in front of its subject is the masked-subject case) |
| what is left for S and R | `r2_left.py K1 R1 --tree T --left <R's list>` | every node still handing the uniform backend a ragged object, a packed batch to `pack_batch`, ragged scales, or calling a deleted name on its own line is on the note's part R list (15 nodes, §5.2); none UNLISTED; LISTED-NOT-SEEN explained (subjects that are words or types). The aliases the witness cannot see (`uo.pack_vectors`) by `k5_scan.py T --detail`, section A |
| the AST | `r2_astdiff.py base T` | EQUAL or MECHANICAL; every OTHER unit read both sides, its assertion / subTest / case / exception counts unchanged |
| comparisons after conversion | reading every OTHER unit and every `unpack_vectors` / `pack_vectors` the diff adds | a packed result compared on its real modes against the same reference as before (never its padding against something, never a thing with itself); `unpack_vectors` at the object's mode sizes (`x[2]`, `frame[4]`, the case's shape), `pack_vectors` at the frame's `N` with `len_P = len(order)` for input jets |
| mutants | `r2_mutants.py run base T SCR --reach R0,R1 -n 2`, then `compare` | no kill lost on a `common` path; the `removed` losses each read (they are the conversions) |
| `TestKpAtTTSlack` apply and entries | the nodes; a scratch check that each control's removal leaves junk in the slots it unmasks (the directions' values in the frame's padding exist at the case built), and that the failure is `the padding is not zero`, not the real block | apply: both controls; entries: the first only, the docstring saying why |
| outside the suite | `test_jax_absent`'s subprocess script read by hand; `test_dispatch`'s jit nodes by their eager calls and forms (traced values hash as `traced`) | the same calls |

**The witness on the uniform backend's paths** (`r2_witness.py`, over K4's `r5_witness`/`r4_witness`): the engine
(inputs normalized to the packed array on the real modes, raw beside; outputs; the rest), **the 19 backend twins**
(`twin-in` with `ww` and a probe `c` normalized at the point's or frame's `N`, an index as one int64 array; `twin-out`
with a probe-type result read as its real modes), **`unpack-out`** as a set (a converted test must unpack where the
twin's mirror did, at the same sizes), **`pack_batch-out`** as a set, `ut3_unscale_coordinates`, `query`, the dense
reference; raises recorded also at the twins, `pack_vectors`, `unpack_vectors`, `pack_index`, `pack_batch`; the
`pack_batch` forms (a member already packed, B1). **Validated** (`r2_validate.py`, six hand conversions of
`test_sampling_functions::TestTheUniformTwins::test_the_point_twins` on the base library): mechanical SAME; other
samples DIFFER; another `W` DIFFER; the probe result compared packed with its padding DIFFER (`unpack-out` only);
junk in the packed sample's padding PADDING-ONLY (the raw sites only); unpacked one width too wide DIFFER. With
`-p k5_ragged_witness` beside it, the ragged witness's caller now skips the value witness's frames.

**Mutants of part T** (`r2_mutants.py list base`: 14 FOUND): common: a twin passing `sum_over_samples=True`; a twin
scaling its held `c`; the engine's packed `N` check dropped; the sample's `W` reversed; the sample not masked on
entry; the transposes' and Hessians' output not masked on exit; `utv`'s re-mask dropped; `pack_vectors` padding with
0.5; `unpack_vectors` one width too many; the unscale scales reversed; `pack_batch`'s `N=None` one too wide.
Removed (expected losses): the engine packing a ragged jet sample with `len_P = 0`; the mirror unpacking one short;
the engine's packing of a ragged `y` perturbed. Runner checked on one node: kills kept, the mirror's lost as designed.
Not killed there by finite junk: the sample's entry mask (the store `D` is masked on `N`, so the sample's padding meets
zeros); it matters only for `inf` / `nan`, which is part S's.

## Part S: values the same, junk cannot reach an output, the program does not grow

**First:** the suite of the built tree `-v -n 2` with `r2_witness` (values against R1, node by node: SAME but the
listed rounding keys and the new nodes).

| check | tool | the bar |
|---|---|---|
| junk | `k5_junk_matrix.py` on the built tree | every block 100% clean; cast only D2's four `'w'` rows |
| values | `k5_values.py record`, `compare` with `records_b7f54141/values_b7f54141.npz` | bitwise or signed zeros only, rounding only in `f` (engine probe), `query`'s `f` and `f_resolution` (and `Jp_norm_sq` if it moves), at about 1e-16 |
| the covering design | `test_sampling_uniform.py` as built (finite and hostile), and with `GARBAGE` set to `inf` and `nan` by `sed` in a copy | green; the slow tier's four values |
| jit, float32, grad, the cast | a script of mine on the built tree: `jit` of the engine with junk, a float32 frame with float64 data with `1e200` in the padding, `jax.grad` of `f` in `y` and the full weight with `inf` in their padding | finite, bitwise the zero-padded call, the gradient's padding exactly 0 |
| the program size | `k5_program_size.py --ds 3,5,8` and the built `TestTheProgramIsTheSameInD`, both counts; on `t3toolbox` and on the floor (`tttt`) | no count grows in `d` |
| the diff as code | reading `sampling_variables`, `sampling_steps`, `data_preparation` | every input selected before the cast, with the right family and the zero of its own dtype on its own module; no boolean indexing; masks `np` (host), never `xnp`; the `'w'` echo selected; the single-operation steps against the dense reference at sizes that coincide (`d = n + 1`, `W` and `K` of size `d`) and that differ |
| mutants | M1 to M9 of the note, plus mine: the selection dropped for one input (each family once), a selection after the cast, a wrong family (`down` for `up`), an output not selected on exit, the block weight on the wrong axis in a single-operation step | each killed by the test the note names |
| `TestKpAtTTSlack` | the controls with finite junk | still bite |

## What I would question, reading the design fresh

1. **The ragged rows of `test_sampling_functions`' twin tests** (`samples()` yields `'ragged'` and `'packed'`
   subtests; the ragged rows' subject is the mirror K5 removes). Converting them in T makes them duplicates of the
   packed rows; dropping them changes the labels. Either is defensible, but the tally must show which, and the
   handover must say it.
2. **The program-size tool's `W` column grows on the prototype too** (W = 3 against 7: 6 to 21 instructions on 15
   of 19 paths). The gate is about `d` only and holds (0 of 19 grow in `d`; today 10 do), so this is not a finding;
   a gate test that compares `W` would be.
3. **The sample's entry selection is invisible to finite junk** (the store's `N` mask already zeroes the products):
   the only test of M5 is the hostile one. Part S's `inf` rows must cover the sample alone, everything else clean.
