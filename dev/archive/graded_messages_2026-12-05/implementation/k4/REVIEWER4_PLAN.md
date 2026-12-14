# K4 part T: the fourth reviewer's plan (2026-12-03)

Reviewer 4 of K4 (Claude). Part under review: part T, the tests converted to K4's call forms on part A's library
(`HEAD` b5be7453 + 59bb7b11), 15 step scripts `k4/steps/stepT_*.py`. Scratch: `scratchpad/k4_reviewer4/` (`base/` =
`git archive HEAD`; `T/` = `remake.sh` with the 15 T steps from `HEAD`: `t3toolbox/` identical to base, `tests/` 18
files changed, 1,029 diff lines, `out/partT.diff`; `rec/` witness records; `V*/` the witness's validation variants).

**Traced in the library (read at `HEAD`):** `PackedVectors` (`__post_init__`, `validate`, `pack`, `unpack`,
`allclose`, `corewise_equal`), `_given_where_packed`, `_real_slots`, `_require_packed`, `_accept_packed`,
`_check_sample`; `UniformTuckerTensorTrain.apply`, `.probe` (wraps the result only for a `PackedVectors` in),
`.probe_corewise_transpose` → `ut3_sampling.ut3_probe` (unpacks on the way out for a ragged sample) → the engine
`sampling_variables` (the uniform branch: `_uniform_index`, `pack_if_ragged` of the sample, of a probe `y` and full
weight, `_check_stacks`' packed `d`/`N` check, the masking on entry and exit); `UT3Tangent.probe_transpose`;
`fitting.prepare_batch` (part A: the packed frontend branch E3/E4/check/`.data`; the ragged and backend branch,
`pack_batch(batch, x.N)` for a uniform point), the frontend batch's `pack` (→ `pack_batch(self.data, N)`),
`LocalModel.residual`/`jacobian`/`batch` (the backend's objects, unwrapped in part A), `local_model` (frame check
before `prepare_batch`), the translation `_translates`/`_translate`; `data_preparation.ut3_unscale_coordinates`; the
backend batch's fields; the harnesses `_fits.py` (`frontend_batch`, `old_model`), `_derivative_data.py`, the sweeps'
`build_model`, `build_exact_model`, `o1_uniform`.

## 1. The bar, and how each part of it is checked

| | check | tool | runs |
|---|---|---|---|
| (a) | every node present and green, the same subtest labels | `k3/.../r2_tally.py R0.log R1.log` | R0, R1 below |
| (b) | the values on the real modes, node by node | **`r4_witness.py compare R0 R1`** | R0, R1 |
| (c) | the diff unit by unit: no assertion, case, label, exception type or regex lost; comparisons not weaker | **`r4_astdiff.py base T`** + reading every OTHER unit (29 on the scratch build) and `out/partT.diff` whole | static |
| (d) | the mutants on the identical library: no lost kill on a path part R keeps | **`r4_mutants.py run base T SCR --reach R0,R1 -n 2`**, `compare` | 15 mutants x 2 |
| (e) | the 10 left nodes rightly left; nothing left unlisted | **`r4_witness.py forms R1 --left ...`** (the uniform methods given ragged / bare forms and `prepare_batch` given a backend or ragged-on-uniform batch, by test code, not the translation); the shim on the whole suite if the orchestrator wants it; each left node read | R1 |
| (f) | the harness: backend tests stay backend; no frontend-built thing compared with itself | reading `_fits.frontend_batch` and its 30-odd call sites; the witness's `prepare-out` (the backend batch handed over equal to what part A's frontend built) | R0, R1 |
| (g) | the slow tier | the two slow nodes that reach converted lines, with the witness, A and T, serially | S0, S1 |

**Runs, in order, one at a time, after the handover** (`-n 2`, detached, `R4W_SEED=1` both sides):
1. **R0**: `base/` (part A's tests), the whole suite `-v` with `-p r4_witness` (about 35 to 40 min).
2. **R1**: the working tree's `tests/` at the handover (copied to `T/`, its md5 recorded; library = `HEAD`'s).
3. Static and record work while each runs: tally, compare, forms, AST reading.
4. Mutants with `--reach R0,R1` (per mutant only the nodes that reach its site; `test_dispatch`, `test_oracle_sweep`
   dropped: jit, values traced; 5 min of sweep per run).
5. Slow: `T3TOOLBOX_SLOW_TESTS=1`, serially, on A and T with the witness:
   `tests/test_oracle_sweep.py::TestExactHessianOracleSweep::test_seeds_layouts_and_order_three_slow` (it alone runs
   `sweep_exact.build_exact_model`'s converted line with `W = (3, 4)` and order 3). The rest of the slow tier reaches
   no converted line (`sweep_optimizers` uses the old call form, unchanged by T; `test_uniform_curvature`'s slow
   tests use `_fits.uniform` and the ragged `dd.forward`); it is part R's gate (the translation changes there).

## 2. The witness: how it compares on the real modes (`k4/reviewer_tools/r4_witness.py`)

One rule: a per-mode object is read as the packed array the engine works on (a `PackedVectors` by `.array`; a
ragged one packed with `packing.pack_vectors(v, N, len_P)` at the object's `N`, which is exactly the engine's
`pack_if_ragged`; a bare array as it is), then its padding zeroed by the mode sizes (`masked`), with the unmasked
array hashed beside it (`raw`). An index: one int64 `(d,)+W` array. A probe-type result of a uniform method: its d
real modes (unpacked, or sliced from a bare array). Sites: the engine (in, raw in, out, the frame, the rest of its
arguments), the 19 uniform methods (in, raw in, out), `prepare_batch`'s return (the backend batch), the unscale
function, the oracle's `query`, the dense reference. A node is SAME, PADDING-ONLY (masked equal, a raw site differs:
read each), or DIFFER. It also records the forms (who handed what to which method, `via` test / translation / lib)
and every exception the engine, `prepare_batch`, `_require_packed` and the unscale function raise (M3: an
`assertRaises(ValueError)` answered by U4/U5/E3/E4 rather than its subject shows here).

**Validated** (scratch `rec/`): 11 nodes of 7 files (uniform probe/apply/entries, transposes, the corewise transpose,
the method-equals-backend table, a PACK node, a CALL-B `_pair` node of `test_fitting` (912 hashes), unscale, two jit
nodes): **base vs T SAME on all**; four deliberately wrong conversions of `test_apply_and_probe` /
`test_same_frame_guard` that still pass: other samples (×1.5): DIFFER; another `W` ((3,) for (4,)): DIFFER; junk in
the PackedVectors' padding: PADDING-ONLY (masked equal, `engine-in-raw`, `method-in-raw` differ); the batch's `y`
doubled: DIFFER. The masked node `test_an_integer_order_raises_a_type_error` is DIFFER by design (base: refused before
the engine; T: reaches the engine's order check, recorded as `raised sampling_variables TypeError order is the jet
shape`).

**Found while validating: unseeded tests.** `test_fitting::TestUniformLayerLocalModel::test_same_frame_guard` draws
its points from the global RNG; its values depended on which tests ran before it in the process (two runs of the same
tests, other node sets: DIFFER). Under xdist that is scheduling. The witness seeds numpy's and Python's global RNGs
from the node id before each test (a test's own seed still overrides); both runs must use it. (Not a finding against
part T: the tree's "per-test seeded" holds for most classes, not this one; noted for the maintainer's backlog.)

**Limits, stated:** the witness sees what the library computes, not what the test asserts: a conversion that compares
`.array` (padding included) where real modes were compared is (c)'s, by reading. jit nodes trace: their values are
'traced' on both sides (`test_dispatch`'s five CALL-U nodes compare by forms, by the AST, and by the eager twin calls
in the same files). `test_jax_absent`'s subprocesses are out of reach: read by hand.

## 3. Mutants (`k4/reviewer_tools/r4_mutants.py`, run by K3's `r5_mutants.py`; all 15 FOUND on `HEAD`)

- **common** (both forms reach; a lost kill is a finding): a uniform method passing `ww`'s array as `c`
  (`UniformTuckerTensorTrain.probe_corewise_transpose`, `UT3Tangent.probe_transpose`); the engine's packed `N` check
  dropped (it also tests the M3 rule: a test of the engine's check now answered by U5 would lose it); the engine's
  sample reversed on its last lead axis (a conversion shrinking `W` loses it); the engine's masking of `w` dropped (a
  garbage-padded sample made clean loses it); `ut3_probe`'s result off by 1e-7; the unscale's scales reversed by mode.
- **new** (T gains kills): `_accept_packed` not checking the sizes; `pack` padding with 7; `unpack` one width too
  wide; the frontend batch's `pack` ignoring `N`; `prepare_batch` not checking a packed batch; `probe` wrapping its
  result with `N` for every mode.
- **removed** (T expected to lose kills; each lost node read): `prepare_batch` packing a ragged batch at `None`; the
  mirror's way out (`ut3_probe` unpacking with the wrong sizes). Validated: the runner on 2 nodes x 3 mutants, A vs T:
  common equal, new gained 2, removed lost 1, as classified.

## 4. Questions from reading the scripts and the diff (to settle in the review)

1. **(e) a node the left list misses: the O2 sweep.** `tests/oracle_sweeps/sweep_models.py:161` reads
   `model.jacobian(p)` of a uniform probe model as a bare packed array (`np.asarray(Jp_lib)`, then `Jp_lib[i]`). Part R
   wraps it as a `PackedVectors` (note §3.8; the prototype did, `proto_edit.py:165-168`), so
   `test_oracle_sweep.py::TestO2ModelOracleSweep::test_full_sweep` turns red there. The shim does not model the
   wrapping (its docstring says so), so the run that made the list could not see it; the note's §7.1 names "the
   `LocalModel` residual/jacobian readers" as part R's. It cannot be converted on part A's library (the reader gets a
   bare array there), so it belongs on the list with that reason. The other readers of `residual`/`jacobian` in the
   suite are ragged (`test_fitting` `_setup`: `GEOMS` ragged; `test_dispatch:1599`; `test_optimizers_frontend:1295`).
   Checked: `np.asarray` of a `PackedVectors` is a 0-d object array, so `Jp_lib[i]` raises `IndexError`, which the
   sweep records as a failure (`sweep_models.py:239-240`) and `test_full_sweep` asserts none. To confirm by a run of
   that node with the wrapping patched in.
2. **The left list covers the 117, not the suite.** The shim ran on the 13 changed files, the sweeps' 3 nodes and six
   harness users; `test_packed_frontend.py` (part A's interim tests) and every other file were not run under it. The
   witness's `forms` on R1 covers the whole suite for direct calls.
3. **`test_dispatch`'s five CALL-U jit nodes now pack outside the trace.** Before, the ragged members were the jit
   arguments, so the frontend's auto-pack (and `ut3_probe`'s way out) ran under the trace; now a `PackedVectors` is the
   argument and the trace sees one packed array. Part R deletes that frontend path, so nothing of R's is lost; the
   backend's ragged-under-jit path (K5's) is covered elsewhere (`test_dispatch.py:883` packs under jit; R1's forms
   will show whether any node still traces the engine with a ragged uniform sample).
4. **`test_frontend_sampling::test_the_uniform_classes`:** its `ragged` and `packed` cases now both hand a
   `PackedVectors` of the same array (one made by `pack`, one by wrapping); the assertion count fell 3 to 2 (two
   branch-specific type checks became one). The cases keep their labels and differ only in how the object was made:
   no subject lost that part R keeps, but the label `sample='ragged'` no longer describes the call. Minor.
5. **`test_optimizers_frontend::TestReview4aChecks::test_frame_on_a_corewise_geometry_raises_structurally`** (unchanged by T) hands a
   uniform corewise point a ragged frontend batch; it stays green after R only because `local_model` checks `frame=`
   before the batch. Not a weakening; worth a line in the list or a conversion.
6. Every `assertRaises(ValueError)` in a converted unit: the witness's `raised` records name the check that answered
   (the M3 rule); `r2_masked_scan.py --all` as the static cross-check.

## 5. Part R, a first look: what I would check

The 219 refusal rows (`k4_refusals.py`) on R's tree; each of the 10 (11 with question 1) left nodes against the
rewrite the list promises; R1's forms rerun on R's tree (no old form reaches a uniform method or `prepare_batch` but
the refusal rows); `_accept_packed`, `_check_sample`, `_as_index`, `_is_packed` gone; the integer-`order` row
(`ux.probe(ragged, 2)`, part A's minor 8); `_NoDrawBatch` a type of its own; the `LocalModel` wrapping with the O2
sweep's reader; the translation's pins (`r2_old_pins.py` against `r2_pins_v265.npz`: only adam's three rows differ);
the note's §5.3 mutants of R's code (E1, E2, the residual wrapping, the translation's `N`, `_require_index_array`
accepting a tuple); the witness's values, R's tests against T's on R's library, SAME on every node R does not change;
prose §4 to §6 and the 10 module doctests; the slow tier (the translation feeds `sweep_optimizers`' full matrix).
