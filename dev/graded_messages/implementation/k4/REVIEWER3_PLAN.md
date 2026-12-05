# K4, third reviewer: plan for part A's build review

Reviewer 3 of K4 (Claude), 2026-12-03, on `k4-wip` (base HEAD `f350add3`; library and tests = K3's `13439805`, and
`git diff 2b4965ae HEAD -- t3toolbox tests` is empty, so R0's records stand for today's base). Oriented on `K_BRIEF.md`,
`BRIEF.md` (rules, the reviewer's job), `CLAUDE.md`, the plan §1, §4.1, §4.3, §4.4, §7 K4, §8, the carryover (K3's last
sections, K4's), the design reviews r2 §6 and r3, the note rev. 4 (§0, §1, §3, §5, §7, §8), the prose (§0 to §3, §4's
preamble, §4.5 to §4.7), decisions 116 to 126, the prenotes, `REVIEWER2_PLAN.md`, `K3_partA_REVIEW_r1.md`.

**Traced at the base:** `TuckerTensorTrain.probe` → `packing.check_vectors` → `probing.t3_probe` →
`sampling_variables._require_layout` → the engine. `UniformTuckerTensorTrain`: `_check_sample`, the twelve sampling
methods (`_check_sample` / `t3._as_index`, then one `ut3_sampling` twin; `probe` mirroring the form), `unscale_coordinates`,
`allclose` (0-d, `xnp`), `corewise_equal` (a `bool`), the pytree. `fitting.py`: `_is_packed`, `prepare_batch`,
`local_model`, the import of the backend batch; `optimizers.py`: `_setup`, `_same_kind_and_order`, `_frontend_draw`,
the translation's batch; `backend/fitting.py`'s batch (constructor checks, `take` building the backend class by name);
the backend reads batches by duck typing only (no `isinstance` on the batch anywhere in `t3toolbox/backend`).

## 1. The bar: part A is additive, so nothing moved

| what | how | reference | expected |
|---|---|---|---|
| every base node present, green, same subtest labels | `k3/reviewer_tools/r2_tally.py BASE A_LOG --expect <the handover's converted nodes>` | `k3/partA_after_review_suite_v.log.gz` (13439805's run; validated: 1,952 SAME against `partA_final`) | SAME but the converted export-switch nodes (each read: is it the switch's class?) and NEW = `test_packed_frontend.py` |
| today's forms: same values, same result types | `k4_values_record.py record --form today` and `--form k4` on A, `diff` with the base's `--form today` | `out/val_base_today.npz` (= `records_2b4965ae/values_2b4965ae_today.npz`, 105 BITWISE) | 105 BITWISE, both forms |
| released rows | `k4_released_rows.py --json` on A; `r3_reldiff.py` | `out/rel_base.json` | same 73, changed 0; the PV rows ONLY-B (OK, and PV-widths RAISE) |
| the old call form | `r2_old_pins.py record` on A; `diff` with the base's and with `r2_pins_v265.npz` | `out/pins_base.npz` | A = base row for row (the translation is part R's); vs 2026.5.0 the base's known rows (adam 6.7e-4, decision 123; the P-2 mixed row still refused) |
| public surface | `r3_surface.py record` / `diff` | `out/surf_base.json` | ADDED `PackedVectors`; the top-level and `fitting` `LeastSquaresBatch` now the frontend class; nothing else changed; privates `_require_packed`, `_given_where_packed`, `_accept_packed`, `_read_kind_and_order` added, `_check_sample`, `_as_index`, `_is_packed` kept |
| import graph | `r3_surface.py imports BASE A` | | new edges `ut3 → backend.contractions` (and `fitting → backend.packing` if used); no new backend→frontend or ragged→uniform edge |
| scope, line by line | `r3_scope.py BASE A` (K3's `r4_scope` with part A's allowlist, written from the note's §1, §7.1 before the build) | | no UNNAMED; the entries methods, `LocalModel`, the translation, `tucker_tensor_train.py`, `manifold.py`, the backend but `fitting.py` untouched |

## 2. The order (long runs first, detached, one at a time, when the orchestrator gives me the machine)

1. **The suite on A's tree, `-v -n 2`** (about 35 min), detached, waited on by PID:
   `PYTHONPATH=$PWD python -B -m pytest tests/ -v -n 2 -p no:cacheprovider > r3_A_suite_v.log`; kept gzipped as
   `k4/reviewer_tools/r3_partA_suite_v.log.gz`. Its red list first (r3 review §3.1): every red node must be of the
   export-switch class; then the tally.
2. **The gate without its suite:** `run_gate.sh --detach -l <scratch>/gate doctest-modules doctest-quickstart
   doctest-pages examples sphinx`; then read the rendered pages of `PackedVectors` and both `LeastSquaresBatch` classes
   (no `nitpicky`: an unresolved name renders silently; the interim sentences in `uniform_manifold.py` write
   `:py:class:`PackedVectors``, a name that module does not define).
3. **Meanwhile, the static checks** (§1's table, but the suite) and the code read as code.
4. **Mutants** after the suite (`r3_mutants.py run`, one process): 16 of the class and the methods, plus the batch's and
   `prepare_batch`'s, refitted to the built text (marked REFIT). Each must be killed by the named class of
   `tests/test_packed_frontend.py`, not only by an old test.
5. The slow tier is the slice's end (note §7.2), unless the tally or the values show anything on the optimizers' path.

## 3. The new code read as code: my own checks, written before the build (`r3_partA.py`)

Sections P (edges: P1 to P7 and K1 to K5 words, widths 0, `d = 1`, `N` above every width, jet axes with a zero
coefficient written out, numpy / jax / mixed members, numpy-integer sizes, views on `unpack`, a new array on `pack`), J
(flatten, `tree_map`, `jit` one trace for the same sizes and a new one for others, the output's sizes, U4 under `jit`,
`grad` with a zero padding gradient, `vmap` whole object, `eval_shape`, pickle, copy), Q (`==`/`hash`, `allclose`
against the written-out norm test on both sides of the threshold with junk and another `N`, 0-d numpy and jax, under
`jit`, one verdict stacked, P8, P9; `corewise_equal` a `bool`, never raising), B (B0 to B13, `pack` with and without
`N` and S1's two batches, `unpack`'s laws against written-out members, `check`'s verdict = the backend's on the ragged
batch, `take` against the ragged take, `data_metric` against the formula with junk in `r`, `repr`, `jit`), U (today's
forms give today's types; a `PackedVectors` gives one exactly for probe-type outputs, zero padding, the dense / ragged
values; jets of differing jet sizes; `N = 8`; mixed `ww` / `c`; U4, U5, U6; the tangent's methods), E (`local_model`'s
`f` written out on a packed, a ragged frontend and a backend batch; E3, E4, E5; F5: a packed batch's structural error
raised by its `check`, before the engine; `newton_cg` with `val_batch`; `mc_sgd` draws).

**Validated:** on the prototype 81 rows ok, the rest explained (the prototype predates the prose's words, and the end
state refuses today's forms); on a snapshot of steps A1 + A2 (2026-12-03, 23:2x) 91 ok, 0 FAIL; **each of the 16
A-mutants is caught by these checks** (scratch `mut_vs_mine.py`). Plus `r2_fresh.py` (§A, §B; its §F is part R's) and
`k4_frontend_check.py --mode k4 --junk finite` (21 / 21 on the prototype), `k4_jit_cache.py --mode k4` (7 / 7).
`k4_refusals.py` on A: the P, K, B, E3 to E5, U4 to U6 rows PASS; U1 to U3, U7, I, E1, E2, T are part R's.

## 4. The texts (`r3_texts.py BASE A`)

§2, §3, §4.5 to §4.7 and §4.3's import pair word for word (the class doctest's line shortened under 120 columns is the
one deliberate difference); part R's texts absent; each of the 13 accepting methods keeps the base docstring plus exactly
one interim sentence of its kind (the noun checked); the entries methods, `LocalModel`, the translation, `_check_sample`,
`_as_index`, `_is_packed` keep the base's docstrings. **Then read whether each part-A text is true of A's tree.**
Prepared: the frontend batch's class docstring (prose §3) says every frontend entry "refuses the backend's" batch and
takes "a uniform point a packed batch": false in part A, which keeps both running (§7.1). `PackedVectors`' "This is the
form every per-mode object takes on the uniform frontend" is borderline in part A (today's forms still run).

## 5. The tests read as tests

Each oracle independent of the function under test (written-out arrays, the ragged layer, dense tensors; never `pack`
against `unpack` alone; never a uniform method against its own engine call); subtest labels builtins; exact words by the
regex before the first `;`; jit rows count traces, not timings. The converted nodes of the export switch: each one's
subject still reached (F14's rule, M3's `ValueError` masking rule for part T noted).

## 6. Found while preparing

- **N-1 (for part A's review, minor):** prose §3's class docstring for the frontend batch states part R's behaviour
  (above, §4). An interim sentence in part A, or the sentence as "the frontend's entries check this class (a packed
  batch against the point's mode sizes and `N`)".
- **N-2 (minor, records):** `K4_partA_BUILD_NOTES.md` is headed "revision 3" and its §1.8 says `allclose` returns a
  Python `bool`; the step script builds revision 4's 0-d boolean (S2, decision 124). The notes are stale, not the code.
- **N-3 (minor, form):** `_require_packed`'s and `_accept_packed`'s signatures put the long `value` type's comment at
  column 76 and the others at 44 within one group (`r3_scope.py`'s alignment check); the prose §1 signature has the
  same layout. `signature_style.md` would split the group or wrap the type.
- Nothing silent found: the 8 WRONG released rows (a packed array of other widths at the same `N`) are the known G1
  case, released and open until part R (decision 116); part A leaves them as they are.

Records of the preparation: scratch `scratchpad/k4_reviewer3/` (`base/`, `proto/`, `v265/`, `snap/` = HEAD + steps A1,
A2; `out/`: every tool's record on base and prototype).
