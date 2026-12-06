# Survey 14: slices M2 to M5 of the data-metric arc (2026-11-22 to 23)

Surveyor's report, 2026-12-05. Assigned: every `M2_*`, `M3_*`, `M4_*`, `M5_*` file in
`dev/graded_messages/implementation/` (Markdown and `*_EXPECTED_RED.txt`), and the folders `m2/`, `m4/`, `m5/` as
inventory. Paths below are relative to `dev/graded_messages/implementation/` unless they start with `t3toolbox/`,
`tests/`, `docs/`, `examples/` or `dev/`.

Depth: design notes, design reviews, handovers, `M2_CI_FIX.md` and the M2 part 1 and part 2 review rounds read in
full; the later review rounds (M2 parts 3 to 5, M3, M4, M5) read by verdict, headings and every deferred, disputed or
minor point (the coordinator's change of depth). The expected-red lists read by header, then scanned. For attribution
I also read `M_ARC_DECISIONS.md` (outside my set; the orchestrator's decision log for these slices, with the
maintainer's rulings of 2026-11-24) and the M-arc entries of `LOG.md` (lines 1416 to 1499), and checked a few
statuses in today's code and `git log`.

**Vocabulary (defined once here).**
- **`z`**: what a sampling operation returns: for probe, one array per mode `i`; for apply and entries, one array.
  Its axes are `F + W + C (+ N_i)`: `F` the jet axes (Taylor coefficients up to a derivative `order`, `F = order+1`),
  `W` the sample stack (one entry per query), `C` the stack of base points (the model's `stack_shape`), and for
  probe the mode's free edge `N_i`. `K` is the stack of tangent directions; it lives on `Jp`/`Kp`, never on data.
- **`y`** the data; **`r = z - y`** the residual; **`omega` (`ω`)** the residual weight; **`γ`
  (`minibatch_scale`)** the scale of a drawn batch (`n/b`); **`M = γ·diag(ω²)`** the data metric; **`f = ½<r, M r>`**
  the misfit; `g`, `JtJp`, `Kp` the gradient, Gauss-Newton product and curvature product; `Jp` a tangent's image.
- **`w_tilde`**: the seed of the engine's adjoint sweep, `flip(ω²·r)` ("turned": the jet axes reversed, which makes
  it a dual jet).
- **The type grammar (M1, M4, M5):** `X` the coordinates of a point or direction (cores); `X*` the blocks a
  transpose returns; `P` the jet ring (axes `F`), `P*` its dual (dual jets); `P_in_i` the input jets' ring; `V_i`
  the mode-`i` vector space (size `N_i`), `V_i*` its dual; `Y*` the measurement space (`z`, `y`, `r`, `Jp`: per mode
  `P⊗V_i*` for probe, `P` for apply, `ℝ` for entries); `Y` its dual (the transposes' argument `c`: `P*⊗V_i`, `P*`,
  `ℝ`); `E` the dense tensor space, `E*` its dual (CP factors); `index^d` an entries index.
- **"Of the type of `z`" / the data-space rule (M2)**: `y` and `ω` have `z`'s rank (probe: exactly `d` arrays),
  every axis either 1 or `z`'s size, never `K`. A size-1 axis means "constant along that axis".
- **Block form**: the pre-M2 weight, one number per `(mode, order)` block: `(d,)+F` (probe), `F` (apply), `()`
  (entries). **`blocks_to_weight`** (built in M1) placed it in the full form.
- **Ragged / uniform (packed)**: tuples of differently shaped arrays vs one padded array plus boolean masks; a probe
  edge `N_i` is padded to a common `N`.
- **Expected-red list**: a measured list of test ids red at the end of an intermediate part, each with its cause,
  checked node by node by the reviewer (P16's method). **Node tally**: a per-test-node comparison of two `-v` logs
  (`m0/tally.py`). **Battery**: `m2/battery.py`, ~25,000 recorded output arrays compared across trees. **Diff
  audit**: a script listing every changed assertion or tolerance line in converted tests.
- **The translation / old vocabulary**: the frontend's mapping of the released (2026.5.0) call forms onto the new
  ones; deleted in P17.
- **`m2-wip`**: the local side branch M2 was built on in five reviewed parts, then squashed onto `graded-messages`.
- **Plan §n**: `dev/graded_messages/DATA_METRIC_PLAN.md`. **Decision n**: `M_ARC_DECISIONS.md` entry n.

## 1. Inventory

| Path | What it is | Dates | Status | Disposition |
| --- | --- | --- | --- | --- |
| `M2_DESIGN_NOTE.md` | M2 implementer's design: five parts bottom-up, the gate, six plan corrections | 2026-11-22 | RECORD | FOLD (corrections are design) |
| `M2_DESIGN_REVIEW.md` | Reviewer agrees with all six corrections; two should-fix gate findings | 2026-11-22 | RECORD | ARCHIVE |
| `M2_part1_HANDOVER.md` | Part 1: reference module's full-form reading, `oracle.py` pins, battery recorded | 2026-11-22 | RECORD | ARCHIVE |
| `M2_part1_REVIEW_r1.md` | NOT YET: "larger than `z` where `z` is 1" refusal untested | 2026-11-22 | RECORD | ARCHIVE |
| `M2_part1_RESPONSE_r1.md` | Refusal test added; `mc_sgd` losses stored in battery | 2026-11-22 | RECORD | ARCHIVE |
| `M2_part1_REVIEW_r2.md` | SIGN OFF part 1 | 2026-11-22 | RECORD | ARCHIVE |
| `M2_part2_HANDOVER.md` | Part 2: engine on the rule, structural check, uniform packing and masks | 2026-11-22 | RECORD | FOLD (mask/packing reasons) |
| `M2_part2_EXPECTED_RED.txt` | 194 red ids after part 2, tagged by cause and route | 2026-11-22 | DATA | ARCHIVE |
| `M2_part2_REVIEW_r1.md` | NOT YET: join across modes in `_pack_data_space` untested | 2026-11-22 | RECORD | ARCHIVE |
| `M2_part2_RESPONSE_r1.md` | Join test added; red-list header made exact | 2026-11-22 | RECORD | ARCHIVE |
| `M2_part2_REVIEW_r2.md` | SIGN OFF part 2 | 2026-11-22 | RECORD | ARCHIVE |
| `M2_part3_HANDOVER.md` | Part 3: `jets` checkers, converters, factorials, `prepare_derivative_data` | 2026-11-22 | RECORD | FOLD (factorials, contragredient) |
| `M2_part3_EXPECTED_RED.txt` | 123 red ids after part 3 (tags P/C/W/Y/S/R) | 2026-11-22 | DATA | ARCHIVE |
| `M2_part3_REVIEW_r1.md` | SIGN OFF part 3, first round | 2026-11-22 | RECORD | ARCHIVE |
| `M2_part4_HANDOVER.md` | Part 4: `f_resolution` as `<y, M y>`, `check_batch(stack_shape)`, `take`, packing | 2026-11-22 | RECORD | FOLD (`take`, `f_resolution`) |
| `M2_part4_EXPECTED_RED.txt` | 23 red ids after part 4, all frontend routes | 2026-11-22 | DATA | ARCHIVE |
| `M2_part4_REVIEW_r1.md` | SIGN OFF part 4; two minors, both done in part 5 | 2026-11-22 | RECORD | ARCHIVE |
| `M2_part5_HANDOVER.md` | Part 5: frontend, translation, page code, M2's full gate and battery | 2026-11-22/23 | RECORD | FOLD (§5 carried items) |
| `M2_part5_REVIEW_r1.md` | SIGN OFF; minor: battery's gauge explanation corrected | 2026-11-23 | RECORD | ARCHIVE |
| `M2_CI_FIX.md` | Floor-leg CI failure after M2: four rounding-decided curvature tests made robust | 2026-11-23 | RECORD | ARCHIVE; FOLD its lesson (§6) into testing docs |
| `M3_DESIGN_NOTE.md` | Weighted block sums, display ratio, `(unwt …)` dropped; decisions D1, D2 | 2026-11-23 | RECORD | FOLD (block-sum definitions) |
| `M3_DESIGN_REVIEW.md` | SOUND; should-fix: validation table's meaning; `frame_stack_shape` proposed | 2026-11-23 | RECORD | ARCHIVE |
| `M3_EXPECTED_RED.txt` | 117 red failures after M3's library change, before test conversion | 2026-11-23 | DATA | ARCHIVE |
| `M3_HANDOVER.md` | M3 built: block sums, display, tests, gate; P19 items | 2026-11-23 | RECORD | FOLD (§5 P19 items) |
| `M3_REVIEW_r1.md` | SIGN OFF M3; minors: P19 list, `C` reader pending maintainer | 2026-11-23 | RECORD | ARCHIVE |
| `M4_DESIGN_NOTE.md` | `residual` → `c` in 42 transposes; type the `c` line; decisions D1, D2 | 2026-11-23 | RECORD | FOLD (meaning of `c`) |
| `M4_HANDOVER.md` | M4 built: scripted rename (275 edits), prose, law tests; P19 items | 2026-11-23 | RECORD | FOLD (§5 P19 items) |
| `M4_REVIEW_r1.md` | SIGN OFF M4; two minors passed to M5 (done there) | 2026-11-23 | RECORD | ARCHIVE |
| `M5_DESIGN_NOTE.md` | Algebraic types in signature comments, 105 signatures; decisions D1 to D7 | 2026-11-23 | RECORD | FOLD (type assignments) |
| `M5_HANDOVER.md` | M5 built: 313 comment edits, engine `Type` column, law tests; P19 items | 2026-11-23 | RECORD | FOLD (§5 P19 items) |
| `M5_REVIEW_r1.md` | SIGN OFF M5; three minors (two still undone, §5) | 2026-11-23 | RECORD | FOLD (open minors) then ARCHIVE |
| `m2/` (10 files) | `battery.py` (the battery), `diff_audit.py` + its output, six node tallies, two green-since lists | 2026-11-22/23 | TOOL + DATA | ARCHIVE |
| `m4/` (4 files + `__pycache__`) | `rename.py` (scripted rename, replayable edit log), `prose.py` (exact prose edits), `edit_log.tsv` | 2026-11-23 | TOOL + RECORD | ARCHIVE (delete `__pycache__`) |
| `m5/` (4 files) | `types.py` (comment edits), `prose.py`, `edit_log.tsv` (313 edits, 219 LEFT), `ast_equal.py` | 2026-11-23 | TOOL + RECORD | ARCHIVE |

On the folders: nothing in them is a live gate script. `m2/battery.py --form new` no longer runs on today's tree
(K1 removed `blocks_to_weight` and other names it calls; `6229d101`). `m5/ast_equal.py` (compare every `.py` with
docstrings stripped, `ast.dump(include_attributes=False)`) is a reusable "comments-only change" check worth keeping
findable if comment-only slices recur. The battery's records (about 20 MB each) and most review scripts lived in
session scratch folders, not in the repository (`M2_part5_HANDOVER.md` §5; `M2_CI_FIX.md` "Evidence").

## 2. What was done

All on `graded-messages` (PR #26, draft), except M2's parts, built on the local side branch `m2-wip` and squashed.
Times from `git log`.

**Base.** `85c6e54d` (2026-11-22 17:57): the M-arc decision log; M2 to start. The maintainer had authorized M2 to M5
to run without stopping (2026-11-22, quoted in §6).

**M2, the data-space rule (2026-11-22 to 23).** Design note at `85c6e54d`, design review at `b32fdb33`. Five parts,
three implementers (rotated when context filled), two reviewers (the second from part 4 on).
- **Part 1, the independent oracles** (at `cec3afbe`). `t3toolbox/backend/sampling_definitions.py` (the dense
  reference module, called by nothing in the library) reads `y` and the weight by the rule, with its own private
  check (`_check_data_space`, `_modes_of_data`), no `jets` import. `tests/oracle_sweeps/oracle.py` gains `expand`,
  `S_taylor`, `weighted_residual_full`, `misfit_full` (additive). New `tests/test_dense_oracle.py` (7 tests, 91
  subtests) and `TestTheWeightIsOfTheTypeOfZ` (brute-force loops). Engine-against-reference tests pass the full form
  to the reference only. `m2/battery.py` recorded on an archive of `85c6e54d`: 25,476 arrays, deterministic. Suite
  1,928 passed, 5 skipped, 1 xfailed, 91,525 subtests. 9 of 9 mutants killed. Reviews: r1 NOT YET (a weight or `y`
  larger than `z` where `z`'s axis is 1 was untested; the reviewer's mutant R1 survived and gave `f` five times too
  large); a refusal test added (8 subtests), `mc_sgd` losses stored; r2 SIGN OFF.
- **Part 2, the engine** (two implementers; unreviewed checkpoint `fe7c7250`, finished over `e782fd79`).
  `sampling_steps`: `r_step = z - y` by position (the old alignment of a `y` without `C` gone); new `_modes`,
  `_with_K`, `_weighted_sum`; `f_step`, `Jp_norm_sq_step` through `data_metric`; `w_tilde_step =
  flip(data_metric(r, ω_K, None))`, no longer `jet_to_dual_jet`. `sampling_variables`: new structural check
  `_check_data_space`; uniform packing by new `ut3_operations._pack_data_space`; masks (probe `y` always, probe weight
  when its edge is `N`); `'weight'` added to `_UNIFORM_MASKS`; a `None`-weight `IndexError` bug fixed. New
  `tests/test_engine_data_space.py` (12 tests, 185 subtests). Suite: 664 failed (counting subtests), 1,839 passed;
  194 expected-red ids, all one cause (the new check refusing old-form objects through the oracle). Reviews: r1 NOT
  YET (the join across modes in packing untested; mutant survived); test added; r2 SIGN OFF.
- **Part 3, `jets`** (at `a80f3a62`). `check_data`/`check_weight(kind, order, sample, obj, stack_shape=())` on one
  rule (`check_weight`'s signature changed; unreleased); converters through `data_metric`; `_squared_weights`
  deleted; `derivative_weight_to_taylor_weight(kind, order, weight)` gains `kind`, factorials on the leading jet
  axes; `prepare_derivative_data` checks the weight against `y`, `weight=None` gives `k!`. `test_data_metric`'s
  bitwise bridge re-pinned against the old block formula written out in the test. Suite 434 failed (subtests), 1,892
  passed; 123 red ids (73 turned green, 2 new). 13 of 13 mutants killed. Review r1 SIGN OFF. Between parts 3 and 4
  `f_resolution` was knowingly wrong on `m2-wip` (decision 16).
- **Part 4, the backend fitting layer** (third implementer, at `14029e05`). `f_resolution` as `<y, M y>` over `z`'s
  shape; `check_batch(batch, shape, stack_shape=())`; `take` draws `y` and the weight alike (it used to pass a weight
  through: a silent wrong answer for a per-sample weight); `pack_data` uses `_pack_data_space` (the old
  `pack_if_ragged` zero-padded an edge-1 value, putting it on entry 0 only); `pack_batch` packs the weight. New
  `tests/test_oracle_data_space.py` (10 tests, 242 subtests). `tests/_fits.py` gains `shared_over`, `at_element`.
  Suite 69 failed (subtests), 1,940 passed; 23 red ids, all frontend routes. 14 of 14 mutants killed. Review r1 SIGN
  OFF with two minors (a doctest directive; an obscure error for `f_resolution` without `y`), both done in part 5.
- **Part 5, the frontend and old forms** (at `7eda5d14`; review 2026-11-23). `prepare_batch` passes
  `stack_shape=x.stack_shape`; the translation (`_old_fit`, `_old_draw`, new `_shared_by_the_stack`) places old block
  weights with `blocks_to_weight` and gives shared data size-1 `C` axes; `query` raises a `ValueError` when
  `f_resolution` is wanted without `y`; `docs/fitting_and_optimization.md` §4.6's example code (not its prose); the
  P16 compile test gains a shape-change case (size 1 to full recompiles once; a new value does not). Gate: suite
  1,954 passed, 5 skipped, 1 xfailed, 92,096 subtests, 0 failed; module doctests 325; quickstart; 47 pages; 14
  examples; Sphinx `-W` clean; slow tier 66 passed, 13,173 subtests. Battery AS EXPECTED: 24,427 bitwise, 956 to
  rounding (max 3.6e-16), 39 jitted, optimizer counts exact. Node tally against part 1: 33 nodes differ, all
  expected. Diff audit: no tolerance changed. Red trail 194 → 123 → 23 → 0. Review r1 SIGN OFF; minor: the battery's
  `mc_sgd` re-seeding was explained by the zero start, but the cause is a sign-gauge flip possible from any start
  (corrected in the handover and in `battery.py`'s comment).
- **Squash:** `68c10621` (2026-11-23 00:34), "M2: the data-space rule: y, the weight and residuals have the type of
  z", 71 files, +7,602 / −784.

**The CI fix (2026-11-23), `M2_CI_FIX.md`, commit `66bdbc1c` (03:05, pushed with M3).** CI run 45125027667 at
`68c10621` failed the floor leg only (py3.9, numpy 1.26.4, jax 0.4.30):
`test_uniform_curvature.py::TestUniformSharedExactNewton::test_zero_padded_shared_restart`, 17 Newton steps against a
bound of 16; also `test_curvature.py::TestExactNewtonRate::test_gauss_newton_control_is_linear` (a ratio 0.25 outside
`(0.3, 0.9)`). Finding: not M2 and not a library bug. Pre-M2 and M2 histories are bitwise identical in both local
environments; the count follows the OpenBLAS kernel (17/17/9/11 on numpy 1.22 over four kernels, 8/8/8/9 on numpy
2.4), and the passing and failing CI runs were on different runner hosts. Test-only fixes:
- `test_zero_padded_shared_restart`: template seed 7 → 9 (uniform counts 6 to 12 over 160 perturbed runs), bound
  16 kept;
- `test_group_ceiling_restart_backend_and_frontend`: seed 7 → 5 and bound 9 → 17 (tied lift 6 to 13, per-mode lift
  22 to 32; the bound's purpose is separation);
- the Gauss-Newton rate control: its window now uses the class's own "n15" criterion (`|pred| > 1e3·res`), so steps
  whose predicted decrease is below the objective's resolution are not counted;
- the ragged T22 test (`TestSharedExactNewtonRestart`): `gtol_rel` 1e-8 → 1e-6, so the stop is `'gradient'`
  robustly (108 of 108 runs).

Mutants of the curvature still fail the fixed tests, except that the `K_{grad f}` term alone is invisible to step
counts (caught by Hessian-level tests). CI went green after M3 (`b59f7cc8`, 03:35).

**M3, weighted block sums and the display (2026-11-23).** Design `b85a6fda` (00:43; one design-review round,
"SOUND"); commit `4e918692` (03:05). Engine `r_block_sumsq_step(r, weight)` = `<r, M r>` per block at `γ = 1`, row
reads `('r', 'weight')`; reference weighted; oracle `y_block_sumsq` = `<y, M y>` per block over `z`'s shape via
private `_y_times_metric_y` (shared with `f_resolution`, which stays bitwise) and `_y_block_metric_y`; private
`_stack_of_frame` reads `C` for both sums; both sums in `_SCALED` (carry `γ`). Display: `(unwt …)` header figure
removed; `format_newton_iter` loses `obj_unweighted` (released, no shim); `errors()` returns two values. Example
`examples/fit_probe_display.py` updated. New `tests/test_block_sums.py`; display tests for a zero-weighted outlier
and for each table under its own batch's weight; two tests removed. Expected red (one run on 18 files): 117
failures, all explained. Suite 1,960 passed, 92,325 subtests; module doctests 325; pages; 14 examples; Sphinx clean;
slow tier not run (M3 touched only two additive sweep helpers). Battery against `68c10621`: `f_resolution` and 24,871
other arrays bitwise; block sums differ by design. Display records: `train_err`/`val_err` within 2.3e-16, everything
else bitwise. 5 of 5 mutants killed. Review r1 SIGN OFF (888 independent checks); minors are P19 items and the `C`
reader pending the maintainer.

**M4, the transposes typed (2026-11-23).** Design `2bc53249` (03:08; no separate design review, decision 24); commit
`2ac0013c` (04:25). Scripted rename (`m4/rename.py`): 275 edits in 18 files, `residual` → `c` in the 42 transposes
and second-order transposes (21 backend: `tv_*_transpose`, `t3_*_corewise_{transpose,hessian}`,
`t3_*_ambient_transpose`, `ut3_*_corewise_*`, `utv_*_transpose`; 21 frontend: `TuckerTensorTrain` 9,
`UniformTuckerTensorTrain` 6, `T3Tangent` 3, `UT3Tangent` 3), 128 keyword calls in tests; replaying the edit log
backwards gives HEAD byte for byte. By hand (`m4/prose.py`): each `c` line typed, the parameter text, `J^T r` →
`J^T c`, two examples gain a comment on the contragredient rule. New `tests/test_transposes_typed.py`: signature
guard, input law on all 42, jet law on the 24 with jets, a drawn-batch gradient against a dense central difference.
Suite 1,965 passed, 92,475 subtests; the implementer stopped the doc steps unfinished, and the reviewer ran them (all
pass). 6 mutants killed. Review r1 SIGN OFF; two minors passed to M5 and done there.

**M5, type comments (2026-11-23).** Design `33c4ea7e` (04:36; no separate design review, decision 25); commit
`fa72e22a` (05:57). No library code changed (AST check, 60 files, 17 changed in text only; the reviewer confirmed by
a token-level check). `m5/types.py`: 313 comment edits in 99 signatures, 16 files. By hand: four corewise Hessian
docstrings ("the curvature term"), the engine table's `Type` column with a paragraph, `LocalModel` comments retyped,
oracle docs, glossary `P` row, `signature_style.md` vocabulary. New `tests/test_sampling_typed.py` (14 tests, 559
subtests) incl. a test that parses the `Type` column and checks it against `_SHAPES` and both laws. Suite 1,979
passed, 93,034 subtests; doc steps all pass. 9 implementer mutants and 4 reviewer mutants killed. Review r1 SIGN
OFF; three minors (§5).

**CI green on the whole M arc:** `43314164` (2026-11-23 06:27). The maintainer discussed the arc's decisions on
2026-11-24 (`M_ARC_DECISIONS.md`, last section). **Afterwards:** K1 (`6229d101`, "the two weights") removed or
renamed most of M2's public surface (§3.10); K2 made the `C` reader public as `frame_stack_shape`.

## 3. The design as it stands

What M2 to M5 established, with the later revisions I found noted. The packing arc (K0 to K7) is surveyed
elsewhere; where it changed something below, I say so but do not trace it in detail.

**3.1 The data space and its dual (M4, M5).** Measurements `z`, the data `y`, the residual `r` and `Jp` are in
`Y*` (per mode `P⊗V_i*` for probe, `P` for apply, `ℝ` for entries). The transposes' argument `c` is in the dual
`Y`, paired with `z` slot by slot: `<c, z> = Σ c·z` over modes, slots, samples and edge, with no metric. The metric
`M = γ·diag(ω²)` maps `Y*` to `Y`: `c = M r`. `ω` itself is not in `Y` (only `ω²` is `M`'s diagonal), so it carries a
role, not a type (`M5_DESIGN_NOTE.md` D3). The engine never sees `γ`; the oracle owns it (`M3_DESIGN_REVIEW.md`
point 1, citing O-21).

**3.2 The data-space rule (M2), as built.** `y`, `ω` and residuals are "of the type of `z`": exact rank, every axis 1
or `z`'s size, never `K`, with the model's stack `C` (a shared `y` carries size-1 `C` axes). Probe: exactly `d`
arrays (a tuple, a list, or one array whose first axis is exactly `d`); apply and entries: one array, a tuple
refused. Per-element data on a stacked model and per-sample or per-entry weights became possible (impossible
before). **Revised by K1** (`6229d101`): the one weight in which a size-1 axis carried meaning became two weights,
`M = γ · block_weight² · full_weight²`; `block_weight` has exactly the block shape; `full_weight` has `z`'s shape,
size 1 allowed only on `W` and `C`; `y` has exactly `z`'s shape, only its `C` axes may be 1. The maintainer's notes
say decisions 13(d), 13(e), 7, 10 and two unlogged choices of form are "overtaken by the packing rulings"
(`M_ARC_DECISIONS.md` last section; `PACKING_REFACTOR.md`).

**3.3 The engine (M2 part 2).**
- `r = z - y` by position. This is safe only because of the structural check: without it a `y` without `C` on a
  stacked model is right-aligned, and at `W = C` its `W` axis lands on `C` silently (`M2_DESIGN_NOTE.md` §4.1).
- `_check_data_space`: static (runs under `jit`), on the objects as given, before packing; exact rank, each axis 1
  or the size, exact mode count, a ragged edge `N_i` or a packed `N`. Still present at
  `t3toolbox/backend/sampling_variables.py:1276` (now checking "y or the full weight").
- `f`, `Jp_norm_sq`: `Σ v · data_metric(v, ω)` over jet axes, `W` and edge, keeping `[K] + C`. The new grouping
  `r·(ω²r)` agrees with the old `ω²(r·r)` to rounding only.
- `w_tilde = flip(data_metric(r, ω_K))` per mode; `_with_K` inserts `len(K)` size-1 axes at `lead + m + len(W)`
  (`lead` = 1 for a mode-leading array). `K` is the engine's to place, never the caller's.
- Mixed precision: the engine casts every floating input (the weight too) to the call's dtype on entry; the
  cast-then-square order matters only in a direct `data_metric` call (pinned by M1's bitwise test).

**3.4 Uniform layout rules (M2 parts 2 and 4).**
- Masks: the probe `y` always (an edge-1 `y` otherwise puts `-y` in the padding of `r`, and `f` sums it); the probe
  weight only when its edge is `N`; apply and entries never (no edge). The weight mask is redundant for ordinary
  finite garbage (`ω²·0 = 0`) but keeps a padding value whose square overflows (`1e200²·0 = NaN`) from poisoning the
  result; kept for that reason, with a test saying why. Padding garbage must be finite (the house rule).
- Packing a ragged probe object: each axis of `F + W + C` is the join across the modes; the edge stays 1 if every
  mode's is 1; otherwise a full edge is zero-padded to `N` and an edge of 1 is **broadcast** to `N`, never padded.
- Gauge: `UNIFORM_MANIFOLD.frame(ux)` and `MANIFOLD.frame(x)` are gauge-equivalent, not equal, so tests comparing
  `g` blocks must pack the ragged frame (`UT3Frame.from_t3frame`) (`M2_part2_HANDOVER.md` §2).
- After K5 the uniform backend takes packed input only (pointer), so the "ragged `y` packed on entry" path is gone.

**3.5 Derivative data and coordinates (M2 part 3).** Everything inside the library is in Taylor coordinates; one
conversion at the boundary. A derivative-coordinate weight converts with the factorials on the **leading** jet axes
(`ω_t = ω_d · k!`), a size-1 jet axis coming back full; no weight gives `k!`. The contragredient rule: an element of
`Y` converts from derivative to Taylor coordinates by `taylor_to_derivatives` (`c_t[k] = k! c_d[k]`), the opposite
of a measurement. The function names (`derivative_weight_to_taylor_weight`, `prepare_derivative_data`,
`jet_to_dual_jet`, `dual_jet_to_jet`) were replaced in K1 by kind-split ones (`derivative_block_weight_to_taylor`,
`prepare_{probe,apply}_derivative_data`, `{probe,apply}_jet_to_dual_jet`, ...).

**3.6 The fitting layer (M2 parts 4 and 5).**
- `f_resolution = eps · (√<y, M y> · √(2f) + |f|)`, `<y, M y>` with `y` broadcast to `z`'s full shape, per element of
  `C` (counting every sample, as `f` does); `z`'s shape read off the call (`F` from `order`, `W` from the sample, `C`
  from the frame, `N_i` from `frame_shape`), not off `r`, which may be held. It needs `y`: a `ValueError` otherwise
  (`f` alone can come from a held `r`). It governs only the `objective_floor` stop and the switch's rounding gate.
- `take`: `y` and the weight drawn by their own form; when every `W` axis is 1, one axis of 1 is kept (no gather, `b`
  times less memory); otherwise broadcast to `W`, flatten, gather. It raises on an object whose `W` part is missing
  or of the wrong size (structural: otherwise a block weight `F` on apply becomes a legal `F + (1,)` on a drawn
  batch that the full-batch check refuses). The maintainer kept this raise (2026-11-24).
- `check_batch(batch, shape, stack_shape=())`, the frontend always passing the model's stack.
- Private helpers stay private behind public `take` and `query` (the razor: no standalone capability).

**3.7 The block sums and the display (M3).**
- `r_block_sumsq = <r, M r>` and `y_block_sumsq = <y, M y>` per `(mode, slot)` block, over `z`'s shape; both carry
  `γ`, so their ratio does not. The display's relative error is `‖ω⊙r_b‖ / ‖ω⊙y_b‖`; an unweighted fit (`ω = 1`)
  reads as before; a weight constant within each block gives the plain ratio; a block weighted zero throughout shows
  `—`; a zero-weighted sample drops out of both sums. This also fixed a released bug: with `y` shared over the stack
  or the samples the ratio was off by `√|C|` or `√|W|`.
- On a drawn batch with `y` constant over `W`, `y_block_sumsq = γ·b·y² = n·y²`: the denominator estimates the full
  one without bias.
- **Each table is under its own batch's weight**: train cells use the run's weight, validation cells `val_batch`'s
  own (so an unweighted `val_batch` gives unweighted validation ratios). Documented in `make_newton_display`, the
  frontend `newton_cg` and the oracle; pinned by a test.
- A user oracle's block sums are what the display divides: plain sums give plain ratios (`Oracle` protocol doc).
- The `(unwt …)` header figure and `format_newton_iter`'s `obj_unweighted` are gone; the header keeps
  `obj = misfit + reg`.
- No optimizer, trust-region or `LocalModel` code reads the block sums; trajectories are unchanged.
- `C` is read off the frame (`D[0]`/`B[0]` leading axes, the uniform supercore's `[1:-2]`), now public as
  `sampling_variables.frame_stack_shape` (K2; `t3toolbox/backend/sampling_variables.py:1716`).

**3.8 What `c` is, and why it replaced `residual` (M4).** The 42 transposes and second-order transposes take `c`, an
element of `Y` (`P*⊗V_i` per mode for probe, `P*` for apply, `ℝ` per sample for entries; for the ambient
transposes, which take no `order`, `V_i` for probe and `ℝ` otherwise), paired with `z` slot by slot. It carries no
metric, and a transpose applies none. For the gradient of a weighted least-squares fit pass `c = M r` (today
`batch.data_metric(r)` or the kind's `*_data_metric`); with no weight and no scale this is `r` itself. Why the rename:
a residual is a measurement, in `Y*` ("of the type of `z`"), but the transpose's argument lives in the dual `Y`; the
old line "of the type of z" was wrong for it; and the weight belongs outside the transpose (`J^T(M r)`), not inside.
`J^T r` in prose became `J^T c`, with "the Gauss-Newton gradient `J^T(M r)` when `c = M r`". The corewise Hessians
are the derivative of `φ(x) = <c, z(x)>`; for the curvature term pass `Kp` at `c = M r`. Inside, the engine turns
`c` into its dual-jet form. No shim: `residual=` raises `TypeError`; positional calls are unaffected. P13's right and
wrong adjoint doctests remain the guard against swapping the sample and `c` (the laws cannot see that swap).

**3.9 The type comments (M5, with M1's grammar).** Each signature line writes the algebraic type before the shape:
- forwards: the point `X`; `ww: P_in_i⊗V_i, len=d, elm_shape=F_in_i+W+(Ni,)`; `index: index^d`; return `z: P⊗V_i*` /
  `P` / `ℝ`;
- tangents (`J: X -> Y*`): directions `X`, the frame a role only (it is not in its own `X`); return in `Y*`;
- transposes: `c` in `Y`; return `X*` blocks; ambient transposes return `E*` CP factors; the `T3Tangent` /
  `UT3Tangent` transposes return "`X*`, in a `T3Tangent` at frame (before the projection)" — the maintainer left this
  pun "for now" (2026-11-24);
- dense functions: `T` in `E`; `jets` converters "`Y*` in derivative coordinates (or `Y` in Taylor ones: the
  contragredient)"; `equalizing_weight` `P` → `P*`; block sums `ℝ` per block; `Vc`, the manifold frame and `omega`
  take a role only;
- the engine table's `Type` column: `P` (edge jets `xi`, `mu`, `nu`, `eta`, ... and dots), `Y*` (`z`, `r`, `Jp`), `Y
  turned` (`w_tilde`, the only tilde on the modes), `P* turned` (every other tilde: dual jets on edges, a refinement
  of plan §9.1's "every tilde is `Y` turned"), `X*` (`V_tilde`, `H_tilde` and dots); pinned by
  `tests/test_sampling_typed.py`, which parses it;
- `LocalModel` comments: `Jᵀ(M r)`, `<M J p, J p>`, `K_{Aᵀ M r}`, `M = gamma * omega**2` stated once; the objective
  `½<r, M r>` (the letter `c` freed for the transposes);
- Unicode in types (`⊗`, `ℝ`, `*`), ASCII identifiers (`omega`, `gamma`, `P_in_i`); lines over 120 characters wrap
  with `#   ` continuations;
- function-level types (`J: X -> Y*`) are read off the lines, not written in docstrings; plan §9.1's table is meant
  for a page (P19);
- scope: only the surface surviving P20 (the old layer was left untyped and has since been deleted);
  `ut3_full_sum` and the unscale functions untyped (no data-space argument).

**3.10 What changed after M5 (pointers).** K1 removed `jets.data_metric`, `blocks_to_weight`,
`derivative_weight_to_taylor_weight`, `prepare_derivative_data`, `jet_to_dual_jet`, `dual_jet_to_jet`,
`check_weight`, `uniform_fitting.pack_data` and `ut3_operations._pack_data_space`, and moved the kind and jet shape
into `LeastSquaresBatch` (with `block_weight`, `full_weight`). The checkers now live in `backend/packing.py`
(`check_{probe,apply,entries}_data`, `check_*_full_weight`). The old block-sum layer
(`SamplingKind.block_sumsq`, `has_block_sumsq`), the `utv_*_from_sweep` helpers and `sampling_derivatives.py` are
gone (K0). M4's docstrings were updated to the new names (`t3toolbox/backend/probing.py:142`).

**3.11 Testing practice these slices established or used.** The reference changes first and is signed off before
the engine (so the errors of reference and engine cannot correlate); expected-red lists recorded by a run, checked
node by node; node tallies (every converted test keeps its outcome and subtest count); a diff audit (no tolerance or
assertion changed); a battery with stated expectations ("bitwise is a numpy claim"; jitted and optimizer runs to a
reasoned tolerance); mutants per part, including ones that showed tests passing for the wrong reason; law tests
(`tests/_typing_laws.py`: the jet law moves `P` and `P*` by `ℓ^k`, `ℓ^-k`; the input law moves inputs by `Δ_i`, frame
cores by `Δ_i^-1`, outputs by their type), which are homogeneity tests blind to a constant factor and to the
`(c, ww)` swap; a pairing identity catches the converters' factors. **The knife-edge rule:** a run decided at
rounding level (an Armijo test, a stop test, an SVD sign gauge, a LAPACK completion) is changed, not the tolerance.
The maintainer's gloss (2026-11-24): bitwise optimizer paths are "an admirable goal but not strictly necessary";
where bitwise agreement is not available, correctness is assessed in other ways.

## 4. Decisions

"Orchestrator" = Claude, ruling on an implementer's or reviewer's proposal. "No objection" = put to the maintainer
on 2026-11-24 as routine and not objected to (`M_ARC_DECISIONS.md` last section), which I record as firm only where
he stated a ruling.

| Source | Decision | Who | How firm | Purpose and limit | Still in force? |
| --- | --- | --- | --- | --- | --- |
| `M_ARC_DECISIONS.md` preamble | Run M2 to M5 without stopping unless a major issue; log Claude's decisions for discussion after | Nick, his own words (2026-11-22, §6) | firm | Speed; decisions reviewed afterwards | Done |
| `M2_DESIGN_NOTE.md` §4.1; decision 13(a) | The engine checks `y` and `ω` structurally against `z` (rank, each axis 1 or size, exact mode count) | orchestrator (implementer's correction) | no objection | Prevents the silent `W = C` misalignment once alignment is gone; plan §2 had said "fails in broadcasting" (true of sizes, not rank) | Yes (`_check_data_space` remains) |
| `M2_DESIGN_NOTE.md` §4.2; 13(b) | Mask the probe `y` on the uniform layout whatever its edge; the weight only when its edge is `N` | orchestrator (implementer) | no objection | Edge-1 `y` leaked `-y` into the padding of `r` | As of M5; after K5 not checked |
| `M2_DESIGN_NOTE.md` §4.3; 13(c) | `f_resolution`'s `<y, M y>` and the block sums over `z`'s shape | orchestrator (implementer) | no objection | Plan's literal sum undercounted by `|W|`, raised for a fuller `ω` | Yes |
| 13(d) | The checkers accept a `d`-leading (mode-leading) array, first axis exactly `d` | orchestrator | overtaken | Keep `blocks_to_weight`'s output legal | Superseded by packing rulings (K arc) |
| 13(e) | `check_batch` gains `stack_shape`, always passed by the frontend | orchestrator | overtaken | Protocol member unreleased | Superseded by packing rulings (batch now carries kind) |
| 13(f), `M2_DESIGN_NOTE.md` §4.6 | "the weight's shape" wording fixed only where M2 makes it false; the display's text left to M3 | orchestrator | no objection | Scope | Done |
| `M2_DESIGN_REVIEW.md` finding 1; 14 | Expected-red lists recorded by a run per part, checked node by node | agent (reviewer), adopted by orchestrator | no objection | Catches a test turning green for a wrong reason | Practice continued in K arc |
| `M2_DESIGN_REVIEW.md` finding 2; 14 | Battery expectations: bitwise for seeded outputs, rounding for `f`, `Jp_norm_sq`, `f_resolution`; jitted to 1e-12; optimizer runs same counts and stops; on a knife edge, change the run, never loosen | agent (reviewer), adopted | no objection; softened by Nick (row below) | "Bitwise is a numpy claim" | Practice |
| `M2_part1_HANDOVER.md` Scope; 15 | The reference module (`sampling_definitions.py`, in the package) changes in part 1, "no library code" read as "no code the library runs"; the 20 MB battery record kept out of the repository | orchestrator | no objection | Reference first, independent of the engine | Done |
| `M2_part3_HANDOVER.md` §6; 16 | Leave `f_resolution` knowingly wrong on `m2-wip` between parts 3 and 4 (off by about 1.02 on the floor), guarded by a red float32 test | orchestrator | Nick ratified: "it is acceptable for a side branch to be temporarily wrong during wip, as long as it is correct at the end." (2026-11-24) | Side branch only, squashed before `graded-messages` | Principle in force |
| 17 | Implementers rotated when context fills; reviewer keeps a successor handoff | orchestrator | no objection | Context limits | Practice |
| `M2_part4_HANDOVER.md` §5; 18 | `take` raises when an object's `W` part is missing or of the wrong size | orchestrator (implementer's departure) | Nick: "keep the raise" (2026-11-24) | Consistency: a drawn batch must not accept what the full batch refuses | Yes |
| `M2_part4_HANDOVER.md` §5; 18 | `tests/_fits.py` keeps the block vocabulary, placed by `blocks_to_weight` | orchestrator | no objection | Test convenience; small diff audit | Test code; `blocks_to_weight` since removed (K1) |
| `M2_part4_HANDOVER.md` §5; M2 part 4 review §1 | `z`'s shape for `f_resolution` read off the call, not off `r` | orchestrator ("Claude's ruling to check") | not recorded | `r` may be held | Yes |
| `M2_part4_HANDOVER.md` §5 | `take` keeps one axis of 1 when constant over `W` (no gather) | plan §4 step 1, followed by agent | not recorded | Memory (`b` times) | Unknown after K1 |
| `M2_part2_HANDOVER.md` §5 | Keep the weight mask although redundant for ordinary garbage | agent, reviewer agreed; plan §4 asks it | not recorded | Overflowing padding (`1e200`) | As of M5 |
| `M2_part3_HANDOVER.md` §1, §5 | `prepare_derivative_data(weight=None)` returns `k!` as one mode-leading array for probe; `prepare_derivative_data` checks its weight against `y`; converters raise under their own names | agent | the first: unlogged; Nick: "overtaken by the packing rulings" | API form chosen in passing. **REVISIT (d)**: an API form chosen by an agent, not logged; now decided in the packing arc | Superseded (K1) |
| `M2_part5_HANDOVER.md` §4; 19 | Battery's two `mc_sgd` runs re-seeded instead of loosening (cores differed by a sign gauge) | orchestrator | Nick: "fine. 'Trying to keep all optimization steps bitwise is an admirable goal but not strictly necessary.'" (2026-11-24) | Knife-edge rule | Principle in force, softened |
| `M2_part5_HANDOVER.md` §4 | `docs/fitting_and_optimization.md` §4.6: example code moved, prose left for P19 | agent / orchestrator | not recorded | Docs slice owns prose | Open (§5) |
| `M2_CI_FIX.md` "Fix", "ragged T22" | Test-only fixes: new seeds; the rate control's window; `gtol_rel` 1e-6; "change the run, not the assertion" ("the coordinator preferred changing the run") | agent, orchestrator | not recorded | Tests decided at rounding level | Yes |
| `M2_CI_FIX.md` "Fix"; M_ARC last section | `test_group_ceiling_restart` bound moved 9 → 17 at a new seed | agent (accepted by orchestrator) | disclosed to Nick 2026-11-24 ("not logged at the time"); no ruling recorded | Bound's purpose is separation (tied 6–13 vs per-mode 22–32) | Yes. **REVISIT (d)**: a test bound moved without logging; disclosed after |
| `M3_DESIGN_NOTE.md` D1; 20 | Remove `format_newton_iter`'s released `obj_unweighted` with no shim; P19 note "remove the fourth argument" (no error promised) | orchestrator | Nick: accepted (2026-11-24) | Clean-break line (TARGET_DECISIONS "documented, not guarded") | Yes |
| `M3_DESIGN_REVIEW.md` finding 1; 21 | Validation cells use `val_batch`'s own weight (option a), documented and pinned | orchestrator (reviewer's recommendation) | no objection | Option (b) (lend the training weight in the translation) rejected | Yes, as far as checked |
| `M3_DESIGN_REVIEW.md` minor 1; 22 | `C` reader kept private (`_stack_of_frame`), public name left to the maintainer | orchestrator | Nick: "make it public" (2026-11-24) | A new public name is the maintainer's | Done in K2 (`frame_stack_shape`) |
| `M3_DESIGN_NOTE.md` D2; 23 | Example's `unwt` text fixed in M3; page sentence (`:114`) to P19 | orchestrator | no objection | Examples run in the gate; prose is P19's | Example done; page open (§5) |
| `M3_HANDOVER.md` §4 | `y_block_sumsq` without `y` raises `ValueError` | agent | not recorded | Clear error | Yes |
| `M4_DESIGN_NOTE.md`; 24 | M4 without a separate design review; type the `c` line in M4, the rest in M5 | orchestrator | Nick: "acceptable here; judgement in future. 'Comments are important. … When in doubt, do the review.'" (2026-11-24) | Avoid a known-wrong word for one slice | Done; the review rule stands |
| `M4_DESIGN_NOTE.md` D2; 24 | `residual=` → `c=`, no shim; P19 upgrade note | orchestrator (following Nick's clean-break line) | accepted with 24 | Released keyword breaks with `TypeError` | Yes |
| `M5_DESIGN_NOTE.md` D1 to D7; 25 | Types per line only (no function-type sentence); point `X`, frame/`Vc`/`omega` a role; `P_in_i`, `index^d`; tangent transposes return `X*` in a `T3Tangent`; wrap at 120; `LocalModel` retyped; engine `Type` column | orchestrator (implementer's proposals, "all agreed") | Nick: acceptable; the `T3Tangent` container pun "left as it is for now" | Comments only | Yes; the pun is **tentative**. **REVISIT (d)**: typing vocabulary decided without the maintainer; he left the pun open |
| `M5_HANDOVER.md` §4 | `Y turned` / `P* turned` refine plan §9.1 ("every tilde is `Y` turned") | agent, reviewer agreed | not recorded | Edge tildes are not in `Y` | Yes |
| `M_ARC_DECISIONS.md` 1–12 | M0 and M1 decisions (outside this set) | orchestrator | mostly no objection; 11 agreed | — | Pointer only |

## 5. Open items

Each item: what, source, schedule, and whether I found it on the central lists (`dev/HANDOFF.md` lines 82–97;
`LOG.md` lines 1484–1498).

**Documentation slice (P19).**
1. **Upgrade note, `format_newton_iter`:** "positional callers: remove the fourth argument" (the released
   `obj_unweighted` is gone; with no table the old call passes silently, so promise no error). Source:
   `M3_DESIGN_REVIEW.md` D1, `M3_HANDOVER.md` §5, decision 20. P19. On HANDOFF.
2. **Page sentence `docs/fitting_and_optimization.md:114`** (`‖S(x)_ij − y_ij‖/‖y_ij‖`): rewrite as "the weighted
   ratio `‖ω⊙r_b‖/‖ω⊙y_b‖`; the same as the plain one for a weight constant within each block". Source:
   `M3_HANDOVER.md` §5, decision 23. P19. On HANDOFF. Caveat: since K1 the weight is two weights; reword for
   `block_weight`/`full_weight`.
3. **`docs/fitting_and_optimization.md` §4.6 prose** still describes the old weight call forms ("a bare vector means
   per-order"); only its example code moved in M2. Source: `M2_part5_HANDOVER.md` §4, §5; `M3_DESIGN_NOTE.md` D2.
   P19. **Not found by name** on HANDOFF or LOG's M-arc entries; possibly covered by K0's "the pages' prose (16
   pages)" list (LOG 1527, 1554) — check.
4. **Upgrade note, transposes:** "`residual=` → `c=` in the 42 transposes and Hessians; positional calls unaffected;
   no shim" (old keyword raises `TypeError`). Source: `M4_HANDOVER.md` §5, decision 24. P19. In LOG 1484.
5. **`docs/transposes.md`** calls the transposes' argument "residual" (lines 20, 36, 209, 210, 214; still there
   today). Source: `M4_HANDOVER.md` §5. P19. In LOG 1485.
6. **`backend/optimizers.py` texts beyond `LocalModel`** still write `Π 𝒥ᵀ ω² r` and `½‖ω⊙r‖²` (near lines 765, 853,
   930, 1107, 1445 at M5; the stats record's `objective`/`misfit` comments; `newton_cg`'s Hessian text): each needs
   `γ` (`M`). Source: `M5_HANDOVER.md` §5. P19. In LOG 1493.
7. **Frontend `fitting` module text** (`:7`, `½‖ω⊙(S(X) − y)‖²`) needs `M`. Source: `M5_HANDOVER.md` §5. P19. In
   LOG 1493.
8. **Plan §9.1's table of function types** (`J: X -> Y*`, ...) goes to a page. Source: `M5_DESIGN_NOTE.md` D1,
   decision 25. P19. In LOG 1494, 1498.
9. **Glossary `K` row and pages §4.12, §4.14** write `K_{Aᵀω²r}` where docstrings say `K_{Aᵀ M r}` (still so:
   `docs/glossary.md:507, 774`; `docs/fitting_and_optimization.md:179, 390, 539`). Source: `M5_REVIEW_r1.md` minor
   2. P19. In LOG 1497.
10. **`docs/contributor/signature_style.md:98` is 130 characters** (house width 120); rewrap. Still 130 today.
    Source: `M5_REVIEW_r1.md` minor 1. P19 per LOG 1497 (a one-line fix that could go anywhere).

**Other slices and later.**
11. **Delete the translation in P17**: `_shared_by_the_stack` and the `blocks_to_weight` calls in `_old_fit` go with
    it (the latter already replaced in K1). Source: `M2_part5_HANDOVER.md` §5. P17.
12. **`type_column()` should assert that no engine-table name repeats** (`len(rows) == len(set(names))`); today it
    compares sets only (`tests/test_sampling_typed.py:448`), so a duplicated row hides. Optional. Source:
    `M5_REVIEW_r1.md` minor 3. **Not on any list I found; not done.** Unscheduled (simplification pass or after
    Part 1).
13. **The unscale functions could carry the type `X`** (they are the input law's own instance, `X -> X`); not
    required. Source: `M5_REVIEW_r1.md` §5. Unscheduled, optional.
14. **The `T3Tangent` "`X*` in a tangent container" pun**: left "for now" by the maintainer (2026-11-24); a class that
    holds both a tangent and a cotangent. Source: `M5_DESIGN_NOTE.md` D5, `M_ARC_DECISIONS.md`. Unscheduled.
15. **Audit decision 4, the Hessians' names** (e.g. `t3_inner_product_corewise_hessian`), and **audit decision 3**
    (corewise as point methods or `COREWISE` tangent operations): M4 left the names unchanged pending these; the
    maintainer kept both pending. Source: `M4_DESIGN_NOTE.md` §5, `M4_HANDOVER.md` §5, `M_ARC_DECISIONS.md` "Still
    pending". Unscheduled (pointer; covered by whoever surveys the audit).
16. **Optional battery improvement** (moot): store each optimizer run's dense tensor, a gauge-invariant check. Not
    adopted. Source: `M2_part5_REVIEW_r1.md` minor 1. Unscheduled; the battery no longer runs on today's tree.

**Caveats a later slice must respect.**
17. **Rank-deficient tied starts:** perturbing a zero-padded shared restart without keeping the tie exact makes both
    layers fail (20 rejections, trust-region floor); ties must be exact by construction (`t3_tie_tucker_factors`).
    "Worth knowing before writing a perturbation study." Source: `M2_CI_FIX.md` "Evidence" 3. Any later test work;
    unscheduled (not in `docs/contributor/` as far as I know).
18. **Step-count tests cannot see the `K_{grad f}` curvature term** on the T22 problem (a mutant scaling it survives);
    Hessian-level tests are what guard it. Source: `M2_CI_FIX.md` "Mutants". Caveat for anyone trimming curvature
    tests.
19. **Exact Newton counts from a zero-padded restart are a draw over the BLAS kernel** (the LAPACK completion of the
    zero block), and an Armijo or stop test below the objective's resolution decides at rounding level: count
    bounds must sit between the measured distributions, and rate windows must use the n15 criterion. Source:
    `M2_CI_FIX.md`. Caveat for tests.
20. **The law tests are homogeneity tests**: blind to a constant factor and to the `(c, ww)` swap; P13's right/wrong
    adjoint doctests and the drawn-batch gradient check are the primary guards — keep them when tidying. Source:
    `M4_REVIEW_r1.md` §4, `M4_DESIGN_NOTE.md` §2.
21. **Input law on edge variables holds for probe and apply only** (an entries index does not move). Source:
    `M5_HANDOVER.md` §4.

**Resolved later (listed so nobody re-opens them).**
- `frame_stack_shape` public: done in K2 (HANDOFF line 85's "if the maintainer approves" is stale).
- M4's two minors (Hessian docstrings say "the curvature term"; nine `#` columns): done in M5.
- M2 part 4's minors (`IGNORE_EXCEPTION_DETAIL`; `f_resolution` without `y`): done in part 5.
- `y_block_sumsq` undercount and the `√|C|` display error: fixed in M3.
- The old block-sum layer, `utv_*_from_sweep`, `sampling_derivatives.py` "left alone" by M4/M5: deleted (K0).
- The CI fix's "full suite and floor leg not run here": CI green at `b59f7cc8` and `43314164`.

## 6. Story material

- **The mandate.** Nick, 2026-11-22: "Go ahead with M2 and continue through the rest of the M slices, unless a major
  issue arises. Please track decisions you make and we will discuss them after the M slice arc is complete."
  (`M_ARC_DECISIONS.md`). The orchestrator logged 25 decisions; he ruled on them on 2026-11-24.
- **Pace.** From `85c6e54d` (2026-11-22 17:57) to CI green on the whole arc (`43314164`, 2026-11-23 06:27): M2's five
  parts in about 6.5 hours, M3 in about 2.5, M4 and M5 in about 1.5 each, overnight. About eight agents: three M2
  implementers, two reviewers, one CI-fix agent, an implementer for M3 and M4, a fresh one for M5.
- **The plan was wrong in a quiet place.** Plan §2 said a mismatched `y` "fails in broadcasting". True of sizes, not
  of rank: with `W = C` a `y` without `C` would line up silently. The implementer's first correction made the engine
  check structurally.
- **Latent released bugs found on the way:** the display's ratio off by `√|C|` or `√|W|` for shared data; `take`
  passing a weight through untouched; `pack_if_ragged` putting an edge-1 value on entry 0 only.
- **Tests passing for the wrong reason, caught by mutants:** the reference's "size 1 or `z`'s size" untested where
  `z` is 1 (would give `f` five times too large); the weight mask redundant except under overflow; a gauge
  comparison failing by 100% on correct code.
- **A coincidence of host, not of code.** M2's CI failure looked like M2's rounding regrouping; it was GitHub runner
  CPUs picking different OpenBLAS kernels. Pre- and post-M2 histories were bitwise equal.
- **A misattribution corrected.** The battery's `mc_sgd` mismatch was first blamed on the zero start; the reviewer
  showed a sign-gauge flip can come from any start.
- **The reversal.** Within two days, the packing investigation (2026-11-23/24) and K1 (`6229d101`) replaced M2's
  central idea — one weight whose size-1 axes carry meaning — with two named weights, and removed most of M2's new
  public names.
- **Maintainer quotes (2026-11-24, `M_ARC_DECISIONS.md`):** "it is acceptable for a side branch to be temporarily
  wrong during wip, as long as it is correct at the end."; "Trying to keep all optimization steps bitwise is an
  admirable goal but not strictly necessary."; "Comments are important. Scripted changes of comments have caused
  problems before (e.g., breaking ascii diagrams, vertically misaligning carefully handcrafted signature type
  comments, etc). When in doubt, do the review."

## 7. Doubts

- **Section 3's "as built" is partly stale.** M2's rule (one weight, size-1 axes meaningful) and its names were
  revised by K1; I did not trace which of M2's mechanics (masks, `take`'s axis of 1, packing's broadcast edge)
  survive unchanged. The K-arc surveys should settle it.
- **HANDOFF's "RESUME HERE (2026-11-23)" block** (lines 78–97) is stale: it still says "`frame_stack_shape` if the
  maintainer approves", and it names only three P19 items, pointing to LOG for the rest.
- **§4.6's prose** (open item 3) appears on no central list by name.
- **Counts that look inconsistent but are not:** part 1's 25,468 vs 25,476 battery arrays (8 `mc_sgd` losses added
  in round 1); M3's note expected six Hessian docstrings for the "gradient" sentence, M5 found four (the other eight
  point to them); M5's note planned 105 signatures, 99 were edited by script plus two classes by hand.
- **Line numbers** in the P19 items (`:114`, `:765`, ...) date from 2026-11-23 and have likely drifted.
- **Evidence not in the repository:** the battery records, the CI fix's measurement scripts (a `/tmp` session
  scratchpad) and the reviewers' check scripts were in scratch folders; I assume they are gone.
- **Who decided the name `c`** (plan Q2) and the type grammar (M1) is outside this set; the records here only
  implement them.
