# S4: splitting `backend/algebra/` into `algebraic/` and `analytic/`

_Scout, 2026-12-11. Nothing in the library was changed. Scripts used (ast, the same resolution as
`tests/test_import_graph.py`) were run from a scratch folder and are not kept; every count below can be
reproduced by the method stated beside it. Line numbers are as of `810ef41f` plus the working tree._

## 0. The answer in brief

The distinction cuts cleanly **at the level of functions** and badly **at the level of modules**.

- Only **5 wrong-way edges** appear once the analytic functions are moved, and each is fixed by moving or
  reassigning one or two functions (section 3).
- But **no module is wholly analytic**. The analytic functions of `algebra/` are about 35 functions and
  **about 1,500 of its 14,712 lines (10%)**, spread over five modules that would each have to be split:
  `tv_operations`, `utv_operations`, `fv_operations`, `ufv_operations`, `sharing`. The tools (about 4,200
  lines in seven modules) cannot leave the algebraic folder without breaking the import order in one
  direction or the other (section 2).
- So the split does **not** make `algebra/` lighter: `algebraic/` would keep 27 modules and about 13,200
  lines. What it would buy is a test that pins the principle: an algebraic function cannot call an
  analytic one. Most of the library's analytic code is not in `algebra/` at all; it is in
  `optimization/geometry.py` and the frontend (`manifold`, `shared_geometry`, `fitting`), per S2.
- If the aim is a lighter folder, a different pair cuts more cleanly and more evenly: **T3s** (`t3_`,
  `tt_`, `ut3_`, `ranks`, `stacking`: 6,982 lines) and **frames and tangents** (`fv_`, `ufv_`, `tv_`,
  `utv_`, `sharing`, the padded frames: 7,722 lines), with 4 wrong-way edges (section 7).

## 1. The 28 modules

Counts: lines from `wc -l`; defs = top-level functions and classes (ast). Kinds from `S1_functions.csv`
(T3 modules) and `S2_functions.csv` (frame and tangent modules); the two CSVs together cover every top-level
def of the folder, with no gaps and no stale rows. S1 also has a `helper` kind for private steps, shown
separately; a helper goes where its caller goes.

| Module | Lines | Defs | Alg | Ana | Tool | Helper | Verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| `__init__` | 9 | 0 | | | | | docstring only |
| `stacking` | 530 | 13 | 12 | | | 1 | wholly algebraic |
| `ranks` | 755 | 11 | 9 | | | 2 | wholly algebraic (but see note a) |
| `t3_constructors` | 95 | 3 | 3 | | | | wholly algebraic |
| `t3_conversions` | 198 | 7 | 7 | | | | wholly algebraic |
| `t3_operations` | 424 | 14 | 13 | | 1 | | algebraic; `t3_squash_tails` (note b) |
| `t3_linalg` | 999 | 22 | 13 | | 3 | 6 | algebraic and tool: the three `t3m_*` products round with `t3svd` |
| `t3_orthogonalization` | 426 | 14 | 1 | | 11 | 2 | tool; the one algebraic row is the checker `t3_orthogonality_residual` |
| `t3_svd` | 803 | 9 | | | 7 | 2 | wholly tool |
| `tt_operations` | 296 | 11 | 6 | | 1 | 4 | algebraic; `tt_squash_tails` (note b) |
| `tt_orthogonalization` | 139 | 4 | | | 2 | 2 | wholly tool |
| `ut3_constructors` | 185 | 7 | 5 | | | 2 | wholly algebraic |
| `ut3_conversions` | 276 | 5 | 5 | | | | wholly algebraic |
| `ut3_masking` | 89 | 2 | 2 | | | | wholly algebraic |
| `ut3_operations` | 403 | 16 | 12 | | 1 | 3 | algebraic; `ut3_squash_tails` (note b) |
| `ut3_linalg` | 434 | 21 | 12 | 1 | | 8 | algebraic; `ut3_norm_orthogonalized` (note c) |
| `ut3_orthogonalization` | 260 | 10 | 5 | | 2 | 3 | tool (note d) |
| `ut3_svd` | 670 | 11 | | 1 | 4 | 6 | tool; the analytic row `_reduce_left_to_right` is a private step of `ut3svd` |
| `fv_conversions` | 264 | 3 | 2 | | 1 | | algebraic and tool (`t3_orthogonal_representations`) |
| `fv_operations` | 1118 | 34 | 31 | 2 | 1 | | **mostly algebraic**; analytic: `fv_center_factors`, `fv_lift_factors`, and the container `LiftFactors` that only they and the lift use (lines 775-967, 188 lines) |
| `ufv_conversions` | 436 | 10 | 9 | | 1 | | algebraic and tool (`ut3_orthogonal_representations`) |
| `ufv_masking` | 225 | 7 | 7 | | | | wholly algebraic |
| `ufv_operations` | 884 | 31 | 28 | 2 | 1 | | **mostly algebraic**; analytic: `ufv_lift_factors`, `ufv_tied_lift_factors` and their private helpers `_real_rcond`, `_real_values`, `_real_group_levels` (lines 494-716, 215 lines) |
| `tv_operations` | 886 | 20 | 13 | 7 | | | **genuinely mixed** (445 of 886 lines analytic): the two gauge projections, the two projections onto the tangent space, `tv_corewise_lift` and its transpose with `_check_lift_lengths`, `_tied_lift_groups`, `tv_retract` |
| `utv_operations` | 802 | 25 | 18 | 7 | | | **genuinely mixed** (295 lines analytic): `utv_retract`, the two gauge projections with `_utv_oblique_gauge_step`, `utv_project_ut3_onto_tangent_space`, `utv_corewise_lift` and its transpose with `_check_uniform_lift_factors`, `_tie_group_slices`, `_group_sum` |
| `sharing` | 1220 | 32 | 24 | 6 | 2 | | **mostly algebraic** (partition bookkeeping, the tied-factor residuals, the tying tools, the filtered solves, the group mean, the weights); analytic: `fv_shared_frame_data`, `ufv_shared_frame_data`, `fv_share_tucker_variations`, `ufv_share_tucker_variations`, `fv_tied_lift_factors` (and see section 3 on `fv_tied_ambient_directions` and the two tied-variation residuals) |
| `padded_frames` | 857 | 32 | 18 | | 14 | | tool (the 18 algebraic rows are its private steps) |
| `uniform_padded_frames` | 1030 | 40 | 2 | | 38 | | wholly tool |
| **Total** | **14,712** | **414** | | | | | |

**How far the CSVs can be trusted.** I read about fifteen rows against the code; the kinds hold, with four
points to know.

- **a.** `ranks`: S1 calls all of it algebraic (shape arithmetic with a flag per end). REDESIGN §1 lists
  "rank arithmetic for minimal ranks" as analytic. The code is integer arithmetic on shapes, so S1 is right
  about the functions; the minimality is a property of what the numbers mean. It must stay algebraic in any
  case, because `t3_svd`, `ut3_svd` and the padded frames import it.
- **b.** The three `squash_tails` are tools in S1. On a T3 they are a contraction, which REDESIGN §5 calls
  "the contraction, as today": algebraic. They must be, since nine algebraic modules call `tt_squash_tails`.
  The tool `squash_tails` of decision 5 is the frame, tangent and cotangent version, which does not yet exist.
- **c.** `ut3_norm_orthogonalized` is analytic (it assumes left-orthogonal input) but its only caller is the
  algebraic `ut3_norm` (`ut3_linalg.py:210`), which orthogonalizes first. It is a step of an algebraic
  function, like `t3_norm`'s fast path, and should stay with it.
- **d.** An inconsistency: S1 calls `t3_down_orthogonalize_tucker_cores` and `t3_up_orthogonalize_tt_cores`
  tools, but their uniform twins `ut3_down_orthogonalize_tucker_cores`, `ut3_up_orthogonalize_tt_cores` (and
  the supercore versions) algebraic. They are the same kind; tool is right. It does not change any placement.
- The checkers (`*_orthogonality_residual`, `*_consistency_residual`, `*_gauge_residual`, `is_*`,
  `frame_has_minimal_ranks`) are algebraic in both CSVs: a checker runs on any input. That is consistent and
  I kept it.
- One reading I would change: `fv_tied_ambient_directions` (S2: analytic) is a clipped least-squares solve.
  Its docstring says it is exact on tied input and a least-squares fit otherwise: that is a caveat, not a
  precondition. As algebraic it resolves two wrong-way edges (section 3).

## 2. Where the tools go

The tools are 7 whole modules (`t3_orthogonalization`, `tt_orthogonalization`, `ut3_orthogonalization`,
`t3_svd`, `ut3_svd`, `padded_frames`, `uniform_padded_frames`: 4,185 lines) plus single functions in six
others. The import graph decides this question more than the taxonomy does.

| Option | For | Against (edges that would point the wrong way) |
|---|---|---|
| With `analytic/` | They exist to serve it; they are where analytic properties are established | Algebraic functions call tools. `t3_inner_product` and `t3_norm` left-orthogonalize for stability (`t3_linalg.py:200-201, 242`); `ut3_norm`, `ut3_inner` the same through `_ut3_left_orthogonalized` (`ut3_linalg.py:191-192`); the frame residuals' helper (`fv_operations.py:272`); the `t3m_*` products (`t3_linalg.py:320, 366-367, 576-579`). Fixing these means moving the T3 norm and inner product out of the algebraic folder, which is backwards |
| A third folder | Names the third kind | No position works. Below `algebraic/`: tools import algebraic code (`t3_svd` imports `t3_operations`, `tt_operations`, `ranks`, `sharing`; `padded_frames` imports `fv_operations`, `ranks`, `sharing`). Above it: the edges in the row above |
| **In `algebraic/`** (recommended) | They run on any input of consistent shapes and keep the tensor (S1's note on most of them: "preserves the open tensor"). Establishing a property, like checking one, needs nothing; only relying on it does. Zero wrong-way edges | The folder name says less about them; a reader looks for orthogonalization under "analytic" |

Recommendation: the tools stay in `algebraic/`, beside the checkers. The rule the folders then state is
"`analytic/` is what relies on a property; everything that runs on any input, including what establishes or
checks a property, is below it". That is a sharper line than the three-way taxonomy and matches the
principle's wording, "a requirement is added at the time and place it is needed".

## 3. The import graph

**Inside `algebra/` today** (module level; every import statement, function-level ones included):

| Module | Imports from `algebra/` |
|---|---|
| `stacking`, `t3_constructors`, `ut3_masking`, `ufv_masking`, `tt_operations` | nothing |
| `t3_operations` | `stacking`, `tt_operations` |
| `t3_conversions` | `t3_operations`, `tt_operations` |
| `tt_orthogonalization` | `tt_operations`; and `t3_operations`, `ut3_operations` (lines 15-16, **unused**) |
| `t3_orthogonalization` | `tt_orthogonalization` |
| `ut3_constructors` | `ut3_masking` |
| `ut3_operations` | `stacking`, `tt_operations`, `ut3_masking` |
| `ut3_conversions` | `t3_conversions`, `t3_operations`, `tt_operations`, `ut3_masking` |
| `ut3_orthogonalization` | `tt_orthogonalization`, `ut3_masking` |
| `fv_operations` | `t3_operations`, `tt_operations`, `tt_orthogonalization` |
| `sharing` | `fv_operations`, `tt_operations`, `ufv_masking`, `ut3_masking`; `tt_orthogonalization` (line 32, **unused**) |
| `ranks` | `sharing` (partition bookkeeping only) |
| `fv_conversions` | `t3_orthogonalization`, `tt_operations`, `tt_orthogonalization`, `ut3_orthogonalization` |
| `t3_svd` | `ranks`, `sharing`, `t3_operations`, `t3_orthogonalization`, `tt_operations`, `tt_orthogonalization` |
| `t3_linalg` | `fv_conversions`, `ranks`, `t3_constructors`, `t3_operations`, `t3_orthogonalization`, `t3_svd`, `tt_operations`, `tt_orthogonalization` |
| `ut3_linalg` | `t3_linalg`, `t3_operations`, `tt_operations`, `ut3_masking`, `ut3_operations`, `ut3_orthogonalization` |
| `ut3_svd` | `ranks`, `sharing`, `tt_operations`, `tt_orthogonalization`, `ut3_masking`, `ut3_operations`, `ut3_orthogonalization` |
| `ufv_conversions` | `fv_conversions`, `ranks`, `ufv_masking`, `ut3_masking` |
| `ufv_operations` | `fv_operations`, `sharing`, `stacking`, `tt_operations`, `ufv_conversions`, `ufv_masking`, `ut3_operations` |
| `tv_operations` | `fv_conversions`, `fv_operations`, `sharing`, `stacking`, `t3_conversions`, `t3_linalg`, `t3_operations`, `t3_svd`, `tt_operations`, `ut3_operations` |
| `utv_operations` | `sharing`, `stacking`, `tt_operations`, `tv_operations`, `ufv_masking`, `ufv_operations`, `ut3_masking`, `ut3_operations`, `ut3_svd` |
| `padded_frames` | `fv_operations` (`fv_variation_shapes`), `ranks`, `sharing` (`validate_sharing`) |
| `uniform_padded_frames` | `fv_operations` (`ZERO_FRAME_SEED`), `padded_frames`, `ranks`, `sharing`, `ufv_masking` |

**Between `algebra/` and the other folders.** `sampling/` imports exactly one module of `algebra/`:
`utv_sampling` imports `ufv_masking` (`sampling/utv_sampling.py:24`), which is algebraic. Nothing in
`algebra/` imports `sampling/`. `optimization/` imports 16 modules of `algebra/` (`geometry.py:60-80`,
`uniform_fitting.py:21`), both kinds; it imports from `sampling/` too.

**The wrong-way edges** under the assignment of section 4, found by building a function-level graph
(which top-level function names which function of another module) and listing every edge from a function
that stays algebraic to one that moves:

| Edge | Where | Resolution |
|---|---|---|
| `tv_to_t3` → `sharing.fv_tied_ambient_directions` | `tv_operations.py:238` | reassign `fv_tied_ambient_directions` as algebraic (a least-squares solve; section 1); it stays in algebraic `sharing` |
| `utv_to_ut3` → `sharing.fv_tied_ambient_directions` | `utv_operations.py:226` | the same |
| `fv_tied_variations_residual` → `fv_share_tucker_variations` | `sharing.py:889` | move the residual with the projection it is defined by (one function, 57 lines; its only caller is `shared_geometry.py:333`) |
| `ufv_tied_variations_residual` → `ufv_share_tucker_variations` | `sharing.py:1075` | the same (22 lines; caller `shared_geometry.py:306`) |
| `ut3_norm` (through `_norm_sq_value`) → `ut3_norm_orthogonalized` | `ut3_linalg.py:210` | reassign: it is a step of the algebraic norm and stays (section 1, note c) |

No other edge points the wrong way. Two that look as if they might do not: `SharedFrameData` is used by the
algebraic filtered solves, so it stays in algebraic `sharing` (the analytic functions import it from there);
`LiftFactors` is used only by the lift and its factors, so it moves. One edge goes from an analytic function
to a private algebraic one, `tv_project_t3_onto_tangent_space` → `t3_linalg._inner_product_frame_transpose`;
that is allowed, though a private name imported across folders is worth making public at the move.

**Folder order proposed:** `base`, `algebraic`, `sampling`, `analytic`, `optimization`, `reference`.
Putting `sampling` before `analytic` makes the test pin that the sampling code imports nothing analytic,
which is the principle ("sampling and its transposes" are algebraic). Nothing in `analytic` imports
`sampling` today; the order allows it later. The other order (`analytic` before `sampling`) is equally
consistent with today's graph but pins less.

## 4. Proposed assignment

| Module today | Goes to | New module (candidates) |
|---|---|---|
| `stacking`, `ranks`, `t3_constructors`, `t3_conversions`, `t3_operations`, `t3_linalg`, `t3_orthogonalization`, `t3_svd`, `tt_operations`, `tt_orthogonalization`, `ut3_constructors`, `ut3_conversions`, `ut3_masking`, `ut3_operations`, `ut3_linalg`, `ut3_orthogonalization`, `ut3_svd`, `fv_conversions`, `ufv_conversions`, `ufv_masking`, `padded_frames`, `uniform_padded_frames` (22 modules) | `algebraic/`, whole | unchanged |
| `tv_operations` | split: to-dense, to-T3, the stack functions, `tv_gauge_residual` stay in `algebraic/`; the 9 functions of section 1 go to `analytic/` | same name, `analytic/tv_operations`; or `tv_projections`; or `tv_metric` |
| `utv_operations` | split the same way (10 functions to `analytic/`) | `analytic/utv_operations`; or `utv_projections`; or `utv_metric` |
| `fv_operations` | split: `fv_center_factors`, `LiftFactors`, `fv_lift_factors` to `analytic/` | `analytic/fv_operations`; or `fv_lift_factors` |
| `ufv_operations` | split: `ufv_lift_factors`, `ufv_tied_lift_factors` and 3 helpers to `analytic/` | `analytic/ufv_operations`; or `ufv_lift_factors` |
| `sharing` | split: `fv_`/`ufv_shared_frame_data`, `fv_`/`ufv_share_tucker_variations`, `fv_tied_lift_factors`, `fv_`/`ufv_tied_variations_residual` to `analytic/` | `analytic/sharing`; or `shared_frames` |

`analytic/` would hold 5 modules, about 33 functions and about 1,510 lines of function bodies (plus module
headers). On names: keeping each module's own name in the new folder coins no word, at the cost that a file
importing both halves (for example `optimization/geometry.py`) needs two aliases. The other candidates are
offered only in case that is unwanted; `geometry` is avoided because it already names the optimization
geometries.

## 5. The blast radius

Counted with a script over `.py`, `.md`, `.rst` files (excluding `docs/_build`). Two variants, because
renaming `algebra/` to `algebraic/` is by itself most of the cost.

**Variant 1: rename the folder `algebra` → `algebraic` and move the analytic pieces.** Every line naming
`backend.algebra` or `backend/algebra` changes.

| Scope | Files | Lines | of which import lines | `:py:` cross-references |
|---|---:|---:|---:|---:|
| library `t3toolbox/` | 43 | 486 | 335 | 140 |
| `tests/` | 49 | 259 | 250 | 0 |
| `docs/` (mostly the how-do-I pages: 12 pages with 39-88 lines each) | 42 | 1,026 | 118 | 27 |
| `examples/` (mostly the generated how-do-I programs) | 55 | 109 | 109 | 0 |
| `dev/dry_port_t3polynomial/` | 1 | 1 | 0 | 0 |
| **Total** | **190** | **1,881** | **812** | **167** |

**Variant 2: keep the name `algebra/`, add `analytic/` beside it.** Only references to the 25 public names
that move change (plus `LiftFactors` and the private helpers, which stay inside the moved code).

| Scope | Files | Lines naming a moved function | of which fully qualified paths (prose, `:py:` links) |
|---|---:|---:|---:|
| library | 12 | 136 | 47 |
| tests | 18 | 300 | 0 |
| docs | 11 | 90 | 48 |
| examples | 14 | 34 | 0 |
| dry port | 0 | 0 | 0 |
| **Total** | **55** | **560** | **95** |

Most of these lines change only the module alias in front of the function name; each of the 55 files also
gains one import line per new module it uses. On top of either variant: about 1,650 lines of code move
(the 1,510 lines of function bodies plus headers), `tests/test_import_graph.py` changes its order tuple and
the padded-frame test's paths, and `backend/__init__.py` and `algebra/__init__.py` change their docstrings.

**Yardstick.** The five-folder move (`dev/archive/backend_folders_2026-12-08/PLAN.md`) moved 48 files
unchanged, rewrote "about 1,600 import lines in three forms, 180 references to `t3toolbox.corewise`, 100
mentions of a file path", touching "about 250 files", and expected "about two hours, most of it the suite
and the documentation build running". It was done by one script (`move.py`, kept beside the plan), with
pages and programs of the how-do-I guide regenerated together. The archive records the estimate, not the
time it actually took. Variant 1 is about the same size as that move plus the five splits; variant 2 is
about a quarter of it. The splits are the part that the earlier move did not have to do: it excluded
"renaming, splitting or merging any module", and a split is not a path rewrite, so it cannot be scripted
the same way (each moved function's callers, doctests and links have to be found by name).

## 6. Interaction with the build order (REDESIGN §10)

What the remaining slices do to the five modules that would be split:

| Slice | Touches |
|---|---|
| 2 Boundary vectors on T3s | the `t3_`, `tt_`, `ut3_`, `ranks` modules: all stay whole in `algebraic/`. No conflict with a split |
| 3 Point from the centers | the 46 carrier readers (S2), many of them in `tv_`, `utv_`, `fv_`, `ufv_operations` and `sharing`: `tv_retract`, `utv_retract`, `fv_center_factors`, the shared frame data, `tv_to_t3(include_shift=True)` |
| 4 Genuine end cores | the tools (orthogonalization, the zero-point frame, the padded frames): all stay in `algebraic/` |
| 5 Frontend nouns | the boundary precondition on the metric functions; new `squash_tails` on frames, tangents and cotangents (tools), `segment`, `concatenate` (algebraic) |
| 6-8 Geometries, Newton, corewise | `optimization/` and the frontend mostly |
| 9 Engine | `sampling/`, untouched by a split |
| 10 Names | a mechanical rename across the library |

| When | What goes wrong |
|---|---|
| Before slice 2 | Nothing is in flight now (the build is paused after slice 1), so no merge conflicts. But some functions change level during slices 3 and 5: the retractions today read the point through the carrier and need an orthonormal frame; reading the centers, they become "form `x + v` (algebraic), truncate (tool)". The lift and center factors and the tangent-space projections gain boundary arguments and a precondition. A split now would classify the code as it is and some of it would have to move again |
| Module by module, as each slice touches it | Every split lands in a commit that also edits the functions it moves, so `git log`/`blame` lose the history at the edit, and review has to separate a move from a change. The import-graph test changes in several slices |
| After, with slice 10 | One pure move, on settled code, in the slice that already rewrites names across the library: one review of mechanical diffs, one full suite. New functions from slices 3-9 land in `algebra/` meanwhile and are sorted at the end, which costs a re-read of about 40 new or changed functions |

**Recommendation: after, together with the names slice**, as one commit that only moves. In the meantime,
each slice can record the level of every function it touches (a column in S1/S2's CSVs, or a line in its
report), so the move at the end is a lookup, not a new survey. The one thing worth doing early, because it
costs a few lines and is independent of the split: delete the three unused imports
(`tt_orthogonalization.py:15-16`, `sharing.py:32`); they are edges in the tested graph that serve nothing.

## 7. Verdict

**Feasible, with named difficulties, and of limited value for the stated aim.**

- Feasible: five wrong-way edges, each fixed by reassigning one function or moving two residuals with the
  projection they are defined by; a clean folder order (`base`, `algebraic`, `sampling`, `analytic`,
  `optimization`, `reference`); the tools stay below with the checkers.
- Difficulties: five modules have to be split (the earlier move split none); about 35 functions and 1,650
  lines move; 55 files and about 560 lines of references change if the folder keeps its name, 190 files and
  about 1,900 lines if it is renamed to `algebraic/`; several of the moved functions change level during
  slices 3 and 5.
- Limited value for "algebra/ is heavy": the algebraic folder keeps 90% of the lines. The value is the
  tested statement that algebraic code never relies on a property.

**What would cut cleanly instead, if the aim is two lighter folders:** T3s against frames and tangents.

| Folder | Modules | Lines |
|---|---|---:|
| T3s | `stacking`, `ranks`, `t3_*` (6), `tt_*` (2), `ut3_*` (7) | 6,982 |
| frames and tangents | `fv_*` (2), `ufv_*` (3), `tv_operations`, `utv_operations`, `sharing`, `padded_frames`, `uniform_padded_frames` | 7,722 |

Its wrong-way edges (T3 side importing the frame side) are four: `ranks.py:16`, `t3_svd.py:21`,
`ut3_svd.py:20` import `sharing`, all for the partition bookkeeping (`validate_sharing`, `nontrivial_groups`,
`_validate_group_tucker_ranks`), and `t3_linalg.py:23` imports `fv_conversions` for `t3_corewise_frame` (used by
`t3_inner_product_corewise_transpose`). They resolve by moving the partition bookkeeping and the T3 tying
functions (`t3_`/`ut3_tie_tucker_factors`, `t3_`/`ut3_sharing_residual`, about 400 lines) from `sharing` to the
T3 side, and the one frame constructor next to its caller or the caller to the frame side. It follows the
existing prefixes, so no module except `sharing` is split. It does not express the algebraic/analytic
principle; the two splits could also be combined later (the analytic pieces all sit on the frames side).
