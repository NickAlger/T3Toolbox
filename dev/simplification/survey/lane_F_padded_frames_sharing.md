# Lane F: padded frames (rank continuation, the alignment) and shared Tucker factors

Surveyor's scope: `t3toolbox/backend/algebra/padded_frames.py` (857 lines), `uniform_padded_frames.py` (1,030),
`sharing.py` (1,220), `t3toolbox/shared_geometry.py` (439), their frontend entry points, and the optimizer seam in
`backend/optimization/{optimizers,geometry}.py`. All counts are from `grep` over `t3toolbox/`, `tests/`,
`examples/`, `docs/` on branch `graded-messages` (2026-12-08). No test was run; five small numpy snippets
confirmed facts marked "(ran)".

---------------------------------------------------------------------------------------------------------------

## 0. The mathematics, then the code against it

### 0.1 Padded and aligned frames, in a paragraph

At a rank increase, a fitted point `x_old` is zero-padded to the new ranks, giving `x0`: the same tensor. Newton
at `x0` works in the tangent space of an orthonormal **frame** of `x0`, and that frame has new slots in each of
its four rank stores (down = Tucker factors, up, left, right) whose directions are not determined by `x0`. Any
orthonormal completion of `x_old`'s own frame represents `x0`; the question is which completion makes a good
first Newton step. The **padded frame** keeps `x_old`'s frame in the leading slots and puts an orthonormal
completion in the trailing ones. The **hint-free start** chooses that completion randomly (seeded Gaussian
columns orthogonalized against the old block by QR). The **alignment** refines it toward a *hint* tensor `h`
(for Newton, the misfit gradient): a fixed-point iteration in which each pass projects `h` onto the current
frame's tangent space and, at every directed edge of the T3 tree, replaces the completion by the leading left
singular directions of the edge's "normal content" off the pinned old block. It is computed by message passing
(two sweeps plus maps) without forming the doubled-rank tangent. Passes are scheduled: a few at oversampled
ranks, one truncating to the target, then Gauss-Seidel "two-colour" passes (`('D','L')`, then `('U','R')`),
because simultaneous passes can cycle with period 2 (`tests/backend/test_padded_frame.py:1112`).

What a user calls: `newton_cg(..., padded_from=x_old)` (and `g0_reference='cone'`, which runs the same loop at
the zero tensor to get a reference gradient norm). The frame-level functions (`T3Frame.padded`,
`fv_aligned_padded_frame`, `T3Tangent.align_padded` and their uniform twins, `padded_start`) are public too.

| Mathematical object | Code (ragged) | Code (uniform) |
|---|---|---|
| frame of the zero tensor | `fv_empty_frame` padded_frames.py:224 | `ufv_empty_frame` uniform_padded_frames.py:133 |
| hint-free start (old block + seeded QR completion) | `fv_padded_frame` :286, `_padded_core` :184, `_padded_tucker_factor` :208, `_seed_rows` :163 | `ufv_padded_frame` :172, `_store_seeds` :89, `_store_completion` :117, `linalg.pad_safe_pinned_completion` |
| one alignment pass at a fixed hint projection | `tv_align_padded_frame` :591 + 13 helpers :335-588 | `utv_align_padded_frame` :615 (validation + host prep) → `_utv_align_kernel` :521 + 16 helpers |
| the loop (schedule, stop) | `fv_aligned_padded_frame` :758 → `_fv_aligned_padded_frame` :784 | `ufv_aligned_padded_frame` :930 → `_ufv_aligned_padded_frame` :957 → `_ufv_aligned_loop_kernel` :878 + 11 loop helpers |
| frame → prefix layout at the level's widths | (none needed) | `ufv_compact_frame` :720 |
| centers of the new frame (old centers zero-padded) | `_fv_padded_centers` :262 | `geometry._ufv_padded_centers` geometry.py:744 |
| Newton's start | `optimizers.padded_start` optimizers.py:977 → `_padded_start` :1049 → `_aligned_padded_frame` :1069 → `geom.aligned_padded_frame` geometry.py:419 / :967 |
| the 'cone' reference `‖Π_T(F) g(0)‖` | `_cone_reference` optimizers.py:1114 (same member, `x_old=None`) |

### 0.2 Shared Tucker factors, in a paragraph

A shared T3 is an ordinary T3 whose Tucker factors are equal within user-chosen groups of modes (SF-Tucker /
SF-ETT, arbitrary partition). There is no new class. The operations with a shared variant are:

| Operation | Mathematics | Where |
|---|---|---|
| enter the format | per group, the dominant left subspace of `[X_(i1) \| ... \| X_(ik)]`, then grouped rounding | `TuckerTensorTrain.share` → `t3_svd.t3_share_tucker_factors` (t3_svd.py:362) |
| tie a nearly tied point | per-group mean of the factors | `t3_tie_tucker_factors` sharing.py:306, `ut3_tie_tucker_factors` :378 |
| check tied | max relative deviation from the group's first factor | `t3_sharing_residual` :205, `ut3_sharing_residual` :923, predicates `*_tucker_factors_shared` |
| grouped T3-SVD | TT bonds rounded with Tucker steps skipped, then one SVD of stacked centers per group | `t3_svd._t3svd_shared` (t3_svd.py:147, 57 code lines), `ut3_svd._ut3svd_shared_supercores` (ut3_svd.py:478, 137 code) + two step bodies |
| minimal / continuation / oversampled ranks, manifold dim | the group ceiling replaces per-mode ceilings | `ranks.py`: 7 functions take `sharing` |
| tied tangent projection (manifold metric) | `Ḋ = M_g⁺[V_i1;...;V_ik]`, `V_i ← S_iᵀḊ`, `M_g` = stacked `S_iᵀ` (thin SVD; the "companion") | `fv_shared_frame_data` :485, `fv_share_tucker_variations` :574 |
| tied projection (corewise metric) | per-group mean of the variations | `fv_share_tucker_variations_corewise` :811 |
| tied embedding / retraction | common ambient direction recovered by the clipped solve, then grouped T3-SVD | `tv_to_t3`, `tv_retract` (`shared_data=`), `fv_tied_ambient_directions` :708 |
| tied exact-Hessian lift | damped filter on the group spectrum `s_g` | `fv_tied_lift_factors` :728 |
| tied weights check | as the factor check, on Tucker edge weights | 4 functions :1091-1206 |
| zero-point frame | one Haar factor per group | `fv_zero_point_frame(frame, groups)` |
| padded frames | one completion per group (members' contents side by side) | `_padded_tucker_factor`, `_down_edge`, kernel lines 566-580 |
| geometry | backend: a `groups` field on each `*GeometryOps`; frontend: a `SharedGeometry` wrapper | geometry.py:305 etc.; shared_geometry.py:75 |

---------------------------------------------------------------------------------------------------------------

## 1. Map

**`backend/algebra/padded_frames.py`** (32 defs, 4 public + 5 `ALIGN_*` constants; 366 code lines, 63 doc,
277 signature). Three layers: (a) structure helpers (`_frame_core_shapes`, `_frame_stores`, `_rank_stores`,
`_require_contains`, `_update_stores`), (b) the start (`_seed_rows`, `_embed`, `_padded_core`,
`_padded_tucker_factor`, `fv_empty_frame`, `fv_padded_frame`, `_fv_padded_centers`), (c) the step as message
passing (`_unfold`, `_fold`, `_root`, `_new_coordinates`, `_edge_content`, `_edge`, 4 message bodies, 4 edge
bodies, `tv_align_padded_frame`), (d) the loop (`_jitted`, `_aligning_pass`, `_peak`, `fv_aligned_padded_frame`,
`_fv_aligned_padded_frame`). The arithmetic of (c) is the math note's message passing, one function per kind of
directed edge; it reads well against `docs/contributor/padded_frame_internals.md`.

**`backend/algebra/uniform_padded_frames.py`** (40 defs, 5 public; 494 code, 67 doc, 301 signature). It imports
seven helpers from the ragged module (`_seed_rows, _unfold, _fold, _root, _new_coordinates, _edge_content`, the
two message scan bodies). It adds: rank-array and padding helpers; a uniform start that reproduces the ragged
seeds; a "block layout" (`[old block | new block]` per slot, static split `(Na, Rb)`); d-batched copies of five
ragged helpers; a pad-safe edge (`_pad_safe_basis`, `_u_edge`, `_u_edge_d`, `_selection`); the step kernel
behind a host-side validator/preparer; `ufv_compact_frame`; and a loop that runs either as Python loops or as
ONE `jax.jit` of the whole loop (`_record`, `_fori`, `_cond`, `_pairs_*`, `_single_*`, `_final_pass`,
`_no_pass`, `_nested_tuple`).

**`backend/algebra/sharing.py`** (31 defs, 24 public; 267 code, 530 doc). Partition handling (5 functions),
tied checks (6 + 4 for weights), the tie (2), the companion (`SharedFrameData`, `fv_/ufv_shared_frame_data`),
tied projections (corewise and manifold, ragged and uniform: 4), the tied solve and its transpose, the tied lift.

**`shared_geometry.py`** (frontend; 25 defs, 180 code). `SharedGeometry(base, sharing)` over one of four
singleton geometries, dispatching each method on `self.base is ...`; `shared`, `shared_manifold`,
`shared_corewise`; a jax pytree registration.

**Seam in `backend/optimization/`.** `optimizers.py:933-1152`: `_alignment_projector`, `_alignment_options`,
`padded_start`, `_alignment_member`, `_padded_start`, `_aligned_padded_frame`, `_cone_options`,
`_cone_reference`, `_movement_record`; `newton_cg` takes `start_frame`, `padded_from`, 6 `padded_*` and 6
`cone_*` keywords (optimizers.py:2036-2051), `gradient_descent` 6 `cone_*` (:1167-1172). `geometry.py`: each
manifold geometry has `with_frame`, `aligned_padded_frame`, `require_frame_structure`; sharing is a field
(`groups`) on every geometry class ("Sharing is a field, not a wrapper", geometry.py:30).

---------------------------------------------------------------------------------------------------------------

## 2. Call stacks

**(a) `newton_cg(MANIFOLD, ..., padded_from=x_old)`, ragged, eager.**

| # | Frame | Adds |
|---|---|---|
| 1 | `t3toolbox/optimizers.py:322 newton_cg` | frontend; `_padded_start_keywords` :262 (layer/manifold checks, drops unset options), `_old_point_data` :291 (type/shape checks, safe-mode tied + allclose checks, reduce to minimal) |
| 2 | `backend/optimization/optimizers.py:2009 newton_cg` | `_alignment_options` validation; calls `_padded_start` |
| 3 | `optimizers.py:1049 _padded_start` | **forwards only** (fetches member, projector) |
| 4 | `optimizers.py:1069 _aligned_padded_frame` | calls member; checks it returned a 4-tuple (protocol guard) |
| 5 | `geometry.py:419 ManifoldGeometryOps.aligned_padded_frame` | reads ranks from `x0`; empty frame or `self.frame(x_old)`; groups→labels (`_sharing_labels`); computes centers |
| 6 | `padded_frames.py:784 _fv_aligned_padded_frame` | knob validation; working ranks; schedule loop |
| 7 | `padded_frames.py:286 fv_padded_frame` | the start: validation, per-store `_padded_core` → `linalg.pinned_completion` → `xnp.linalg.qr` |
| 8 | `padded_frames.py:724 _aligning_pass` | `project(frame, hint)` then `step`; optional clock |
| 8a | `optimizers.py:955 project` (closure from memoized factory) | `oracle.query(..., ('g',))` then `geom.project` |
| 9 | `padded_frames.py:591 tv_align_padded_frame` | ~30 lines validation, then two message stages: `xmap/xscan` over `_up_message`, `_left/_right_message_step`, `_down_message`, `_down_edge`, `_left/_right_edge_step`, `_up_edge` |
| 10 | `_edge` :398 → `linalg.pinned_leading_columns` :940 → `xnp.linalg.svd` + `pinned_completion` → `xnp.linalg.qr` | the edge's new completion |

Depth from the frontend to the arithmetic: 10. Layers 3 and 4 do almost nothing; the public `padded_start` (layer
2b) is the same chain minus one validation.

**(b) `fv_aligned_padded_frame(x_old, ranks, hint)` (frontend, frame_variations_format.py:1750).**
frontend: `_old_frame_data` (type, structurally-zero, tied check, reduce, orthogonalize) and default projection by
hint class → `padded_frames.fv_aligned_padded_frame` :758 (**forwards only**, drops `timing`) →
`_fv_aligned_padded_frame` :784 → as (a) 7-10. Depth 5.

**(c) `ufv_aligned_padded_frame(..., use_jit=True)`.** frontend twin → `uniform_padded_frames.ufv_aligned_padded_frame`
:930 (**forwards only**) → `_ufv_aligned_padded_frame` :957 (validation, working ranks, `schedule` tuple,
`partition_static`) → `_jitted(_ufv_aligned_loop_kernel)` :878 → `ufv_padded_frame` :172 → `_fori(_oversampled_body)`
→ `_aligning_pass` :761 → `utv_align_padded_frame` :615 (validation + host prep, `partition_static`) →
`_utv_align_kernel` :521 → `_sweep` :495 → `_u_left_edge_step` :434 (**forwards only**) → `_u_left_edge` :405 →
`_u_edge` :305 → `_pad_safe_basis` :287 → `linalg.pad_safe_svd`. Then `xwhile(_pairs_cond, _pairs_body)`,
`_cond(_single_cond, _final_pass, _no_pass)`, `ufv_compact_frame`. Depth about 12. Note: under the whole-loop jit,
`utv_align_padded_frame`'s full validation (:630-685) and host prep run inside the trace on every pass call site.

**(d) `SharedGeometry.project(v)` (manifold, ragged).** shared_geometry.py:223 (4-way `if base is ...`) →
`tv_operations.tv_orthogonal_gauge_projection(..., shared_data=...)` → (unshared gauge projection, then)
`sharing.fv_share_tucker_variations` :574 → `_tied_filter` → `linalg.filtered_reciprocal`; `_tied_filtered_solve`
:667 (einsums). Depth 4; each layer computes something. The companion is built on demand by
`shared_frame_data` :199 → `fv_shared_frame_data` :485 → `fv_operations.fv_center_factors` + one SVD per group.

---------------------------------------------------------------------------------------------------------------

## 3. Findings

### Summary

| id | cat | one line | rough size | conf |
|---|---|---|---|---|
| F1 | 3, other | 12 `padded_*`/`cone_*` keywords mirror 6 loop knobs on `newton_cg` (+6 on `gradient_descent`); 4 of the 6 are never set to a non-default value outside the library | ~25 sig lines × 4 signatures, 2 validators, `_padded_start_keywords` | high |
| F2 | 3, 2iii | Schedule knobs: `oversampled_passes`, `alternate`, `tol` have no user evidence; `alternate=False` cycles; `tol` never fires in the recorded ladders | loop: ~15 lines ragged, ~25 uniform; 7 signatures | medium |
| F3 | 1 | Five uniform "d-batched" helpers are bitwise copies of ragged ones (the `C` group absorbs `d`) (ran) | ~45 lines | high |
| F4 | 2i | Uniform start reproduces the ragged start's seeds exactly (host seed placement + order-preserving pad-safe QR), although the two layers' starts differ anyway in practice | ~70 code lines (+`pad_safe_pinned_completion`, ~35 code, 55 doc) + `TestStartAgainstRagged` | high (what it does), medium (removal is safe) |
| F5 | 1 | Per-pass `timing` threaded through 2 geometry members, 2 private loop twins, 2 `_aligning_pass`, a kernel `clock` slot, and a 4-tuple protocol guard | ~50 lines + docstrings | high |
| F6 | 1 | Uniform loop runs as one whole-loop jit with lax control flow, a NaN-padded movement record and 11 helpers; the ragged loop uses a host loop around a jitted step | ~110 lines | medium (perf question) |
| F7 | 3, 4 | Public frame-level surface: 9 backend publics + 5 constants, 6 frontend entry points, `padded_start`, 3 geometry members; uniform exposes the internal "block layout" via `split` | API | medium |
| F8 | 1 | Optimizer seam forwards through 4 frames (`padded_start` → `_padded_start` → `_aligned_padded_frame` → member) with two option validators and a protocol guard | ~60 lines | high |
| F9 | 2i | Sharing "drift-form mean" written three times to make an exactly tied group a bitwise fixed point | 3 × 5 lines | high |
| F10 | 2iv / 2i | "One array object per group" aliasing (identity, not value) enforced in 5 places and asserted in doctests/tests; no library code reads identity | ~15 lines + ~20 test asserts | medium |
| F11 | 1, 4 | Three representations of one partition (labels, groups-with-singletons, nontrivial-or-`()`) and seven converters, three of them groups→labels | ~45 lines | high |
| F12 | 1 | Tied-residual loop written three times; four `*_shared` predicates are `residual <= rtol` | ~45 lines, 4 publics | high |
| F13 | 1, 3 | Sharing lives twice in the geometry layer: a `groups` field on backend geometries and a frontend `SharedGeometry` wrapper with a 4-way `if base is` dispatch, its own equality/pytree and a third label converter | shared_geometry.py 180 code | medium |
| F14 | 3 | `shared`, `shared_manifold`, `shared_corewise`: three constructors for one class | 3 publics | high |
| F15 | 3 | Tucker-weight sharing checks: 4 public functions, one library caller each (frontend `has_shared_tucker_weights`), `ut3_tucker_weights_sharing_residual` has no caller outside its predicate | ~40 code, 35 doc | high |
| F16 | other | Two seeded random frames at the zero tensor (zero-point frame for `'zero'`; the empty frame's hint-free start for `'cone'`/padded) with different seed conventions | conceptual; ~30 lines | medium |
| F17 | 2iii | `_update_stores` keeps a 2026.4.0 migration message; `utv_align_padded_frame` validates as much as it computes | ~5 + ~40 lines | high |
| F18 | 4 | Glossary: about 25 terms for this lane; 9 appear in no identifier; about 6 are needed by a user | glossary | high |

### F1. Mirrored `padded_*` and `cone_*` keyword families on the optimizers

*Category*: 3 (API surface), other. *Where*: backend `newton_cg` optimizers.py:2036-2051 (`start_frame`,
`padded_from`, 6 `padded_*`, 6 `cone_*`); backend `gradient_descent` :1167-1172 (6 `cone_*`); frontend
`t3toolbox/optimizers.py` `newton_cg` forwards all 12 (:737-740); `_padded_start_keywords` :262 (frontend);
`_alignment_options` :962 and `_cone_options` :1101 (backend validators: "max_passes=0 with an option it would
not read is an error", "cone_* set without the cone is an error").

*What is there*: the six loop knobs (`oversampling, oversampled_passes, max_passes, tol, alternate, seed`) are
repeated under two prefixes so two loops in one call can be tuned separately, each defaulting to `None` ("the
member's default"), with validators that reject combinations.

*Evidence of use* (counts of non-default settings, tests / examples / docs prose):

| keyword | tests | examples | docs |
|---|---|---|---|
| `padded_oversampling`, `padded_oversampled_passes`, `padded_alternate` | 0 | 0 | 1 each (release-notes list) |
| `cone_oversampling`, `cone_oversampled_passes`, `cone_alternate` | 0 | 0 | 0 |
| `padded_tol`, `cone_tol` | only error-path tests and one `cone_tol=0.0` (test_padded_start.py:781) | 0 | 0 |
| `padded_max_passes`, `cone_max_passes` | 9 each (mostly `=0`, the hint-free start) | 0 | 5 |
| `padded_seed`, `cone_seed` | 2 and 4 | 0 | 3 |

The user doc itself says (aligned_padded_frame.md:175) "in practice `padded_max_passes` is the knob that sets
the alignment's cost".

*Why it may be more than is needed*: 12 keywords plus two validators for what is used as 2 knobs (passes, seed),
mostly as `max_passes=0`.

*Options*:
1. One knob per loop: `padded_passes=None` (`0` = hint-free) and `cone_passes`, with the seed taken from a single
   `seed` the optimizer already has (or a constant). The other knobs become module constants of the loop. The
   validators vanish (nothing unread can be set).
2. One `alignment=AlignmentOptions(...)` (or dict) shared by both loops, for research use; `newton_cg` passes it
   through. Keeps every knob reachable without 12 keywords.
3. Keep `padded_start` (backend) as the research route with all knobs; `newton_cg` gets only `padded_from` and
   `padded_passes` (a user who needs more calls `padded_start` and passes `start_frame=`; the docstring at
   optimizers.py:1025 already shows this route).

*What would be lost*: the ability to tune `oversampling`/`alternate`/`tol` of the Newton start from `newton_cg`
directly (no test, example or doc uses it). No numerics change.

*Size*: ~25 signature lines on each of 4 signatures, `_alignment_options`, `_cone_options`, most of
`_padded_start_keywords`; tests: the error-path cases in test_padded_start.py:440-467 and
test_aligned_padded_frame_frontend.py:271-273.

*Question for Nick*: should an optimizer's keyword list carry the full option set of every sub-algorithm it runs,
or only the knobs that a measurement has shown to matter, with the full set reachable through the sub-algorithm's
own public function? (This case: 12 keywords versus 2.)

### F2. The schedule's knobs and the simultaneous-pass branch

*Category*: 3, 2iii. *Where*: `_fv_aligned_padded_frame` padded_frames.py:808-857;
`_ufv_aligned_loop_kernel` uniform_padded_frames.py:878-927, `_single_cond` :834, `_single_body` :842;
constants padded_frames.py:48-52.

*What is there*: `oversampling` (default 5), `oversampled_passes` (2), `max_passes` (10), `tol` (0.05),
`alternate` (True), `seed`. Seven public signatures carry all six.

*Evidence*: `oversampled_passes` is never set to a non-default value anywhere (0 tests, 0 examples, 0 docs).
`alternate=False` is set only in the cycle regression (`test_padded_frame.py:1112`, which shows it does not
converge) and one dispatch row (test_dispatch.py:3437). `oversampling` non-default only in the cycle test
(`=0`), dispatch rows and one docstring comparing 0 with 5. `tol`: the recorded ladders say "Every alignment
stopped on the 10-pass cap, never on `tol=0.05`" (aligned_padded_frame.md:173).

*Principle III*: the two-colour schedule is what makes the loop converge (the cycle test); keep it. Oversampling
"usually helps" (aligned_padded_frame.md:50; docstring frame_variations_format.py:1888 shows `oversampling=5`
capturing >1.2x more than 0). Keep the mechanism; the question is only how many knobs reach the user.

*Options*: (a) drop `alternate` and the simultaneous branch (always two-colour): removes ~6 lines ragged
(:851-856), `_single_cond`, `_single_body` and the `else` arm (~20 lines uniform), and the cycle test becomes a
note in the math doc. (b) make `oversampled_passes` a constant. (c) keep `tol` (cheap) but say plainly that the
cap sets the cost.

*Minimal interface*: loop functions take `max_passes` and `seed` (and `oversampling` if Nick wants the research
knob); everything else is a named constant.

*Lost*: the ability to demonstrate the period-2 cycle from the public API (it stays demonstrable from a test by
calling the step directly with `update=('D','U','L','R')`).

### F3. Five uniform helpers are exact copies of ragged ones

*Category*: 1. *Where* (uniform_padded_frames.py): `_new_coordinates_d` :272 (= `padded_frames._new_coordinates`
:366 minus the middle-axis branch), `_u_up_messages` :369 (= `_up_message` :416), `_u_down_messages` :381 (=
`_down_message` :474), `_u_content_d` :357 (= `_edge_content` :383 with one member), `_u_edge_d` :331 (=
`_u_edge` :305 with `'dC...'` strings).

*What is there*: each repeats the ragged body with contract strings `'dCik,...'` instead of `'Cik,...'`. Because
an uppercase letter in `contract` is a *group* of axes, `C` already absorbs a leading `d`. I ran each pair on
random `(3, 2, ...)` arrays: all five return **bitwise equal** results (ran).

*Option*: call the ragged helpers (and `_u_edge` for `_u_edge_d`). The uniform kernel's call sites change
names only.

*Lost*: nothing. *Size*: ~45 code+signature lines. Tests: none tied to the names (all private).

*Also noted*: `_u_left_edge` :405 / `_u_right_edge` :450 repeat the ragged `_left_edge_step` :513 /
`_right_edge_step` :540 line for line except the edge call (`_u_edge(Abar, pins, g_old, Y, rows, sel)` versus
`_edge(Abar, g_old, Y, k1)`) and the fold widths; and the four one-line `_u_*_step` / `_u_*_transport_step`
wrappers (:434-492) exist because a scan body must be module-level and `on` cannot ride in `xs` on the uniform
layer. Merging those is possible (pass the edge's extra fields in `x`, choose the edge by whether masks are
present) but is a judgement call; medium confidence it is worth it.

### F4. The uniform hint-free start reproduces the ragged seeds exactly

*Category*: 2i (bitwise/cross-layer equality of a random draw), 2iv (representation). *Where*:
`_store_seeds` uniform_padded_frames.py:89 (a host loop per core and stack element placing ragged seed rows at the
real rows "in their ragged row-major order"), the Tucker seed loop in `ufv_padded_frame` :230-237, and
`linalg.pad_safe_pinned_completion` linalg.py:1003 (host permutations so the QR runs in the ragged column order;
its only callers are the two sites in this file, linalg.py grep). Test: `TestStartAgainstRagged`
(test_uniform_padded_frame.py:154; "the uniform start reproduces the ragged one").

*Why it may be more than is needed*: the start is a random completion; its job is to be orthonormal, orthogonal
to the old block, reproducible from `seed`, and isotropic. Equality with the ragged layer's draw is not a
mathematical property, and by the docs' own account it does not hold in practice: "the ragged and the uniform
starts of the same point differ: the two layers' orthogonalizations pick different slot signs. Measured span
distances were 0.95 to 1.00" (aligned_padded_frame.md:110). It holds only when the uniform old frame is a
scatter of the ragged one, which is how the test builds it. The pad-safe pinned QR's docstring says why it
exists: "its padded twin must reproduce that order exactly, which an SVD does not" (linalg.py:1016).

*Options*:
1. Draw the uniform seeds directly in the padded layout from one keyed stream (`RandomState([seed, store, mode])`
   at the padded size, masked), and complete them with the pad-safe edge the step already has
   (`_pad_safe_basis` with `Y = seeds`, i.e. one `pad_safe_svd` of `[Abar | seeds/(4‖seeds‖)]`). A random
   Gaussian subspace ordered by singular value is still a random subspace. `pad_safe_pinned_completion` and
   `_store_seeds` go.
2. Keep the QR but drop the ragged-order placement (seeds generated at padded size).

*What would be lost*: the uniform start equals the ragged start per element on scattered inputs; the "slot `s`
seeded by row `s`" nesting property on the uniform layer (keep it if wanted: generate rows `w..w+k-1` at the
padded size). Tests: `TestStartAgainstRagged` would become a property test (orthonormal, orthogonal to the old
block, represents `x0`, deterministic). Numerics: none (both are valid completions; the aligned output "does not
depend on the representation, up to tol", aligned_padded_frame.md:113).

*Size*: ~25 lines in `_store_seeds`/seed loop, ~35 code + ~55 doc lines in `pad_safe_pinned_completion`, test
code ~60 lines.

*Question for Nick*: is a seeded random draw required to be the *same draw* on both layers (and across
backends), or only reproducible within a layer? (The same question governs the sign-fix in
`pinned_completion`, linalg.py:935-937, which is 2 lines and cheap.)

### F5. Per-pass timing plumbing

*Category*: 1. *Where*: `_aligning_pass` padded_frames.py:724 (`clock`), `_fv_aligned_padded_frame` :784
(`timing`, the public wrapper drops it :778), `uniform_padded_frames._aligning_pass` :761 (`clock` in the statics
tuple), `_ufv_aligned_loop_kernel` :878 (a `clock` slot that raises under jit, :900-902), `_ufv_aligned_padded_frame`
:957; both geometry members (`timing`, a 4-element return, geometry.py:419, :967); `_aligned_padded_frame`
optimizers.py:1069 (a guard that the member returns 4 elements, with an error message about "an older protocol");
the Geometry protocol text (optimizers.py:118-124). 48 occurrences of `clock|timing` in the two padded modules.

*What it buys*: `newton_cg(timing=True)` reports `alignment_passes` / `reference_passes` (seconds per pass), eager
only (`None` under the uniform jit). Uses: tests 12/11, docs 7/5, examples 0.

*Options*: time the alignment as a whole in `newton_cg` (it already does, aligned_padded_frame.md:153) and drop the
per-pass clock: the loops return `(frame, movements)` everywhere, the private `_fv_aligned_padded_frame` /
`_ufv_aligned_padded_frame` twins merge into the public functions, the member returns 3 elements and
`_aligned_padded_frame`'s guard goes. Per-pass time is roughly total/passes.

*Lost*: per-pass seconds (a benchmarking diagnostic). *Size*: ~50 code lines, ~30 doc lines, two private
functions, one protocol element; tests touching `alignment_passes`/`reference_passes` (~23 lines).

### F6. The uniform loop as one whole-loop jit

*Category*: 1 (with a performance question). *Where*: uniform_padded_frames.py:750-927 (`_record`,
`_aligning_pass`, `_oversampled_body`, `_pairs_cond`, `_pairs_body`, `_final_pass`, `_no_pass`, `_single_cond`,
`_single_body`, `_fori`, `_cond`, `_nested_tuple`, the kernel) plus the movement record "NaN after the last pass"
and `_movement_record` optimizers.py:1144 that strips it again.

*What is there*: the schedule written twice, once as Python control flow (ragged, padded_frames.py:837-856) and
once as `fori_loop/while_loop/cond` bodies with an explicit state tuple (uniform). The NaN-padded record is
forced by the static output shape; the docs note it "cannot tell a NaN movement from a pass that never ran".

*Why it may be more than is needed*: the ragged layer gets jit by a host loop around a memoized jitted step
(2-4 programs per level, "nothing recompiles across passes"); the uniform could do the same with a jitted step
(the kernel is already jittable) and a jitted projector. The schedule would then be written once and shared.

*Principle III*: the whole-loop jit's argument is that the projection (an oracle query) also runs inside the
program; with a host loop the projection must be jitted separately, or eager jax pays the compile storm
documented at aligned_padded_frame.md:140-148. At 10 passes per level the host dispatch overhead is small
against a projection. Not measured by me.

*Options*: (1) host loop + jitted step + jitted projector on both layers, one schedule function; (2) keep.

*Size*: ~110 lines, NaN record semantics, part of the jit compile-count tests in test_dispatch.py.

*Question for Nick*: where a loop runs a handful of iterations of heavy work, is a whole-loop jit worth a second
copy of the control flow? (Not determined without a timing at realistic sizes.)

### F7. The public frame-level surface, and the uniform "split"

*Category*: 3, 4. *Where*: backend publics: `fv_empty_frame`, `fv_padded_frame`, `tv_align_padded_frame`,
`fv_aligned_padded_frame`, 5 `ALIGN_*` constants (padded_frames.py:31-41); `ufv_empty_frame`, `ufv_padded_frame`,
`utv_align_padded_frame`, `ufv_compact_frame`, `ufv_aligned_padded_frame` (uniform :39-45). Frontend:
`T3Frame.padded`, `UT3Frame.padded` (returns `(frame, split)`), `T3Tangent.align_padded(old_tucker_ranks,
old_tt_ranks, ...)`, `UT3Tangent.align_padded(split, ...)`, `fv_aligned_padded_frame`, `ufv_aligned_padded_frame`.
Optimization: `padded_start`, and geometry members `with_frame`, `aligned_padded_frame`, `require_frame_structure`
(×2 layers).

*What a user needs*: `newton_cg(padded_from=)` and `g0_reference='cone'` (the docs' two "tools",
aligned_padded_frame.md:7-12). The frame-level functions are research tools.

*Observations*: the two `align_padded` methods take different arguments for the same thing (old ranks on ragged,
the block-layout `split` on uniform), so the uniform user must learn "block layout" and "split" to run one pass.
`ufv_compact_frame` is a step a user only needs because the uniform start/step return block layout.

*Options*: (a) keep `fv_aligned_padded_frame` / `ufv_aligned_padded_frame` and `padded_start` public; make the
start and the one-pass step backend-only (they are a pass of the loop, `max_passes=0` already gives the start).
(b) If the one-pass step stays public, have the uniform one take old ranks like the ragged one and return a
compacted frame, so "block layout" and "split" stay internal.

*Lost*: direct access to one pass from the frontend (used by docstring demonstrations of the fixed point,
frame_variations_format.py:1869-1871). Counts: `UT3Frame.padded` tests 9 / examples 1 / docs 11;
`.align_padded(` tests 4 / examples 5 / docs 6.

### F8. The optimizer seam forwards through four frames

*Category*: 1. *Where*: optimizers.py:977 `padded_start` → :1049 `_padded_start` (one line) → :1069
`_aligned_padded_frame` (call + 4-tuple guard) → member; `_alignment_member` :1038 (getattr + error);
`_cone_reference` :1114 repeats the getattr with its own message (:1130-1133).

*Options*: one private `_align(geom, oracle, batch, x0, x_old, options, use_jit)` that does getattr, calls the
member and returns; `padded_start` validates and calls it; `_cone_reference` calls it with `x_old=None`. With F5
the protocol guard goes too.

*Size*: ~35 lines, 2-3 frames off the call stack. *Lost*: nothing.

### F9. The "drift-form" group mean, for a bitwise fixed point

*Category*: 2i. *Where*: sharing.py:365-372 (`t3_tie_tucker_factors`), :442-446 (`ut3_tie_tucker_factors`),
:835-839 (`fv_share_tucker_variations_corewise`).

*What is there*:
```python
# mean = B_ref + mean(B_i - B_ref): algebraically the group mean, but an exactly-tied
# group is a bitwise fixed point ... the plain (sum B_i)/k rounds twice and perturbs the last ulp
drift = tucker_cores[group[1]] - B_ref
for ii in group[2:]:
    drift = drift + (tucker_cores[ii] - B_ref)
mean = B_ref + drift / len(group)
```
*Who relies on it*: `SharedGeometry.frame` ties every point silently, and its docstring (shared_geometry.py:178)
and the corewise retract comment (:318-324) argue "the ordinary path is unchanged to the last ulp";
test_sharing.py:175-182 asserts `array_equal` of a tie of a tied point.

*Option*: `mean = sum(cores[i] for i in group) / len(group)` (one line, or `xnp.mean(xnp.stack(...), 0)`), and
compare with tolerance in the test.

*Lost*: bitwise identity of a re-tied tied point (a last-ulp change). *Size*: ~12 lines and 2 comments; 2-3 test
asserts.

### F10. One array *object* per group

*Category*: 2iv (representation), with 2i flavour. *Where*: aliasing in `t3_tie_tucker_factors` sharing.py:374,
`fv_share_tucker_variations_corewise` :841, `geometry.t3_alias_tied_tucker_factors` geometry.py:159 (a public
function that exists only to alias), `t3_svd.py:268`, `fv_padded_frame` padded_frames.py:319-320, `_down_edge`
consumers :673. Asserted by `is` in 7 doctests (tucker_tensor_train.py:1289, 4503, 4508, 4588, 4597, 4793;
shared_geometry.py:107) and ~16 test lines (test_sharing.py:165, 230, 293, 325, 345, 362, 400 ...).

*Why it may be more than is needed*: the mathematics is equality of values. No library code tests identity to
decide anything (grep for `] is ` in `t3toolbox/`: only doctests). Identity does not survive a jax pytree
round trip, `jit`, or a uniform↔ragged conversion, so it cannot be a guarantee anyway. `t3_alias_tied_tucker_factors`'s
docstring gives the reason: "a downstream consumer that checks identity ... sees one factor per group". The
docs present it as the format ("the same array at every group mode", sharing.md:20).

*Option*: state the format as equal values; drop `t3_alias_tied_tucker_factors` (5 code, 6 doc) and the
"SAME array object" comments; doctests show `has_shared_tucker_factors` instead of `is`.

*Lost*: a memory saving where the same object is reused (the docs say the storage is "deliberately redundant"
anyway, sharing.md:21). *Confidence*: medium (did not check every consumer of a tied point for an aliasing
assumption, e.g. in-place updates; none use in-place ops in numpy that I saw).

### F11. Three representations of a partition and seven converters

*Category*: 1, 4. *Where*:

| representation | example | built by |
|---|---|---|
| labels (the user spec) | `(0, 1, 1)` | user; `groups_to_labels` sharing.py:172; `_sharing_labels` geometry.py:242 (labels `d+k`); `_labels_from_partition` shared_geometry.py:419 (labels `'g%d'`) |
| groups, singletons included | `((0,), (1, 2))` | `validate_sharing` :70, `_groups_from_labels` :112 (no size check) |
| nontrivial groups / `()` for unshared | `((1, 2),)` / `()` | `nontrivial_groups` :152, `canonical_groups` :135 |

74 library functions take `sharing` (labels), 18 take `groups`, 25 take `shared_data` (AST count). The backend
geometry stores `canonical_groups` (`()` when unshared) and converts back to labels to call the padded-frame loops
(`_sharing_labels`, geometry.py:461, :1015); the frontend wrapper stores labels and a partition and converts the
partition back to labels for its pytree (`_labels_from_partition`).

*Why it may be more than is needed*: one mathematical object, a partition of the modes. Three groups→labels
converters exist because two callers needed labels again after canonicalizing.

*Options*: pick one internal form, the full canonical groups (singletons included; unshared = all singletons),
which every algorithm can loop over without a special case (`fv_padded_frame` already does:
`groups = tuple((i,) for i in range(d)) if sharing is None else ...`, padded_frames.py:309). Labels are accepted
only at the frontend and converted once. `canonical_groups`'s reason for `()` is a single jit-key form for the
unshared case; the all-singleton tuple is equally unique for a given `d`. Then: `groups_to_labels`,
`_sharing_labels`, `_labels_from_partition`, `canonical_groups`, `nontrivial_groups` (as a separate public) can go;
backend functions take `groups`.

*Lost*: the `()`-means-unshared shortcut that dispatches `t3svd(sharing=all singletons)` to the literal unshared
sweep "bit-identical" (sharing.md:63) — which would become a `all(len(g)==1 ...)` test at the dispatch.
*Size*: ~45 code lines, ~60 doc lines; signature change on ~30 backend functions (a convention change, so
every wrapper's tests). *Confidence*: high on the duplication; the migration cost is real.

*Question for Nick*: should the backend take the user's spelling (labels) or one canonical mathematical form
(the partition), converting once at the frontend?

### F12. The tied-residual loop three times; four predicates

*Category*: 1, 3. *Where*: the group-deviation loop in `t3_sharing_residual` :258-272, `ut3_sharing_residual`
:964-978 (identical body after masking), `_weights_deviation` :1095-1109 (same, axis=-1). Predicates that are
`residual <= rtol`: `t3_tucker_factors_shared` :303, `ut3_tucker_factors_shared` :994, `t3_tucker_weights_shared`
:1171, `ut3_tucker_weights_shared` :1206 (each with a signature of 8-10 lines and a docstring).

*Option*: one `_group_deviation(arrays, groups, core_axes)` used by all three; `ut3_sharing_residual` =
mask then call. The predicates are one comparison a caller can write; each has exactly one library caller (the
frontend `has_shared_*` method).

*Size*: ~30 code lines, 4 public functions (with ~30 doc lines). Tests: 7+3+1 references to the predicates.

### F13. Sharing in the geometry layer twice: a field and a wrapper

*Category*: 1, 3. *Where*: backend: `groups` field on `ManifoldGeometryOps` geometry.py:305,
`CorewiseGeometryOps` :561, `UniformManifoldGeometryOps` :798, uniform corewise; `with_sharing` constructors
(4); the module says "Sharing is a field, not a wrapper. One class, one code path" (geometry.py:30-34).
Frontend: `SharedGeometry` (shared_geometry.py:75) wraps the four frontend singletons; every method is an
`if self.base is ...` chain over four bases (`project` :228-248, `retract` :293-340, `project_ambient`, `transport`,
`frame`, `shared_frame_data`); its own `__eq__`/`__hash__` keyed on a partition (:152-161); a pytree registration
(:411-439). The optimizers convert it to the backend field (`fitting._sharing_of`, `backend_geometry`,
fitting.py:1013-1034) and special-case it in `_require_layer`, `_is_manifold` (fitting.py:986-1010).

*What the wrapper adds over the backend*: frontend methods on `T3Tangent`/`T3Frame` objects (the safe-mode tied
checks, the silent tie in `frame`). Its arithmetic is the backend's.

*Options*:
1. Mirror the backend design in the frontend: the frontend geometries carry `sharing` (e.g.
   `MANIFOLD.with_sharing(sharing)` returning a geometry of the same class); the 4-way dispatch collapses into the
   existing per-class methods with an `if self.groups:` branch, as the backend has.
2. Keep the wrapper but have it hold a backend geometry and delegate, removing the per-base branches.

*Lost*: nothing mathematical; a public class name (`SharedGeometry`, docs 27 mentions). *Size*: most of
shared_geometry.py's 180 code lines, plus the special cases in fitting.py. *Confidence*: medium (I did not read
the frontend `manifold.py` geometry classes in full, so I have not verified that each wrapper method maps to an
existing method plus one branch).

### F14. Three constructors for one class

*Category*: 3. *Where*: `shared(base, sharing)` :390, `shared_manifold(sharing)` :401, `shared_corewise(sharing)`
:406 (ragged only; no uniform shorthands). Uses: `shared_manifold` tests 35 / examples 5 / docs 11;
`shared_corewise` 15 / 1 / 9; `shared(` 28 tests. *Option*: one constructor (or none, if F13 option 1).
*Size*: 2 publics, ~6 lines.

### F15. Tucker-weight sharing checks

*Category*: 3. *Where*: sharing.py:1091-1206: `_weights_deviation`, `t3_tucker_weights_sharing_residual`,
`t3_tucker_weights_shared`, `ut3_tucker_weights_sharing_residual`, `ut3_tucker_weights_shared`.
`ut3_tucker_weights_sharing_residual` has 0 callers outside sharing.py and 0 tests; the others have one library
caller each (`has_shared_tucker_weights` on the two frontend classes). *Option*: fold into F12's single helper;
drop the uniform residual's public name. *Size*: ~25 code, ~35 doc.

### F16. Two random frames at the zero tensor

*Category*: other (two conventions for one idea). *Where*: `fv_zero_point_frame` (fv_operations.py:627, 44 code,
79 doc; Haar Tucker rows from `RandomState([seed, key])` + identity-prefix TT cores; used by `g0_reference='zero'`)
and the hint-free start from `fv_empty_frame` (padded_frames.py:224 + `fv_padded_frame`;
`RandomState([seed, store tag, key])`, all four stores seeded; used by `'cone'` with 0 passes and by a structurally
zero `padded_from`). Both use `ZERO_FRAME_SEED` (fv_operations.py:598, "a fixed CONVENTION, not a tunable", yet
exposed as `seed`/`padded_seed`/`cone_seed`). The docs must explain the difference: "`cone_max_passes=0`
evaluates it at the zero tensor's hint-free start, which is a different frame from `'zero'`'s ... so the two
references differ" (aligned_padded_frame.md:86). A stale test docstring still says the opposite
(test_padded_start.py:20, "`cone_max_passes=0` equals `'zero'`"; the test body at :397 says it no longer does).

*Option*: define the zero-point frame as the hint-free padded frame of the empty frame
(`fv_padded_frame(fv_empty_frame(shape), ranks)`), retiring `fv_zero_point_frame`/`ufv_zero_point_frame`'s
separate convention. *Lost*: the numerical value of the `'zero'` reference changes (a different random frame);
no numerical property is lost. *Confidence*: medium (did not check what else uses `zero_point_frame`; 17+9
identifier hits).

### F17. Compatibility message and validation volume

*Category*: 2iii; validation. `_update_stores` padded_frames.py:67-70 carries a 2026.4.0 migration message ("the
2026.4.0 form, whose 'U' was the Tucker store"), tested by test_uniform_padded_frame.py:516. Validation volume (one
line, as asked): `tv_align_padded_frame` ~30 of 88 code lines, `utv_align_padded_frame` ~40 of 78,
`ufv_padded_frame` ~20 of 71, `_fv/_ufv_aligned_padded_frame` ~12 each; mostly store-arithmetic consistency
checks that the matcher arc could absorb.

### F18. Nomenclature

See section 7 (the table). Headline: about 25 glossary terms serve this lane; 9 appear in no identifier (doc
words only: hint-free, old block, new block, block layout, two-colour, captured hint energy, cone merit, fixed
point, representation dependence, store transport, seed rows); a user of `newton_cg(padded_from=)` needs about 6.

---------------------------------------------------------------------------------------------------------------

## 4. What the padded-frame code guarantees beyond the mathematics (question 2)

| Guarantee | Code that provides it | Who relies on it | Without it | Verdict |
|---|---|---|---|---|
| **Old block kept bitwise** (`x_old`'s frame in the leading slots) | None extra. The old block is concatenated, never recomputed: `_padded_core` :205, `_edge`'s `concatenate([Abar, P])` :535, `_new_coordinates`' `head` slice :373-379, uniform `_pad_trailing` of the A-block | `_fv_padded_centers` :262 and `_ufv_padded_centers` (old centers zero-padded are centers of the new frame); `require_frame_structure`; docs | Centers would still be valid to rounding if the old block were recomputed. But holding it fixed is the algorithm ("pinned") and costs nothing. | Keep the code; drop the word "bitwise" from docs/signature comments (:294-297, :603). It is a by-product, not a cost. |
| **Sign-fixed QR** | `pinned_completion` linalg.py:935-937 (2 lines); `pad_safe_pinned_completion` :1087 | the start's determinism across backends (numpy vs jax Householder signs), F4's cross-layer equality | A completion unique only up to column signs; the start would depend on the LAPACK build (it already does per the docs) | Cheap; keep or drop, no real cost either way (2i, trivial). |
| **"No tolerance"** (no rank decided from content) | `pinned_leading_columns` completes a rank-deficient content by QR instead of thresholding; uniform `_pad_safe_basis` + host `_selection` | jit (static shapes), degenerate hints (`test_degenerate_hints` test_padded_frame.py:680), the zero tensor needing no special case | Data-dependent ranks: not jittable, and degenerate content would need a branch | **Essential** (principle III and jit). Keep. |
| **Completion orthonormal** | QR / SVD completion | everything (a frame must be orthonormal) | — | **Essential.** Keep. |
| **Seeded Gaussian streams keyed by (seed, store, mode), slot-indexed** | `_seed_rows` :163 (1 line), `_SEED_TAGS` | reproducibility of a run (legitimate); "successive starts never reuse a seed" (D-41: an earlier convention repeated a span at coordinate-structured points, test_uniform_padded_frame.py:242-260) | An unkeyed draw would make a start depend on call order | Keep the keyed stream (cheap, a real user need). The *cross-layer placement* of the same rows (F4) is the costly part and is separable. |
| **`ZERO_FRAME_SEED`** | constant fv_operations.py:598; default of 6 signatures + 2×6 optimizer keywords | reproducibility | — | Keep as a default; whether `seed` needs to be a keyword on 7+ signatures is F1/F2. |
| **Representation dependence** (documented) | none: a caveat that follows from seeding in the old frame's basis | docs only (aligned_padded_frame.md:101-117, a glossary term) | — | A sentence ("the start depends on the old frame's basis; the aligned frame does not, to `tol`"), not a named concept. |
| **Movement arrays, NaN after the last pass** (uniform) | `_record` :750, `xnp.full(..., nan)` :910, `_movement_record` optimizers.py:1144 strips it | `stats['start_movements']`, `cone_movements` | — | Forced by the whole-loop jit (F6). Disappears if the uniform loop becomes a host loop. |
| **Stop rule: a NaN never stops the loop** | `_peak` uses `np.max` | correctness under a NaN hint | — | Keep (one line). |
| **Stats: per-pass seconds** | F5 | benchmarking | — | Candidate to drop. |
| **"garbage changes nothing, bitwise"** (uniform) | masking once at entry | tests `test_garbage_changes_nothing` (test_uniform_padded_frame.py:209, :414) | — | The masking is needed for correctness (junk must not contract); the *bitwise* assertion is a test choice; a tolerance would do. |

Reproducibility of a random start is a user need and is cheap (keyed stream + seed). Bitwise preservation of the
old block costs nothing. The only costly guarantee is F4's cross-layer equality of the draw.

---------------------------------------------------------------------------------------------------------------

## 5. Ragged versus uniform padded frames (question 4)

| uniform adds | lines (code) | why | duplication? |
|---|---|---|---|
| `_rank_array` | 9 | per-element ranks over the stack (uniform ranks may vary per element) | no |
| `_pad_trailing`, `_pad_mask` | 3 | block layout | no (small) |
| start: `_store_seeds`, `_store_completion`, seed loop, `ufv_padded_frame` | ~95 | block layout + reproduce ragged seeds (F4) | partly 2i |
| `_new_coordinates_d`, `_u_up_messages`, `_u_down_messages`, `_u_content_d`, `_u_edge_d` | ~45 | none: bitwise equal to ragged (F3) | **yes** |
| `_pad_safe_basis`, `_u_edge`, `_selection` | ~22 | the edge with masks: one `pad_safe_svd` of `[Abar \| Y⊥/(4‖Y⊥‖)]`, pins lead because σ=1 > 1/4 | no: the masked form of `pinned_leading_columns` (needed) |
| `_u_left_edge`, `_u_right_edge` + 4 step wrappers | ~32 | mask-aware edge; module-level scan bodies | mostly yes (repeats ragged bodies) |
| `_sweep` | 5 | a scan over a stacked axis with an empty case | no |
| `_utv_align_kernel` | 69 | the step on supercores, maps as batched contractions | parallel to `tv_align_padded_frame` step 1/2 (different data layout; not mergeable as is) |
| `utv_align_padded_frame` (validation + host prep) | 78 | masks, rows, pins, selections, group tables into a static skeleton | about half is validation |
| `ufv_compact_frame` | 23 | block layout → prefix layout at the level's widths, so Newton reuses compiled programs | no: needed because of block layout (performance: no recompiles) |
| loop: 12 helpers + kernel + private twin | ~110 | whole-loop jit (F6), timing (F5) | the schedule is written twice |

Block layout earns its keep: a static split `(Na, Rb)` lets the kernel slice old/new blocks statically while
per-element ranks vary, and the compaction makes the output reuse Newton's compiled programs. What does not earn
its keep: ~45 lines of exact duplicates (F3), ~30 of near-duplicates, the cross-layer seed placement (F4), and the
second copy of the schedule (F6). Leaking block layout to users (`UT3Frame.padded` returns a split) is F7.

---------------------------------------------------------------------------------------------------------------

## 6. Sharing: function table and threading (question 5)

### 6.1 `sharing.py`

Code lines from functions.csv (non-blank, non-comment, after the docstring). "Lib" = library callers outside
sharing.py; "T/E/D" = tests / examples / docs mention lines.

| name | line | code | doc | mathematical function | lib callers | T/E/D |
|---|---|---|---|---|---|---|
| `validate_sharing` | 70 | 9 | 27 | labels → partition (with singletons), equal mode sizes | 21 | 34/3/6 |
| `_groups_from_labels` | 112 | 14 | 3 | labels → partition (no size check) | 1 (shared_geometry) | 0 |
| `canonical_groups` | 135 | 4 | 7 | labels → nontrivial partition, `()` if none | 13 | 7/0/1 |
| `nontrivial_groups` | 152 | 1 | 14 | groups of size ≥ 2 | 23 | 20/0/0 |
| `groups_to_labels` | 172 | 6 | 9 | partition → labels | 2 (tv/utv_operations) | 0 |
| `_validate_group_tucker_ranks` | 192 | 6 | 1 | equal Tucker ranks in a group | — | — |
| `t3_sharing_residual` | 205 | 21 | 38 | `max_g max_i ‖B_i − B_g0‖/‖B_g0‖` | 5 | 9/3/10 |
| `t3_tucker_factors_shared` | 275 | 1 | 20 | residual ≤ rtol | 1 | 7/3/6 |
| `t3_tie_tucker_factors` | 306 | 16 | 40 | `B_i ← mean_{j∈g} B_j` | 12 | 29/3/9 |
| `ut3_tie_tucker_factors` | 378 | 16 | 41 | same, supercore | 2 | 0/1/3 |
| `SharedFrameData` | 453 | — | 23 | per group: centers, thin SVD of `M_g = [S_i1ᵀ;...]` | 20 | 2/0/1 |
| `fv_shared_frame_data` | 485 | 19 | 53 | frame → companion (zipper centers, one SVD per group) | 6 | 29/1/6 |
| `fv_share_tucker_variations` | 574 | 14 | 44 | tied projection, manifold metric: `V ← M_g M_g⁺ V` | 2 | 11/0/1 |
| `_tied_filter` | 647 | 4 | 6 | `f(s_g)`: clipped or damped reciprocal | — | — |
| `_tied_filtered_solve` | 667 | 8 | 6 | `Ḋ = V_Mᵀ f(s) U_Mᵀ [V_i]` | — | — |
| `_tied_filtered_solve_transpose` | 690 | 6 | 4 | its transpose | 2 (lift) | 0 |
| `fv_tied_ambient_directions` | 708 | 3 | 7 | `Ḋ` per group (exact solve) | 4 | 2/0/0 |
| `fv_tied_lift_factors` | 728 | 4 | 66 | lift factors + tied filters | 9 | 15/0/4 |
| `fv_share_tucker_variations_corewise` | 811 | 11 | 11 | tied projection, Euclidean: per-group mean | 3 | 4/1/4 |
| `fv_tied_variations_residual` | 846 | 14 | 34 | `‖Π_sh V − V‖/‖V‖` | 1 | 6/2/7 |
| `_validate_group_tucker_rank_masks` | 910 | 6 | 1 | equal masks in a group | — | — |
| `ut3_sharing_residual` | 923 | 22 | 23 | as `t3_sharing_residual`, masked | 3 | 2/0/5 |
| `ut3_tucker_factors_shared` | 981 | 1 | 3 | residual ≤ rtol | 1 | 3/4/7 |
| `ufv_shared_frame_data` | 997 | 2 | 19 | mask, then `fv_shared_frame_data` | 7 | 15/1/4 |
| `ufv_share_tucker_variations` | 1028 | 7 | 6 | mask, ragged call, re-mask | 2 | 6/0/2 |
| `ufv_share_tucker_variations_corewise` | 1048 | 6 | 2 | mask, ragged call | 3 | 2/1/3 |
| `ufv_tied_variations_residual` | 1062 | 9 | 7 | as ragged, masked | 1 | 7/1/3 |
| `_weights_deviation` | 1091 | 15 | 3 | as the factor residual, on vectors | — | — |
| `t3_tucker_weights_sharing_residual` | 1112 | 12 | 26 | weight deviation | 1 | 2/0/0 |
| `t3_tucker_weights_shared` | 1159 | 1 | 4 | ≤ rtol | 1 | 1/0/0 |
| `ut3_tucker_weights_sharing_residual` | 1174 | 8 | 3 | masked | 0 | 0/0/0 |
| `ut3_tucker_weights_shared` | 1195 | 1 | 2 | ≤ rtol | 1 | 0/0/1 |

Doc:code ratio 2:1 (530:267). The companion, the tied projection and the tied lift (≈60 code lines) are the
mathematical core and read cleanly; the uniform functions are thin mask-then-ragged wrappers (good reuse).

### 6.2 How sharing threads through the library

- A `sharing=` parameter on **74** functions (AST count): 13 in sharing.py, 10 on `TuckerTensorTrain`, 7 in
  `ranks.py`, 5 on `UniformTuckerTensorTrain`, 9 in the padded-frame modules, 3+3 in the frame formats, 3 t3_svd,
  3 ut3_svd, 2 manifold, and others. `groups=` on 18, `shared_data=` on 25 (tv/utv operations: projection,
  embedding, retraction).
- Special branches: grouped T3-SVD (`_t3svd_shared` 57 code; `_ut3svd_shared_supercores` 137 code + two step
  bodies 30, the steps near-copies of each other differing in one SVD call — a sibling to report to the SVD lane);
  `ranks.py` group ceilings; the padded frames (one completion per group: `_padded_tucker_factor` keyed by the
  group's first mode, `_down_edge` stacking members, kernel :566-580 with `members/valid/first/group_of` tables);
  `fv_zero_point_frame(groups)`; the lift (`_lift_sigma_min` geometry.py:198); the geometries (a field) and the
  frontend wrapper.

### 6.3 Is the cost proportionate; simpler ways to offer it

The mathematical core (companion, tied projections, grouped SVD, group ceilings, tied lift) is a real
generalization with stability content (the thin SVD of `M_g` rather than a Gram solve, sharing_internals.md:45;
keep). The cost beyond it is in representation: three partition forms (F11), identity aliasing (F10), bitwise
mean (F9), duplicated residuals and predicates (F12, F15), and two geometry designs (F13, F14).

Could sharing be offered **only as a geometry wrapper**? No: `share`, grouped `t3svd`, `rank_adjustment_sweep`,
minimal/continuation ranks and the padded frames all need the partition, because they produce or round a point
that must stay tied. But many of the 74 `sharing=` parameters are pass-throughs: e.g. the frontend padded-frame
functions take `sharing` only to reduce `x_old` and to pass to the loop, while the optimizer path already knows it
from the geometry. A plausible smaller surface: `sharing=` on the point operations that must preserve tying
(`share`, `t3svd`, `rank_adjustment_sweep`, the rank functions) and on the geometry; everything downstream of a
geometry reads it from there.

### 6.4 `shared_geometry.py`: what the wrapper does; are `shared`, `shared_manifold`, `shared_corewise` needed

The wrapper adds frontend methods that tie: `frame` (silently ties the point), `project` (tied projection),
`retract` (tied retraction with safe-mode tied checks), `project_ambient`, `transport`, `randn`. Arithmetic is all
backend. It is consumed by the optimizers only through conversion to the backend's `groups` field. One
constructor suffices (F14); with F13 option 1 none is needed.

---------------------------------------------------------------------------------------------------------------

## 7. Nomenclature (question 6)

"Ident" = appears in an identifier or parameter in `t3toolbox/`; "doc only" = only in prose (docstrings, docs).
"User" = needed to use `newton_cg(padded_from=)` / `'cone'` or the shared format; "dev" = needed to maintain.

| term | in code? | user / dev | candidate |
|---|---|---|---|
| padded frame | ident (`fv_padded_frame`, module names) | user (research), dev | keep |
| aligned padded frame | ident (`aligned_padded_frame` ×25) | user | keep (the feature's name) |
| alignment pass | doc only (2 lib, 3 docs) | dev | merge into "pass" |
| hint | ident (`hint` ×142) | user (research) | keep |
| hint-free start | doc only (`T3Frame.padded`) | user | merge: "the random start" / "the start" |
| old block / new block | doc only | dev | keep as plain words, drop from glossary |
| block layout | doc only (+ `split`) | dev, and uniform user via `split` (F7) | internal only if F7(b) |
| compaction | ident (`ufv_compact_frame`) | dev | keep internal |
| completion | ident (`pinned_completion`) | dev | keep (standard linear algebra) |
| pinned completion | ident | dev | keep, one entry with completion |
| seed rows | doc only (`_seed_rows`) | dev | drop (the code says it) |
| schedule | ident (`schedule` tuple in uniform kernel) | dev | drop from glossary |
| two-colour pass | doc only (`_COLOURS`, `alternate`) | dev | merge into "schedule" prose; drop if F2(a) |
| movement | ident (`movements` ×91) | user (stats) | keep |
| captured hint energy | doc only | dev (math note) | drop from glossary (math note term) |
| cone merit | doc only | dev (math note) | drop from glossary |
| fixed point | doc only | dev | plain word, drop from glossary |
| representation dependence | doc only | dev | drop (a sentence in the docs) |
| store transport | doc only (`transported` in comments) | dev | drop; say "a store not updated keeps its completion, re-expressed" |
| carrier | ident (`carrier` ×30 in comments/locals) | dev | keep (names `left[d-1]`, `right[0]`) |
| slack | prose (not padded-frame specific) | user (ranks) | not this lane |
| empty frame | ident (`fv_empty_frame`) | dev | keep |
| zero-point frame | ident (`fv_zero_point_frame`) | user ('zero' reference) | merge with empty-frame start if F16 |
| structurally zero | ident (`_structurally_zero` ×3 copies) | user (rank-0 `x_old`) | keep; dedupe the three helpers |
| sharing spec | doc only | user | merge into "sharing" |
| sharing group | prose (58) | user | keep ("group") |
| group ceiling | prose (`ceiling` locals) | user (ranks) | keep |
| group spectrum | prose (`svd_s`) | user (diagnostic) | keep |
| grouped T3-SVD | prose | user | merge: "`t3svd(sharing=)`" |
| tied | ident (×301) | user | keep |
| tied projection | prose | dev | merge into "tied" |
| shared geometry | ident (`shared_geometry`, `SharedGeometry`) | user | keep or retire with F13 |

A user of the feature needs: aligned padded frame, hint (research), movement, structurally zero, sharing/group,
tied, group spectrum/ceiling. About 12 terms are math-note or developer vocabulary that the glossary need not
carry.

---------------------------------------------------------------------------------------------------------------

## 8. What is right and should stay

- **The step as message passing** (padded_frames.py:335-705). One function per kind of directed edge, matching
  the math note; it never forms the doubled-rank tangent ("nothing wider than old + 2k is factorized"). This is
  the performance core. Keep.
- **The two-colour schedule.** Required for convergence (cycle test). Keep (as the only schedule, F2).
- **Pinned completion without tolerances**, and the uniform edge's single `pad_safe_svd` of
  `[Abar | Y⊥/(4‖Y⊥‖)]` with a host one-hot selection: jittable, no content-dependent ranks, degenerate hints
  handled uniformly. Essential.
- **The empty frame** as the zero tensor's frame: the cone reference and a rank-0 `padded_from` run the same code
  with no special case. Good design.
- **Block layout and compaction** on the uniform layer (static slicing under varying per-element ranks; output
  reuses Newton's compiled programs). Keep, internally.
- **The optimizer seam's protocol** (geometry members `with_frame`, `aligned_padded_frame`,
  `require_frame_structure`): the optimizer imports no T3 module. Keep the idea; slim the forwarding (F8).
- **The sharing companion** (`SharedFrameData`, zipper-recomputed centers, thin SVD of `M_g`): stability
  measured (float32 trailing spectrum 7.5e-5 vs 3.1e-1 for Gram-eigh). Keep.
- **Uniform sharing functions as mask-then-ragged wrappers** (`ufv_shared_frame_data`,
  `ufv_share_tucker_variations`): the right kind of reuse.
- **"Sharing is a field" in the backend geometry**: one class, one path. This is the design the frontend could
  follow (F13).

---------------------------------------------------------------------------------------------------------------

## 9. Themes (as principles)

1. **A random draw needs to be reproducible, not identical across layers or backends.** Settles F4, the sign-fix,
   and the "bitwise" test assertions on starts. The only costly instance is the uniform start's seed placement.
2. **Equality of values, not identity of arrays or last ulps.** Settles F9 (drift-form mean), F10 (one array
   object per group), "old block bitwise" wording, "garbage changes nothing bitwise" tests.
3. **A sub-algorithm's full option set lives on its own function; a caller exposes the knobs that measurement
   showed matter.** Settles F1, F2, and the 7 signatures repeating 6 knobs.
4. **One internal form per mathematical object, converted once at the frontend.** Settles F11 (partition forms)
   and, by the same logic, F7(b) (block layout kept internal; ragged and uniform one-pass take the same arguments).
5. **When `C` is a group, a d-batched copy is the same function.** Settles F3 and probably siblings elsewhere in
   the uniform layer (worth a grep for `'dC` strings library-wide).
6. **A diagnostic that needs plumbing through every layer (per-pass timing, NaN-padded records) should earn it
   by use.** Settles F5 and part of F6.

---------------------------------------------------------------------------------------------------------------

## 10. Not determined

- **F6's performance**: whether a host loop with a jitted step and a jitted projector matches the whole-loop jit
  on the uniform layer at realistic sizes (A100, d=6-24). Needs one timing.
- **F13**: whether every `SharedGeometry` method maps to an existing frontend geometry method plus one branch; I
  did not read `manifold.py`'s and `uniform_manifold.py`'s geometry classes in full.
- **F10**: whether any consumer mutates a tied factor in place (which would make aliasing observable); none seen.
- **F16**: all users of `fv_zero_point_frame` (17 identifier hits) and whether `'zero'`'s Haar/identity-prefix
  structure matters to any test of exact values.
- **Grouped SVD**: `_ut3svd_shared_supercores` (137 code) and the plain/pad-safe step pairs look like near-copies
  of the unshared sweep's; belongs to the SVD lane, not read in depth here.
- The F11 migration cost (a convention change on ~30 backend signatures) is estimated, not counted precisely.
