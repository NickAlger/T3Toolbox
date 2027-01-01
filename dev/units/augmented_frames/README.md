# U36. The augmented frames: three operations in place of what is there

**State.** Opened on 2026-12-31 by the maintainer, for after U25: "There are too many problems to address here." Not sized. Nothing below is a design beyond the three operations he named.

## What is wanted

Three operations, as the maintainer stated them:

1. **The frame at the zero tensor.** A function that creates a frame at the zero tensor of a given shape and ranks, with Haar-random Tucker factors and identity TT cores.
2. **A frame of increased ranks.** A function that takes a frame and returns another of increased ranks. The span of the returned frame contains the span of the original. Its ranks are the orthonormal ranks that belong to the new ranks the user gives. It is orthonormal. The extra basis is a Haar-random completion.
3. **Alignment.** A function that aligns a frame with a hint by fixed-point iteration. The initial frame need not have any special structure. The returned frame is orthonormal and has the orthonormal ranks that belong to the input.

Behind them: the object is the span of a frame; the frame and its ranks are a representation of it, and gauge. So lowering target ranks to minimal ones in the augmented frame is intended.

## Where the work is (2026-12-31)

**The ragged layer is done**: `t3toolbox/backend/algebra/augmented_frames.py`, its docstrings and its tests (`tests/backend/test_augmented_frame.py`) say what it does. Scripts that compared ways to organize the loop are outside the repository, in
`/media/nick/Expansion/t3toolbox_work/augmented/` (`measure_*.py`).

**The uniform layer is not begun.** Its functions have the old schedule, which `fitting.augmented_start` keeps for both layers. Its tests use the old ragged code as their reference, kept for that alone in
`tests/backend/_ragged_augmented_frames_before.py` and `_ragged_augmented_frame_cases_before.py`; both go when the uniform functions are rewritten.

The table below is of before this work.

## What is there, against that (read from signatures, docstrings and `docs/aligned_augmented_frame.md` on 2026-12-31; not run)

| Operation | Functions | Differences |
|---|---|---|
| 1 | uniform `ufv_zero_point_frame(shape, N, frame_masks, groups, seed, dtype, use_jax)`; ragged `fv_zero_point_frame(frame, groups, seed)`; what a fit calls, `zero_base_point(frame)` of the optimizers' geometry | The uniform one takes the frame's four masks, not a T3's ranks: it does not work out the frame's ranks from them, and refuses ranks no orthonormal frame has. The ragged one and the geometry's take a frame only to read its shapes. No frontend function. A second frame at zero exists: `fv_empty_frame` / `ufv_empty_frame` (ranks 0, no vectors), which operation 2 completes with seeded TT cores, not identity ones |
| 2 | `fv_augmented_frame`, `ufv_augmented_frame`; frontends `T3BasePoint.augmented`, `ut3.augmented_base_point`; `fv_augmented_centers`, `ufv_augmented_centers` | The old frame must be orthonormal, with ranks an orthonormal frame can have. The completion is a keyed Gaussian stream by slot, completed against the old block by a sign-fixed QR: Haar in distribution, but read in the old frame's bases, so it depends on how the old frame is represented. The new ranks come as a T3's ranks; the frame's are `compute_orthogonal_representation_ranks` of them, each at least the old frame's or it raises. The two end cores have a rule of their own. Boundary legs of size 1 only. The frontends take a point and return a base point. On the uniform layer the result is in a block layout (old slots, then a new block of widths `tucker_block`, `tt_block`), returned with a `split`, and brought to the ordinary layout by `ufv_compact_frame` |
| 3 | the loop `fv_aligned_augmented_frame`, `ufv_aligned_augmented_frame`; one step `tv_align_augmented_frame`, `utv_align_augmented_frame`; frontends `T3Tangent.align_augmented`, `ut3.tangent_align_augmented`, `ut3.aligned_augmented_frame`; `fitting.augmented_start` | There is no function that aligns a frame. The loop augments and aligns in one: it takes an old frame and target ranks, makes operation 2 inside itself, and aligns only the new directions; the old block is pinned. So the frame has structure (`old_ranks`; on the uniform layer `split` and the block layout). The hint is a pair, `hint` and a function `project(frame, hint)`. A schedule of five options: oversampled working ranks, oversampled passes, a truncating pass, two-colour passes, a tolerance and a cap. The backend loop expects an orthonormal old frame; the frontend makes it one first (`orthonormalized`, U35), the backend twin does not. Boundary legs of size 1, no stack. The zero tensor is a special input, the empty frame |

About fifteen public functions on the two layers serve the three operations, counting the steps, the centers, the empty frame and the compaction.

## Loose ends that belong here

- **A branch of 2026-12-31 in `ufv_aligned_augmented_frame`** (`55e308ef4`): where the old frame holds no vector, the loop's start is replaced by `ufv_zero_point_frame`. An audit found it to be a choice of fitting inside a general function, not reached by a continuation begun from `ut3.zeros` of rank 1 (a tensor counts as zero there only where a rank is 0), and the uniform and ragged starts from zero, which agreed to rounding before, now differ. Whether to revert it before this unit is the maintainer's to say.
- **The reference `‖g0‖`**: taken at the zero-point frame; an option `g0_reference='aligned'` and a "cone reference" from `augmented_start` at the zero tensor exist. How these relate to "alignment sweeps on top, with the gradient as the hint, for the start and for the reference alike" is to be read.
- **Template arguments**: `fv_zero_point_frame`, `zero_base_point`, `fv_augmented_centers` / `ufv_augmented_centers` take a frame for its shapes.
- **The end cores and the legs**: U33 (`dev/units/alignment_of_a_segment/`), with the proposal on outgoing messages; `orthonormalized`: U35 (`dev/units/orthonormalized/`).
- `docs/contributor/curvature_internals.md` describes the older `ufv_zero_point_frame`.

## Read first

`docs/aligned_augmented_frame.md`, `docs/rank_continuation.md`, `docs/frame_variations.md`; `t3toolbox/backend/algebra/augmented_frames.py` and `uniform_augmented_frames.py`; the audit reports of 2026-12-31 are outside the repository, with the session.
