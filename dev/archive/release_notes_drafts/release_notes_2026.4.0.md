The headline is **the aligned padded frame**: after a zero-padded rank increase, `newton_cg` can start from a frame
whose new directions are aligned with the misfit gradient (`padded_from=x_old`), and measure its relative stop
against the gradient norm at the zero tensor on such a frame (`g0_reference='cone'`). The frame twins behind them
are public on both layers. All of it is opt-in; no default changes. User guide: `docs/aligned_padded_frame.md`;
mathematics: the math note `docs/padded_frame_cone.pdf` (source `docs/padded_frame_cone.tex`). Upgrade notes:
`docs/release_notes.md`, "Upgrading from 2026.3.0".

**Measured** (A100, exact Hessian, `gtol_rel=1e-3`, the Darcy rank-continuation ladder of the downstream
T3Polynomial project, 2026-11-10). On 10 points × 100 directions (six levels), the Newton totals were 254 for the
library's own start frame with the `'zero'` reference, 119 with `'cone'`, 110 for the hint-free padded start with
`'cone'` and 115 for the aligned start with `'cone'`; CG totals 10,175 / 2,610 / 2,576 / 1,839. The reference, not
the start, halves Newton: `'cone'` was 20–100× larger than `'zero'` there, so the same `gtol_rel` stops at a larger
`‖g‖`, with best test errors within 4 % (p50 0.0607–0.0631). Within `'cone'`, the aligned start took about 30 % fewer
CG iterations than either other start, mostly at levels 3–5. At 20 points × 1000 directions (eleven levels, the same
reference), the aligned start took 166 Newton / 4,130 CG against the hint-free start's 191 / 4,719, with identical
test error; a library-start run from 2026-11-01 (zero-type reference, another card) took 167 / 4,688. **Every
alignment stopped on the 10-pass cap, never on `tol=0.05`** (last movements 0.27–0.43): in practice
`padded_max_passes` is the knob that sets the alignment's cost.

### Added

- **`newton_cg(..., start_frame=, padded_from=)`**, keyword-only. `start_frame=F` linearizes iteration 0 at a frame
  of `x0` that you built (checked structurally always; orthonormal and representing `x0` in safe mode).
  `padded_from=x_old` builds iteration 0's frame by aligning `x0`'s new directions with the misfit gradient, where
  `x0` is `x_old` zero-padded; options `padded_oversampling`, `padded_oversampled_passes`, `padded_max_passes`,
  `padded_tol`, `padded_alternate`, `padded_seed`. `padded_max_passes=0` is the cheap hint-free start.
  `stats['start_frame']` (`'given'` / `'padded'`) and `stats['start_movements']` record it. Manifold geometries only.
- **`g0_reference='cone'`** for `newton_cg` and `gradient_descent`: the gradient norm at the zero tensor of `x0`'s
  ranks on the frame aligned with the data gradient there, like-for-like with the gradient norms the stop compares
  (use it with `gtol_rel` near `1e-4`). Options `cone_oversampling`, `cone_oversampled_passes`, `cone_max_passes`,
  `cone_tol`, `cone_alternate`, `cone_seed`; `stats['cone_movements']` records the passes. `cone_max_passes=0` is
  the zero tensor's hint-free start, which is a different frame from `'zero'`'s.
- **The frame twins**, ragged and uniform:
  - `T3Frame.padded(x_old, tucker_ranks, tt_ranks, sharing=None, seed=0)` / `UT3Frame.padded(...)`: the hint-free
    padded frame (`x_old`'s frame in the leading slots, Gaussian slot-indexed seeds completing the new ones; the
    uniform twin returns the block layout and its split);
  - `frame_variations_format.fv_aligned_padded_frame(x_old, tucker_ranks, tt_ranks, hint, ...)` /
    `uniform_frame_variations_format.ufv_aligned_padded_frame(...)`: the aligned padded frame for any hint (a T3 or a
    dense array, or a custom `project`), and the movement of every pass; the uniform twin returns the frame at a
    level's widths;
  - `T3Tangent.align_padded(...)` / `UT3Tangent.align_padded(...)`: one alignment pass (`update` selects the stores;
    `'UL'` / `'RO'` are the two colours).
- **The schedule** of the loops: oversampled passes (`oversampling=5` for `oversampled_passes=2`), one truncating
  pass, then two-colour `('UL', 'RO')` pairs; the loop stops after a pair whose two movements are both below `tol`
  (never on the truncating pass; a NaN movement never stops it), or at `max_passes` (default 10) in all.
- **`use_jit`** on the loops and on `padded_start`: a memoized jitted step inside the host loop (ragged) or the whole
  loop as one `jax.jit` program (uniform). `newton_cg`'s own `use_jit` governs the alignment too. With jax inputs
  pass `use_jit=True`: eager jax compiles every op of a new structure (about 22 s on the first step at d = 4) and
  adds thousands of process memory mappings per alignment.
- **`Problem.local_model(..., frame=F)`** and **`backend.optimizers.padded_start(problem, x0, x_old, ...)`**: a
  problem's aligned frame without Newton, and a local model at it, for custom optimizers.
- `TuckerTensorTrain.oversampled_ranks(p, sharing=None)` / `UniformTuckerTensorTrain.oversampled_ranks(...)` and
  `backend.ranks.oversampled_ranks`: `+p` on every rank, structurally minimal, never below the input.
- Backend: the modules `backend.padded_frames` (`fv_empty_frame`, `fv_padded_frame`, `tv_align_padded_frame`,
  `fv_aligned_padded_frame`, the `ALIGN_*` defaults) and `backend.uniform_padded_frames` (`ufv_empty_frame`,
  `ufv_padded_frame`, `utv_align_padded_frame`, `ufv_compact_frame`, `ufv_aligned_padded_frame`);
  `backend.linalg.pinned_completion`, `pinned_leading_columns` and `pad_safe_pinned_completion`;
  `backend.ufv_masking.ufv_frame_widths`; the optional geometry members `with_frame`, `require_frame_structure` and
  `aligned_padded_frame` on the manifold geometries (the `Geometry` protocol documents them).

### Changed

- No existing behaviour changes. The default Newton reference stays `'zero'`, `fv_zero_point_frame` is unchanged, and
  a `newton_cg` call without the new keywords returns bit-identical `stats`.
- Tests: a dispatch row (numpy in, numpy out; jax in, jax out; under `jax.jit` where jittable) for every new public
  function, host loops included; `tests/test_import_graph.py` keeps the backend import graph acyclic; the heavy
  jax dispatch tests release their compiled programs (`jax.clear_caches()`), so parallel workers stay under the
  process memory-map limit.
- CI: the py3.9 floor job is pinned to `ubuntu-24.04` (`ubuntu-latest` moved to 26.04, where `setup-python` has no
  3.9 build).

### Removed

- None released. (A template-signature `fv_operations.fv_padded_frame` existed during development and never shipped.)

### Known limitations

- The hint-free start is a function of the old frame's representation, slot signs included: the ragged and uniform
  starts of one point differ, and a start can differ across BLAS builds. The aligned frame is
  representation-independent up to `tol`.
- At a fixed point, every store's completion spans the leading new directions of its own content, given the other
  stores' completions, so one more pass moves nothing. The completions are then a stationary point of the captured hint
  energy `‖Π_{T(F)} hint‖²` (proved for matrices, measured on T3s) but generally not a maximum of it: rotating one
  store's completion alone never lowers that energy and generically raises it at second order. In measurements on small
  trees, they are a strict local maximum of the cone merit, one of many. The one reached depends on the start and the
  schedule. The cone merit is the share of the hint's normal part that the new directions represent on one side of every
  edge; its best value does not depend on which side.
- The uniform movement record is NaN after the last pass and cannot tell a NaN movement from an unrun pass.
