# Names after the redesign of frames, tangents and geometries

_Written 2026-12-14, when the redesign was closed out. For a reader of a working note in `dev/` that was written
before it: the plans of the other arcs (`refactor/`, `validator/`, `howdoi/`, `paper_scope.md`, the dry port) were
not rewritten, and a line at the top of each points here. This page translates their names. The library as it is
now is described in `docs/` (`docs/glossary.md` for every term, `docs/tiers_and_preconditions.md` and
`docs/boundary_legs.md` for the design); the record of the redesign is
`dev/archive/simplification_redesign_2026-12-14/`._

## What changed in structure

| Before | Now |
|---|---|
| A frame held the base point in two slots (the "carriers": the last left core and the first right core) | A frame holds orthonormal cores only, every one of them. The point is separate data: its **centers** `(Vc, Hc)`. A base point is a frame and centers: `T3BasePoint` |
| A tangent was a frame and a `T3Variations` object | A tangent is a frame and **coordinates** `(V, H)`, plain arrays; `T3Variations` is gone |
| A transpose returned a tangent | A transpose returns a **cotangent** (`T3Cotangent`); the Riesz map takes it to a tangent |
| One geometry object per layer (`MANIFOLD`, `UNIFORM_MANIFOLD`, …), and a `SharedGeometry` wrapper | `MANIFOLD` and `COREWISE` each serve both layers; `shared(MANIFOLD, s)`, `shared(COREWISE, s)` |
| A local model's gradient was a projected tangent | It is a covector; the solver applies the projections |
| Boundary legs were squashed by a flag (`squash_tails=`), or silently inside some uniform functions | A function whose result depends on the legs takes `left_boundary=`, `right_boundary=`: `'ones'` (the default), a vector, or `None` for an open leg |

## Names

| Old | New |
|---|---|
| "variations" (the arrays in a frame's slots) | "coordinates"; "raw core variations" (a direction of a core) kept that word |
| "carrier" | "end core" (a genuine orthonormal core); the point is its centers |
| `t3toolbox/frame_variations_format.py` | `t3toolbox/tangent_vectors.py` |
| `t3toolbox/uniform_frame_variations_format.py` | `t3toolbox/uniform_tangent_vectors.py` |
| `t3toolbox/uniform_manifold.py`, `t3toolbox/shared_geometry.py` | gone; the geometries are in `t3toolbox/manifold.py` |
| (new) | `t3toolbox/corewise_vectors.py`: `T3CorewiseTangent`, `T3CorewiseCotangent` and their uniform twins |
| `T3Variations`, `UT3Variations` | gone: `T3Tangent.coordinates`, `T3Cotangent.coordinates` |
| `UNIFORM_MANIFOLD`, `UNIFORM_COREWISE` | `MANIFOLD`, `COREWISE` |
| `SharedGeometry`, `shared_manifold`, `shared_corewise` | `shared(geometry, sharing)`; class `SharedManifoldGeometry` |
| `geometry.frame(x)` | `geometry.base_point(x)` |
| `geometry.project(...)` | `riesz` (cotangent to tangent); `gauged` (the same vector, gauged); `project_ambient` (a T3 or dense tensor) |
| backend geometry `base_point` (the point's cores) | `point_cores` |
| backend geometry `zero_point_frame` | `zero_base_point` |
| the engine's and the oracle's `Vc=`, `variations=` | `centers=`, `coordinates=` |
| `local_model(frame=)`; `newton_cg(start_frame=)`; `stats['start_frame']` | `base_point=`; `start_base_point=`; `stats['start_base_point']` |
| `stack_shape=` for the stack of vectors at a point | `tangent_stack_shape=` |
| properties `minimal_ranks`, `has_minimal_ranks`, `tangent_space_dimension` | methods of the same names, taking the boundary arguments |
| `…rescale_coordinates`, `unscale_coordinates`, `check_coordinate_scales` | `…rescale_modes`, `unscale_modes`, `check_mode_scales` |
| `fv_variation_*`, `fv_variations_*`, `t3variations_to_ut3variations`, … | the same with `coordinate`, `coordinates` |
| `core_variations` (the argument of the lift's transpose) | `core_directions` |
| uniform coordinates as a 4-tuple `(V, H, shape, masks)` in the backend | a bare pair `(V, H)`; masks from the frame, or an argument of their own |
| (new) | `x.pushforward(v)`: the tensor of a corewise vector |

The prefixes `fv_`, `ufv_`, `tv_`, `utv_` were kept.

## Words that now mean one thing

"Layer" is the ragged or the uniform representation. The five steps in which the library adds structure (a network
of arrays, linear spaces, the metric, the manifold, optimization) are **tiers** (`docs/tiers_and_preconditions.md`).
The working notes of the redesign also say "tier 1, 2, 3" for the stages of the boundary work; "tier 3" there is the
planned work on graded boundary messages (`dev/graded_boundary_messages/`).
