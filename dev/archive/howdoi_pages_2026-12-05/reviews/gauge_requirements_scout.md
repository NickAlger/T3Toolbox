# Which tangent operations need which gauge (scout, 2026-12-04)

Question (from the maintainer): `T3Tangent.reverse()` gives a vector that `is_gauged()` calls ungauged
and that `MANIFOLD.norm` / `inner` refuse in safe mode, yet its unchecked inner product and norm are
right. The explanation: the reversed vector satisfies the MIRRORED gauge. This note catalogues which
operations need no gauge, any gauge, or the library's specific gauge.

Method: read the source (refactor head, `graded-messages`), then run each operation with checks off
on three representatives of ONE tangent vector at one frame, and compare with dense ground truth:
(i) the library's gauge (`MANIFOLD.randn`); (ii) the mirrored gauge, made as
`project_oblique(u.reverse()).reverse()` (verified to represent the same tensor to 2e-16 and to meet
the mirrored conditions to 3e-16); (iii) no gauge, `u + (z - project_oblique(z))` for raw `z` (a
gauge-orbit direction added; same tensor to 4e-16). Shapes: d = 2, 3, 4 (and 5 for part c),
asymmetric ranks, frame stack `C = (2,)` and tangent stack `K = (3,)`. The released library and the
branch head gave the same results wherever both were run.

## The two gauge conditions

Frame `(D, U, L, R)`, variations `(V, H)`, `d` modes. The tangent vector is
`sum_i [Tucker term i] + sum_i [TT term i]`, TT term `i` = `L_0..L_{i-1} H_i R_{i+1}..R_{d-1}` (with `D`
on every mode).

- **Library gauge** (eqs (47)-(48), `tv_gauge_residual`, `tv_orthogonal_gauge_projection`,
  `tv_oblique_gauge_projection`):
  - `einsum('...ia,...ja->...ij', D_i, V_i) = 0` for all `i` (Tucker variations orthogonal to `D`);
  - `einsum('...abi,...abj->...ij', L_i, H_i) = 0` for `i = 0..d-2` (TT variation orthogonal to the
    LEFT core over its left bond and mode index; `H_{d-1}` is free).
- **Mirrored gauge** (what `u.reverse()` satisfies at `u.reverse().frame`):
  - the same Tucker condition, `D_i V_i^T = 0` for all `i`;
  - `einsum('...iaj,...kaj->...ik', R_i, H_i) = 0` for `i = 1..d-1` (TT variation orthogonal to the
    RIGHT core over its mode index and right bond; `H_0` is free).

Verified: for gauged `u`, `u.reverse()` has library residual 0.24-0.39 and mirrored residual
<= 4e-16, on d = 2, 3, 4, with `C = (3,)` and with `K = (3,)`, `C = (2,)`; the uniform `ur = uu.reverse()`
likewise (`utv_gauge_residual` 0.34; mirrored residual of its ragged twin 3e-16).

Two facts that simplify the whole catalogue:

1. **The Tucker variations are identical in the two gauges** (measured 1e-15 relative): the Tucker
   condition is the same and `V_i` is then fixed by the vector. Only the TT variations `H` differ. So
   anything that reads only the Tucker variations (the sharing post-pass, the tied residual, the tied
   ambient directions) is indifferent to which TT gauge is used.
2. **`frame.reverse()` is an orthogonal frame in the library's sense** (`is_orthogonal`, consistent,
   and `allclose` to `MANIFOLD.frame(x.reverse())`). `fv_frame_reverse`: down cores reversed; up cores
   reversed with bonds transposed (`tt_reverse`); new left = `tt_reverse(old right)`, new right =
   `tt_reverse(old left)`. The store ranks reverse with it (e.g. down (2,4,5,3) -> (3,5,4,2), left
   (1,2,6,3,1) -> (1,3,6,2,1)). So every operation that takes only a frame (`project_ambient`,
   `randn`, the transposes of the sampling operations, `point_tangent`) is fine at a reversed frame; the
   question is only about the reversed VARIATIONS.

## Catalogue

Classes: **none** = correct for any variations; **any** = correct in the library gauge or the
mirrored one, provided all operands share one gauge, wrong in no gauge; **specific** = right only in
the library's gauge. "Checks" = what safe mode enforces. lib / mir / none in the evidence column are
relative errors against dense ground truth (or against the library-gauge result where there is no
dense truth).

| Operation | Layer | Class | Safe mode checks | Evidence |
|---|---|---|---|---|
| `T3Tangent.to_dense`, `to_t3`; `tv_to_dense`, `tv_to_t3` | ragged front/back | none | nothing | all three 2e-16..4e-16 |
| `T3Tangent.reverse`; `T3Variations.reverse` | ragged | none | nothing | dense of reverse 3e-16 for all |
| `+`, `-`, scalar `*`, `/`, `-u`, `sum_tangents` | ragged | none | same frame | linear in the coordinates (read) |
| `to_vector` / `from_vector`, `save` / `load`, stack / unstack (`tv_*_stack`) | ragged | none | structural | coordinate bookkeeping (read) |
| `T3Tangent.probe`, `apply`, `entries`; `tv_probe`, `tv_apply`, `tv_entries` | ragged | none | structural | vs dense 4e-16..1e-15 for all; stacked probe agrees too |
| `MANIFOLD.project_oblique`; `tv_oblique_gauge_projection` | ragged | none | ORTH | dense kept 3e-16 and result library-gauged 4e-16, for all |
| `MANIFOLD.retract`; `tv_retract`; `ManifoldGeometryOps.retract` | ragged | none | ORTH | equals `retract(lib)` to 7e-15 |
| `MANIFOLD.transport` | ragged | none | ORTH (new frame) | 5e-16 for all |
| `tv_corewise_lift` (`ManifoldGeometryOps.lift`) | ragged backend | none | nothing (structural) | dense kept 2e-14 for all (eps = 0); the docstring says "any coordinates" |
| `ManifoldGeometryOps.curvature_precompute` (`z = tv_to_t3(frame, grad)`) | ragged backend | none | nothing | `z` is only used as a tensor; `tv_to_t3` 3e-16 for all |
| `T3Tangent.corewise_inner`, `corewise_norm`, `COREWISE.inner`/`norm` | ragged | none for the coordinate value they claim; **any** for it to equal HS | same frame | equal HS: lib/mir 2e-16, none 0.6..3.3 |
| `MANIFOLD.inner`, `MANIFOLD.norm` | ragged front | **any** | same frame, ORTH, library GAUGE on each operand | lib/mir 1e-15, none 0.5..3.3; **mixed (lib with mir) 0.08..0.83 wrong** |
| `ManifoldGeometryOps.inner` | ragged backend | **any** | nothing | as above |
| `T3Tangent.normalized` | ragged | **any** (for HS norm 1) | nothing | HS norm 1 to 8e-16 lib/mir, none 0.4..0.8 off |
| `T3Tangent.allclose` | ragged | **any**, both operands in the SAME gauge | same frame | `allclose(mir, lib)` is **False** for the same vector; so is `allclose(none, lib)` |
| `SharedGeometry.inner`, `norm` (manifold base) | shared | **any** | as `MANIFOLD` | norm lib/mir 2e-16, none 0.47 |
| `SharedGeometry.project_oblique`, `retract`, `transport` | shared | none | ORTH, tied factors; retract also TIED coordinates (Tucker only, so mir passes) | 3e-15 / 3e-16 / 5e-16 for all |
| `fv_share_tucker_variations`, `fv_tied_variations_residual`, `fv_tied_ambient_directions` | sharing backend | none (read only the Tucker variations) | nothing | dense kept 5e-16; tied residual 7e-16 for all |
| `MANIFOLD.project`; `tv_orthogonal_gauge_projection`; `ManifoldGeometryOps.project`; `SharedGeometry.project` | ragged + shared | **specific** (as a map on tangent vectors: the identity only in the library gauge) | ORTH | lib 5e-16; mir 0.22..0.57, none 0.77..0.91 changed |
| `is_gauged`, `gauge_residual`; `tv_gauge_residual` | ragged | **specific** (it is the library-gauge checker) | it is the check | mir 0.24..0.40 |
| `weighted_norm`, `weighted_inner`, `absorb_weights`; `fv_weighted_norm`, `fv_weighted_inner` | ragged | **specific** (a coordinate metric: the value depends on the representative) | frame-weights stack only | mir differs 4%..110%, none 12%..600% from the lib value |
| `T3Tangent.align_padded`; `tv_align_padded_frame` | ragged | **specific** (result depends on the representative) | structural | up/left/right completions of mir and none span different subspaces from lib's (projector differences 1.2..1.5); movement equal |
| `UT3Tangent.to_dense`, `to_ut3`, `reverse`; `utv_to_ut3` | uniform | none | nothing | 2e-16..3e-16 |
| `UNIFORM_MANIFOLD.project_oblique`, `retract`, `transport`; `utv_oblique_gauge_projection`, `utv_retract` | uniform | none | ORTH | 3e-16 / 1e-14 / 8e-16 for all |
| `UT3Tangent.apply` (and `probe`, `entries`, read) ; `utv_probe` / `utv_apply` / `utv_entries` | uniform | none | structural | apply vs dense 3e-16 for all |
| `UNIFORM_MANIFOLD.inner`, `norm`; `UT3Tangent.corewise_*`; `utv_corewise_inner`; `UniformManifoldGeometryOps.inner` | uniform | **any** | as ragged | norm lib/mir 2e-16, none 0.53 |
| `UT3Tangent.allclose` | uniform | **any**, same gauge | same frame | `allclose(mir, lib)` False |
| `UNIFORM_MANIFOLD.project`; `utv_orthogonal_gauge_projection` | uniform | **specific** | ORTH | mir 0.54, none 0.69 changed |
| `UT3Tangent.is_gauged`, `gauge_residual`; `utv_gauge_residual` | uniform | **specific** (checker) | it is the check | mir 0.34 |

Counts (one entry per row above, ragged and uniform twins in one row where they share a row):
**none 16 (the corewise-inner row counted here), any 7, specific 6.** By operation family rather than row: the only families that need the
library's own gauge are the orthogonal gauge projection `Pi` (all layers), the gauge checkers, the
weighted (Grasedyck-Kramer) coordinate metric, and the padded-frame alignment step.

### Classified by reading only

- `tv_probe_transpose`, `tv_apply_transpose`, `tv_entries_transpose` and the uniform twins, and the
  frontend `probe_transpose` / `apply_transpose` / `entries_transpose`: they take a frame and data, no
  variations; they output a cotangent ("`X*`, before the projection"). No gauge question on input; fine
  at a reversed frame since it is a library frame.
- `t3_{probe,apply,entries}_corewise_tangent` and the corewise Hessians: corewise frames, no gauge.
- `tv_corewise_lift_transpose`, `utv_corewise_lift`, `utv_corewise_lift_transpose`: lift is exact for
  any coordinates per its docstring (ragged lift tested); the transpose takes raw core variations.
- `utv_corewise_retract`, `fv_share_tucker_variations_corewise`, `COREWISE.*`: corewise geometry, no
  gauge.
- `ufv_share_tucker_variations`, `ufv_tied_variations_residual`, `ufv_weighted_norm` /
  `ufv_weighted_inner`: uniform twins of tested ragged ones; same class assumed.
- `UniformManifoldGeometryOps.project` / `retract` / `lift`: delegate to the tested utv functions.
- **The fitting layer (not examined, out of scope):** the Gauss-Newton and exact-Hessian matvecs apply
  `Pi` to the input direction (`H p = Pi J^T w^2 J Pi p + Pi L^T (...) L Pi p`), so they inherit
  `Pi`'s class: specific on the input. Inside the optimizers every direction comes from `Pi`, so this
  never bites there; it would bite a user who feeds a reversed vector to a local model.

## Mismatches between need and check

- **Stricter than needed:** `MANIFOLD.inner` / `norm` (and the uniform, shared and fitting-free twins)
  check the library gauge on each operand, but need only that both operands share a gauge (library or
  mirrored). They refuse a mirrored-gauge vector whose value they would compute correctly.
- **Looser than needed:**
  - `T3Tangent.allclose` / `UT3Tangent.allclose` check only the same frame. Their docstring says
    "the same tangent vector", but they compare coordinates, so two representatives of one vector in
    different gauges (or one ungauged) are reported not close, silently.
  - `MANIFOLD.inner` with one library-gauged and one mirrored operand would be wrong (0.08-0.83
    relative), but the check refuses it anyway (the mirrored operand fails), so this is not reachable in
    safe mode. In unsafe mode it is silent.
  - `weighted_norm` / `weighted_inner` / `fv_weighted_*` check nothing about the gauge; their value is
    the library-gauge value only on library-gauged input (`absorb_weights`' docstring warns about the
    gauge of its output, not about its input). Side note: `weighted_norm(u.reverse(), W.reverse())`
    equals `weighted_norm(u, W)` exactly, but differs from the norm of the library-gauged reversed
    vector (3.44e6 vs 1.88e6 in one test) -- so reversal does not commute with "gauge, then weight".
  - `tv_align_padded_frame` documents its input as "a tangent vector at `frame` (gauged or not)", but
    its output depends on the representative (the completions it picks differ). Either the docstring
    should say "gauged" or the step should gauge its input. Its loop (`fv_aligned_padded_frame`) always
    feeds it `project(...)` output, so the loop is unaffected. **Flag for the maintainer.**
- **`MANIFOLD.project`** checks ORTH only, which matches its documented purpose (a raw cotangent ->
  Riemannian gradient; for that use the input has no gauge and any library frame, reversed included,
  is fine). As a map on tangent vectors it is the identity only in the library gauge.

## (c) A check that accepts both gauges

Cheap: the mirrored residual costs the same as `tv_gauge_residual` (the same `d` Tucker grams, plus
`einsum('...iaj,...kaj->...ik', R_i, H_i)` for `i = 1..d-1` in place of the left grams). An
inner-product check that accepts both would pass when BOTH operands meet the library gauge or BOTH
meet the mirrored one (mixed must fail; see above).

More generally the two are the ends of a family: the **centre-k gauge** (Tucker condition, left
condition for `i < k`, right condition for `i > k`, `H_k` free) also makes the coordinate inner
product equal the HS one. Verified at d = 5 for every `k = 0..4` (k = 4 is the library's, k = 0 the
mirrored): each centre-k representative keeps the tensor (2e-16) and gives HS inner products to 8e-15.
A check over the family computes the left and right grams once per mode and asks for a split `k`
shared by both operands.

The library has no notion of this today: no right-gauge or mirrored residual, no checker other than
the library-gauge `tv_gauge_residual` / `utv_gauge_residual` / `is_gauged` (searched the whole
package for "mirror", right-core grams against `H`).

## Page changes

`docs/howdoi/modes.md`:

| Where | Old | New |
|---|---|---|
| note under the tangent table | "A reversed tangent vector is [no longer gauged](#tangent-vectors), hence the "gauge it again" row" | "A reversed tangent vector is in the [mirror image of the library's gauge](#tangent-vectors), hence the "gauge it again" row" |
| Tangent vectors, lead-in | "...and the reversed vector represents the reversed tensor:" | "...and the reversed vector is the same tangent vector of the reversed T3:" |
| Tangent vectors, second paragraph | "The reversed vector is not gauged, so the `MANIFOLD` inner product and norm refuse it in safe mode. `project_oblique` gauges it without changing the tensor it represents (not `project`, which changes the vector):" | "Its variations are in the mirror image of the library's gauge: each TT variation but the first is orthogonal to the right core at its mode, instead of each but the last to the left core. That gauge also makes the coordinate inner product equal the inner product of the tensors, so the unchecked norm, inside `unsafe()`, is right. But `is_gauged` checks the library's gauge only, so in safe mode the `MANIFOLD` inner product and norm refuse the vector (Numerical contracts). `to_dense`, `retract`, `transport` and the sampling operations need no gauge; `MANIFOLD.project` (which changes the vector), the weighted norms, and an inner product or `allclose` with a gauged vector need the library's own. `project_oblique` puts it back in the library's gauge without changing the tensor it represents:" |
| the code under it | showed `is_gauged()` False and that `MANIFOLD.norm` raises | adds: the unchecked norm inside `t3t.unsafe()` equals the dense norm (`True`), and `MANIFOLD.project(ur)` changes the vector (`False`) |
| Backend: tangent vectors | "Reverse both, then gauge again." | "Reverse both, then gauge again: the reversed variations are in the [mirrored gauge](#tangent-vectors)." |
| API reference | -- | adds `MANIFOLD.project`, `unsafe` |

`docs/howdoi/tangent_vectors.md` (two statements Part 1 shows to be wrong as written):

| Where | Old | New |
|---|---|---|
| introduction | "Keep the variations **gauged**: inner products and norms are correct only then." | "Keep the variations **gauged**: inner products and norms rely on it." |
| The gauge | "...Variations that meet them are **gauged**, and only for gauged variations does the coordinate inner product equal the inner product of the tensors." | "...Variations that meet them are **gauged**, and for gauged variations the coordinate inner product equals the inner product of the tensors; for variations in general it does not. (A [reversed vector](modes.md#tangent-vectors) meets the mirror image of these conditions, which also gives the right inner product, but `is_gauged` says `False`.)" |

The program `examples/howdoi/modes_tangent.py` was regenerated by the drift guard. Both pages pass the
guard on both exports (released and branch head) with both the current and the old environment.
