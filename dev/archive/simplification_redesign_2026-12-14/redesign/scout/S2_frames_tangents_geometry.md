# Scout S2: frames, coordinates, tangents, geometry, sharing, padded frames, the local model

_2026-12-11. Read against `../PRINCIPLES.md` (the working design: `d` cores in every store, genuine end cores,
the point passed separately) and `../../design/SPEC.md` revision 4. Line numbers are today's, branch
`graded-messages`. Nothing in the library was changed. Checks were run with short scripts (kept in the session's
scratchpad, not in the repo); each result quoted below says what it was run on._

The companion table `S2_functions.csv` has one row per function or method (895 rows: 683 algebraic, 122 analytic,
90 tools), with the property each needs, whether today it is checked, assumed or enforced, what changes under the
working design, and how it treats a boundary leg. Backend `optimizers.py` is restricted to its frame-related members.
Housekeeping members (`to_jax`, `copy`, `__repr__`, `size`, the rank properties) are rows too, classed algebraic with
no change. A checker (a residual) is classed algebraic, since it accepts any cores; its column says what it measures.

## 1. The extra sweep step

### 1.1 What it is

Today `t3_orthogonal_representations` (`fv_conversions.py:123`) squashes the tails (184-186), orthogonalizes the Tucker
cores, runs a left sweep (`tt_left_orthogonalize`, `tt_orthogonalization.py:58`) and a right sweep over the left chain.
Each sweep stops one core short: its last output is the remainder, which is stored as the carrier (`L[d-1]` is the left
remainder, bitwise `Hc[d-1]`; `R[0]` the right remainder, bitwise `Hc[0]`; M3 check 1).

One more step at the right end is the SVD (or QR) of the remainder's left unfolding, a matrix `(r[d-1]·n[d-1]) × b`,
with `b` the right boundary leg. With `b = 1` (after squashing) it is a normalization:

    L[d-1] = Hc[d-1] / ‖Hc[d-1]‖,      R[0] = Hc[0] / ‖Hc[0]‖,      the factor left over = ‖x‖ (a 1×1 matrix)

Checked (`d = 4`, shape `(4,5,6,7)`): both end cores are unit; `‖x‖·T(D, L) = x` and `‖x‖·T(D, R) = x` to 3e-13
(relative 3e-16). Normalizing rather than calling an SVD fixes the sign: the leftover factor is `+‖x‖`.

Where it goes: either as an option of `tt_left_orthogonalize` that also orthogonalizes the last core and returns the
leftover `b × b` factor, or as two lines after the sweeps in `t3_orthogonal_representations`. Uniform: the pad-safe
sweep (`fv_conversions.py:188-260`) needs one more step whose masks are `left[d-1] × down[d-1]` (rows) and the
boundary row (columns); `_tt_left_sweep_pad_masks` builds `d-1` steps today and would build `d`.
`t3svd_orthogonal_representations` (`already_left_orthogonal=True`) needs the same step.

### 1.2 The hard cases

| Case | What happens | What it needs |
|---|---|---|
| The zero tensor | The remainder is zero. numpy's SVD of a zero column returns a unit vector and singular value 0 (checked), so an SVD step is safe; a division is not. The pad-safe SVD gives a unit vector on real rows by its contract. | A fixed unit core where `‖Hc‖ = 0` (the identity prefix of `fv_zero_point_frame`), chosen per stack element with `where`, so a stack mixing zero and nonzero points works and `jit` sees one program. |
| A rank-deficient point (internal ranks above the minimal ones) | The interior steps already meet singular matrices; LAPACK or the pad-safe SVD completes them. The end step sees only `x` itself: its matrix is `(r·n) × 1` and is zero only when `x = 0`. | Nothing beyond the zero case. |
| A non-minimal point | As above: the end step is rank-deficient only at `x = 0`. | Nothing. |
| The empty frame (Tucker or interior TT rank 0) | `fv_empty_frame` (`padded_frames.py:224`) has end cores `(1, 0, 0)` and `(0, 0, 1)`: a column with no rows. **No unit core of that shape exists.** Today it is a carrier, exempt from every check. | The empty frame cannot satisfy "every core orthonormal". It is used only as the old frame of a padded start; see 1.3. |
| An open boundary leg wider than one (`squash_tails=False`) | The end step's matrix is `(r·n) × b`. If `b ≤ r·n` the end core keeps its leg `b` and the leftover is a `b × b` matrix, not a scalar. If `b > r·n` no orthonormal end core with a leg of size `b` exists: the leg would shrink to `r·n`. | A rule for `b > r·n` (raise, or let the leg shrink). This is the only case where the extra step changes a shape. |
| The uniform layer | The pad-safe SVD completes on real rows; the real column is the boundary row's real slot. | The extra step's masks (above). |

### 1.3 The padded and aligned frames

`fv_padded_frame` keeps the carriers as "old content only" (`padded_frames.py:322-325`), and the alignment step appends
them the same way (`padded_frames.py:702-703`; uniform `uniform_padded_frames.py` lines 244-254 of `ufv_padded_frame`
and the two appended lines at the end of `_utv_align_kernel`). With genuine end cores this special case is the general
padded core with no new output slot: the end core's output is the boundary bond, whose width does not grow, so the
old unit column embedded with zeros is still a unit column. So the code can stay, but its comment changes from
"carrier" to "an end core gains no output slot".

**From the zero tensor it breaks.** Checked: `fv_padded_frame(fv_empty_frame((5,6,7)), (2,3,2), (1,2,2,1))` gives
`L[2]` of shape `(2,2,1)` and `R[0]` of shape `(1,2,2)`, both all zero, and the residual passes only because they are
exempt. Under the working design these two cores need their single column completed (a seeded unit vector on the new
rows: `_padded_core` with the old column counted as new when its rows are empty). The same holds for the alignment's
appended end cores when the old frame is empty, ragged and uniform. This is the one place where the extra step adds
logic to the padded-frame code rather than removing it.

### 1.4 The frame now determines the point up to its norm

With genuine end cores, `T(D, L) = T(D, R) = x / ‖x‖` (checked above). So:

- **A frame holds the point's direction.** SPEC section 2's "a frame holds no part of the point (D)" no longer holds.
  The point is the frame plus one number per stack element, `‖x‖` (the leftover factor of the extra step).
- **The `2d` centers are derived data.** `fv_center_factors` (`fv_operations.py:775`) zips `L` against `R` from a ones
  matrix at the right boundary; checked: on the genuine frame it returns every center divided by `‖x‖` exactly (ratio
  `8.501e-4` at every site, `1/‖x‖ = 8.501e-4`). Started from `‖x‖` instead of ones it returns today's centers. So the
  working design's "centers passed wherever the point is needed" could be "the norm passed": one scalar per stack
  element instead of `2d` arrays. This is a choice for the redesign, not settled here. Against it: a frame built by
  hand need not be consistent, and the `2d` centers make the inconsistency visible; at a segment the leftover is a
  bond matrix, not a scalar (section 4).
- **The frame's own consistency check regains a meaning.** `fv_frame_consistency_residual` compares `T(D, L)` with
  `T(D, R)`. Today they are equal because both carriers hold the point. With genuine end cores they are equal exactly
  when the frame's two chains describe one direction, which is a property of the frame alone; with the sign rule of
  1.1 the comparison is sign-safe. SPEC section 4 drops this function; it would instead stay, with a new meaning.
- **Frame equality.** Tangents at `x` and `2x` now have bitwise-equal frames (today their carriers differ, so the
  same-frame guard `_check_same_tangent_space`, `manifold.py:396`, rejects them). Tangents at `x` and `−x` have frames
  that differ in the two end cores' signs, while their tangent spaces are equal: the guard is stricter than the
  mathematics there. Neither end core enters the tangent map (section 3.4), so a guard that skipped them would be
  exact; that is the old exemption in another form, and is a decision.

### 1.5 The danger of keeping `d` cores: carrier reads fail silently

With `d − 1` cores a function that reads a carrier would fail on a missing index. With `d` cores it runs, and reads
the unit-norm end core where it read the point: it then computes at `x/‖x‖`. Every reader (46 rows marked `SILENT` in
the CSV):

| Reader | file:line | What it computes after the change if left alone |
|---|---|---|
| `tv_to_dense(include_shift=True)`, `tv_to_t3(include_shift=True)` | `tv_operations.py:83, 278, 321` | `x/‖x‖ + v` |
| `utv_to_ut3(include_shift=True)` | `utv_operations.py:298-300` | the same, uniform |
| `tv_retract`, `utv_retract`, both frontend `retract`s, `SharedGeometry.retract` | `tv_operations.py:879`; `utv_operations.py:333`; `manifold.py:1282` | retraction from `x/‖x‖` |
| `fv_center_factors`, `fv_lift_factors`, `ufv_lift_factors`, `fv_tied_lift_factors` | `fv_operations.py:841`; `ufv_operations.py:595`; `sharing.py:805` | factors divided by `‖x‖`; the damping `eps = c·‖X‖` becomes `c` |
| `fv_shared_frame_data`, `ufv_shared_frame_data` | `sharing.py:553, 1025` | the tied companion of the unit-norm point (its spectrum scaled) |
| `fv_base_point_tangent`, `ufv_base_point_tangent`, `point_tangent`, the regularizer's gradient | `geometry.py:121, 138, 387`; `regularization.py:90` | the unit-norm point as a tangent |
| `ManifoldGeometryOps.base_point`, `_manifold_curvature_data` (`z` sweep at `(frame[0], frame[2])`) | `geometry.py:334, 235` | the curvature term at `x/‖x‖` |
| `fv_centers_consistency_residual` (reference `T(D, L)`) | `fv_operations.py:415` | a residual of about `1 − 1/‖x‖` on a correct base point |
| `T3Frame.to_t3`, `to_dense`, `allclose`, `orthogonalize`; `UT3Frame` twins | `frame_variations_format.py:715-742` | `±x/‖x‖` |
| `check_given_frame` (`base = T(D, L)`) | `fitting.py:1121-1123` | rejects a correct frame of `x` unless `‖x‖ = 1` |
| `local_model(frame=)` without centers; `newton_cg(start_frame=)` | `optimizers.py:482-484, 2295` | the model at `x/‖x‖` |
| `_zero_reference_gnorm` ("its last left core is zero") | `optimizers.py:871` | the gradient at a unit-norm point, not at 0 |
| `_alignment_projector` ("every frame of the loop has the loop's base point") | `optimizers.py:949-958` | the alignment against the wrong residual |

These are the same sites the lanes listed (M3 §1, M4 G1, G4, G5, G7); the design change makes each of them silent.
Each needs a test that fails on the unit-norm reading: a point with `‖x‖ ≠ 1` in every test of these functions.

## 2. What changes, per function (summary of the CSV's "change" column)

| Kind of change | Rows | Examples |
|---|---|---|
| Nothing | ~770 | the gauge projections' index ranges, `fv_variation_shapes`, `fv_frame_reverse`, stacks, masks, converters, all corewise members |
| Reads the point through a carrier; takes the point's data | 97 (46 silent) | section 1.5 |
| Treats the end slots specially today; need not | ~25 | `fv_frame_orthogonality_residual` exempts `L[d-1]`, `R[0]` (`fv_operations.py:223, 226`); `ufv_frame_orthogonality_residual` (`ufv_operations.py:300-303`); `fv_zero_point_frame` zero carriers and exempted admissibility (742-743, 763, 765); the padded "old content only" lines |
| Gains the extra sweep step | ~20 | the orthogonal representations, both layers; every constructor that calls them |
| Gets harder | ~12 | the empty frame and every padded or aligned start from the zero tensor (1.3); open wide legs with `b > r·n` |

Two exemptions that are not exemptions: `left[:-1]` in `tv_orthogonal_gauge_projection` (`tv_operations.py:126`) and
`tv_gauge_residual` (825) reads "no gauge condition on the last TT slot", which is the mathematics, and stays. The
uniform gauge functions read `L_sc[d-1]` and discard it (`utv_operations.py:473-475, 532, 565-576`); with `d` slices
kept this is wasted work, not a hazard.

The special cases at an end that disappear with the `d`-core layout, against the `d − 1` layout the lanes planned:
every index shift (`R[e]` meaning the core at site `e+1`), the `d = 1` branches with empty stores
(`t3_linalg.py:737-742` stays as it is; `ufv_lift_factors`' `d == 1` branch stays), the rank tuples renumbered by site,
the masks renumbered to `d` rows, the alignment's explicit zero blocks (M4 G12) and seed-key question (G13).

## 3. Boundary legs

### 3.1 Every function whose result depends on how a boundary leg is closed

| Function | How it closes today | `left_boundary=` / `right_boundary=` would mean |
|---|---|---|
| `tv_to_dense`, `T3Tangent.to_dense`, `T3Frame.to_dense`, uniform twins | ones (through `t3_to_dense`, `t3_conversions.py:79-81`) | ones: today; `None`: the leg is an axis of the output; array: that vector |
| `tv_to_t3`, `utv_to_ut3`, `fv_to_t3` | keeps the leg as a tail of the output T3 | nothing to close: the output keeps the leg. A keyword would squash the output (a convenience, not needed) |
| `probe`, `apply`, `entries` and their transposes | the engine's sweeps start from ones | the start vector of each sweep (other lane); `None`: a leg axis on the output |
| `tv_project_t3_onto_tangent_space`, `utv_project_ut3_onto_tangent_space`, `project_ambient(method='contraction')`, `transport` | squashes `z`'s tails (`t3_linalg.py:727`), starts the zippers from ones against the frame's legs (741-745), then gauges in the open metric | the closing applied to the frame's legs. Checked on a frame with legs `(3, 2)`: the result `p` satisfies `p·b = ⟨z, close(Φ b)⟩` for gauged `b` (−121.818158 both ways): it is the Riesz image of the closing's transpose, an exact and well-defined operation in the open metric |
| `tv_project_dense_onto_tangent_space`, `project_ambient(method='dense')` | **assumes size 1** (`reshape(stack + (1,) + Ns)`, `tv_operations.py:411`; trailing `(1,)`, 427) | `None` would mean a dense input with leg axes `(bL, N…, bR)`. Today a wide leg gives wrong shapes silently: checked, `H[2]` came back `(3, 3, 1)` where the frame needs `(3, 3, 2)`, the einsums broadcasting the size-1 axis |
| `fv_center_factors`, `fv_lift_factors`, `fv_shared_frame_data` (the zipper from a ones matrix at bond `d`) | ones | under the working design the zipper should start from the leftover factor (1.4); for an open leg the right start is the identity on the leg (a trace), not a ones matrix |
| `ufv_lift_factors` | **assumes the boundary's real slot is slot 0** (`boundary[..., 0, 0] = 1.0`, `ufv_operations.py:607-608`) | SPEC 6 forbids this assumption |
| `t3_orthogonal_representations` (both layers) | `squash_tails=True` sums the tails into the end cores | ones: today; `None`: keep the legs and make the cores orthonormal as 3-tensors (today's `squash_tails=False`); array: contract it first |
| `point_norm_sq` (`geometry.py:377`) | squashes | the norm of the closed tensor; `None`: of the open one |
| `fv_frame_consistency_residual`, `fv_centers_consistency_residual` (via `_tt_left_orthogonal_form`, `fv_operations.py:270-271`) | sums both tails | ones: today; `None`: compare open tensors |
| `tv_retract`, `utv_retract` | keeps the boundary ranks as truncation targets (`tv_operations.py:881`) | `None` is today's behaviour (the leg is carried through the T3-SVD); a vector would squash first |
| `padded_frames._rank_stores` (142), `ufv_padded_frame` (`uniform_padded_frames.py:202`), `fv_empty_frame` | **require boundary 1** (raise) | these build frames of points with boundary 1 only; widening them is not needed |
| `ufv_make_frame_masks` | boundary row from rank 1: real slot 0 | as SPEC 6: any real slots |

### 3.2 Rule 6 against the code

Rule 6 says the metric functions are right for the open tensor at any leg size and wrong only for a wide leg closed by
a vector. Checked on a frame from `t3_orthogonal_representations(x, squash_tails=False)` with boundary legs 3 and 2
(shape `(4,5,6)`, its orthogonality residual 1e-15, every core orthonormal as a 3-tensor):

| Claim | Result |
|---|---|
| The oblique gauge projection keeps the open tensor | 2e-16 |
| Its result is gauged | 2e-16 |
| The coordinate dot of two gauged tangents is the inner product of the open tensors | 27.4463653940989 against 27.4463653940989 |
| ... and not of the ones-closed tensors | 70.67 |
| `tv_to_dense` is the open tensor closed with ones | 9e-16 |

So rule 6 holds for the gauge projections, the gauge residual, `inner`, `norm`, `randn` (Π of white noise), `riesz`,
and `orthogonality_residual` (which already checks orthonormality as a 3-tensor, `fv_operations.py:225, 228`). It does
**not** hold, or needs a word, at four places:

1. `tv_project_dense_onto_tangent_space` assumes size 1 and has no open form: neither right for the open tensor nor
   raising. It needs leg axes on its input or a structural check.
2. `ufv_lift_factors` assumes the boundary's real slot is slot 0.
3. The center and lift factors' zipper starts from a ones matrix: on an open wide leg the factors are those of the
   closed tensor, while the lift acts in the open coordinates. Untested; the anchor tests record "the lift is wrong on
   a tailed frame".
4. `project_ambient(method='contraction')` at an open frame and a closed input is exact, but it is the projection of
   `z ⊗ 1 ⊗ 1` in the open metric, not the projection of `z` in the closed metric. Under rule 6 this is right by
   definition; a reader expecting the closed projection would be surprised. The rule's "raise for a wide leg closed by
   a vector" would apply here if `project_ambient` took `left_boundary=`.

SPEC 3.1 says `orthogonality_residual` checks "the boundary legs closed with ones". The code checks the open view, as
rule 6 does. The SPEC line is the one to change.

### 3.3 Two legs that are never legs of a tangent

Each basis has a size at every bond, so a frame has four boundary sizes: `left_ranks[0]`, `right_ranks[0]`,
`left_ranks[d]`, `right_ranks[d]`. In the block chain `[1 0] · C_0 ⋯ C_(d-1) · [0 1]ᵀ`, only `left_ranks[0]` and
`right_ranks[d]` are legs of a tangent; `right_ranks[0]` (the far leg of `R[0]`) and `left_ranks[d]` (the far leg of
`L[d-1]`) meet the zeros of the boundary vectors. They are legs only of the frame's two chains as tensors (`T(D, L)`,
`T(D, R)`), so they matter to `orthogonality_residual`, the frame's consistency check and the point's direction. The
design needs to say what `left_boundary=` means for these frame-only functions; today they are 1 by construction and
`T3Frame.validate` (`frame_variations_format.py:465`) does not constrain them.

## 4. Cut and join

| Object | Slicing every store to sites `a..b` | Concatenating two | What breaks |
|---|---|---|---|
| Frame, ragged | a valid `T3Frame` (`validate` is shapes only); each core keeps its orthonormality, so a slice of an orthonormal frame is orthonormal (open view) | inverse of slicing; the join must check that bond `c`'s sizes agree on both sides, in both bases | nothing |
| Frame, uniform | valid after slicing the supercores' leading axis `[a:b]` and the bond masks `[a:b+1]`; boundary rows then have many real slots, which SPEC 6 allows | needs equal padded widths (`N, nD, nU, rL, rR` are one per store for all sites) or re-padding to the larger; the shared bond row of the masks must agree, and one copy is dropped | widths, shared mask row, the static `shape` tuple |
| Coordinates, tangent | valid data; stacks `K + C` untouched | inverse as data. **But the joined tangent's tensor is not a function of the two segment tangents' tensors**: the block product gives `T(L-chain of 1) ⊗ v2 + v1 ⊗ T(R-chain of 2)`, contracted at the cut bond (the `L` basis on one side meets the `L` part, the `R` basis the `R` part) | the meaning, not the data |
| Base point (frame + `2d` centers) | valid and consistent: the slice's centers all give `L_{<a}ᵀ x R_{≥b}ᵀ`, by orthonormality of the outer chains. Checked at sites 1..2 of a `d = 4` point: `Hc[1]·R[2]` and `L[1]·Hc[2]` agree to 2e-13 (norm 1.2e3) | inverse of slicing | if the point is carried as the norm alone (1.4), a segment's leftover is the bond factor `T_b`, a `left_ranks[b] × right_ranks[b]` matrix that the whole's scalar does not contain (it is the zipper at bond `b`) |
| Sharing | per-site labels slice cleanly; groups as index tuples shift by `a` | a group spanning the cut becomes two partial groups; joining tied tangents needs their common `Ḋ_g` to agree, and the tied subspace (`S_iᵀ = ⟨U_i, Hc_i⟩` over the group) is not a product across the cut | groups across the cut |
| `K` stacks | untouched | both pieces need the same `K` | nothing |

What the classes offer today: no `__getitem__` exists anywhere in this area (searched). `T3Frame.stack` / `unstack`
(`frame_variations_format.py:575, 609`) act on the base-point stack `C`; `T3Tangent.stack_tangents` /
`unstack_tangents` on `K`, `stack_frame` / `unstack_frame` on `C` (`manifold.py:1003-1067`); `T3Variations.stack`
on the whole leading stack. None of them cuts by site.

## 5. Analytic requirements in layouts and constructors

| Where | What it enforces | Needed by |
|---|---|---|
| `t3_orthogonal_representations`, `ut3_…`, `MANIFOLD.frame`, `from_t3`, `random_orthogonal`: `squash_tails=True` default | output boundary legs of size 1 | the closed metric. Under rule 6 an open frame is equally valid; the default is a choice, not a requirement |
| `padded_frames._rank_stores` (142), `ufv_padded_frame` (202), `fv_empty_frame`, `T3Frame.padded` | boundary TT ranks 1 (raises) | the alignment's end messages (`edge_end`, 643-644) |
| `fv_zero_point_frame` (739-747) | shapes must admit an orthonormal frame (raises); unstacked only | the zero reference |
| `ufv_zero_point_frame` (488-491) | prefix masks (raises) | packing the ragged construction |
| `ufv_make_frame_masks`, `UT3FrameMasks` | prefix masks; the boundary real slot is slot 0 | `ufv_lift_factors` (607-608), which reads slot 0 |
| `ranks.frame_has_minimal_ranks` (`ranks.py:744`) | left and right ranks equal at every bond | minimal ranks (a property of the point) |
| `check_given_frame` (`fitting.py:1101`) | orthonormal, consistent, represents `x`, tied: numerical, safe mode | the local model at a given frame |
| `T3Frame.validate`, `UT3Frame.validate`, `T3Tangent.validate`, `check_fv_pair`, `check_ufv_pair` | shapes only | (algebraic: nothing analytic here) |
| `UT3VariationsMasks` | variation masks equal the frame's sliced masks | structural only; leaves under SPEC 6 |

The constructors of the classes are algebraic already. The analytic requirements sit in the padded-frame builders
(boundary 1), the zero frame (admissible shapes), the uniform masks (slot 0) and the orthogonalizing default (squash).

## 6. Revision 4, statement by statement, for this area

Marks: **stands**; **index** (stands with a changed index or count); **gone** (no longer needed); **rethink**.

| SPEC | Statement | Mark |
|---|---|---|
| 2 | Ranks indexed by site, `left_ranks`, `right_ranks` of length `d` | **gone**: each basis at every bond, length `d + 1`, as today |
| 2 | Internal edge `e` has size `left_ranks[e+1]` / `right_ranks[e]` | **gone** with it: bond `i` has `left_ranks[i]`, `right_ranks[i]` |
| 2 | Frame table: `L[e]`, `R[e]`, `e = 0…d−2`, `R[e]` at site `e + 1` | **gone**: `L[i]`, `R[i]`, `i = 0…d−1`, today's shapes |
| 2 | Centers `Hc[i]: (left_ranks[i], nD[i], right_ranks[i])` | **index**: `(left_ranks[i], nD[i], right_ranks[i+1])` |
| 2 | Base point, coordinates, tangent, cotangent, corewise classes, geometries | **stands** |
| 2 | A frame holds no part of the point | **rethink**: it holds `x/‖x‖` (1.4) |
| 2 | The stores hold `d − 1` cores; old `L[d−1]`, `R[0]` gone | **gone**: they stay, as genuine cores |
| 2 | Boundary legs `left_ranks[0]`, `right_ranks[d−1]`; metric operations need size 1 | **index** (`right_ranks[d]`); **rethink**: rule 6 (open or size 1), and the two far legs (3.3) |
| 2 | A frame need not be orthonormal; coordinates any arrays; `.data` orders; `C` and `K` | **stands** |
| 2 | Coordinates combine when frames are equal (identity, then values, plus a structural compare) | **stands**; the compare now includes two cores the tangent map does not read (1.4) |
| 2 | `d = 1`: empty left and right stores, one-entry rank tuples, legs read off `U` | **gone**: one core per store, two-entry rank tuples |
| 3.1 | The member list of `T3Frame` | **stands** |
| 3.1 | `orthogonality_residual`: every core of every store, boundary legs closed with ones | "every core" **stands**; "closed with ones" **rethink**: the code and rule 6 check each core open |
| 3.1 | `squash_tails()` on a frame: end cores summed over the leg | **rethink**: summing rows of an orthonormal core does not give an orthonormal core, and changes the tangent space; squashing is a tool on a point, followed by the sweep |
| 3.1 | `allclose`: the same cores | **stands** (with 1.4's remark on signs) |
| 3.1 | transposes return `T3Cotangent`; `random_orthogonal` | **stands** |
| 3.2 | `to_t3`: TT cores `L[0], …, L[d−2], Hc[d−1]` | **stands** (equivalently `‖x‖` times the `L` chain) |
| 3.2 | `as_tangent`, `consistency_residual` (`2d − 1` differences), `padded`, the makers | **stands**; "squashing is the first step of the sweep" gains "and the end steps are its last" |
| 3.3 | Tangent members; `to_t3` without `include_shift`; `gauged`; residuals without scale | **stands** |
| 3.3 | `T3Tangent.squash_tails()`: the same vector at the squashed frame | **rethink**: the squashed frame is not orthonormal and the summed coordinates need not be gauged |
| 3.4 | Cotangent; `pair`; `squash_tails` averaging | **stands**, except `squash_tails`: **rethink** with 3.3 |
| 3.5 | The three geometries, `riesz`, `inner`, `retract`, `project_ambient`, `transport`, `randn`, `project_tied`, one layer per call | **stands**. `project_ambient(method='dense')` needs leg axes or a check (3.2) |
| 3.6 | `t3_corewise_frame` returns `(B, G, G[:d−1], G[1:])` | **gone**: `(B, G, G, G)` as today |
| 3.6 | Corewise classes, `pushforward` | **stands** |
| 3.7 | The table of what needs boundary size 1 | **rethink**: the right column becomes "open or size 1"; `project_ambient(method='dense')` moves out of both columns until it has an open form |
| 3.7 | "inner and the lift are wrong on a tailed frame" | **rethink**: `inner` is right for the open tensor (3.2); the lift is unverified |
| 3.7 | "A frame from `squash_tails=False` is orthonormal core by core and not as the network sees it" | **stands** as a fact; under rule 6 that frame is the open frame, a valid one |
| 4 | Representations return `((D, U, L[:d−1], R[1:]), (Vc, Hc))` | **gone**: `d` cores with genuine ends (1.1) |
| 4 | `squash_tails=` goes ("an orthonormal frame cannot keep a tail") | **rethink**: it can keep an open tail; the reason no longer holds |
| 4 | `already_left_orthogonal=True` requires boundary rank 1 | **stands** |
| 4 | The point passed as centers | **stands**, or the norm alone (1.4) |
| 4 | Center and lift factors as local contractions, no zipper | **stands** as one option; the zipper from the leftover factor is the other (M3 G6) |
| 4 | New: the point's cores from `(frame, centers)` | **stands** |
| 4 | `tv_to_t3` without `include_shift`; residual without `scale=` | **stands** |
| 4 | `fv_frame_consistency_residual` goes | **rethink**: it becomes a check on the frame alone (1.4) |
| 4 | `fv_base_point_tangent(frame)` → `fv_point_coordinates(centers)`; padded centers public | **stands** |
| 4 | Rank arithmetic by site, length `d` | **gone** |
| 4 | Squash functions for frames, centers and coordinates | **rethink** (3.1 and 3.3 above); for a point and for coordinates as plain arrays they are algebraic and fine |
| 4 | Uniform coordinates bare; masks from the frame | **stands** |
| 4 | Backend geometry members, `point_cores`, the local model, CG with `riesz` in the preconditioner, the regularizer as covectors, `local_model(frame=, centers=)` | **stands** |
| 6 | `L_sc`, `R_sc` with `d − 1` slices | **gone**: `d` |
| 6 | Masks indexed by site, `d` rows; `L_sc[e]` by `left[e], down[e], left[e+1]`; `R_sc[e]` by `right[e], down[e+1], right[e+1]` | **gone**: bond rows, `d + 1`; `R_sc[i]` by `right[i], down[i], right[i+1]` (today's) |
| 6 | A boundary row may have any number of real slots; no assuming slot 0 | **stands**; the code assumes slot 0 in `ufv_lift_factors` (607-608) |
| 6 | Bare coordinates; `UT3VariationsMasks` goes; corewise masks; `save`/`load`; `UNIFORM_*` go | **stands** |
| 7 | Modules | **stands** |
| 8 | Names | **stands**; `squash_tails` becomes rule 6's `squash_tails(left_boundary=, right_boundary=)` |
| 9 | What leaves the public surface | **stands**, except the reason given for removing `squash_tails=` (rethink, above). `T3Frame.to_t3` and its kin must leave or change: kept, they return `±x/‖x‖` |
| — | The padded frames (SPEC 3.2 `padded`, 4 "padded centers") | **stands**, plus the end-core completion from the zero start (1.3) |
| — | The zero point: a base point with zero centers | **stands**; its frame's end cores are unit (identity prefix), and the zero reference must receive the zero centers (1.5) |
| — | `is_orthogonal` | **stands**: every core; the exemption goes. The empty frame then fails it (1.2) |

## 7. Size

Against the lanes' estimates, which assumed the `d − 1` layout:

| Lane | Their estimate | Disappears with `d` cores kept | Remains |
|---|---|---|---|
| M3 (backend algebra) | ~330 code lines + ~350 docs | most of the masks (~90: H19-H23), ranks (~15), the index shifts in `tv_to_t3`, the oblique projection, `project_dense`, `t3_linalg`'s frame transpose and its `d = 1` branch, the sliced uniform adds (H14, H29-H34): about 170-200 lines, and the docstring rewrites of `len=d` stores (perhaps 150 of the 350) | the centers and factors (~50), the residuals (~40, now with the frame residual kept), the end exemptions (~15), `include_shift` removal (~30) |
| M4 (geometry, fitting, padded) | ~600 lines (~200 needing thought) | the 13 ragged and ~18 uniform alignment index sites, the explicit zero blocks (G12), the seed key (G13), the boundary masks synthesized in the uniform padded frame (G10): about 100 lines, half of them the "thought" kind | `+centers` on ~16 geometry signatures, the alignment projector's centers (G4), the start frame (G5), the zero reference |
| M1 (ragged frontend) | ~1,500 touched | `validate`'s chain rewrite (H11-H14), the rank tuples (G14), `d = 1` (G15), the docstring diagrams for `d − 1` stores: perhaps 100-150 lines and three decisions | the new classes, the leavers, the geometry rewrite: unchanged by the layout |
| M2 (uniform frontend) | ~2,000 touched | the `e0` boundary masks (G4), `R`'s mode mask `down[1:]` (G5), `to_ut3` at `d = 1` (G3), the minimal-rank helpers with boundaries re-attached (G6): about 60-100 lines and four decisions | as M1 |

What is added:

| Addition | Estimate | Note |
|---|---|---|
| The extra sweep step, both layers, with the zero case and the sign rule | ~30 lines | plus the pad-safe masks for one more step |
| The end-core completion at a padded or aligned start from zero, both layers | ~30 lines | the one hard case (1.3) |
| A test per silent carrier reader (1.5), with `‖x‖ ≠ 1` | ~16 tests | without them the layout change is unsafe |
| Boundary keywords in this area: `to_dense` (three classes, two layers), the orthogonal representations (`None` = open), `project_ambient` (`dense` with leg axes), `point_norm_sq`, the residuals; the raise of rule 6 in the metric functions | ~150-250 lines with docstrings | the engine's sampling keywords belong to the engine lane |
| Cut and join for frame, coordinates, base point, cotangent, both layers | ~100-150 lines | plus uniform width alignment and the shared mask row at the join, and a rule for sharing groups across the cut |

Net, for this area: roughly 300-450 lines of index and layout work disappear from the lanes' plan (with about ten
decisions: G3-G6, G10, G12-G15, H11-H14), and roughly 300-450 lines are added, most of them boundary keywords and cut
and join, which the principle asks for. The work that stays the same is the bulk: the new classes, `+centers`, the
geometry and local-model retyping.
