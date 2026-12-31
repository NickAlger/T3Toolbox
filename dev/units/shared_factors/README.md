# U15. Shared factors: what "tied" promises

**Purpose.** Decide what rank, dimension and conversion functions promise for tied (shared) Tucker factors, fix the
silent untying and the silent acceptance of a companion made elsewhere, and rewrite `sharing.py` to one partition form.

**Kind of session.** A planning session with the maintainer, then independent work. **Size:** medium. **Depends on:**
nothing.

## An observation of the maintainer's, 2026-12-23 (not a decision)

"This is a mess. In my thinking the issue derives from the current architecture which views sharing as an option of functions rather than a property of objects." And, the same day: "I am not saying that sharing should or should not
become a property of an object. I am not making that decision at this time. I am simply pointing out an issue as I see it." So the question is open, and nothing here leans either way.

"For the rest let's leave it for now and come back to it after we work on other more straightforward units."

**Done that day, by his word:** scaling, negation and subtraction keep tied factors tied (the number goes into the last TT core; `t3_even_out` gives factors of one norm one power of 2); `sharing=` on `minimal_ranks`,
`has_minimal_ranks` and `tangent_space_dimension` of T3s and frames, both layers (item 2, and the second half of 9). **Found and left:** `shared(...).base_point(x)` averages the factors of an untied `x`, which can be another tensor without
a word (one factor doubled: off by a fifth). `docs/numerical_contracts.md` says it ties "quasi-optimally on the manifold", which the code does not. Proposed: refuse, and name `x.share(...)`. Item 6 measured again: the layers
differ by 1e-4 at most in projecting onto the tangent space at a point with a singular value of 1e-13; the 17 % was not reproduced. Item 7: 10 of 10 such points refuse. `has_numerically_minimal_ranks` has no `sharing=`.

**The averaging, measured (2026-12-27), and left for this unit.** `shared(..., (0, 0, 1)).base_point(x)`, relative error of the tensor, both layers alike, beside `x.share(...)` at the same ranks:

| `x` | mean, as `base_point` does | `share` |
|---|---|---|
| factors equal | 1e-15 | 1e-15 |
| the same kind of tensor after a plain `t3svd`, which rotates each factor by itself | 0.69 | 1e-15 |
| the same tensor, one factor rotated | 0.86 | 2e-15 |
| unrelated factors | 0.80 | 0.27 |

So a tensor that does have shared factors is destroyed if its factors are stored in different bases. Ideas, not decided: `base_point` refuses in safe mode what is not equal up to rounding, and names `share`, on both layers; examples, tests and
the optimizers, which tie an untied start by the mean, would then call `share` first. `t3toolbox/uniform/` has no `share`: `ut3.to_t3(x, masks).share(...)`, then `ut3.from_t3`. A uniform one would be a new algorithm with masks; it is needed
once, before a fit, unless someone wants it under `jit` or for a large stack.

## Items

Sources: `LF` = `dev/archive/howdoi_pages_2026-12-05/LIBRARY_FINDINGS.md`; `SR` =
`dev/archive/simplification_surveys_2026-12-08/README.md`; `08` = `dev/archive/refactor_notes_2026-12-20/08_ROADMAP.md`.

| # | What | Came from | Checked | Kind |
|---|---|---|---|---|
| 1 | **FIXED 2026-12-22**: refused, by groups in every mode and by its centers in safe mode. A shared companion (`shared_data=`) made at another base point is accepted and gives a wrong answer (`_companion` checks only the layer, `manifold.py:835`) (LF S1) | LF | read | F (silent) |
| 2 | `has_minimal_ranks()` ignores sharing; `tangent_space_dimension()` of a shared frame gives the unshared count (69 against 55) (LF #97, #98). A `sharing=` argument? | LF | ran | D |
| 3 | A tied tangent's `to_t3` has untied factors; several operations silently untie (LF #99, #100) | LF | #99 ran | D |
| 4 | Backend grouped operations trust ties (by design); `fv_share_tucker_variations_corewise` with manifold coordinates: a numpy error, or silent on the uniform layer (LF #102, #103) | LF | no | D / message |
| 5 | T13: one partition form; the tied projection as `U diag(keep) Uᵀ`; the continuation rule on explicit edges; a leafwise stack (the four-way dispatch of the old shared geometry is gone) | SR T13 | partly | B |
| 6 | The uniform tied projection clips (17% off the ragged one near a singular point) | 08 §5d | no | F/I |
| 7 | `shared(MANIFOLD).retract` refuses a tied vector in safe mode when every Tucker rank equals its mode size: the tangent then has no Tucker part (rounding level), and `fv_tied_coordinates_residual` divides noise by noise. 15 of 19 such points refused the geometry's own `randn` (2026-12-21; the old code too). A reference that takes in the TT coordinates would do | U24, stage 1 | ran | F |
| 8 | **One Tucker coordinate for each group**: up cores orthonormalized together over a group, so that "tied" means equal down cores and equal Tucker coordinates, the maintainer's definition; it settles item 3 and the clipping of the projection (item 6). `ONE_COORDINATE_PER_GROUP.md`, with a script | the maintainer, 2026-12-22 | ran | B, agreed for later |
| 9 | One form for `SharedFrameData` on the two layers (the maintainer, 2026-12-16: "a difference in form between ragged and uniform is a code smell"); `minimal_ranks` and `has_minimal_ranks` have no `sharing=` | U2 | read | B, with the item above |
| 10 | The dimension of the tied vectors at a frame of any ranks is not known: the count of `docs/tangent_space_dimension.md` is for vectors that are not tied. Today `tangent_space_dimension` and `minimal_ranks` of a frame, given `sharing=`, answer only at a frame with the ranks of the frame of a T3 and raise elsewhere, a limitation | U25, finding 78 | ran | open mathematics |
| 11 | Whether `sharing=` belongs on the frame's functions at all (`minimal_ranks`, `has_minimal_ranks`, `tangent_space_dimension`): tied vectors are defined at a base point, and a frame alone has none | U25, finding 78 | read | D |
| 12 | Whether the alignment functions (`aligned_augmented_frame`, `tangent_align_augmented`; ragged `fv_aligned_augmented_frame`, `T3Tangent.align_augmented`) should tie untied down cores themselves. Today a frame that is not tied is refused in safe mode. One factor that spans every mode's old one needs room in the target ranks: up to the sum of the old Tucker ranks of a group | U25, finding 94 | ran | D |
| 13 | The order of truncation in the shared T3-SVD. It truncates the bonds first and the group's factor after, and its error is bounded by the sum of the two tails (`docs/sharing.md`, "Grouped truncation"). Truncating the group first would give the bound of the unshared T3-SVD, the root of the sum of the squared tails: in the example of finding 89 the errors are 1.5297 and 1.4982. In the repairs of U25 the order was kept and the documentation corrected; whether the other order is wanted was not looked at further | U25, finding 89 | ran | D |

## Two words for "tied" in the type language (2026-12-31)

A signature has two ways to say that things are tied:

- `Spec(properties='tied if sharing')`, of a whole object. What it means depends on the object. For a T3 or a frame it is that the Tucker (down) cores of a sharing group are equal. For a tangent it is not that the `V[i]` are equal: they are
  `S[i]' Ddot` for one motion `Ddot` of the common factor, and may differ in shape.
- `Spec(..., tied_by='g')`, of one sequence `x`: `x[i] = x[j]` whenever `g[i] = g[j]`, where `g` is the `name=` of the argument with the group labels. It says which things are equal, whatever they are: cores, ranks, masks.

An example, the point `TuckerTensorTrain.randn((6, 5, 6), (3, 3, 3), (1, 2, 3, 1)).share(('a', 'b', 'a'))` and a random vector of the shared geometry there: `D[0]` and `D[2]` are the same array, `V[0]` is `(2, 6)` and `V[2]` is `(3, 6)`. So
`tied_by` can say what the property says of a T3 or a frame, and cannot say what it says of a tangent.

`tied_by` came later, with the work on the augmented frames (U36), and the older signatures were not converted. To look at here, with the rest of how sharing is done: whether the property goes for T3s and frames, and what a tied tangent is
called. With one Tucker coordinate for each group (item 8) the members of a tied tangent would be equal too, and `tied_by` could say all of it.

## Read first

`docs/contributor/sharing_internals.md`; `docs/numerical_contracts.md`; `t3toolbox/backend/algebra/sharing.py`;
`dev/archive/simplification_surveys_2026-12-08/survey2/R9_sharing_ranks_stacking.md` and `survey2/checks_r9/` (old names).

## Questions for the maintainer that belong here

1. What rank and dimension functions report for a shared frame (item 2), and whether conversions may untie (item 3).
