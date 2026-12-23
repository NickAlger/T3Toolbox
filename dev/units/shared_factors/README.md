# U15. Shared factors: what "tied" promises

**Purpose.** Decide what rank, dimension and conversion functions promise for tied (shared) Tucker factors, fix the
silent untying and the silent acceptance of a companion made elsewhere, and rewrite `sharing.py` to one partition form.

**Kind of session.** A planning session with the maintainer, then independent work. **Size:** medium. **Depends on:**
nothing.

## Where the trouble comes from (the maintainer, 2026-12-23)

"This is a mess. In my thinking the issue derives from the current architecture which views sharing as an option of functions rather than a property of objects." **Start there when the unit is taken up**: with sharing on
the object, a function could not forget it, and most items below would not arise. To weigh against the guide's "an object has few properties; a function has preconditions", which this may be an exception to.
"For the rest let's leave it for now and come back to it after we work on other more straightforward units."

**Done that day, by his word:** scaling, negation and subtraction keep tied factors tied (the number goes into the last TT core; `t3_even_out` gives factors of one norm one power of 2); `sharing=` on `minimal_ranks`,
`has_minimal_ranks` and `tangent_space_dimension` of T3s and frames, both layers (item 2, and the second half of 9). **Found and left:** `shared(...).base_point(x)` averages the factors of an untied `x`, which can be another tensor without
a word (one factor doubled: off by a fifth). `docs/numerical_contracts.md` says it ties "quasi-optimally on the manifold", which the code does not. Proposed: refuse, and name `x.share(...)`. Item 6 measured again: the layers
differ by 1e-4 at most in projecting onto the tangent space at a point with a singular value of 1e-13; the 17 % was not reproduced. Item 7: 10 of 10 such points refuse. `has_numerically_minimal_ranks` has no `sharing=`.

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

## Read first

`docs/contributor/sharing_internals.md`; `docs/numerical_contracts.md`; `t3toolbox/backend/algebra/sharing.py`;
`dev/archive/simplification_surveys_2026-12-08/survey2/R9_sharing_ranks_stacking.md` and `survey2/checks_r9/` (old names).

## Questions for the maintainer that belong here

1. What rank and dimension functions report for a shared frame (item 2), and whether conversions may untie (item 3).
