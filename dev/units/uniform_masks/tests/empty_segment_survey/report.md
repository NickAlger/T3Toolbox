# Survey: the empty segment and width-0 storage on the uniform layer

Branch `uniform-masks`, commit 5e05c206f. Nothing in the library was changed.

## Judgement

**Neither "just works", for different reasons.**

- **The empty segment is where the cost is.** As storage and as the unit of joining it is clean: building, joining, reversing, stacking, `direct_sum`, save and load are already right. As a *tensor* it is not. Three obstacles are structural:
  1. **It can only be the identity.** It stores no numbers, so `2x`, `-x`, `x/s` and the closed `squash_tails` have no result to return. `x * 2.0` and `-x` silently return `x` today.
  2. **Its real slots exist only in the masks.** The backend's rule is "mask the supercores first, then every slot is real". With no core to mask, `ut3_to_dense`, `ut3_norm`, the inner product and the sampling functions are given only the padded width. With simple guards alone, "closed with ones" would give the width (4 in my example) and not the rank (3). This is read from their signatures; I did not build that repair.
  3. **An empty piece of a base point loses a matrix.** At a bond, the left and right bases of a frame differ by a matrix that is held in the centers. A piece with no site has no center. The left and right ranks there can differ too.
- **Width 0 is a small, separate matter with an existing answer.** Sampling, linear algebra, gauge, transport and save/load are right. What fails is everything that takes an SVD or closes a leg. The same zero tensor stored at widths of at least 1, with rank 0 in the masks, had no wrong result and no bare error in the same calls. The library's own constructors and `from_t3` already choose widths of at least 1 for this reason (comment in `t3_to_ut3`).

By the stated condition (yes if it works out nicely), my reading is **no** to the empty segment as a full T3. A limited version is possible: a neutral piece for `segment` / `concatenate`, and a named refusal elsewhere. For width 0, either refuse it in the class or leave it; supporting it buys nothing that rank 0 at width 1 does not give.

## Totals

Counted by kind of call (a function with one set of options), at its worst result over the configurations. One function can be several rows. "Ran" means it returned, and I did not compare the value.

| | right | ran | wrong | named refusal | bare error | rows |
|---|---|---|---|---|---|---|
| (a) empty, numpy | 46 | 23 | 4 | 24 | 122 | 219 |
| (a) empty, jax | 51 | 24 | 4 | 27 | 113 | 219 |
| (a) empty, numpy, with trial guards | 73 | 26 | 4 | 23 | 93 | 219 |
| (b) width 0, numpy | 113 | 59 | 0 | 11 | 37 | 220 |
| (b) width 0, jax, `C=()` only | 110 | 59 | 0 | 11 | 37 | 217 |
| control: the same zero tensor at widths >= 1, numpy | 148 | 62 | 0 | 14 | 0 | 224 |

- (a): `C = ()` and `(2,)`; `(n, N) = (0, 0)` and `(2, 3)`; `r = 4` with gaps in the mask. On jax also `compiled=False`: same counts.
- (b): `d = 3`; `(n, r) = (0, 3), (3, 0), (0, 0)`. `d = 2` was not run.
- The 4 wrong rows are 3 findings; `x * 2` under `jit` is counted separately.
- Trial guards, in memory only: `min`/`max` of an empty shape, numpy's scan over no steps, a segment with no site. They removed about a quarter of the bare errors on (a). Behind them are about 20 more places.
- Refusals in (b): 4 are the empty segment itself, 2 are `narrowed`; the other 5 are the existing limit to legs of size 1.

## Wrong results

| Call | Returned | Should be |
|---|---|---|
| `x * 2.0`, empty segment | the identity, `[1 0 0; 0 1 0; 0 0 1]` | twice that; cannot be stored |
| `-x`, empty segment | the identity | its negative; cannot be stored (`x / 2.0` raises a bare `IndexError`) |
| `base_point_to_ut3`, empty frame with left rank 3 and right rank 4 | a T3 of bond rank 4, the right one | has no definition: the matrix between the two bases is not stored |

Seen on the way, **in the library today and unrelated to this change**: ragged `continuation_ranks()` of the zero tensor at rank 0 shrinks the boundary legs. `tt_ranks (1,0,0,1)` gives `(0,0,0,0)`, and `(2,0,0,3)` gives `(0,0,0,0)`, though its docstring says the legs keep their sizes. The uniform function gives `(1,1,1), (1,1,1,1)` and `(1,1,1), (2,1,1,3)` for the same tensors, though its docstring says the two give the same ranks.

## By module

Kinds of repair: **guard** = a line or two; **first core** = reads a size, stack or end from core 0 or -1; **structural** = see the three obstacles.

| Module and functions | Empty segment | Width 0 | Repair |
|---|---|---|---|
| Classes: T3, masks, frame, base point, tangents, corewise vectors | all can be built; attributes and copies right | right | none |
| `concatenate` (empty first, last, both ends; equal and different widths), `reverse`, `direct_sum`, `direct_sum_stack`, `stack`, `unstack`, `widened` | right | right | none |
| `segment` of T3, masks, frame, base point, tangent | named refusal: at least one site | right; an empty piece refused | guard in `_segment_sites`, which must also handle a stop before the start |
| `narrowed` | refused if `n = 0` | refused: widths at least 1 | guard |
| `x * s`, `-x` | **wrong** | right | structural (1): only a refusal is possible |
| `x / s` | bare error | right | as above |
| `zeros`, `ones`, `randn`, `random_orthogonal_frame(_like)` at `shape = ()` | bare error (`max` of nothing) | right; they make widths >= 1 | guard; but `zeros` has no answer (1) |
| `to_dense`, `norm`, `inner`, `allclose`, `sum` | bare error | `to_dense`, `sum` right; `norm`, `inner`, `allclose` bare error | empty: structural (2). Width 0: guard |
| `apply_masks`, `corewise_equal`, `resize` | bare error, right with the trial guards | right | guard |
| `squash_tails` of T3, frame, base point, tangent | bare error | right at `n = 0`; bare `IndexError` at `r = 0` | empty: structural (1). `r = 0`: the rule "return width 1" |
| `left_`, `right_`, `up_`, `down_orthogonalize...` | bare error | `down` right; `up` fails at `(0, 0)`; `left`, `right` fail | empty: first core. Width 0: guard in `pad_safe_svd` and the sweep |
| `t3svd`, `rank_adjustment_sweep`, `continuation_ranks` | bare error; behind it, an empty list of ranks becomes a float array | bare error | guards, several places |
| `minimal_ranks` | right | right | none |
| `has_minimal_ranks`, `oversampled_ranks`, frame rank functions, `tangent_space_dimension` | bare error (`has_minimal_ranks` only with a stack) | right or ran | guards in `ranks.py`: `np.stack` of nothing |
| `PackedVectors`, `.pack` | named refusal: no mode | ran | guard |
| Entries, applies, probes of T3s, tangents and corewise tangents; transposes; Hessians | bare error | right | first core (`_check_padded_widths` reads `sizes[0]`), then structural (2) |
| Corewise dots, norm, `pair`, `corewise_allclose`, `pushforward` | right | right or ran | none |
| `orthogonal_representations`, `t3svd_orthogonal_representations`, `frame_orthonormalized` | bare error | the first two: bare error; the third ran | guard, first core |
| `base_point_to_ut3` | right if left and right slots agree, else **wrong** | right | structural (3) |
| `gauged`, `normalized`, `tangent_allclose`, `tangent_pair`, `MANIFOLD.inner` | numpy: bare error; jax: works | right or ran | guard: numpy's scan cannot return zero steps, jax's can |
| `tangent_to_ut3` | value right; the bond gets rank 0 (choice 3) | right | none |
| `MANIFOLD` `riesz`, `randn` | right | right | none |
| `MANIFOLD` `base_point`, `retract` | bare error | bare error (the SVD) | first core; guard |
| `MANIFOLD` `project_ambient`, `transport` | bare error; right with the trial guards | right | guard |
| `COREWISE` `inner`, `norm`, `retract` | right | right | none |
| `shared(...)` | mostly bare error (`np.stack` of nothing) | as the unshared geometry | guards in `sharing.py` |
| `to_t3`, `to_t3frame`, other conversions to ragged | named refusal: at least one mode | right or ran | not possible (choice 6) |
| `save`, `load` | right, widths and masks kept | right | none |
| Augmented frames | refused: legs of size 1 only | named error: the new block is 0 wide | limitation |
| Fitting, `newton_cg` | batches refused: no mode | `COREWISE` runs; `MANIFOLD` bare error (the SVD) | not worth supporting |

## Choices

| | Options | Real choice? |
|---|---|---|
| 1. `2x`, `-x`, closed `squash_tails` of an empty segment | raise; or store a scalar beside the arrays | **Real.** Raising is the only small answer, and it makes the empty segment an exception among T3s |
| 2. `base_point_to_ut3` where left and right bonds differ | take the left bond; take the right; refuse | **Real.** Neither is the point. Refusing is honest |
| 3. The bond of `tangent_to_ut3` | rank 0, as now (closed with ones it is 0, which is right); or `left + right` (needed for `a.b' + a'.b` and for joining, but closed with ones it gives the two ranks added) | **Real.** For `d >= 1` the ends already keep only one block each, so rank 0 is consistent |
| 4. Stored `n`, `N` | 0; or the neighbour's | Natural: `segment` keeps the widths, `concatenate` takes the largest. A larger `N` in the empty piece does widen the result |
| 5. Joining at different widths | widen; refuse | Natural and built: arrays widen themselves, masks must be widened first, as for any two pieces |
| 6. `to_t3` | refuse; or give the ragged class a stored bond | Natural: refuse, as now. A tuple of no arrays carries no bond, stack or dtype. `from_t3` never meets the case |
| 7. Sample stack `W` of a probe | - | No choice on the uniform layer: the packed array `(0,) + W + (N,)` carries it |
| 8. Closing with `'ones'` | real slots; padded width | Natural: real slots. The difficulty is obstacle 2 |
| 9. `max(shape)` at `shape = ()` | 0; 1 | Natural: 0 |
| 10. `zeros(())`, `randn(())` | refuse; return the identity | **Real**, same cause as 1 |
| 11. Singular values at the bond | - | No choice: 1 on the real slots. Not confirmed, since `t3svd` did not get through |
| 12. `squash_tails` at `r = 0` | return width 1; refuse | A small real choice: it would be the one function here that changes a width unasked |
| 13. SVD sweeps at width 0 | guard each; widen to 1 on entry; refuse width 0 in the class | **Real**, about design. Refusing agrees with `narrowed` and the constructors |
| 14. Save and load | - | No choice: works |

## Ragged layer at rank 0

It handles the zero tensor at every rank 0, with legs of rank 0 or 1, with and without a stack: `to_dense`, `norm`, `inner`, `sum`, `+`, `squash_tails` (legs become 1), `t3svd`, orthogonalization, `apply`, `probe`, `base_point`, `randn`, `retract`. The exception is `continuation_ranks`, above. `entries` was not tested: my script passed the index in the wrong form.

## Limits of the survey

- `PackedVectors` refuses `d = 0`, so to look past it I made them by hand without the check.
- One failing row at width 0 (`tangent_unit`) is not a fault: no entry exists to ask for.
- I classified "named refusal" by script from the traceback, then corrected known cases such as an inner function's complaint about a caller's ranks.

## Files

In `the scratch folder `empty_survey`: `:

- `survey.py` (`a`, `b`, or `c` for the control; then `np`, `jax` or `jit0`; optional `guards`, `nostack`), `guards.py`, `cmp.py`
- `extra.py` (ragged layer, fitting), `legs_at_rank0.py` (the `continuation_ranks` finding), `jax_width0.py`, `tuple_check.py`
- `out_*.txt`: every failure with its message and place; `results_*.json`: the same as data
