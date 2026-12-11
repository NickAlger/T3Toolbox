# Build notes: the frame, tangent and geometry design

_Raw material for the report at the end of the build and for the changelog, kept by the orchestrating session as the
slices go. The design is `SPEC.md`; the plan is `PLAN.html`. One entry per slice: what a user sees change, the calls
made, what was noticed and left, and what the docstring guidelines' trial showed._

## Slice 2a: boundary arguments on the ragged T3 (2026-12-12)

**For the changelog:**

- `to_dense`, `t3_to_dense`, `t3_to_dense_chain` lose `squash_tails`: `squash_tails=False` becomes
  `left_boundary=None, right_boundary=None`.
- `sum_stack`, `t3_sum_stack` return the direct sum over the stack: boundary legs `S·r0`, `S·rd` where they were 1.
  Closed with ones it is the same tensor as before.
- The ones vector takes the core's dtype: a float32 numpy T3 stays float32 through `to_dense()`, `squash_tails()`
  and `sum()`, where it was promoted to float64. `inner` and `norm` still promote.
- About 35 functions take `left_boundary=`, `right_boundary=` (after their existing arguments); new page
  `docs/boundary_legs.md`.
- Fixed, predating this work: the `TuckerTensorTrain.apply` docstring example left jax in 64-bit mode, which made
  another doctest fail depending on worker order.

**Calls made:**

| Call | Alternative |
|---|---|
| `t3m` and the truncating products take no boundary arguments and close their operands with ones, as before; `squash_tails` first is the way to close with another vector. The reviewer's point: a vector that closes each operand gives a product closed with `a⊗a`, a different meaning from every other truncating function, and the specification lists products among the operations on chains | one vector per operand per end |
| A partial `sum` (which returns a T3) leaves its boundary legs alone with `'ones'` or `None`, as before, and contracts only an explicit array | squash a closed leg always, as the truncation tools do |
| `TuckerTensorTrain.minimal_ranks` and `has_minimal_ranks` stay cached properties, for the ones closure; the open form is `get_minimal_ranks(left_boundary=None, …)`, `has_numerically_minimal_ranks(…)` | methods taking the arguments: about 60 uses change |
| The dense SVD functions (`t3svd_dense`, `dense_t3svd`, `dense_ttsvd`) take no boundary arguments: a dense array has no legs | `None` meaning "the first and last axes are legs" |
| `left_svd_tt_core`, `right_svd_tt_core` take the one argument that their end index reads; `None` there raises | no argument: squash first |
| The experimental edge weights keep closing with ones | |

**Noticed and left:** `T3.allclose` and `to_vector` take no boundary arguments (operations on chains);
`compute_raw_sweep_ranks` and the frame rank functions still write ones (slices 2b and 4).

**Docstring guidelines, observations:**

- The rule "type information in signature comments is not duplicated in function docstrings" removes shapes from the
  rendered docs for functions too: Sphinx renders no `#` comments. The guidelines make the exception for classes
  only; the same reason applies to functions (reviewer, slice 2a).
- Applying the plain-paragraph form piecemeal leaves a class with two styles: converted methods beside numpydoc ones
  that only gained parameter entries (reviewer, slice 2a).
- What worked: first sentence states the result; examples check the defining identity against `einsum`; one page
  holds the shared explanation and each docstring says only what is specific to its function.

## Slice 2b: boundary arguments on the uniform T3 (2026-12-12)

**For the changelog:**

- `UniformTuckerTensorTrain.from_t3` and `t3_to_ut3` lose `squash_tails=` and no longer squash.
- Uniform `x + y`, `x - y`, `sum_stack()` no longer squash: boundary ranks add, and the end masks are concatenated,
  with gaps.
- Uniform `norm()` is right when the left boundary rank is above 1 (was 321.85 against a dense 283.67 on a test
  case). The uniform orthogonalizations keep the input end masks (they lost content when an end mask had gaps).
- `UniformTuckerTensorTrain.segment`, `.concatenate`.
- The uniform optimizers raise on a point with wide boundary legs (`from_point`: "requires a minimal-rank point");
  before, `from_t3` had squashed them. Squash first.
- New raises (for `d > 1`): `t3svd(assume_orthogonal=True)`, ragged and uniform, and
  `ut3svd_supercores(skip_orthogonalization=True)` with its default squash, when the right leg is closed and wider
  than one slot; the uniform `rank_adjustment_sweep` when the leg at the end its input must be orthogonal at is
  closed and wide; both layers' orthogonal representations with `already_left_orthogonal=True` and a wide closed
  left leg.
- Uniform `t3svd` and `rank_adjustment_sweep` ignore caps on the boundary bonds, as the ragged layer does.
- `ut3_precompute_inner_product_sweep` returns `(z_cores, theta_cores, kernel_sweep)`.
- Also fixed by this slice: findings A and B of `dev/howdoi/LIBRARY_FINDINGS.md` (the norm of
  `UT3Tangent.to_ut3()` was 0; `ut3_norm` wrong on the output of `ut3_add`).

**A rule found in review, applied in both layers.** Closing a wide boundary leg with a vector contracts into the end
core, which voids any orthogonality claimed for that core. So a flag that claims orthogonality (`assume_orthogonal`,
`already_left_orthogonal`) needs the leg at that end open or of size 1, and raises otherwise. It is the specification's
rule 4.1 applied to the truncation tools. Without it: `t3svd(assume_orthogonal=True)` on a right-orthogonal train
with a wide right leg truncated badly (uniform: relative error 0.550 against 0.0747), and the uniform frame with
`already_left_orthogonal=True` had a base point off by 5%.

**Calls made:**

| Call | Alternative |
|---|---|
| On a wide closed leg an orthogonality flag raises | ignore the flag silently and re-orthogonalize: the right number, but the caller's assumption is wrong and they are not told |
| The uniform Hessian-from-a-sweep takes no boundary arguments: the sweep carries what it needs (a mismatch was silently wrong, relative error 1.18) | document that they must match |
| Across a stack, a closing vector or an open leg needs one real length at that end for every element | ragged outputs |
| An open leg in the uniform `inner` pairs the k-th real slot of one operand with the k-th of the other, so gaps and padded widths may differ; only the real lengths must agree | require equal masks |
| The uniform path of `tt_squash_tails` has no masks, so its closing vector has the padded width; on `ut3_*` functions a closing vector has the real length | |

**A fact I had wrong:** uniform masks carry the stack axes (`tt_edge_mask: (d + 1,) + stack + (r,)`,
`uniform_tucker_tensor_train.py:532`), so gap positions may differ per stack element. What a stack shares is the
padded widths and `shape`.

**Noticed and left:** the ragged `rank_adjustment_sweep` on an input that is not oppositely orthogonal at a wide
closed leg loses nothing but does not reach minimal ranks (a documented caveat); the message of the uniform
`from_point` on a point with wide legs speaks of minimal rank, not of the boundary (for the geometry slice);
`ut3svd_supercores(squash_tails_first=True)`: its default branch is now unused by the library;
`UT3Masks` and some `ut3_` docstrings still say masks are "canonically a prefix" (true for interior bonds and SVD
outputs); `dev/howdoi/LIBRARY_FINDINGS.md` probably still lists the uniform `norm`/`inner` fault, now fixed; nan in
padding gives nan through masking by multiplication (a maintainer decision, per the guide).

**Docstring guidelines, observations:**

- Aim G ("what must hold") made it easy to document a hazard ("must be those the sweep was computed with") instead
  of designing it out. Neither the guidelines nor the project guide prompts "remove the precondition if you can"
  (reviewer, slice 2b).
- How-do-I pages edited to stay true kept examples whose point had gone (the same `True` before and after a squash).
  When a gotcha disappears, the passage goes, not just its wording.

## The order of the remaining slices (decided by the orchestrating session, 2026-12-12)

The plan page has slice 4 (genuine end cores) before slice 5 (the frontend nouns). That order does not work: once
the two carriers become unit cores, a frontend frame no longer holds the point, and until `T3BasePoint` exists the
frontend has nowhere else to keep it. So the frontend nouns that carry the centers come before the end cores change:

| Step | What | Why here |
|---|---|---|
| 3a | Backend algebra takes the point as `centers` (retraction, center and lift factors, sharing, residuals, `include_shift` goes), both layers | nothing depends on it |
| 3c | The sampling engine: the `G` store, `centers=`, the closing step; the dense reference | the optimization code calls it |
| 3b | Backend optimization: the geometries, the local model, the optimizers' state, fitting, the padded frames | uses 3a and 3c |
| 5a, 6 | Frontend nouns and geometries: `T3BasePoint` holds the centers; cotangent; plain coordinates; the retyped geometry | after this nothing reads a carrier |
| 4 | Genuine end cores; the boundary arguments on the orthogonal representations; open frames | now safe: a missed carrier reader would have failed 3's junk tests |
| 5b | `segment`, `concatenate`, `squash_tails` on the four classes; the rule "open or of size 1" on the metric functions; the dense ambient projection with leg axes | needs open frames to test against |
| 7 to 10 | The solver; corewise; the engine's boundary; names | as planned |

**The bridge.** Between 3a and 5a, code that has only a carrier frame gets the centers from one backend function
that reads the carriers (the zipper behind today's center factors). It is the single reader of a carrier, it has a
name that can be searched for, and it is deleted in step 5a. The check of slice 3 is on the functions that take
centers: with junk in the two carriers and the true centers, no result changes.
