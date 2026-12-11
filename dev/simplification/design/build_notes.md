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
