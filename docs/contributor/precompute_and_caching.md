# Precompute and caching: the design principle

> Where derived data may be computed once and reused during optimization, where it must not be, and
> why: the principle behind the geometry's `precompute` and the regularizer `aux=` threading.

## The economics, and the real cost axis

Precompute-and-store pays when `(cost of X) × (reuses within X's lifetime)` exceeds computing it
once plus *carrying* it. In this library the carrying cost is usually small in memory (frames, companions, masks); a held
sweep over a large sample is not, so weigh memory there. The other cost is **staleness risk and state
channels**: a cache that can be stale is the classic source of silent wrongness, and a cache in the
wrong place breaks the execution model. So the design question is never "should we precompute?"
(usually yes) but "**where does the cached object live, and what invalidates it?**"

## Three mechanisms, in increasing order of danger

1. **Lazy caches on immutable objects** — `functools.cached_property` on the frozen dataclasses
   (`T3Frame.orthogonality_residual`, `T3Frame.consistency_residual`, `T3Tangent.gauge_residual`). Invalidation is impossible
   because mutation is impossible. Safe, but limited to things derivable from one object alone.
2. **Explicit aux threading at scope boundaries** — compute X at the moment its inputs settle and
   pass it along as a value: the local model's `held` variables, the SF-T3 companion (the geometry's
   `precompute` → `backend.optimization.optimizers.LocalModel.geom_aux`, which the frontend
   `fitting.LocalModel` wraps), the packed sample. This is the
   functionally *pure* form of caching: reuse follows **provenance** (the same object flowing
   through the loop), invalidation is structural (a new frame simply *is* a new aux), and it
   composes with jit (the aux is a pytree **leaf**, like `held`).
3. **Hidden caches on data objects** — a memo dict on a frame, keyed by whatever. In a jax-pytree
   world this is wrong by construction, not by convention: flatten/unflatten drops or duplicates
   hidden state, a trace poisons it with tracers, and it silently perturbs recompile keys:
   **mechanism 2 is the only correct one for data not derivable from one object.** A related non-mechanism: *value-memoization* (hash the arrays, cache by
   content) — rejected outright; hashing costs what it saves, float-equality semantics are a swamp,
   and reuse should follow provenance, not value coincidence.

**The one seeded cache.** `T3Tangent._gauge_scale` / `UT3Tangent._gauge_scale`
is a mechanism-1 slot whose value is *not* derivable from the object alone: tangent arithmetic
(`±`, scalar `*`, `stack_tangents`) writes its operands' scale into the RESULT's cached-property slot,
so the safe-mode gauge check measures a cancellation `a − b` against `max(‖a‖, ‖b‖)` rather than its own
tiny norm ([`numerical_contracts.md`](../numerical_contracts.md)). In form that is mechanism 3, and it is
admissible only because it has the three properties that make hidden state harmless — a candidate
missing any of them belongs in mechanism 2:

- **correctness-neutral** — it feeds a safe-mode *check*, never a computed number;
- **conservative on loss** — a dropped value (a pytree round trip, any rebuild) reverts the check to
  self-relative, which can only be *stricter*, never blind;
- **never traced** — it is recorded only with checks active (safe mode, eager), so no tracer lands in
  it, and it is neither a pytree leaf nor aux: recompile keys and the dataclass's cores-only contract
  are untouched.

Its price is eager, and paid in safe mode only: every `±` computes both operands' coordinate norms
whether or not the result is ever checked (measured on numpy: a safe-mode add of two
mid-size leaf tangents cost ~4–6× the bare add; unchanged under `unsafe()`). The optimizers' inner
loops run on backend `.data` and never pay it; frontend tangent arithmetic does.

## The scope ladder

Match each cached object to the widest scope whose invalidation is *structural* — keyed by an
object identity/value the loop already threads:

| scope | invalidated by | lives as | examples |
|---|---|---|---|
| per-fit | new data | the batch, the geometry's fields | sample, `y`, weights; `groups` |
| per-rank-level | a genuine rank change | value-hashed jit aux / closure statics | uniform masks, compilations |
| per-frame (outer step) | the iterate moving | a **leaf** beside `held` | the held variables, the SF-T3 companion (incl. `row_splits`) |
| per-call | — | nothing cached | the matvec itself |

The refined form of "if we can precompute, we should":

> **Precompute at the widest structurally-invalidated scope, through a channel the loop already
> threads. Once the channel exists, hoisting one more item is nearly free — do it. Creating a NEW
> state channel for a sub-percent win is where to stop.** Hidden state on a pytree data object is lost
> by a round trip and poisoned by a trace; `_gauge_scale` is the one exception, admissible for the three
> reasons above.

## Not built: retract→frame fusion

The manifold retraction returns a left-orthogonal point, and the outer loop's next act is `frame(x)`, whose
centers the SF-T3 companion then reproduces by a bit-identical re-sweep. A fused `retract → (point, frame,
companion)` seam would save about one sweep and a third of frame construction per outer step: low single-digit
percent of a Newton step, a real fraction of a first-order manifold step. Its cost is a new seam, and the loss of
the companion deriving from **any** frame however obtained. Worth building only if first-order manifold fitting
becomes a hot path. Retaining the centers on the frame instead would be mechanism 3.

## Checklist for adding a precomputed object

1. Name its exact invalidation scope; find the existing channel at that scope (a batch field /
   value-hashed aux / a leaf beside `held`). If none exists, that is a design decision, not a
   refactor — stop and weigh it.
2. Keep an `aux=None` recompute fallback so standalone calls stay correct (as the shared
   geometry's `project(..., aux=None)` does).
3. The object flows as a pytree **leaf** if it holds arrays; only hashable statics go in aux keys.
4. Audit *every* consumer seam: a seam that calls without the aux (a regularizer's `hessian`, say)
   recomputes the object once per matvec.
