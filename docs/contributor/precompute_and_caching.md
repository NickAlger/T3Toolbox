# Precompute and caching

For someone adding data that is computed once and reused during optimization: a geometry's
`precompute` companion, something the oracle hands back in `held`, an `aux=` argument, or a cache on
a frontend object.

| If you are asking | Read |
|---|---|
| I am adding a precomputed object. What do I check? | [Checklist](#checklist-for-adding-a-precomputed-object) |
| Where should it live? | [The scope ladder](#the-scope-ladder) |
| May I cache on the object itself? | [Three mechanisms](#three-mechanisms) |
| Why does a tangent carry a hidden `_gauge_scale`? | [The one seeded cache](#the-one-seeded-cache) |

## The question to ask

Precomputing pays when the cost of computing something times the number of times it is reused
exceeds computing it once and carrying it. Here it usually does, and the carrying cost in memory is
small (frames, companions, masks); a held sweep over a large sample is the exception worth weighing.
The real risk is elsewhere: a cache that can be stale gives wrong answers silently, and a cache in
the wrong place breaks `jit`. So the question is rarely whether to precompute, but **where the cached
object lives and what invalidates it**.

## Three mechanisms

| Mechanism | Invalidated by | Safe for | Examples |
|---|---|---|---|
| A lazy cache on an immutable object: `functools.cached_property` on a frozen dataclass | nothing needed: the object cannot change | what follows from that one object | `T3Frame.orthogonality_residual`, `T3Frame.consistency_residual`, `T3Tangent.gauge_residual` |
| A value passed along explicitly, computed when its inputs settle | structure: a new frame simply has a new value | anything, including data from several objects | the oracle's `held`; the geometry's `precompute` (the SF-T3 companion), kept as `LocalModel.geom_aux`; the packed sample |
| A hidden cache on a data object: a memo dict on a frame | nothing reliable | nothing, apart from [one exception](#the-one-seeded-cache) | — |

The second is the pure form of caching: reuse follows **provenance** (the same object flowing
through the loop), invalidation is structural, and it works with `jit`, because the value is a pytree
leaf like `held`. It is the one to use for data that does not follow from a single object.

The third goes wrong in a jax setting whatever the care taken: flattening and unflattening a pytree
drops or duplicates hidden state, a trace fills it with tracers, and it can change recompile keys
without anyone noticing. Caching by value (hashing the arrays and looking them up) is not used
either: hashing costs about what it saves, equality of floats is a poor key, and reuse should follow
provenance rather than coincidence of values.

## The scope ladder

Give each cached object the widest scope whose invalidation is structural, that is, keyed by an
object the loop already passes along:

| Scope | Invalidated by | Lives as | Examples |
|---|---|---|---|
| per fit | new data | the batch, the geometry's fields | the sample, `y`, weights; `groups` |
| per rank level | a real rank change | value-hashed `jit` aux, closure statics | the uniform masks, the compiled programs |
| per frame (outer step) | the iterate moving | a leaf beside `held` | the held variables, the SF-T3 companion (with its `row_splits`) |
| per call | — | nothing cached | the matvec itself |

Once a channel exists at the right scope, putting one more item through it is nearly free and worth
doing. Creating a new channel for a gain under a percent usually is not.

## Checklist for adding a precomputed object

1. **Name the scope that invalidates it, and find the existing channel at that scope**: a batch
   field, value-hashed aux, or a leaf beside `held`. If there is none, adding one is a design
   decision worth raising rather than a refactor.
2. **Keep a recompute fallback** (`aux=None`) so that a standalone call stays correct, as the
   geometries' `project(..., aux=None)` does.
3. **Arrays travel as pytree leaves**; only hashable statics go in aux.
4. **Check every place that consumes it.** A caller that omits the aux still gets the right answer,
   but recomputes the object every time: a regularizer's `hessian` called without `aux` would rebuild
   the companion once per matvec.

## The one seeded cache

`T3Tangent._gauge_scale` and `UT3Tangent._gauge_scale` are `cached_property` slots whose value does
*not* follow from the object alone. Tangent arithmetic (`+`, `-`, scalar `*`, `stack_tangents`)
writes its operands' scale into the result's slot, so the safe-mode gauge check measures a
cancellation `a − b` against `max(‖a‖, ‖b‖)` rather than against its own tiny norm
([`numerical_contracts.md`](../numerical_contracts.md)).

In form this is hidden state on a data object. It is harmless because it has three properties, and a
candidate lacking any of them belongs in an explicit channel instead:

- **It does not change a result.** It feeds a safe-mode check, never a computed number.
- **Losing it is conservative.** A dropped value (a pytree round trip, any rebuild) makes the check
  self-relative again, which is stricter, never blind.
- **It is never traced.** It is recorded only while checks are active (safe mode, eager), so no
  tracer lands in it, and it is neither a pytree leaf nor aux, so recompile keys and the dataclass's
  cores-only contents are untouched.

Its price is paid eagerly and in safe mode only: every `+` or `-` computes both operands' norms
whether or not the result is ever checked. Measured on numpy, a safe-mode add of two mid-size leaf
tangents cost about 4–6 times the bare add, and nothing extra under `unsafe()`. The optimizers' inner
loops work on backend `.data` and do not pay it; frontend tangent arithmetic does.

## Not built: fusing the retraction with the next frame

The manifold retraction returns a left-orthogonal point, and the outer loop then calls `frame(x)`,
whose centers the SF-T3 companion recomputes by a bit-identical sweep. A fused
`retract → (point, frame, companion)` would save about one sweep and a third of frame construction
per outer step: a few percent of a Newton step, a real fraction of a first-order manifold step. The
cost is a new seam, and the companion would no longer derive from any frame however obtained. It is
worth building if first-order manifold fitting becomes a hot path. Keeping the centers on the frame
instead would be a hidden cache on a data object.
