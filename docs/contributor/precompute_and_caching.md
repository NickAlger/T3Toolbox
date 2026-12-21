# Precompute and caching

For someone adding data that is computed once and reused during optimization: a geometry's
`precompute` companion, something `fit_variables` hands back in `held`, an `aux=` argument, or a cache on
a frontend object.

| If you are asking | Read |
|---|---|
| I am adding a precomputed object. What do I check? | [Checklist](#checklist-for-adding-a-precomputed-object) |
| Where should it live? | [The scope ladder](#the-scope-ladder) |
| May I cache on the object itself? | [Three mechanisms](#three-mechanisms) |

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
| A lazy cache on an immutable object: `functools.cached_property` on a frozen dataclass | nothing needed: the object cannot change | what follows from that one object | `T3Frame.orthogonality_residual`, `T3BasePoint.consistency_residual` |
| A value passed along explicitly, computed when its inputs settle | structure: a new frame simply has a new value | anything, including data from several objects | the `held` of `fit_variables`; the geometry's `precompute` (the SF-T3 companion), kept as `LocalModel.geom_aux`; the packed sample |
| A hidden cache on a data object: a memo dict on a frame | nothing reliable | nothing | — |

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
   geometries' `retract(frame, centers, ..., aux=None)` does. Where the inputs cannot rebuild the object, the
   call raises instead: a shared geometry's `riesz(frame, ..., aux=None)` has no centers to build its
   companion from.
3. **Arrays travel as pytree leaves**; only hashable statics go in aux.
4. **Check every place that consumes it.** A caller that omits the aux either recomputes the object
   every time or, where it cannot, raises: a shared geometry's `retract` called without `aux` rebuilds
   the companion on every call, and its `riesz` refuses.

## Not built: fusing the retraction with the next base point

The manifold retraction returns a left-orthogonal point, and the outer loop then calls
`base_point(x)`, which orthogonalizes it again to get the frame and the centers. A fused
`retract → (point, frame, centers)` would save part of that sweep per outer step. The cost is a new
seam. It is worth building if first-order manifold fitting becomes a hot path.
