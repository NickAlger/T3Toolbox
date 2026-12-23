# Contracts: precondition or caveat, and why

For someone adding a numerical check to an operation, or deciding whether a property such as
orthogonality, gauge or minimal rank should be checked at all. The user page
[`../numerical_contracts.md`](../numerical_contracts.md) lists, surface by surface, what safe mode
checks and what is only a caveat, with the minimal-rank evidence. This page gives the distinction
behind those tables, the reasons for the less obvious entries, and how a check is written.

## Precondition or caveat

- **Precondition**: without the property the operation is undefined or its numbers are wrong. Safe
  mode checks it and raises; `safety.unsafe()` and a jax trace skip it.
- **Caveat**: the operation is valid as computed; the property only governs what the result means
  (e.g. "this coordinate inner product equals Hilbert–Schmidt"). It is documented, not checked,
  because a check would reject legitimate use.

The question to ask of a property is therefore not "is it usually true here?" but "is the result
wrong without it?".

Some preconditions are read from shapes and not from the numbers: a tensor projected onto a tangent space
needs boundary legs of the sizes of the frame's. Those are checked by the functions that need them, in every mode. The
reason for a precondition (algebraic or analytic) and the way it is checked (from shapes or from numbers)
are separate matters: [`../tiers_and_preconditions.md`](../tiers_and_preconditions.md).

The common trap: orthogonality and gauge are **caveats** for a raw coordinate inner product (valid on
any frame; they only make it equal HS). So `T3Tangent.coordinate_dot` checks only same-frame and
`coordinate_norm`, which takes one tangent, checks nothing; the HS `MANIFOLD.inner` checks same-frame and the
orthogonal frame and gauges its operands, and `MANIFOLD.norm` checks the orthogonal frame.

## Reasons for the less obvious entries

- **Same-frame is numerical, not structural.** Two tangents share a tangent space when their frames
  are numerically equal, not when they are the same object. An identity test would fail a jit round
  trip and would force the frame into jax `aux_data` (a recompile per frame); the value test lets the
  frame be a pytree leaf.
- **`MANIFOLD.retract` needs neither an orthogonal frame nor gauged coordinates**: its result depends on the
  tensor `x + v` only, and that tensor is the same however the frame and the coordinates write it.
- **`MANIFOLD.riesz` and `T3Tangent.gauged` need an orthogonal frame**: only then are the gauge
  projections the HS-orthogonal one and the tangent-preserving one.
- **`fitting.LocalModel`** checks same-frame per call, and on a shared manifold geometry that a step is a tied
  vector (an untied one gives the Hessian of a vector outside the shared tangent space, off by 1 to 11 % in a
  measured case). The frame's orthogonality is a construction invariant (`geometry.base_point(x)` produces it),
  and `evaluate` and the quadratic forms pair through `coordinate_dot`, the coordinate metric, so they make no
  HS claim to check.
- **No operation audited needs minimal ranks.** They could be a precondition, and were expected to be one. Each operation was compared on a minimal and a
  non-minimal orthogonal frame against the dense oracle (the table in the user page): orthogonal plus
  gauged suffices everywhere. Minimal rank survives as the `retract` rank-preservation caveat and as
  diagnostic checkers. `t3_orthogonal_representations` does not guarantee minimality (the frame of
  `TuckerTensorTrain.randn((10,11,12),(4,5,4),(1,2,3,1))` has `has_minimal_ranks == False`), and a minimal-rank gate
  would reject such legitimate frames. A "super-safe" mode that would also check minimal rank was
  considered and dropped: no operation needs it.
- **The diagnostic minimal-rank checkers.** `has_minimal_ranks` is structural (integer arithmetic).
  `TuckerTensorTrain.has_numerically_minimal_ranks(rtol)` checks the structural condition first, then
  compares with `t3svd`. `T3Frame.has_numerically_minimal_ranks(atol)` needs no SVD: an orthogonal,
  structurally minimal frame is numerically minimal; a non-orthogonal frame returns `False` (no SVD path
  is implemented for it). Bare `minimal_ranks` means structural; `numerically_minimal` means the
  SVD-grade notion.

## When an input does not meet a precondition

Sometimes a function does the work itself, and sometimes it raises. No rule is known that separates the two; it
has been a judgement each time. The cases below are the ones the library has, with what weighed in each. They are
here to inform the next judgement, not to decide it.

| The function does the work itself | What it does | What weighed |
|---|---|---|
| `MANIFOLD.inner(u, v)` with ungauged coordinates | gauges both | ungauged coordinates still mean one tangent vector; gauging touches only the operand; ungauged is an ordinary state (the transposes and `randn(entrywise=True)` produce it) |
| `x.norm()`, `x.inner(y)` on any cores | orthogonalizes a copy | the tensor is the same; a more stable route to the same number |
| `x.norm()` with a boundary leg of size 2, by default | closes the leg with ones | it is what a T3 means by default, and the zipper is exact at any boundary |

| The function raises | What weighed |
|---|---|
| `u + v` at different frames | the result is a tangent at a frame, and which frame is the caller's choice |
| `x + v` for a corewise vector `v`; `x == y`; a uniform point with a ragged tangent | each has two readings; the message names them |
| `t3svd(assume_orthogonal=True)` on a wide closed right leg | the caller claimed a property that closing the leg makes false |
| `gauged`, `riesz` at a non-orthonormal frame | the result is coordinates at the caller's frame; orthonormalizing would hand back another frame |
| `MANIFOLD.inner(u, v)` at different frames; at a non-orthonormal frame; on a wide leg by default; with a cotangent | The hard ones: each has one meaning as tensors and a number as its result, so it could have been computed. What weighed: the fix would leave or change the frame that the caller's other objects are written in; the other members of the metric family cannot do it, and one behaviour for the family is easier to hold; `TuckerTensorTrain.inner` serves the general case; and each of these states more often means a mistake |
| a local model given an untied step on a shared geometry | the step is outside the tied tangent space, and projecting it is a choice. (The optimizers do tie an untied start: fitting is less consistent here than the rest) |

What has been worth weighing, across the cases: whether the input has one meaning as an argument of this function,
or a choice would be made on the caller's behalf; whether the work stays within the function's own operand, or
changes something the caller shares with other objects (a frame, a point, the legs); whether a general function
already serves the unprepared input; whether the state is an ordinary one, or more likely a mistake.

Closing a leg, truncating ranks or tying factors inside a function, so that it can proceed, changes the object the
function was given. The uniform layer once closed boundary legs inside `+` and `sum_stack`, so a sum of open tensors
lost its legs without a word. A wish to do something of this kind is worth raising before it is built.

## Writing a check

`_require_orthogonal_frame` (`tangent_vectors.py`), which `ManifoldGeometry.norm` and the other
members needing an orthonormal frame call, shows the whole pattern:

```python
if safety.checks_active(frame.data):
    atol = safety.effective_rtol(frame.data)
    safety.require(
        frame.is_orthogonal(atol=atol).all(),
        '{} requires an orthonormal frame. Make one with MANIFOLD.base_point(x) or '
        't3_orthogonal_representations(x), or run in unsafe mode (safety.unsafe()).'.format(who))
```

- **The frontend checks; the backend does not.** The backend offers the checkers and residual
  functions and runs none of them; a raw-`.data` user guards with the same public checkers.
- **`checks_active` first**, so the condition is not even computed in unsafe mode or inside a trace.
  `effective_rtol` picks `rtol_single` (looser) when any operand has an array in single precision (jax's
  default), else `rtol_double`. A good message names the way out (the unchecked variant, or unsafe mode).
- **Checkers are per stack element** (a verdict of shape `stack_shape`), so a precondition reduces with
  `.all()`. The structural `has_minimal_ranks` is a scalar in the ragged layer
  ([`batching_and_stacking.md`](../batching_and_stacking.md) §9).
- **Same-frame**: `a.frame is b.frame or safety.frames_equal_or_skip(a.frame.data, b.frame.data)`. The
  identity test keeps the common case O(1); the value compare runs only when the objects differ.
- **Cache the residual, not the verdict**: `T3Frame.orthogonality_residual` is a cached property and
  `is_orthogonal(atol)` compares against it, so a fixed frame in an inner loop is contracted once and the
  tolerance stays free. `T3Tangent.gauge_residual(...)` is a method, since it takes the boundary
  arguments, and is not cached; no frontend precondition reads it.
- **The gauge residual can be scaled by the operands** for a tangent built by cancellation (`a - b`): the
  backend takes the scale as `tv_gauge_residual`/`utv_gauge_residual(..., scale=)`. The frontend records no
  scale; its `gauge_residual()` is relative to the tangent's own norm.
- **Trace detection** must also catch a closed-over concrete operand inside a jit trace, where a jnp op
  still yields a tracer. `safety.is_tracing` checks the operands for tracers and, failing that, probes
  an op on a committed array; the probe detects jit only (under `grad`/`vmap` with concrete operands the
  checks simply run).
