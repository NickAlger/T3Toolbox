# Numerical contracts: precondition or caveat, and why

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

The common trap: orthogonality and gauge are **caveats** for a raw coordinate inner product (valid on
any frame; they only make it equal HS). So `T3Tangent.corewise_inner` checks only same-frame and
`corewise_norm`, which takes one tangent, checks nothing; the HS `MANIFOLD.inner` checks same-frame,
orthogonal frame and gauged operands, and `MANIFOLD.norm` the last two.

## Reasons for the less obvious entries

- **Same-frame is numerical, not structural.** Two tangents share a tangent space when their frames
  are numerically equal, not when they are the same object. An identity test would fail a jit round
  trip and would force the frame into jax `aux_data` (a recompile per frame); the value test lets the
  frame be a pytree leaf.
- **`retract` needs an orthogonal frame only, not gauged variations**: it is gauge-invariant (the gauge
  relabels the variations, not the represented step).
- **`MANIFOLD.project` needs an orthogonal frame**: only then is the gauge projection the HS-orthogonal
  one.
- **`fitting.LocalModel`** checks only same-frame per call. The frame's orthogonality is a construction
  invariant (`geometry.frame(x)` produces it), and `evaluate` and the quadratic forms pair through
  `corewise_inner`, the coordinate metric, so they make no HS claim to check.
- **Minimal rank is a precondition of nothing.** Each operation was compared on a minimal and a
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

## Writing a check

`ManifoldGeometry.norm` (`manifold.py`) shows the whole pattern:

```python
if safety.checks_active(t.frame.data, t.variations.data):
    atol = safety.effective_rtol(t.frame.data, t.variations.data)
    safety.require(t.frame.is_orthogonal(atol=atol).all(),
                   'ManifoldGeometry.norm is the Hilbert-Schmidt metric and requires an '
                   'orthogonal frame. Use T3Tangent.corewise_norm, or run in unsafe mode.')
    safety.require(t.is_gauged(atol=atol).all(),
                   'ManifoldGeometry.norm requires gauged variations. Gauge via '
                   'ManifoldGeometry.project / project_oblique, use T3Tangent.corewise_norm, '
                   'or run in unsafe mode.')
```

- **The frontend checks; the backend does not.** The backend offers the checkers and residual
  functions and runs none of them; a raw-`.data` user guards with the same public checkers.
- **`checks_active` first**, so the condition is not even computed in unsafe mode or inside a trace.
  `effective_rtol` picks `rtol_jax` (looser; jax runs float32 by default) when any operand is a jax
  array, else `rtol_numpy`. A good message names the way out (the unchecked variant, or unsafe mode).
- **Checkers are per stack element** (a verdict of shape `stack_shape`), so a precondition reduces with
  `.all()`. The structural `has_minimal_ranks` is a scalar in the ragged layer
  ([`batching_and_stacking.md`](../batching_and_stacking.md) §9).
- **Same-frame**: `a.frame is b.frame or safety.frames_equal_or_skip(a.frame.data, b.frame.data)`. The
  identity test keeps the common case O(1); the value compare runs only when the objects differ.
- **Cache the residual, not the verdict**: `T3Frame.orthogonality_residual` and
  `T3Tangent.gauge_residual` are cached properties and `is_orthogonal(atol)`/`is_gauged(atol)` compare
  against them, so a fixed frame or tangent in an inner loop is contracted once and the tolerance stays
  free.
- **The gauge residual is scaled by the operands** for a tangent built by `±`, scalar `*` or
  `stack_tangents` (the user page, "The gauge-check scale"); the frontend records the scale in a cached
  slot ([`precompute_and_caching.md`](precompute_and_caching.md), "The one seeded cache"), and the
  backend takes it as `tv_gauge_residual`/`utv_gauge_residual(..., scale=)`.
- **Trace detection** must also catch a closed-over concrete operand inside a jit trace, where a jnp op
  still yields a tracer. `safety.is_tracing` checks the operands for tracers and, failing that, probes
  an op on a committed array; the probe detects jit only (under `grad`/`vmap` with concrete operands the
  checks simply run).
