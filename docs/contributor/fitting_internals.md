# Fitting and optimization: implementation notes

For someone changing the optimizers, the regularizer or the sampling transposes that feed them, and
wanting to know why they are built as they are. The user reference (structure, usage, the properties
users rely on) is [`../fitting_and_optimization.md`](../fitting_and_optimization.md); the exact
Hessian has its own page, [`curvature_internals.md`](curvature_internals.md).

| If you are asking | Read |
|---|---|
| Where does a new optimizer, or a check, go? | [Backend-first](#backend-first-the-razor) |
| Why does the apply or entries gradient recompute a sweep? | [Store or recompute](#store-or-recompute-the-gradients-right-context) |
| What does the local model return, and how does CG use it? | [The Newton system](#the-newton-system-and-its-solver) |
| How do I add a regularizer, or change the identity one? | [Regularization](#regularization) |
| Is this feature already planned? | [Not built yet](#not-built-yet) |

## Backend-first (the razor)

The algorithms live in `backend/optimization/optimizers.py` and work on raw cores and tangent tuples
through backend functions; the frontend `optimizers.py` validates its inputs once and calls them.
Some users work only on raw `.data` tuples, and this way they run the same optimizer code as everyone
else. The numerical preconditions are checked in the frontend only, so the backend has nothing for
`jit` to skip and needs no `unsafe()`.

An optimizer sees a fit through its model at a point, and reaches T3s only through a geometry and the data only
through the engine, so one optimizer serves every geometry, kind and layer. A new one is best written the same way.

The same aim decides how work is reused at one frame. `fit_variables` returns the sweep variables it
computed (`HeldVariables`), and handing them back (`held=`) skips recomputing them. This is a public
argument rather than a private cache, so a raw-`.data` user composes the same public functions, with
their docstrings, that the optimizers do.

## Store or recompute: the gradient's right context

The gradient `𝒥ᵀr` needs the right context of the sweep as well as the left sweep the forward pass
computes. There are two ways to have it:

- **store** the whole frame sweep `(xi, mu, nu, eta)`: each transpose is cheap, and the memory is larger;
- **recompute** the right side in each transpose, as the plain recurrence started from the residual's
  seed: only `(xi, mu)` is kept, at the cost of one sweep per transpose.

For apply and entries the library recomputes, which halves the memory that scales with `W`. At real
sizes the `W`-batched edge variables are what fills a 40 GB GPU first, and minibatched Newton-CG is the
worst case: smaller batches give a worse-conditioned `H`, which wants more data, so a larger `W`. This is
the checkpointing tradeoff, and for operations that scale with `W` the library prefers to spend about
twice the compute to save about half the memory.

The probe kind cannot do this. Its residual is a vector per sample (one free mode), so its adjoint needs
the full `nu` and `eta`. For apply the residual is one number per sample, and the adjoint's seed sits on
the vector of ones that closes bond `d` (`backend/sampling/sampling_variables.py`, "The apply kind").
What each kind keeps between queries:

```python
>>> import numpy as np
>>> import t3toolbox.tucker_tensor_train as t3
>>> from t3toolbox.backend.algebra.fv_conversions import t3_orthogonal_representations
>>> from t3toolbox.backend.optimization.fitting import ApplyBatch, Plan, ProbeBatch, fit_variables
>>> np.random.seed(0)
>>> x, target = (t3.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1)) for _ in range(2))
>>> frame, centers = t3_orthogonal_representations(x.data)
>>> ww = [np.random.randn(7, N) for N in x.shape]
>>> for batch in (ApplyBatch((), ww, target.apply(ww)), ProbeBatch((), ww, target.probe(ww))):
...     _, held = fit_variables(frame, batch, ('f', 'g'), Plan(), centers=centers)
...     print(batch.kind, held.keys())
apply ('xi', 'mu', 'r')
probe ('xi', 'mu', 'nu', 'eta', 'r')

```

How `contract` chooses between numpy and jax, and its pairwise path, is in
[`contractions_internals.md`](contractions_internals.md#6-dispatch-and-why-the-pairwise-path-is-computed-on-the-grouped-string).

## The Newton system and its solver

With `J: T → Y*` the derivative of the sampling map, `M: Y* → Y` the data metric and `r` the residual, the local
model states

    H p = −g,      H = Jᵀ M J : T → T*  (symmetric),      g = Jᵀ M r  ∈ T*

and applies no projection: `LocalModel.gradient` is the covector `g` and `LocalModel.hvp(p)` the covector `H p`,
coordinate arrays read on gauged coordinates. The geometry supplies the Riesz map `Π: T* → T`
(`geom.riesz`, `LocalModel.riesz`): on the manifold the orthogonal projection onto the gauged coordinates, onto the
tied ones when shared; on the corewise geometries the identity or the per-group mean. An optimizer that needs a
direction applies it to the gradient (`gradient_descent`, `mc_sgd`, `adam`, the references `‖g0‖`).

Newton-CG solves the system by plain conjugate gradients on the sandwiched system `Π H Π p = −Π g` (`_cg_core`):
`Π` is applied to the right-hand side once, and in each iteration twice, to the direction before the Hessian product
and to the product after it:

| quantity | type | what it is |
|---|---|---|
| `Π H Π d` | `T` | the operator applied to the direction: `Π d` handed to `hvp`, its covector projected |
| `r = −Π g − Π H Π p` | `T` | the residual of the sandwiched system (updated recursively) |
| `p`, `d` | `T` | the iterate and the direction, gauged (tied) |
| `⟨r, r⟩` | number | the squared norm the loop stops on (the reported CG residual is its square root) |
| `α = ⟨r, r⟩ / ⟨d, Π H Π d⟩` | number | `⟨d, Π H Π d⟩ ≤ 0` is the negative-curvature exit |
| `‖p‖`, `⟨p, d⟩` | numbers | the geometry's metric on vectors: the trust-region test |

Every quantity the loop forms is a vector in gauged coordinates. A covector's raw coordinates can carry a large part
orthogonal to the gauged (tied) ones that CG never reduces: a regularizer's terms (the misfit's covectors annihilate
the gauge directions, the regularizer's are gauged) and the untied part of a shared gradient, up to 4e8 times the tied
part late in a shared fit. Projecting the gradient and each product removes it, so it never reaches a norm the loop
reads. Applying `Π` once per iteration, to the residual (CG preconditioned by `Π`), has the same iterates in exact
arithmetic; the second projection is kept for numerical stability, and a projection is cheap beside a Hessian
product. The loop relies on `Π` being the orthogonal projection of the metric `geom.inner`. The step's quadratic
forms (`pHp`, `pKp`, the Cauchy length of `Δ0`) are read at `Π p` likewise. `tests/backend/test_newton_system.py`
checks the iterates on a dense model of a real local model.

**What the vector arguments must satisfy.** The Gauss-Newton product reads only the vector, since `J p` is the
same for every representative of `p`, and so do the exact product and the quadratic forms on an unshared geometry
(measured, 2026-12-22). The regularizer's terms, and the exact mode on a shared geometry, read
coordinates, so every member of the model that takes a vector requires gauged coordinates, tied on a shared
geometry ([`curvature_internals.md`](curvature_internals.md#the-formula-and-where-each-piece-lives)). CG's iterates
and Riesz images are; the frontend model gauges a tangent before handing it down.

## Regularization

A regularizer is a term `ρ(x)` of the objective. It enters the backend `LocalModel` (`objective`,
`gradient`, `gn_quadratic`, `hvp`) and `point_objective`, which are all the optimizers ever touch, so it
reaches every optimizer and every kind. Its gradient and Hessian product are covectors, like the model's. It lives in `backend/optimization/regularization.py`, with no
checks, and the frontend `optimizers.py` re-exports it, so a raw-`.data` user attaches it with the same
keyword. A new regularizer is a subclass of `Regularizer` with its four methods, `value`, `gradient`,
`hessian` and `quadratic`; `LocalModel` and the optimizers need no change.

It is a term of the objective, and not a damping of the Newton Hessian, because a damping of the Hessian
alone is invisible to the objective and the gradient: the first-order optimizers (`gradient_descent`,
`mc_sgd`, `adam`), and even Newton's line search, would then run unregularized.

**The identity regularizer** is `ρ = ½λ‖x‖²` in the geometry's own tangent metric, so `H_R` is `λ` times the
lowering map `T → T*`, `u ↦ ⟨p, u⟩`: a covector's coordinates act on gauged coordinates, so on a gauged `p` its
coordinates are `λp`, and the regularizer returns `λp` for the gauged `p` it is given. On the manifold the tangent coordinate metric is the Hilbert–Schmidt metric,
so this is exactly the ambient ridge `½λ‖x‖²_HS`. On the corewise geometry it is weight decay
`½λΣ‖core‖²`, which also makes the otherwise gauge-singular corewise Newton Hessian positive definite.
Working in each geometry's own metric is also what keeps the uniform layer right (below).

### The base point as a tangent

The regularizer's gradient needs `x` in tangent coordinates. The base point `X` is a single gauged
tangent term: every coordinate is zero except the last TT coordinate, which is the last TT center
`Hc[d−1]` (`fv_point_coordinates`, `ufv_point_coordinates` in `backend/algebra/`).
That slot has no gauge condition, so the term is already gauged, `dense(v_X) = X`, and
`‖X‖²_HS = ‖Hc[d−1]‖²`.

The tempting shortcut, the sum of the frame cores' squared norms, is wrong: an orthogonal frame core
has norm `√rank` whatever the tensor (measured 42291.8 against the true `‖X‖² = 42280.8`). The tangent
isometry (T4S, Appendix A.3) is stated for the space centred at zero, and it extends to `X` because
`v_X` is itself gauged.

A consequence: on the manifold, `H_R` is the exact Riemannian Hessian of `ρ`, not a Gauss–Newton
approximation. Its gradient is `λx`, which is tangent (scaling keeps the rank), so the curvature term
vanishes.

**`‖X‖²_HS` for any point.** `ManifoldGeometryOps.point_norm_sq` left-orthogonalizes first and then
reads `‖last TT core‖²`, so it is exact for any point. `t3_left_orthogonal_norm_sq` skips the
orthogonalization, and is right only for a point already left-orthogonal (the point's cores at a frame,
`fv_point_cores`, a `t3svd` output); on a raw point it is simply wrong.

### Uniform padding

`ρ` is a reduction, so summing `½λ·Σ(supercore²)` directly would add up whatever is in the padding:
a wrong value, and a different one on each run. The regularizer reads the point only through
`geom.inner`, `geom.point_tangent` and the uniform tangent norms, which mask, so its value does not depend on
the padding.

### Minibatches

`ρ` is deterministic. A draw of `b` of `n` samples returns the drawn batch and `γ = n/b`; the optimizer builds the
model of `γ·misfit + ρ` (`local_model(..., misfit_scale=γ)`), so the misfit estimates the full batch's at the same
magnitude and the regularizer is unscaled. So `λ` means the same at every batch size. `γ` belongs to the draw and the
optimizer, not to the batch or the data metric: `M` is the user's inner product on the data space.

## Not built yet

Each of these is reachable from what exists. The wider ledger is
[`deferred_and_rejected.md`](deferred_and_rejected.md).

| What | What it would be | Where it starts |
|---|---|---|
| A `fit(...)` entry point | "Fit my tensor": picks a geometry and optimizer, the right `x0`, and runs rank continuation with validation. The current layer is a mid-level toolkit. | The rank ladder is library surface (`x.continuation_ranks(...)`, `backend.algebra.ranks.compute_continuation_ranks`, [`../rank_continuation.md`](../rank_continuation.md)); the outer loop and the validation live in examples. Their defaults: manifold, zero start and warm continuation; corewise, nonzero start and a cold start per level. |
| A Riemannian L-BFGS with vector transport | The quasi-Newton method only this library can provide. The Euclidean one is left to the scipy bridge on purpose. | |
| Order-slicing minibatches; continuation in order or polynomial degree | Research, probably outer loops. Order is an output-only axis (the forward computes the whole jet at once), so subsetting orders masks the output rather than slicing the input, and is not a `draw`. | |
| Per-sample gradients, multi-source fits (SVRG; applies and entries together) | Packaged support. | Reachable in the backend: the engine's `sum_over_samples=False`. |
| Grasedyck–Kramer regularization | A `SingularValueRegularizer` with a frame-dependent SPD `M` built from the matricization and unfolding singular values, penalizing the poorly determined, small-σ directions more. The sharper tool for denoising a good fit, where identity `λ` is a modest knob (user doc §5). | The same four `Regularizer` methods, with no change to `local_model`, `LocalModel` or the optimizers; `point_tangent` composed with an `M`-apply on gauged tangents, which is absorb ([`weighted_internals.md`](weighted_internals.md#not-built-yet)). |
| The base point as a tangent, in the frontend | A `T3Tangent` / `UT3Tangent` factory for `v_X`, which is useful beyond the regularizer. | The backend functions `fv_point_coordinates`, `ufv_point_coordinates`. |
| Reusing the retraction's orthogonality | `MANIFOLD.retract` (`t3svd`) returns left-orthogonal cores, and the next step's `t3_orthogonal_representations` orthogonalizes again from scratch; `already_left_orthogonal=True` skips that sweep, on every Newton step. | The optimizer would carry a "came from a retraction" flag. |

The studies behind the user doc's §5 advice (MC-SGD minibatches, the symmetric-fit "halo") are in a
separate research repo (maintainer-local).
