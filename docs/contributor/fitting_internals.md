# Fitting & optimization — implementation internals

Contributor-facing rationale behind the fitting stack. The user-facing reference — structure,
usage, and the design properties users rely on — is
[`../fitting_and_optimization.md`](../fitting_and_optimization.md); this note carries the
engineering decisions, tradeoffs, and deferred work.

## Backend-first (the razor)

The **algorithms live in the backend** (`backend/optimization/optimizers.py`), operating on raw cores / tangent tuples
via backend functions only, **free of the numerical safety preconditions** (which live in the frontend).
The frontend `optimizers.py` is a thin validate-once adapter. **Why:** an important minority of users
bypass the OO frontend and work on raw `.data` tuples — they must be able to run the *same* optimizer code.
It also means `jit` just works (no `unsafe()` wrapping — the backend has no checks to skip).

## Low-memory transpose: adjoint-state over scatter (store-vs-recompute)

The gradient `𝒥ᵀr` for apply/entries needs a **right context** beyond the forward's left sweep. Two ways:
the **scatter** *stores* the full frame sweep `(xi,mu,nu,eta)` (cheap matvec, more memory), or the
**adjoint-state** method *recomputes* the right context as a seeded `sigma_hat` reverse sweep (stores only
`(xi,mu)`, costs a sweep per matvec). T3Toolbox uses **adjoint-state** — **exactly 2× less `W`-scaling
memory**. **Why:** at real scale the `W`-batched edge variables get large; memory is the binding constraint
on a 40GB GPU, *worst* for minibatched Newton-CG (smaller batches → more ill-conditioned `H` → wants more
data → larger `W`). It is the classic **checkpointing** tradeoff, and the project's standing preference is
low memory over compute (trade ~2× compute for ~2× memory on `W`-scaling ops). *Probe can't use it* — its
residual is a vector (one free mode), which must be propagated by the full adjoint sweeps + `nu`/`eta`;
the scalar-seed shortcut is apply/entries-only (in the sampling engine, the apply kind's adjoint is seeded
on the ones closing bond `d`).

(The numpy/jax einsum dispatch is described in
[`contractions_internals.md`](contractions_internals.md#6-dispatch-and-why-the-pairwise-path-is-computed-on-the-grouped-string).)

## Design notes

- **Geometry as a bundle.** Optimizers are written once against a geometry and an oracle, not per
  geometry.
- **Reuse at a frame is `held=`.** A sampling call returns the variables it computed, and passing them back
  (`sampling_variables(..., held=...)`) skips recomputing them; this is public in the backend (rather than a
  private cache) so a raw-`.data` user composes public functions with docstrings — the razor's "capability,
  not line count" corollary.

## Regularization

A `regularizer` is an **objective term** `ρ(x)` folded into the backend `optimizers.LocalModel`
(`objective`/`gradient`/`gn_quadratic`/`hvp`) and `point_objective`, so it reaches **every** optimizer and
kind for free (they only ever touch those surfaces). It is **backend-homed** (`backend/optimization/regularization.py`,
check-free) and re-exported, so a raw-`.data` user attaches it with the same one kwarg as the frontend.
**Why an objective term and not Newton-Hessian-only damping**: damping the Hessian alone is
invisible to the objective and gradient, so the first-order optimizers (`gradient_descent`/`mc_sgd`/`adam`)
and even Newton's line search would be *unregularized*. To reach all of them, regularization must be a term
in the objective, hence contribute to the gradient.

**Identity reg is `ρ = ½λ‖x‖²` in the geometry's own tangent metric** → it contributes
`H_R = λ·project` (`= λp` for a gauged tangent). On the **manifold** the tangent coordinate metric *is* the
Hilbert–Schmidt metric, so this is exactly the ambient ridge `½λ‖x‖²_HS`; on **corewise** it is weight decay
`½λΣ‖core‖²` (which, as a bonus, makes the otherwise gauge-singular corewise Newton Hessian strictly PD).
Regularizing in each geometry's own metric — rather than an ambient ridge bolted on some other way — is also
what makes the **uniform** layer safe (below), because it inherits the mask-correctness of `inner`/`project`.

**The base point as a tangent (`v_X`) — the non-obvious part.** The reg gradient needs `x` in tangent
coordinates. Key fact: the attachment point `X` is a *single gauged tangent term* — **all variations zero
except the last TT variation, set to the frame's last left core `L_last`** (the one slot with no gauge
condition, so it is already gauged; `dense(v_X)=X`). Hence `point_tangent(frame)=v_X` is a direct
construction and `point_norm_sq = ‖L_last‖²` — **not** the naive "sum of frame-core norms," which is *wrong*
(orthogonal frame cores have norm `√rank`, not content: measured `42291.8` vs the true `‖X‖²=42280.8`). The
tangent isometry (paper Appendix A.3) is stated for the zero-centered space but extends to `X` because `v_X`
is itself gauged. A consequence worth knowing: on the manifold `H_R = λI` is the **exact** Riemannian Hessian
(grad `= x` is fully tangent — scaling preserves rank — so the Weingarten curvature term vanishes), not just
a Gauss–Newton approximation.

**`‖X‖²_HS` for any point.** `ManifoldGeometryOps.point_norm_sq` left-orthogonalizes first, then reads
`‖last TT core‖²`, so it is exact for any point; the check-free fast path for a point known to be
left-orthogonal is `t3_left_orthogonal_norm_sq`.

**Uniform mask-safety.** `ρ` is a *reduction*, so a naive `½λ·Σ(supercore²)` would sum the garbage padding in
the out-of-mask rank slots — wrong *and* nondeterministic (the phantom-rank failure class,
[`testing_strategy.md`](testing_strategy.md)). The regularizer reads the point only through `geom.inner` /
`geom.project` and the uniform tangent norms, which mask, so its value does not depend on the padding.

**Stochastic scaling.** `ρ` is deterministic; the misfit on a drawn batch of `b` of `n` samples is scaled
up by `minibatch_scale = n/b`, so it estimates the full batch's misfit, and the optimizers add the
regularizer unscaled. So `λ` means the same on every batch size.

## What's deferred (not built)

- **The Goal-1 `fit(...)` facade** — a "just fit my tensor" entry point that picks a sensible geometry +
  optimizer, supplies the geometry-correct `x0`, and runs **rank continuation** with validation. The
  current layer is a clean *mid-level toolkit*; the facade is what delivers "standard user, no fiddling".
  The rank *ladder* is library surface (`x.continuation_ranks(...)` / `backend.algebra.ranks.compute_continuation_ranks`,
  user page [`../rank_continuation.md`](../rank_continuation.md)); what is still example-only is the outer
  continuation **loop** and validation (the right defaults: manifold → zero start + warm continuation;
  corewise → nonzero start + cold per level).
- **A Riemannian L-BFGS** (with vector transport) — the quasi-Newton method only this library could
  provide; the Euclidean case is deliberately left to the scipy bridge.
- **Order-slicing minibatches** and order/polynomial-degree continuation — research, likely outer loops.
  Order-slicing is not a `draw`: order is an *output-only* axis — the forward computes the whole jet jointly,
  so subsetting orders is output-*masking*, not input-*slicing*.
- **Per-sample gradients / multi-source fits** (SVRG-style; fitting from applies *and* entries together) —
  reachable at the backend level (`sum_over_samples=False`; a user `Oracle` for a multi-source fit), not
  packaged.
- **Grasedyck–Kramer regularization** — a `SingularValueRegularizer` implementing the same four
  `Regularizer` methods with a frame-dependent SPD `M` built from the matricization and unfolding singular values
  (penalize poorly-determined, small-σ directions more). Drops in with **no** change to
  `local_model`, `LocalModel`, the optimizers or the oracle, and is the sharper
  tool for denoising a *good* fit (where identity λ is only a modest secondary knob; user doc §5). Reuses
  `point_tangent`/`project` composed with an `M`-apply on tangents.
- **Base-point-as-tangent as a public op.** Representing `X` as its gauged tangent `v_X` (last TT variation
  `= L_last`, else zero — already gauged) is broadly useful beyond the reg gradient; worth a first-class
  `T3Tangent`/`UT3Tangent` factory + backend helper. The reg's `point_tangent`
  (`backend/optimization/geometry.py::fv_base_point_tangent` / `ufv_base_point_tangent`) is the
  current internal implementation to promote.
- **`already_left_orthogonal` retraction amortization** — `MANIFOLD.retract` (`t3svd`) emits left-orthogonal
  cores, but the next step's `t3_orthogonal_representations` re-orthogonalizes from scratch;
  `already_left_orthogonal=True` skips that sweep. Passing it after a retraction speeds **every** Newton step
  (needs the optimizer to carry a "came from retract" flag).

The polynomial/derivative fitting studies (MC-SGD minibatch findings, the symmetric-fit "halo") live in a
separate research repo (maintainer-local); the user doc's §5 carries their practical takeaways.
