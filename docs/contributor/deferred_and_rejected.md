# Deferred and rejected — the ledger

Deliberately-not-built features and considered-and-rejected designs, each with its *why*, so
settled calls are not re-litigated and deferred ideas are not lost. (Entries that live in another
internals doc appear here as one-line cross-references.)

## Rejected

- **Truncation kwargs on dense tangent projection** (`project_dense_onto_tangent`). Rejected: with
  the library's full-SVD `truncated_svd`, the t3svd-then-project path's *first* matricization SVD costs
  `O(Nᵈ·N₀)` regardless of any tolerance — truncation only shrinks steps that are not the
  bottleneck — while the contraction method's dominant step is `O(Nᵈ·n)` with `n ≤ N₀` the Tucker
  rank. Contraction therefore dominates everywhere; the literature agrees (projection is
  contractions; the SVD belongs to retraction/rounding).
- **Any global / ambient jit toggle** (context manager, module flag, contextvar). Rejected: the
  bar for global toggles is very high (`safety.py`'s contextvar is the one sanctioned global,
  justified as correctness-neutral); the jit choice must be **per-function, at the call site** —
  which is what the `use_jit` per-optimizer parameters and the close-over recipe deliver.

- **The exact Hessian by automatic differentiation**. Rejected as the shipped route, kept as an
  oracle. Differentiating *through the T3-SVD* (the "level 3" Hessian of `f ∘ R`) is expensive, numerically
  fragile at the near-degenerate points continuation lives at, and unnecessary: the T3-SVD retraction is
  second order, so the Riemannian Hessian is the Lagrangian form the hand-written two-hole sweeps compute
  exactly. A `jax.jvp` of the corewise transpose and a polynomial finite difference are the **test oracles**
  (`TestCurvatureJvpOracle` in `tests/test_dispatch.py`; the block-sum and dense oracles of
  `tests/backend/_curvature_oracles.py`), never a production path — the jvp would make the numpy path
  jax-dependent and give up the factored assemblies.
- **The damping as a geometry field.** Rejected: it changes how the solver approaches the problem,
  not the set optimized over, so it is a solver option threaded to the call that reads it
  ([`parameters_not_closures.md`](parameters_not_closures.md) §"Options are not parameters").
- **Other completions for the zero-reference frame** (adopted the seeded, keyed, nested Haar recipe —
  [`curvature_internals.md`](curvature_internals.md)). (a) A coordinate-aligned completion (an identity
  prefix, or LAPACK's completion of a zero core): rejected, because it gives a reference of **exactly 0**
  on data with no energy on the leading coordinates. (b) `'warm_start'` as the default with `'zero'` opt-in:
  rejected, because it keeps the continuation deflation the zero reference was introduced to remove (every
  warm-started level ran to its cap at the default `gtol_rel`). (c) Per-mode seeds: equivalent to the
  adopted per-group keying (a singleton group is its mode). A possible later refinement, not planned:
  averaging the reference over a few seeds (each draw is a one-sweep estimate of a frame-averaged norm; the
  O(1) seed spread is that estimate's sampling variance).

## Deferred (would be built if the need materializes)

- **Per-axis uniform `sum_stack(axis=)`**. Ragged
  `sum_stack` takes an axis subset; the uniform twin sums the whole stack only. The gap is the mask
  algebra: a subset sum multiplies ranks by the summed sizes per element while keeping the other
  stack axes' rank variation, so the S-fold concat/gappy-mask machinery of `+` must be applied along
  a kept/summed axis split. Reachable from the existing primitives; meanwhile the ragged detour
  (`to_t3()` → `sum_stack(axis)` → `from_t3`) or unstack/restack covers it. The `sum_stack`
  docstring states the asymmetry.

- **Stacked optimization.** A stacked point carries a batch of base points `C`, so every objective is
  an array of shape `C` -- but the optimizers' convergence tests, Armijo line searches and plateau
  detection all reduce it with a Python `float()`. All four raise `NotImplementedError` at the
  entry rather than failing from inside the loop. The *model* supports stacked points and
  returns a shape-`C` objective, so rolling your own loop works today; making the optimizers vectorize
  over `C` (and deciding what a per-element convergence test means when elements converge at different
  rates) is the real work. Low priority.
  Regularizing a stacked point is a separate, sharper problem: the misfit keeps `C` while every
  regularizer scalar collapses it, so it raises regardless of the optimizer
  ([`fitting_and_optimization.md`](../fitting_and_optimization.md) §4.10).

- **Consolidating the sharing-partition normalization at its remaining call sites.** `None`-or-
  all-singletons → "skip the shared path" is open-coded at seven sites in `backend/algebra/ranks.py`,
  `backend/algebra/t3_svd.py` and `backend/algebra/ut3_svd.py`, each normalizing to a `None` sentinel.
  `sharing.canonical_groups` is now the named form (it normalizes to `()`, which a geometry can store
  as a field and compare by value). The seven were verified duplicative, not wrong; converting them
  means touching the SVD layer.

- **A shared base for the repeated uniform-geometry methods.** `_variations`, `n_stack`, `base_point`
  and `inner` are identical across `UniformManifoldGeometryOps` and `UniformCorewiseGeometryOps`
  (~20 lines). A mixin would remove the repetition; left alone because dataclass inheritance with
  defaulted fields is finicky enough that the duplication is currently the clearer of the two.

- **Jitting the outer Newton loop.** Per iteration the host does roughly a dozen device→host syncs,
  plus one per line-search backtrack (up to 40). Noise on CPU, not on a GPU. It is downstream of the
  pytree `LocalModel`, so the prerequisite is met; what it fights is the `callback`
  diagnostic display, which reads the concrete residual host-side (`jax.debug.callback` is the likely
  route).

- **Structured tangent stacks (`K`) — open idea.** When the `K` tangent vectors
  carry special structure — e.g. an orthonormal block within one tangent space `T_x M` — can
  `𝒥⁽ˢ⁾` be applied more cheaply than the general 3-group sweep? Plausible angles: shared
  sub-contractions across the block, a factored form of the perturbation edge variables, work that
  cancels under orthonormality. Not pursued; the general (arbitrary-`K`) path stays the default
  regardless.
- **Riemannian L-BFGS with vector transport** — see the deferred list in
  [`fitting_internals.md`](fitting_internals.md) (which also records why plain L-BFGS is
  deliberately *not* a library optimizer: the scipy bridge is the intended pattern).
- **The ambient derivative transpose.** Deferred: its back-projection has intrinsically exponential
  rank, and there is no use case. Its mathematics is kept in the maintainers' working notes and is not
  part of the current library.
- **numpy 2-operand einsum: `optimize=False` is not BLAS** (unresolved; low priority). `_grouped_einsum`'s docstring claims *"2-operand contractions are already BLAS, so they
  pass straight through on both."* For numpy that is **false**: passing through means `optimize=False`,
  which runs `c_einsum`, never BLAS. Forcing the path (`_pairwise_path` already returns the correct
  `('einsum_path', (0,1))` for 2 operands) buys BLAS but pays a fixed ~20–25µs dispatch overhead, so
  there is a **real crossover**, measured on `'WCi,Cio->WCo'`: **0.1× at W=1, 0.7× at W=32, 1.8× at
  W=64, 9.0× at W=2048.** It loses up to 10× below W≈64 and wins up to 9× above. So the short-circuit's
  *effect* is a defensible default for small contractions — a regime-dependent tradeoff, not a bug.
  **The library's operating point sits well above the crossover** (`W` indexes the samples being fitted,
  so it is large by construction; the core dims are tied to it, `r ≈ a ≈ i ≈ b` ranging 1..`sqrt(W)/2`
  for probing, 1..`cbrt(W)/2` for entries/apply). But **numpy is not the performance path** — jax is,
  and jax's einsum has good path selection — so the bar here is "not doing something dumb", not
  "optimal". Not free either: the BLAS path is **not bit-identical** (~1.7e-16, one ULP — different
  summation order). *(Not to be confused with the MULTI-operand case, where numpy's own optimizer picks
  a FLOP-tied non-BLAS path and `_pairwise_path` was measured 22× faster on a 4-operand contraction. That
  machinery is doing real work.)*
- **Normal-space sector norms — deferred.** The curvature term's normal-space operand Z
  (the misfit gradient's ambient lift) splits into 2^d sectors `E_S = ⊗_k (D_k^⊥ if k ∈ S else D_k)`. The tangent
  space sees `∅` (the core) and the singletons `{k}` (the Tucker slots). So the normal part decomposes as
  `‖N_core‖² = ‖P_∅Z‖² − ‖H^grad‖²`, `‖N_k‖² = ‖P_{k}Z‖² − ‖V_k^grad‖²`, and `‖N_{≥2}‖²` as the remainder. Per
  sector, they would say where the data pull leaves the manifold: a rank-continuation signal and a curvature
  diagnostic. Two routes: an exact Gram route, `O(m²dN)`, for apply/entries; and unbiased rank-one Gaussian
  probing, `E[⟨Z, P_S(⊗y_j)⟩²] = ‖P_S Z‖²`, for every kind. Deferred because the always-on diagnostics (Δ, ρ, κ,
  σ_min) cover the solver's needs, and rank continuation already reads the t3svd matricization and unfolding condition numbers.
- **The Newton schedule — an open, empirical question.** Which mode a continuation level should start in
  (Gauss-Newton, exact, or `hessian='switch'`, [`../fitting_and_optimization.md`](../fitting_and_optimization.md)
  §4.14) is unsettled: on the downstream measurements the switch beat exact from the library start and lost to it
  from the aligned start (`padded_from`). Every schedule knob is a per-call `newton_cg` keyword, so a
  continuation loop can run a per-level schedule. Numbers: [`verification_records.md`](verification_records.md).
- **What the Gauss-Newton-to-exact switch leaves out.** Each is reachable from the shipped pieces. *Switching back* (the switch is one-way). *A delayed
  tracking start*: run the product only once Gauss-Newton is visibly linear (its `|1 − ρ|`, or the ratio of
  successive gradient norms, levels off); in the implementation it was adapted from, the switch fired one or two steps before convergence on
  Rosenbrock, where the tracking bought nothing. *A trigger with no product* (Fletcher–Xu: the relative decrease of
  `f`), as a baseline. *A secant `S`* (NL2SOL-style). *Carrying the state across calls*:
  decided against for continuation levels, since after a rank increase the run may have left the basin. *Thinning
  or jitting the tracking* (`switch_track_every`, a jitted product, a measured default): on an A100 at 10 points × 100 directions the eager product was dispatch-bound,
  about 80 ms at every rank (12–32 Gauss-Newton applies, against about 2 on a CPU), yet at most 3.3 % of a switch
  run's net wall: a jitted product is the candidate if a problem tracks much longer. *Public `_switch_sample` /
  `_gauss_newton_view`* (public when a user asks). *The lift diagnostics on Gauss-Newton-phase rows*: left
  `None`, so a Gauss-Newton-phase row equals the pure Gauss-Newton run's; the price is that the rows cannot show why
  the switch holds off near small singular values. *`gradient_descent`, `mc_sgd`, `adam`*: no Hessian to switch.
- **Exact-Newton refinements** (each reachable from the shipped pieces). *Storing* the
  residual-dependent curvature state per model instead of recomputing it per Hessian-apply (~+60 % of the
  jet sweep resident for ~10–15 % of the two-hole; the T/S transforms of
  [`curvature_internals.md`](curvature_internals.md) are how); a **preconditioner** for the inner CG, LM damping
  or an NL2SOL-style β (the trust region bounds the step, not the CG count; 3–8 Hessian-applies per step were
  measured); a **per-mode** lift damping `ε`; reusing the shared companion's **centers** across the projection
  and the lift (not reused, recomputed by zipper); a **curvature-carrying regularizer hook** (the
  curvature uses the misfit gradient because `∇ρ` is tangent for ridge and weight decay; a Grasedyck–Kramer
  prior would need an optional `Regularizer.normal_gradient`); an **η floor** and an **objective-plateau stop**
  (the trust region's `objective_floor` covers the resolution limit, not a slow plateau); `tr_radius0`
  carried across continuation levels (today each level recomputes `Δ0`); a zero **start** using the canonical
  zero-point frame too (it would make zero-start trajectories layer-independent, but changes
  today's zero-start numerics — left as is, to investigate).
- **The uniform tied projection's clip.** `ufv_share_tucker_variations` — the shared
  uniform manifold's Gauss-Newton `project` — still clips at the PADDED dims and does not mask padded `s_g`
  levels, unlike the tied lift (which clips at the REAL dims × the group rank mask). A level between the two
  clips (~1e-15 relative) is kept by the lift and the ragged layer but dropped by the projection — 17 % off
  ragged at a near-singular point, which the equivalence contract exempts (at the default damping the Hessian
  cannot see the difference). Deferred because the fix touches Gauss-Newton code and needs its own
  bit-identity run.
- **The operand-scaled gauge check's follow-ups** ([`curvature_internals.md`](curvature_internals.md)).
  Carry the operand scale through `normalized` / `sum_tangents` / `unstack_tangents`; give `UT3Tangent` a
  `__truediv__` (ragged has `/`); and a faster `corewise_stack_norm` would remove most of the safe-mode `±`
  cost (a leaf add 55 → 314 µs at 3.2k dof).
- **Small dtype / dispatch leftovers** (backlog; measured before the sampling engine, to re-check on it).
  **A float32 fit comes back float64** (numpy, or jax under x64) on every `MANIFOLD` fit and most others:
  default-dtype constructors in several backend modules sit upstream -- the sampling scan inits, `tt_squash_tails`'s tail vectors (so `t3_orthogonal_representations` builds the frame
  in float64), the TT zipper boundaries, the tangent-to-T3 block builders, the uniform T3-SVD and
  shared-retraction paddings, `to_dense`'s tail vectors. Passing the operands' dtype at each site keeps a
  float32 numpy fit float32 end to end and leaves float64 bit for bit; it is its own piece of work because each scan
  init must take the dtype of ALL its scan's operands (a jax carry may not change type under x64 with
  mixed-precision inputs), which wants a mixed-dtype jax test per site. Separately,
  `sharing.fv_share_tucker_variations` infers the redistribution's backend from the variations only but the
  solve's from all inputs (a mixed numpy / jax call returns numpy through a jax float32 solve — harmless,
  but the two should agree).
