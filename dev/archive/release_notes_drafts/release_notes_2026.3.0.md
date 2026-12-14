
The headline is **the exact Riemannian Hessian for `newton_cg`** (`hessian='exact'`): the Gauss-Newton term
plus the manifold's curvature, under a Steihaug–Toint trust region — the superlinear Newton tail on a
nonzero-residual fit, for every sampling kind on every geometry and representation. It comes with a
breaking-release groundwork: a zero-tensor default for the Newton reference, new `stats` keys, a public
problem constructor, the `GaussNewtonModel` → `LocalModel` rename, clean uniform padding, and recurrence
jet kernels. The mathematics -- the lift, the two-hole sweep, the canonical zero-point frame, the trust region
and their verification -- is written up in the math note `docs/exact_hessian_two_hole.pdf` (source
`docs/exact_hessian_two_hole.tex`). Upgrade notes: `docs/release_notes.md`, "Upgrading from 2026.2.0".

### Changed — breaking

- **`fitting.GaussNewtonModel` is renamed `fitting.LocalModel`** (also `t3toolbox.LocalModel`), mirroring
  the backend class it wraps, `backend.optimizers.LocalModel`. It is **not aliased** -- the old name is
  gone, as `UniformGaussNewtonModel` went in 2026.2.0 -- so a breaking release breaks loudly once rather
  than carrying two names. The six `*_model` factories keep their names, and the rename leaves the class's
  methods and fields as they were (the exact mode adds to them, under Added).
- **The default Newton reference is the zero tensor of the level's ranks, on the manifold geometries.**
  `newton_cg`'s relative stop `‖g‖ ≤ gtol_rel·‖g₀‖` and its CG forcing term, and `gradient_descent`'s
  stop, used the warm-start `‖g(x0)‖` as `‖g₀‖`. After a zero-padded continuation restart that gradient
  is deflated, so the stop was unreachable at the default `gtol_rel` and every level ran to its cap. Now
  `g0_reference=None` means the geometry's own reference: on `MANIFOLD` / `UNIFORM_MANIFOLD` and their
  shared wrappers, the gradient norm at the zero tensor of `x0`'s ranks; on the corewise geometries (where
  the zero cores are a critical point) the warm start, as before. The reference is evaluated at a
  canonical zero-point frame (under Added), so it is a deterministic convention good to an O(1) factor, the
  same on the ragged and uniform layers, and nested across continuation levels. It moves every manifold
  stop by an O(1) factor relative to 2026.2.0, **zero starts included** (the old reference sat at the
  start's LAPACK completion). Pass `g0_reference='warm_start'` to keep the old reference; the explicit
  `g0norm_newton` / `g0norm_cg` overrides still win. The downstream measurement behind the change
  (T3Polynomial, 30 Newton iterations per continuation level):

  | level | dof | `‖g₀‖` at the zero tensor | warm start / zero |
  |---|---|---|---|
  | 1 | 417 | 10.0 | 1.03 |
  | 3 | 1617 | 14.4 | 0.37 |
  | 5 | 4609 | 17.7 | 0.21 |
  | 7 | 10545 | 22.2 | 0.13 |
  | 9 | 17917 | 27.3 | 0.053 |

  The zero reference also tightens the CG forcing term (~2× more CG work per step at high rank there, for
  the same accuracy). Continuation loops that carried `stats['history'][0]['gnorm']` into `g0norm_newton`
  can drop that bookkeeping.
- **`newton_cg`'s `stats['newton']` is replaced** by `stats['newton_steps']` (the same count: CG solves),
  `stats['newton_accepted']` (steps taken: `newton_steps` minus the rejections -- an Armijo-exhausted step
  under `on_line_search_failure='stop'`, or a rejected trust-region trial) and `stats['stop_reason']`
  (`'gradient'` / `'max_newton'` / `'line_search'`, and with the trust region `'objective_floor'` /
  `'trust_region_floor'`). It is removed, not aliased: it overloaded "solves" and "steps".
- **A non-positive `g0norm_newton` / `g0norm_cg` raises `ValueError`.** `0.0` used to crash with a
  `ZeroDivisionError` in the forcing term.
- **The private `optimizers._setup` is removed**, replaced by the public `optimizers.least_squares_problem`
  (under Added), which takes the same arguments (plus `hessian`, the mode the problem will be solved in)
  and returns a named `LeastSquaresSetup` rather than a 3-tuple. Not aliased.
- **`optimizers.newton_cg` no longer takes `**kwargs`.** Its options are explicit keywords --
  `max_newton`, `gtol_rel`, `cg_maxiter`, `c_armijo`, `on_line_search_failure`, `g0_reference`,
  `g0norm_newton`, `g0norm_cg` and `cg_forcing_power`, beside the existing ones, and the exact-Hessian
  options `hessian`, `curvature_damping`, `step_control` and `tr_radius0` (under Added) -- with the
  backend's defaults, so every option is in its signature and its docs. A misspelt option raises
  `TypeError` at the call, before the problem is built (it used to be forwarded, and the backend call
  rejected it after the setup work). Every valid call is unchanged. (`gradient_descent` / `mc_sgd` /
  `adam` still forward `**kwargs`.)
- **Uniform transposes return clean padding.** Every uniform transpose wrapper that holds the frame's or
  the point's masks now re-masks its output, so the padded slots come back as exact zeros instead of the
  raw sweep's garbage (the boundary-bond squash broadcasts the gradient into the padded boundary slots;
  measured up to ~3e12 on a moderate case). That covers the six uniform kinds' `transpose`
  (`backend.uniform_fitting.Uniform*Kind`), the public `utv_{probe,apply,entries}_transpose` and
  `utv_*_derivatives_transpose` (and so `UT3Tangent.*_transpose`), and `ut3_*_corewise_transpose` /
  `ut3_*_corewise_derivatives_transpose` (and so `UniformTuckerTensorTrain.*_corewise_*transpose`). This
  is numerical hygiene, not a change of numerics: the real block is **bit-identical** (one multiply by a
  host mask, which under jit is a folded constant), so every result that honours the equivalence
  contract's "padding is don't-care" is unchanged, and a new consumer -- the CG state included -- no
  longer has to remember to mask on entry. It breaks only code that read the padding. The bare
  `utv_*_transpose_from_sweep` seam halves stay bare by contract; their callers, the kinds, re-mask.
- **Every production jet kernel is now a recurrence or an order scan; the binomial tensor is test-only**
  (`backend.sampling_derivatives`; performance and memory, numerics equal to ~1e-15 relative -- not bitwise,
  the summation order changed). 2026.1.0's move off the dense `trs[t,r,s] = C(t,r)·[r+s=t]` contraction had
  stopped partway: the apply/entries-derivative forward and transpose, the probe transpose's `dx̃i` combine
  and the TT gradient assembly (on every branch -- the W-chunked form only wrapped the dense kernel) still
  contracted `trs` or a slice of it, and the order scans applied `(order+1)²` weight slices. Now an affine
  factor gives a banded two-term recurrence, and a full convolution is an order scan whose binomial weights
  come from a shift recurrence on a carried jet. Measured (CPU, float32 `memory_analysis`, per W-row, uniform,
  unchunked): the TT assembly 4-8× less scratch, `dx̃i` 13-15×, the exact Hessian's two-hole TT assembly
  5-14×; the jitted uniform probe-derivative transpose 4.3× and the two-hole 6.4× less temporary (d=4,
  r=16, order 3, W=2000). Time: the ragged-numpy GN probe-derivative transpose 2.3× faster there, the
  apply-derivative transpose 2×; small jitted uniform problems pay the sequential scans' latency (~1.6× at
  d=5, r=8, W=300). Breaking, for backend callers of the jet kernels:
  - **`trs` arguments are gone.** `compute_mu_jets` / `compute_nu_jets` take `order` in its place (their
    input jets stop at order 1); `compute_eta_jets`, `compute_{sigma,tau,deta}_jets`,
    `compute_{tau,sigma}_tilde_jets`, `compute_dxi_tilde_jets`, `compute_sigma_hat_jets`,
    `assemble_tt_variation_jets`, `compute_{tau,sigma}_tilde_tangent_jets`, `compute_dxi_tilde_tangent_jets`
    and `assemble_tt_tangent_variation_jets` drop it (the order is read off their jets).
  - **`compute_dxi_tilde_jets` / `compute_dxi_tilde_tangent_jets` return only the two rows that are read**:
    `(2,)+W+K+C+(nOi,)` (rows `u = 0, 1`; row 1 is zero at order 0), not `(order+1,)+...`;
    `assemble_tucker_variation_jets` / `assemble_tucker_tangent_variation_jets` take that two-row jet.
  - **Removed** (not aliased): `binomial_combine_tensor` and the dense `*_trs` twins
    (`compute_{mu,nu,eta}_jets_trs`, `compute_{sigma,tau,deta}_jets_trs`, `compute_{tau,sigma}_tilde_jets_trs`,
    `assemble_tt_variation_jets_trs`) -- they are the test suite's reference forms now (`tests/_jet_trs_twins.py`);
    `assemble_tucker_variation_jets_trs` (which contracted no `trs`) is removed too -- it lives on privately as
    `_assemble_tucker_variation_jets_dense`; pass `chunk_size=None` to `assemble_tucker_variation_jets` for the
    unchunked assembly.
  - **`estimate_chunk_size` / `max_chunk_size_within` measure the running program**: the per-row cost is
    now the slope in `chunk_size` of the compiled chunked transpose (and, for `hessian='exact'`, of the
    two-hole) -- the assemblies plus the chunk's slices of their input jets -- where it was one dense kernel
    lowered alone. The answers grow with the smaller cost: rank 128, order 5, a 16 MiB budget gives 195 (was
    2); the balanced policy now admits the whole `W` in the usual case (the assemblies cost less per row
    than the resident jets), so `chunk_size='auto'` fits chunk less or not at all. The measured cost is the
    jax release's own (figures above: current jax): jaxlib 0.4.30 packs the chunk loop into memory the
    earlier stages free, about one jet slice per row (~5-15× less), so its budget chunks are that much larger.

### Changed

- **`SamplingKind` has a sixth operation, `corewise_hessian`**, needed only for the exact Hessian
  (`hessian='exact'`): the derivative of `transpose` along raw core directions. A kind written against the
  five-operation recipe keeps working with the default Gauss-Newton model; `Problem.local_model(...,
  hessian='exact')` (and so `newton_cg` and the `*_model` factories in exact mode) rejects it up front with
  a structural `ValueError` naming the missing operation (the base method carries the stdlib
  `abc.abstractmethod` marker, which the check reads; the class is not an `ABC`, so instantiation is
  unaffected). Every built-in kind and its `Uniform*` twin implements it. Likewise a custom geometry needs
  the four exact-mode members (under Added) only for `hessian='exact'`, and `zero_point_frame` is optional.
- **`NewtonInfo.cg_truncated` excludes trust-region boundary stops**: it is now `(not cg_converged) and (not
  cg_ok) and (not cg_boundary)` -- a Steihaug stop on nonpositive curvature is a boundary step, not a
  truncation -- and `cg_converged` is `False` on a boundary stop, so a row's CG outcome is exactly one of
  converged / boundary / truncated / the cap. With the default line search there is no boundary, so both
  are unchanged there.
- **Display only, numerics unchanged:** the `verbose=True` / `make_newton_display` converged line names its
  reference -- `converged (‖g‖ ≤ gtol·‖g₀‖, g₀ = zero tensor)` / `warm start` / `override` (a hand-built
  `NewtonInfo` row with no reference kind prints exactly as before) -- and a run's last row names its stop
  when that is not the gradient test (`| stop: max_newton`, `line_search`, `objective_floor`,
  `trust_region_floor`). The Gauss-Newton line-search rows are otherwise byte-identical.
- **The backend's private CG `_cg_solve` returns a 5-tuple** `(p, iters, resid², ok, boundary)` and takes a
  trailing `radius` (default `inf`: the plain CG, bit for bit). Internal, listed for scripts that called it.
- **Bit-identical refactors** the exact Hessian reuses: `backend.sharing.fv_shared_frame_data` takes its
  centers from the new `fv_operations.fv_center_factors`; `backend.tv_operations.tv_project_t3_onto_tangent_space`
  gauges the shared T3-to-T3 kernel `t3_linalg.t3_inner_product_corewise_transpose`; the shared manifold's
  tied projection and retraction share the filtered solve with the tied lift; the ragged
  `t3_precompute_inner_product_sweep` / `t3_inner_product_corewise_hessian_from_sweep` are polymorphic over
  supercores (`d`-prefixed contractions).

### Fixed

- **The safe-mode gauge check no longer rejects a near-cancelling difference of gauged tangents.**
  `MANIFOLD.norm` / `inner` (and the uniform twins) measured `a - b` against its own norm, so the
  finite-difference check of a Hessian, `MANIFOLD.norm(H_fd - hessian(p))` with the two agreeing to `1e-8`,
  raised on each operand's `1e-16` roundoff gauge violation. A tangent built by `+` / `-` / scalar `*` /
  `stack_tangents` is now measured against its operands' scale (`max(‖a‖, ‖b‖)`, `|c|·‖a‖`, per stack
  element, recursively) as a floor under its own norm, so the check is never stricter than before; a tangent
  computed directly (a projection, a gradient) keeps the self-relative check, and one ungauged in its own
  right still fails when checked itself. The scale is recorded only in safe mode, eagerly, and is not jax
  pytree state, so a jit round-trip measures self-relative again. Its limit, documented: dividing a
  finite-difference quotient by its step divides the recorded scale too, so to certify a computed tangent's
  gauge, check that tangent itself. Backend: `tv_gauge_residual` / `utv_gauge_residual` take `scale=`
  (default `None`: unchanged, bitwise). `docs/numerical_contracts.md`.
- **Jet outputs keep their inputs' dtype.** Each jet kernel (the `*_derivatives` forwards, transposes and the
  two-hole) now preserves float32, under `jax_enable_x64` and on numpy alike. Their scan inits (the order-0
  ones, the zero boundary jets, the adjoint zeros, the inner-scan accumulators, the entries one-hots) were
  built in the default dtype and promoted every float32 jet to float64 -- 2026.2.0 did the same. A float32
  *fit* can still come back float64 (every manifold fit does): the frame build
  (`t3_orthogonal_representations`), the plain `probe` / `apply` / `entries` ops and a few uniform paddings
  still build default-dtype arrays upstream of the kernels (recorded in the deferred ledger for a follow-up).
- **Uniform tangent stacks reach the local model.** A uniform kind's `forward` (hence a Gauss-Newton or exact
  `hvp`), the uniform geometries' `project` and `inner`, and the uniform `fitting.LocalModel`'s
  actions took a `K`-stacked trial tangent's coordinates (a stack of tangents at one frame) with the frame's
  `C`-stacked masks and failed in a reshape; the masks are now broadcast over `K`, as the ragged layer and the
  uniform transposes already did. The uniform geometries' `inner` keeps the whole `K + C` stack per element, as
  the ragged twin (it kept only `|C|` leading axes -- `K`'s, on a stacked pair -- unreachable until now).
- **A uniform `fitting.LocalModel` keeps its static structure out of the traced leaves.** Its jax flatten
  traced the frame sweep's mode sizes (Python ints) as leaves, so under `jit` they became tracers; it now
  partitions them into the treedef like the backend `LocalModel` (`backend.common.partition_static`).
- **The uniform tied projection's padding is exactly zero.** `backend.sharing.ufv_share_tucker_variations` (the
  shared uniform manifold's `project`) left roundoff (~1e-16 relative) in the padded rows of the group modes'
  Tucker variations -- the companion SVD's `U_M` is not exactly zero there -- so its output was not masked-clean
  as documented; it is now re-masked. The real blocks, and every fit, are unchanged bit for bit.
- **`estimate_chunk_size` / `max_chunk_size_within` no longer warn on a float64 `dtype` with x64 off.** jax
  truncated the requested float64 to float32 with a `UserWarning` on every lowering (so `chunk_size='auto'`
  warned for every numpy-float64 uniform fit); the measurement now requests the canonical dtype itself --
  the same float32 program, the same answer, silently.

### Added

- **The exact Riemannian Hessian** -- `hessian='gauss_newton' | 'exact'` (case-insensitive; Gauss-Newton
  stays the default) on `newton_cg` (frontend and backend), the six `fitting.*_model` factories and the
  backend `Problem.local_model(x, sample, data, hessian, curvature_damping)`. An exact model's Hessian action
  is `Π[𝒥ᵀω²𝒥Πp + Lᵀ(K_{Aᵀω²r} − K_{grad f})LΠp] (+ H_R p)` -- the Gauss-Newton term plus the Weingarten
  curvature (Absil, Mahony & Trumpf 2013), through the lift `L` from gauged coordinates to raw core
  directions, the kind's `corewise_hessian` at the weighted residual and the inner product's two-hole at the
  misfit gradient -- equal to the second derivative of the objective along the T3-SVD retraction (second
  order on a minimal, numerically full-rank frame); on a corewise geometry it is the plain Hessian of
  `f ∘ Φ` in the cores. It runs for **every sampling kind** (`apply`, `entries`, `probe` and their
  `*_derivatives`), on **every geometry and representation** -- `MANIFOLD` / `COREWISE`, `UNIFORM_MANIFOLD` /
  `UNIFORM_COREWISE` and the `shared(...)` wrappers of all four -- `use_jit` included; per stack element the
  uniform exact model is the ragged one. It gives the superlinear Newton tail where Gauss-Newton is linear on
  a nonzero-residual fit (q-quadratic with `cg_forcing_power=1.0`; the default stays `0.5` in both modes),
  at about 3-4× the cost of a Gauss-Newton Hessian-apply (measured 2.8-3.9× on numpy CPU across the six kinds;
  the two-hole's memory peak is ~2× the Gauss-Newton transpose's). Per Newton step the model does one misfit
  transpose, shared by the gradient (an exact model's gradient is the Gauss-Newton one, bit for bit) and the
  curvature term. `curvature_damping` (default `None` = `backend.geometry.DEFAULT_CURVATURE_DAMPING = 1e-6`,
  relative to `‖X‖_HS`) damps the lift's pseudo-inverses; it raises with the Gauss-Newton model and on a
  corewise geometry, where nothing would read it. Where the representable set is flat (a slot at maximal
  rank; every slot at `d = 1`) the curvature term vanishes by itself, and the manifold `d = 1` model skips
  it. At a zero-padded continuation restart the clipped lift drops the new zero-singular-value directions
  from the curvature (no special case); on the shared manifold the lift is **tied** -- each sharing group's
  coordinates lift to ONE raw factor direction, `U̇_g = M_g^{+ε}[V_i₁; …]`, against the same stacked-`S` SVD
  the tied projection uses, its transpose summing the group's copies -- the normal part is taken against the
  shared misfit gradient, a padded restart's zero `s_g` levels filter to exactly 0, and the shared retraction
  is second order as measured (O(h²)), not proven. On the uniform layer every padded slot of a direction is
  masked (with the masks of the FRAME, a strict subset of the point's at TT slack) before the second
  derivative sees it -- the masks are load-bearing there, not hygiene -- and every output is re-masked; from a
  numerically full-rank start a uniform exact run is the ragged run (counts and objective row by row), from a
  zero-padded restart the two layers' frames legitimately differ and each converges on its own.
  `docs/fitting_and_optimization.md` §4.12.
- **Trust-region step control in `newton_cg`** (both layers): `step_control='line_search' | 'trust_region'`
  (`None`: the line search with Gauss-Newton, unchanged bit for bit; the trust region with the exact Hessian;
  either combines with either) and `tr_radius0`. Steihaug-Toint CG inside `‖p‖ ≤ Δ` -- it steps to the boundary
  on nonpositive curvature or when it would leave the region -- then one trial `retract(p)`, accepted iff
  `ρ = Δf / (gᵀp + ½pᵀHp) > 0.1`; `Δ ← ¼‖p‖` when `ρ < 0.25`, `Δ ← min(2Δ, 10⁴Δ0)` when `ρ > 0.75` on a
  boundary step; `Δ0 = tr_radius0`, by default the Gauss-Newton Cauchy length `‖g‖³/⟨g, H_GN g⟩`
  (`tr_radius0` with the line search raises, as does `on_line_search_failure='accept'` with the trust region).
  A rejected trial keeps `x` and its local model and counts toward `max_newton`. Two new `stop_reason` values,
  checked only after a rejection: **`'objective_floor'`** -- the predicted change is below the objective's
  floating-point resolution, `|pred| ≤ 10·ε·(‖ω⊙y‖·‖ω⊙r‖ + |f|)` with `ε` the residual dtype's machine
  epsilon: the attainable accuracy is reached, **not a failure** -- and **`'trust_region_floor'`**
  (`Δ < 10⁻¹²·Δ0`). A trust-region `NewtonInfo` row has `ls_steps = ls_failed = None` and `alpha = 1.0`
  (filter history rows on `step_control`).
- **`NewtonInfo` fields**, all defaulting to `None` (so a hand-built row needs none) and carried in
  `stats['history']`: `g0_reference` (the Newton-stop reference: `'zero'` / `'warm_start'` / `'override'`),
  `cg_reference` (the CG-forcing one), `step_control`, `hessian`, `stop_reason` (on the last row), and the
  trust-region / exact ones `tr_radius`, `tr_accepted`, `cg_boundary`, `pKp` (the curvature term's part of
  `pHp`), `lift_sigma_min` (the smallest lift singular value; a shared group's `s_g` in place of its modes'
  own), `lift_eps` (the absolute lift damping). The display's `step` segment reads `TR Δ … ✓/✗` on a
  trust-region row, CG's symbol `∂` on a boundary stop, and an exact row appends `κ σ ε` (`κ = pKp/(pHp −
  pKp)`).
- **The frontend exact model**: `fitting.LocalModel` gains the `curvature` field (the backend
  `CurvatureState`, a jax leaf: a rebuilt model or a new damping does not recompile) and the derived read-only
  `is_exact`; new methods, in both modes, `hessian(p)` / `quadratic(p)` (the mode's Hessian action and form --
  `gn_hessian` / `gn_quadratic` on a Gauss-Newton model, plus the curvature term on an exact one) and
  `retract(p)` (`geometry.retract(p)` at the model's frame, with the shared manifold's stored companion -- the
  twin of `backend.optimizers.LocalModel.retract`); on an exact model only (a Gauss-Newton one raises),
  `curvature_hessian(p)` / `curvature_quadratic(p)`, the curvature term alone. `evaluate(p)` is mode-aware (the
  Gauss-Newton value is unchanged). The frontend run is the backend run, bit for bit; the exact `hessian(p)`
  sums its two gauged halves and so equals the backend `hvp` to rounding.
- **The exact mode's backend surface.** `backend.optimizers.LocalModel` gains `curvature`, `is_exact`,
  `curvature_hvp`, `quadratic` and `curvature_quadratic` (`gradient`, `gn_quadratic`, `jacobian` and `retract`
  are unchanged); `backend.optimizers.CurvatureState` (the model's one misfit gradient and the geometry's
  per-frame curvature data, pytree leaves). The geometries gain four exact-mode members --
  `curvature_precompute`, `lift`, `lift_transpose`, `tangential_curvature` -- with
  `backend.geometry.ManifoldCurvatureData` (diagnostics `sigma_min` / `eps`) and `DEFAULT_CURVATURE_DAMPING`;
  the kinds gain `corewise_hessian` (under Changed). The building blocks, each a standalone backend function
  (ragged ones polymorphic over uniform supercores; uniform `ut3_` / `utv_` / `ufv_` twins mask their inputs
  with the point's or frame's masks and re-mask their outputs):
  - **the lift** -- `backend.linalg.filtered_reciprocal` / `damped_pseudo_inverse` (the clipped, optionally
    Tikhonov-damped reciprocal of a spectrum, and the pseudo-inverse built on it);
    `backend.fv_operations.fv_center_factors` (a frame's centers `H_i`, Tucker factors `S_iᵀ` and bond factors
    `T_i`, recomputed by zipper), `LiftFactors` and `fv_lift_factors(frame, curvature_damping)`;
    `backend.sharing.fv_tied_lift_factors` (a shared point's tied lift factors; `LiftFactors` gains
    `shared_data` / `tied_filters`); `backend.tv_operations.tv_corewise_lift` / `tv_corewise_lift_transpose`,
    exact at zero damping on every numerically full-rank orthogonal frame, minimal or not; the uniform
    `ufv_operations.ufv_lift_factors` / `ufv_tied_lift_factors` and `utv_operations.utv_corewise_lift[_transpose]`
    (each block clipped at its REAL dimensions; padded singular values exactly 0);
  - **the T3-to-T3 term** -- `backend.t3_linalg.t3_inner_product_corewise_transpose` (the gradient of
    `θ ↦ ⟨z, Φ(θ)⟩`), `t3_precompute_inner_product_sweep` and `t3_inner_product_corewise_hessian[_from_sweep]`
    (its Hessian on a stack of directions, by a two-hole sweep), the tangent zippers
    `backend.tt_operations.tt_zipper_tangent_left_to_right` / `_right_to_left`, and the uniform
    `ut3_linalg.ut3_inner_product_corewise_transpose` / `ut3_precompute_inner_product_sweep` /
    `ut3_inner_product_corewise_hessian[_from_sweep]`;
  - **the sampling terms** -- per kind, the derivative of its corewise transpose along raw core directions by a
    hand-written two-hole sweep (exact, symmetric; the weight enters as `ω²r`, as in the gradient):
    `backend.sampling_derivatives.t3_probe_corewise_derivatives_hessian[_from_sweep]` (its assemblies W-chunked
    by `chunk_size` like the transpose's) with its public pieces `compute_deta_tilde_tangent_jets`,
    `compute_tau_tilde_tangent_jets` / `compute_sigma_tilde_tangent_jets` (the dotted adjoint sweeps),
    `compute_dxi_tilde_tangent_jets`, `assemble_tucker_tangent_variation_jets` and
    `assemble_tt_tangent_variation_jets` (factored by the product rule);
    `backend.probing.t3_probe_corewise_hessian[_from_sweep]` (with `compute_deta_tilde_tangent`,
    `compute_tau_tilde_tangent` / `compute_sigma_tilde_tangent`, `compute_dxi_tilde_tangent`,
    `assemble_tucker_tangent_variations`, `assemble_tt_tangent_variations`);
    `backend.apply.t3_apply_corewise_hessian[_from_sweep]` and
    `backend.entries.t3_entries_corewise_hessian[_from_sweep]` (the residual-seeded right context swept through
    the cores); `sampling_derivatives.t3_apply_corewise_derivatives_hessian[_from_sweep]` /
    `t3_entries_corewise_derivatives_hessian[_from_sweep]` (with `compute_sigma_hat_tangent_jets`, beside
    `compute_sigma_hat_jets`); and their uniform twins `backend.ut3_sampling.ut3_{probe,apply,entries}_corewise_hessian[_from_sweep]`,
    `ut3_probe_corewise_derivatives_hessian[_from_sweep]` and `ut3_{apply,entries}_corewise_derivatives_hessian[_from_sweep]`;
  - **chunk sizing** -- `estimate_chunk_size` / `max_chunk_size_within` take `hessian='gauss_newton'` (the
    default, the transpose-only answer) or `'exact'` (anything else raises `ValueError`); `'exact'` sizes the
    chunk so that the two-hole, whose chunk costs ~1.3-2.2× the transpose's per row, also fits.
    `chunk_size='auto'` resolves to `None` for the five kinds other than `probe_derivatives` in both modes, as
    their transposes do not chunk.
- **`g0_reference`** on `newton_cg` and `gradient_descent` (frontend and backend): `None` (the geometry's
  own), `'zero'` or `'warm_start'`, case-insensitive. An explicit `'zero'` on a geometry with no zero-point
  frame (a corewise one) is a `ValueError`; a vanishing zero reference (e.g. all-zero data) falls back to
  the warm start with a `RuntimeWarning` by default and raises when `'zero'` was asked for explicitly.
- **The canonical zero-point frame**: `backend.fv_operations.fv_zero_point_frame(frame, groups, seed)` and
  its uniform twin `backend.ufv_operations.ufv_zero_point_frame`, with the fixed seed
  `fv_operations.ZERO_FRAME_SEED = 0`. Seeded Haar Tucker factors (one per sharing group, from a stream
  keyed by the group's first mode) and identity-prefix TT cores: rank-independent, nested, and the same
  real blocks on both layers. A Haar completion because a coordinate-aligned one gives a reference of
  exactly 0 on data with no energy on its leading coordinates.
- **`Geometry.zero_point_frame(frame)`**, an **optional**, duck-typed member: the four backend geometries
  define it (`None` on the corewise ones). A custom geometry without it keeps working, with the warm-start
  reference as its default.
- **`optimizers.least_squares_problem(geometry, kind, sample, data, x0, order, weight, regularizer,
  chunk_size, batch, hessian)`**, the frontend twin of `backend.optimizers.least_squares_problem`: it builds the
  backend `Problem` from the frontend vocabulary (a geometry singleton or `SharedGeometry`, a kind name,
  `order` / `weight`, a ragged or uniform `x0`) -- the constructor the four optimizers use, now public
  for scripts that build local models or drive a backend optimizer directly. `hessian` (`'gauss_newton'`
  default, or `'exact'`) is the mode the problem will be solved in: it does not fix the mode, it sizes
  `chunk_size='auto'` for the exact Hessian's two-hole too (`newton_cg` passes its own). It returns
  **`optimizers.LeastSquaresSetup`**, a frozen dataclass with `.problem`, `.x0_cores` (the backend
  starting cores, reduced to minimal ranks where the optimizers reduce them) and `.rewrap` (backend cores
  -> the frontend tensor). Module-level only, not re-exported at the root.
- **`backend.geometry.UniformManifoldGeometryOps.from_frame(frame_data, plain_masks, sharing)`**: the uniform
  manifold geometry from a frame already in hand -- its variation masks are the frame's own, gauge-shifted --
  the same geometry as `from_point` without re-orthogonalizing. The uniform `fitting.LocalModel` builds its
  backend geometry this way (one orthogonalization fewer per regularized or exact model).

