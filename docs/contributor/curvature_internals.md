# The exact Hessian: curvature internals

For someone about to change the code behind `hessian='exact'` and `hessian='switch'`: the lift, the
two-hole rows of the sampling engine, the curvature companions, the Gauss-Newton view, the zero-point
frame, the gauge check of a difference or the trust region. It says how the exact Riemannian Hessian is
assembled from the library's own sweeps, what each piece relies on, and why.

When to use it, the API and the display are in
[`../fitting_and_optimization.md`](../fitting_and_optimization.md) §4.12 and §4.14. The mathematics in
full (the derivations, the two-hole sweep as algorithms, the verification) is the math note
[`../exact_hessian_two_hole.pdf`](../exact_hessian_two_hole.pdf) (source `docs/exact_hessian_two_hole.tex`).
The measurements from the verification runs are in
[`verification_records.md`](verification_records.md#the-exact-riemannian-hessian-202630).

| If you are asking | Read |
|---|---|
| Which function computes which term? | [The formula](#the-formula-and-where-each-piece-lives) |
| Is the lift exact? What does the damping do? | [The lift](#the-lift-and-its-one-sided-exactness) |
| How are the curvature variables computed and tested? | [The two-hole sweep](#the-two-hole-sweep) |
| How is the exact model built, and what must stay the same as Gauss-Newton's? | [Model-level rules](#model-level-rules) |
| Which masks does a uniform direction use? | [Masking from the frame](#masking-from-the-frame-uniform) |
| Where does the default Newton reference come from? | [The zero-point frame](#the-canonical-zero-point-frame-the-default-newton-reference) |
| What changes with shared factors? | [Shared factors](#shared-factors) |
| Why does `M.norm(a - b)` not false-fail its gauge check? | [The gauge check of a difference](#the-gauge-check-of-a-difference) |
| How does the trust region accept and stop? | [The trust region](#the-trust-region-steihaugtoint) |
| How do I test a change here? | [Testing](#testing) |

## The formula, and where each piece lives

At a point `X = Φ(θ)` with orthogonal frame `(D, U, L, R)` (`T3Frame.data`) and gauged coordinates
`p = (V_i, H_i)`, the exact Riemannian Hessian of `f(X) = ½⟨A X − y, M (A X − y)⟩` (`M` the data metric,
`block_weight²·full_weight²`) maps the vector `p` to the covector

```
H p = 𝒥ᵀM𝒥 p  +  Lᵀ (K_{AᵀMr} − K_{grad f}) L p  +  H_R p            (T → T*)
```

the Gauss-Newton term plus the Weingarten term (Absil, Mahony & Trumpf 2013, "An extrinsic look at the
Riemannian Hessian"): the residual's normal part paired with the second fundamental form, written as the
Hessian of the Lagrangian `f∘Φ − ⟨grad f, Φ⟩` pulled back through the lift. References: T4S
(arXiv:2603.21141) App. A for the frame and gauge, Psenka–Boumal (arXiv:2011.13395) for the second-order
retraction.

| Math | Code | Notes |
|---|---|---|
| frame factors `T_i = ⟨L_i, H_i⟩`, `S_iᵀ = ⟨U_i, H_i⟩`, from the centers `H_i` (so `H_i = L_i T_i`) | `fv_operations.fv_center_factors(frame, centers)` | one local contraction each, never stored on the frame; `σ(S_i)` is the mode-`i` Tucker spectrum, `σ(T_i)` the bond spectrum; `‖X‖² = Σσ(S_0)² = Σσ(T_i)²` (≤ 1.4e-15) |
| the lift `L`: `Ḃ_i = (S_iᵀ)^{+ε} V_i`, `Ġ_i = H_i ×₃ T_i^{+ε}` (`i ≤ d−2`), `Ġ_{d−1} = H_{d−1}` | `tv_operations.tv_corewise_lift`, `tv_corewise_lift_transpose`; factors `fv_lift_factors` | raw core directions of the point's cores `θ = (D, (L_0, …, L_{d−2}, H_{d−1}))` (`fv_point_cores`) |
| the filter `f(σ) = σ/(σ²+ε²)`, clipped, `f(0) = 0` | `linalg.filtered_reciprocal`, `damped_pseudo_inverse` | `ε = curvature_damping·‖X‖_HS`; `eps=None` is the tied solve's filter |
| `K_c θ̂ = d/ds ∇_θ⟨c, S(Φ(θ + sθ̂))⟩` | `t3_{probe,apply,entries}_corewise_hessian` and the `ut3_*` twins (`backend/sampling/`), each one engine call wanting `Kp`; in a fit, the oracle's `Kp` | the two-hole sweep; raw `K + C` |
| `Z = grad f` as a doubled-rank T3 with the point's legs; `K_Z θ̂` | `t3_fixed_environment(tv_to_t3(frame, g), ...)`; `t3_linalg.t3_inner_product_corewise_hessian[_from_sweep]` | the geometry's `tangential_curvature` |
| the model | `backend.optimization.fitting.LocalModel.hvp`, `curvature_hvp`; `fitting.local_model(..., hessian='exact')` | a covector, no Riesz map; `p` must be gauged (below) |
| corewise exact | `GN + K_{AᵀMr}` | no lift and no gradient term: the plain Hessian of `f ∘ Φ` |
| regularizer | `H_R p = λp` (the lowered `p`, on gauged coordinates) | already exact (`X` lies in its own tangent space); the curvature uses the **misfit** gradient only |

**Where the metric enters.** Only in `grad f`, the Riesz image of `df` at an orthonormal frame. `𝒥ᵀM𝒥`, `K_c` and the lift need no
metric, and the result is a covector. Away from a critical point a choice is unavoidable: two curves with the velocity `p` can
differ in acceleration by a tangent vector `t`, and then the second derivative of `f` by `df(t)`. Removing the tangent part of `df` makes
every lift of `p` give one number, and another metric gives another number. The lift's formulas ask for an orthonormal frame; that is a limitation.

The curvature part of `LocalModel.hvp` (with `_curvature_from`) is four calls, each a member of the
geometry or `fit_variables`: `θ̂ = geom.lift(frame, p, data)`; one `bfit.fit_variables(..., ('JtJp', 'Kp'),
core_directions=θ̂)`, shared with the Gauss-Newton product; `k = Kp − geom.tangential_curvature(frame, θ̂,
data)` (`None` on corewise); and `y = geom.lift_transpose(frame, k, data)`. Everything specific to T3s is
behind those members, so `backend/optimization/optimizers.py` imports no T3 module. A change that needs
T3 knowledge in the optimizer probably belongs in the geometry.

**The exact product needs gauged coordinates.** The Gauss-Newton term reads only the vector (`𝒥 p` is the
same for every representative of `p`). The curvature term reads `p` through the lift, and there the coordinates
matter on the shared manifold: adding a gauge direction to a tied `p` moves `Lᵀ K_N L p`, as a covector, by 2 to 4
per cent (the tied lift reads the Tucker coordinates). On the unshared manifold it does not, up to the damping: at
`curvature_damping = 0` the covector moves by 5e-15, at the default `1e-6` by about 1e-9 (a vertical lifted
direction has zero normal curvature, `K_N L p_vert = 0`; the damped lift is not exactly the undamped one). So every
member of the model that takes a vector requires gauged coordinates (tied on a shared geometry). Newton-CG's iterates
are gauged, being Riesz images; the frontend model gauges a tangent before handing it down.

## The lift and its one-sided exactness

The lift turns gauged frame coordinates into raw core directions of the base point, so that a corewise
second derivative can act on a tangent direction. It is a pseudo-inverse, exact on one side:
`tv_to_dense(t3_corewise_frame(fv_point_cores(frame, centers)), L v) == tv_to_dense(frame, v)` for every tangent `v`, at zero
damping, on every frame `t3_orthogonal_representations` builds, minimal or not. On a Tucker-slack frame
`S_iᵀ` is wide and on a TT-slack frame `T_i` is tall, and the pinv is still an exact one-sided inverse
there (6e-15 and 9e-16). Only a hand-built frame with a wide `T_i` would give a least-squares lift; the
library never builds one, so this is a caveat. The last TT slot passes through undamped. The same factors
serve both directions, so `Lᵀ_ε K L_ε` is symmetric for every `ε`.

```python
>>> import numpy as np
>>> import t3toolbox.tucker_tensor_train as t3
>>> import t3toolbox.backend.algebra.fv_conversions as fvc
>>> import t3toolbox.backend.algebra.fv_operations as fvo
>>> import t3toolbox.backend.algebra.tv_operations as tvo
>>> np.random.seed(0)
>>> x = t3.TuckerTensorTrain.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1))
>>> frame, centers = fvc.t3_orthogonal_representations(x.data)
>>> v = tvo.tv_orthogonal_gauge_projection(frame, fvo.fv_coordinates_randn(fvo.fv_coordinate_shapes(frame), ()))
>>> lift = fvo.fv_lift_factors(frame, centers, 0.0)        # undamped
>>> theta_hat = tvo.tv_corewise_lift(frame, v, lift)       # raw directions of the point's cores
>>> a = tvo.tv_to_dense(fvc.t3_corewise_frame(fvo.fv_point_cores(frame, centers)), theta_hat)
>>> b = tvo.tv_to_dense(frame, v)
>>> bool(np.linalg.norm(a - b) < 1e-12 * np.linalg.norm(b))     # the lift represents the tangent
True

```

**The damping is a solver parameter, not a geometry field**: it changes how the solver proceeds, not
the set optimized over ([`parameters_not_closures.md`](parameters_not_closures.md#where-a-value-goes)).
It reaches the computation only through the traced leaf `LiftFactors.eps`, so a new damping does not
recompile. The default `1e-6` is `DEFAULT_CURVATURE_DAMPING` in `backend/optimization/geometry.py`, which
resolves `None`. At a zero-padded warm start the new singular values are roundoff (about 1e-17); the
relative clip zeroes them, which is why restarts need no special case (the trust region bounds the rest).

## The two-hole sweep

`K_c θ̂` is the directional derivative of the corewise transpose. The one-hole sweep leaves one core
out and contracts everything else; its derivative along `θ̂` leaves one core out and replaces one other
core by its direction: two holes. The curvature variables are the product rule applied to the
Gauss-Newton recurrences, written as rows of the sampling engine's declared graph (the `*_dot` rows of
`backend/sampling/sampling_variables.py`). Autodiff and the T3-SVD serve only as test oracles
([`deferred_and_rejected.md`](deferred_and_rejected.md) says why autodiff is not the shipped route).

**Jets.** Every edge quantity is multilinear in the cores and the sample vectors. The core direction is
an index independent of the jet's, truncated at first order, so Leibniz needs no binomials:
`(fgh)˙ = ḟgh + fġh + fgḣ`. In the graph the dotted rows carry the direction stack `K` and the plain rows
do not (the `carries_K` column), so no plain variable is broadcast over `K`. Jet products go through
`jet_contract`, which never forms a binomial tensor.

**The T/S transforms.** At the manifold frame, the corewise sweep and adjoint state are cheap transforms
of the manifold ones (`ν_c = Tν`, `η_c = Sη`, `σ̃_c = Tσ̃`, `dx̃i_c = S dx̃i`, apply's `σ̂_c = Tσ̂`; to
≤ 9.5e-16). At the corewise frame they are not (`ν_c = Tν` is off by 6.2). The library recomputes
instead, reusing the model's held variables (`held=`); a variant that stores the transforms is in
[`deferred_and_rejected.md`](deferred_and_rejected.md).

**The T3-to-T3 term.** `K_{grad f}` is the same second derivative for `θ ↦ ⟨Z, Φ(θ)⟩` at the misfit
gradient `Z` (a doubled-rank T3 with the point's legs: `tv_to_t3`, then `t3_fixed_environment`): the
ungauged kernel `t3_inner_product_corewise_transpose` (which `tv_project_t3_onto_tangent_space`
gauges), its precomputed sweep, and the two-hole through the dotted zippers `tt_zipper_tangent_*`.
Its cost does not depend on the number of samples.

## Model-level rules

**The misfit gradient is computed once.** Exact mode costs no second transpose: `local_model` computes the
covector `g = 𝒥ᵀMr` once and stores it in `CurvatureState.misfit_gradient`; `LocalModel.gradient` (plus `g_R`)
reads it, and the geometry's `curvature_precompute` is given its Riesz image. So an exact model's gradient is the
Gauss-Newton one, and the overhead per Newton step is the `Z` build, one T3-to-T3 sweep and
`2d − 1` small SVDs (the lift's `d` Tucker and `d − 1` bond pseudo-inverses).

**The companion pytrees.** `LiftFactors`, `ManifoldCurvatureData` and `CurvatureState` are registered
pytrees (each under `if jax_available:` in its defining module) whose flatten runs `partition_static`:
arrays are leaves; masks, shape integers and Python bools go into a value-hashed `StaticSkeleton` aux. One
registration serves both layers (the backend `LocalModel` and the frontend model carry the companion as a
child), so a rebuilt exact model, a new frame or a new damping is one jit cache key, and a uniform
companion's host masks are never traced. The mode is derived, never stored (`is_exact` is
`curvature is not None`); the term is present when `geometry_data is not None`.

**The Gauss-Newton view** (`hessian='switch'`). In the switch's Gauss-Newton phase each point is built
once, in exact mode, and CG, the step control and the history row get `_gauss_newton_view(lm)`, which is
`dc.replace(lm, curvature=None)`. Frame, centers, held, `f`, companion and regularizer are shared, so its
`hvp`, `quadratic`, `gn_quadratic` and `retract` are a Gauss-Newton model's, and since the
mode is derived from `curvature`, so is its pytree structure.

- **One build, one transpose.** The loop reads `g` from the exact build
  (`CurvatureState.misfit_gradient`), never from the view, whose `gradient` would query the misfit
  gradient again.
- **Two CG programs per structure.** Under `use_jit` the Gauss-Newton phase reuses a pure Gauss-Newton
  run's compiled `_cg_core` and the exact phase adds one (measured: two on a cold run that switches, none
  on a repeat, none for a `switch_tau=0` run after a Gauss-Newton trust-region run).
- **The tracking product** is the exact build's `curvature_quadratic(p)`, the term alone, reported as
  `switch_pKp` and never added to the row's `pHp`. So the display's `κ = pKp / (pHp − pKp)`, which
  assumes `pHp` contains `pKp`, is unaffected. The host loop calls the build and the product as it calls
  exact mode's build and `pᵀHp`: under `use_jit` each is a compiled program of its own.

### Masking from the frame (uniform)

On a uniform supercore, a direction's padding multiplies into real slots in the second derivative, so
the masks decide the answer: an unmasked `θ̂` corrupts the real block by 2.6e3, against 5.5e-17 masked.
The point in the uniform curvature data has the cores `ufv_point_cores(frame, centers)` and the masks `ufv_point_cores_masks`: the **frame's** down and left
masks (the right mask at bond `d`), not the point's own, which are a strict superset at TT slack, and `θ`, `θ̂`
and the result are masked with them, by the geometry (`curvature_precompute`, `tangential_curvature`): the `ut3_inner_product_corewise_*`
functions take no masks. The
uniform lift factors clip each block at its real dimensions; padded singular values are exactly 0.

### Flat slots

The curvature term is the second fundamental form of the representable set. A slot at maximal rank
(Tucker rank = mode size, or a TT rank = the product of its neighbours) puts no constraint on its
matricization (a Tucker slot) or unfolding (a TT slot), so the set is locally open in that slot's
directions and the term has no component there. At `d = 1` every slot is maximal at once (the set is open
in `ℝ^N`). The formula needs no special case: the filtered pinvs and the two-hole sum give `Lᵀ K_N L = 0`
numerically, and a test checks this. The manifold geometry's `curvature_precompute` returns `None` at
`d = 1` only to save the cost.

## The canonical zero-point frame (the default Newton reference)

The default Newton reference (`g0_reference='zero'` on the manifolds) is `‖Π𝒥ᵀ(−ω²y)‖` (`Π` the Riesz map) at the zero
tensor of `x0`'s ranks. At `X = 0` every orthonormal completion is a valid frame, and the gradient norm
depends on the choice, so the library fixes one: `fv_zero_point_frame(frame, groups, seed=ZERO_FRAME_SEED)`.
Per sharing group `g` (a singleton is its own group), with `k_g` its first mode index:

```
G   = np.random.RandomState([seed, k_g]).standard_normal((n_g, N_g))
Q, R = np.linalg.qr(G.T)
D_g = (Q * sign(diag(R))).T                  # replicated over the group's modes
```

and identity-prefix TT cores (the end cores `L[d−1]`, `R[0]` unit cores, as the orthogonal representation gives
the zero tensor). Three properties hold by construction:

- **Rank independence.** Each group draws from its own keyed stream, so a factor never depends on
  another mode's rank or size.
- **Nesting.** QR column `j` depends only on draw rows `≤ j`, so level `r`'s factor is exactly the
  leading-row prefix of level `r + 1`'s: the references along a continuation ladder are taken on nested
  subspaces.
- **Layer independence.** The uniform twin `ufv_zero_point_frame` unpacks, builds the same real blocks
  and packs back (equal to ≤ 3.9e-16), so ragged and uniform runs share one reference. With a LAPACK
  completion per layer, the references differed by 0.56–1.93× and 6 of 16 ragged/uniform pairs drifted
  (O2 pairs off by 5.2e-4 and 3.9e-3); with one reference, 0 of 16, and the 44 O2 pairs agree to 3.5e-12.

```python
>>> def zero_frame(tucker_ranks, tt_ranks):
...     f = fvc.t3_orthogonal_representations(t3.TuckerTensorTrain.randn((6, 7, 8), tucker_ranks, tt_ranks).data)[0]
...     return fvo.fv_zero_point_frame(f)
>>> lo, hi = zero_frame((3, 2, 2), (1, 2, 2, 1)), zero_frame((4, 2, 3), (1, 3, 3, 1))
>>> lo[0][0].shape, hi[0][0].shape
((3, 6), (4, 6))
>>> bool(np.array_equal(hi[0][0][:3], lo[0][0]))     # nested: rank 3 is the prefix of rank 4
True
>>> bool(np.array_equal(hi[0][1], lo[0][1]))         # rank-independent: mode 1 unchanged by modes 0 and 2
True
>>> bool(np.isclose(np.linalg.norm(t3.TuckerTensorTrain(lo[0], lo[2]).to_dense()), 1.0))   # the left chain: a unit tensor
True

```

**Why Haar, and only for `D`.** The Tucker factor is the only part of the frame that meets the data. A
coordinate-aligned completion (LAPACK's of a zero core, or an identity prefix) gives a reference of
**exactly 0** whenever the data have no energy on the leading coordinates; a Haar draw does not (seeds
0–5 gave 9.5–24 on such data). The TT cores act on rank indices, which carry no orientation of the data,
so identity prefixes are exact and simple.

The reference is therefore a convention: a deterministic scale of the data gradient at these ranks,
good to an O(1) factor (another seed, or a rotation of the problem, moved it by up to about 1.7×), which
is harmless for a relative stop. `RandomState`'s legacy stream is frozen (NEP 19), so `G` is
the same across numpy versions; the QR is reproducible to about 1e-15 across BLAS builds.

The corewise geometries have no zero-point frame: the zero cores are a critical point, so the reference
would be exactly 0, so their `zero_base_point` returns `None` and their default is the warm start. Alternatives considered: [`deferred_and_rejected.md`](deferred_and_rejected.md).

## Shared factors

The shared set is the tied parametrization `Φ(Tθ)` (`T` copies each group's factor to its modes), so
its Hessian is the same formula through a **tied lift** (`sharing.fv_tied_lift_factors`). Each group's
coordinates lift to one raw factor direction, `Ḃ_g = M_g^{+ε}[V_{i₁}; …]`, against the stacked-`S` SVD
the tied projection already uses (the two share `_tied_filtered_solve`); the transpose
sums the group's copies; and the normal part is taken against the **tied** misfit gradient. A per-mode
lift represents the same tangent but not a tied direction. The two coincide exactly when every `S_iᵀ` is
square, so the tests use **group-ceiling** structures (a group rank above some member's own ceiling
`rL·rR`), where the per-mode lift is off by 5.6–19 in the quadratic form.

- **`s_g` replaces the group modes' own spectra.** The tied lift inverts `M_g`, never a group mode's
  `S_iᵀ`, so `lift_sigma_min` is the minimum of the bond spectra, the untied modes' Tucker spectra and
  each group's `s_g`. A group mode's own spectrum can be tiny at a perfectly regular shared point (a mode
  barely using a basis row that another member uses fully).
- **Zero-padded warm starts.** The new `s_g` levels are zero and filter to exactly 0: the gated tied
  channel gets no curvature, as it gets no first-order motion, and the TT coordinates carry the way out.
  The group part of the lift stays exact there (a tied tangent's group coordinates lie in the range of
  `M_g`; 8.8e-16).
- **The uniform padded `s_g` mask**: [`sharing_internals.md`](sharing_internals.md#the-uniform-mirror).
- **The shared corewise geometry** needs no lift: its exact Hessian on a tied direction is the plain one; its
  Riesz map, a per-group mean, turns the result into a tied direction. The shared retraction's second order is measured
  (O(h²) finite differences), not proven; the [proof for the unshared one](../retraction_order.md) does not carry over.

## The gauge check of a difference

`MANIFOLD.norm` and `inner` gauge their operands first, on both layers, and check nothing of it. So
the finite-difference check of a Hessian, `M.norm(H_fd − hessian(p))`, needs no tolerance on the gauge:
the operands agree to 1e-8 and each carries a gauge violation of 1e-16 relative, so their difference
is gauged only to 1e-8 of itself, and its norm is right all the same. The tangents hold no scale of
their operands. The backend `tv_gauge_residual(frame, coordinates, scale=None)` and `utv_gauge_residual`
take one explicitly.

## The trust region (Steihaug–Toint)

One CG body serves both step controls: its state carries `radius` and `boundary`, and with
`radius = inf` it is plain CG on the sandwiched system `Π H Π p = −Π g`
([`fitting_internals.md`](fitting_internals.md#the-newton-system-and-its-solver)). Steihaug stops on the boundary at
nonpositive curvature or when the next iterate would leave the region; a boundary stop is not a
truncation (`cg_truncated` excludes it).

Each row makes one trial `retract(p)`, accepted when `ρ > 0.1`. The radius rules and constants (0.1,
0.25, 0.75; `¼‖p‖`; `2Δ`; `Δ_max = 10⁴Δ0`; `Δ0` 1.1 times the Gauss-Newton Cauchy length
`‖g‖³/⟨g, H_GN g⟩`) are the module constants `_TR_*` in `backend/optimization/optimizers.py`. `‖g‖` is the norm of the gradient's Riesz
image, and the descent guard steps along `−riesz(g)`. A descent-guard step with scale < 1
counts as a boundary step for the `2Δ` rule. `pHp` is `gn_quadratic(Π p) + curvature_quadratic(Π p)` with one
two-hole (`== lm.quadratic(Π p)`), the step's form read at its projection as CG's products are.

The floors are checked only after a rejection (an accepted step never stops the run). First
`objective_floor`, when `|pred| ≤ 10·res`, where `res = _objective_resolution(lm, ρ)` is the fit's
`f_resolution`, `ε(‖y‖_M‖r‖_M + |f|)` for least squares, plus `ε|ρ|`, with `ε` read off the dtype of `f`.
Then `trust_region_floor`, when `Δ < 10⁻¹²·Δ0`. The switch's rounding gate reads the same resolution, at a
hundred times this floor.

A rejected trial keeps `x` and its local model. Each row describes `x` before its step, so the row after a
rejection is at the same point and reuses the rejected row's error tables. The display reuses them only
when that row was rejected **and** `info.lm is` its model, so a callback shared across continuation
levels never prints a stale table.

## Testing

The tests that guard this code are `tests/backend/test_curvature.py`,
`tests/backend/test_uniform_curvature.py`, the exact oracle sweep `tests/oracle_sweeps/sweep_exact.py`
and the dispatch tests. Their reference values come from four oracles that share no code with the
two-hole:

| Oracle | Where | Checks |
|---|---|---|
| the block sum: embed `(θ, θ̂)` in a doubled-rank train `Y` whose `i`-th diagonal block carries `θ̂_i`, run the one-hole corewise transpose at `Y`, read back the blocks | `tests/backend/_curvature_oracles.py` | each two-hole, exactly; a central finite difference of the one-hole agrees to its resolution |
| `jax.jvp` of the shipped corewise transpose along `θ̂` | `tests/test_dispatch.py`, `TestCurvatureJvpOracle` | each two-hole, float64, 1e-12 |
| the extrinsic Weingarten form through the parametrization's exact Jacobians, dense | `tests/oracle_sweeps/sweep_exact.py` | the whole Hessian, every kind × geometry × representation × sharing |
| a finite difference along the retraction | `test_curvature.py` | `⟨p, Hp⟩` |

Facts worth knowing before writing a test here:

- **A finite difference needs a step scaled with the smallest lift singular value.** Near a small bond
  σ (1e-2 to 1e-4) the exact Hessian matches FD to 5–6 digits, but the quadratic model is valid only on a
  radius of about σ, and the Hessian is indefinite there. `_fd_step` in `test_curvature.py` takes
  `h = 0.05·min(σ_min, 1)`.
- **Float32 cancellation in the curvature term is benign** (measured).
- **A step's `ρ` is meaningful only above the resolution.** Every step with `|pred| > 10³·res` had
  `|1 − ρ| ≤ 10⁻³`; the rate test uses this as its step criterion.
- **The trust-region floors**: both degenerate cases end in `objective_floor`, and a test checks it.
- **The rates, the seeded convergence counts and the cost measurements** are in
  [`verification_records.md`](verification_records.md#the-exact-riemannian-hessian-202630), with what an
  `apply_derivatives` rate test would need (a start drawn by predicate: one seed was genuinely indefinite).
