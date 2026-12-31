# Sharing internals

For someone changing the shared-Tucker-factor (SF-T3) code: the per-frame companion, the tied
projections, the grouped `t3svd`, the tied retraction, or their uniform twins. It gives the reasons for
the design and the measurements they rest on. The user account is [`../sharing.md`](../sharing.md); the
derivations are in [`../shared_t3_math.tex`](../shared_t3_math.tex). What sharing promises and
assumes numerically (grouped operations assume tied factors) is in
[`../numerical_contracts.md`](../numerical_contracts.md).

The implementation follows two papers: SF-Tucker (Peshekhonov, Arzhantsev & Rakhuba, "Training a Tucker
Model With Shared Factors: a Riemannian Optimization Approach", AISTATS 2024, PMLR 238,
[link](https://proceedings.mlr.press/v238/peshekhonov24a.html)) and SF-ETT (Molozhavenko & Rakhuba,
"Optimization on the extended tensor-train manifold with shared factors", Comput. Appl. Math.
45(6):221, 2026, [doi](https://doi.org/10.1007/s40314-025-03605-0)), whose Algorithm 1 and Theorem 5 are
implemented here for arbitrary partitions.

| If you are asking | Read |
|---|---|
| How is the companion `S_i` computed, and why not stored or re-SVD'd? | [The `S_i` machinery](#the-s_i-machinery-computed-by-zipper-on-demand) |
| Which projection does my geometry use? | [One principle, two formulas](#one-principle-two-formulas) |
| Why is full shared rank not checked? What happens at a restart? | [Warm starts](#warm-starts-zero-padded-which-tangent-channels-are-alive) |
| Where is the companion computed during a fit? | [The geometry's `precompute`](#the-geometrys-precompute) |
| What changes in the uniform layer, and how do I compare layers in a test? | [The uniform mirror](#the-uniform-mirror) |

## The `S_i` machinery: computed by zipper on demand

The tied tangent subspace at a shared point needs no basis: per group, `V_i = S_iᵀ Ḋ` for one common
gauged ambient `Ḋ`, where `S_i = W2_i U2_iᵀ` is the small factor the frame construction itself produces
(`backend/algebra/t3_orthogonalization.py`, the local `Cxi`; `S_i S_iᵀ = Γ_i` and `W2_i = S_i U2_i`
exactly). Three choices follow.

1. **Derived when needed, never stored.** The companion `SharedFrameData` is computed from a frame and
   the point's centers (`fv_shared_frame_data(frame, centers, groups)`), so frames stay minimal dataclasses.
2. **One contraction with the centers**, not a re-sweep or a re-SVD: `S_iᵀ = ⟨U_i, H_i⟩` with `H_i` the
   TT center the construction returns beside its frame, which pairs with the stored `U_i` exactly. Matrix
   products only, exact to roundoff. A re-SVD would face sign and degenerate-block hazards (symmetric
   tensors have repeated `Γ` eigenvalues), and a re-sweep reproduces the construction's signs only on the
   same arrays, not on a frame converted between layers. (A base point holds its centers, so the companion is built from it directly.)
3. **The companion holds a thin SVD of the stacked `M_g = concat_i(S_iᵀ)`, not a Cholesky or Gram
   factorization.** Squaring destroys the trailing spectrum in float32 (measured below). The SVD also
   solves the projection with sensitivity `κ_g` rather than the normal equations' `κ_g²`, and gives a
   clipped pseudoinverse that is well defined (minimum norm) at the rank-deficient points that
   zero-padded warm starts visit by construction.

| Claim | Measured |
|---|---|
| zipper recompute against the construction | ≤ 4.5e-15 (float64), ≤ 3.2e-7 (float32), flat in `d` and `κ_TT` |
| trailing level of the group spectrum, jax float32, `s_min/s_max ≈ 1e-4` | SVD 7.5e-5 against Gram-eigh 3.1e-1 (relative error) |
| tied post-pass against the dense orthogonal projection | 1.6e-13 |
| multi-group dimension formula against the dense tangent rank | 44 == 44 (the unshared reduction gives 42) |

## One principle, two formulas

Each geometry projects onto its own tied subspace, in its own metric, on its own coordinates.

- **Manifold** (gauged, `S`-absorbed coordinates, where the corewise metric is the Hilbert–Schmidt one):
  the tilted projection `Ḋ = M_g⁺ [V_{i₁}; …; V_{iₖ}]`, redistributed as `V_i ← S_iᵀ Ḋ`.
- **Corewise** (raw factor copies, Euclidean metric, additive retraction): the tied subspace is
  `{Ḃ_i all equal}`, and the projection is the plain per-group arithmetic mean.

Using either formula in the other geometry gives a wrong projection, and an adversarial test pins both
directions. In the strongest case the mean is not even defined: gauged manifold coordinates can differ in
shape across a group when the `nU_i` differ.

Means are computed in drift form, `ref + mean(differences)`, so an exactly tied group is a fixed
point; the plain `(ΣB_i)/k` already changes the last bit at `k = 3`.

## Grouped `t3svd`: why two-phase, and what it implies

A group's Tucker step cannot fire inside the interlaced sweep: the sweep's single moving center never
has all of a group's matricizations orthogonal at once. So the grouped `t3svd` follows the paper in two
phases: round the TT, collect all centers of that one rounded tensor, do all Tucker SVDs at once, then
re-orthogonalize to the left without loss. With `sharing=None` or all singletons it is the plain
interlaced sweep.

What this implies:

- Under truncation the two-phase treats even singleton modes differently from the interlaced sweep (all
  Tucker steps see one TT-rounded tensor); without truncation the two agree exactly. It also makes the
  reported spectra one consistent family, which the continuation's κ comparison wants.
- The group truncation error is **bounded** by the `s_g` tail, not equal to it: the tail is the sum of
  the single-mode projection errors, and equality holds only for singletons (measured 4.19e2 against a
  tail of 4.80e2).
- `share()` without caps is the lossless common-span rewrite; all rank selection happens in the grouped
  rounding.

## The tied retraction: an embedding, not a repair

The naive doubled factor `[D_g; V_i]` is not tied: the `V_i` differ across a group in value and, when
the `nU_i` differ, in shape, so nothing can be averaged afterwards. The shared retraction builds the
embedding tied (SF-ETT §5.2, generalized):

1. balance first: divide `x + v` by its size `s`, and each group's centers `H_i` by their size `c` (powers of 2), so that `Ḋ` comes
   out as `c Ḋ` and every block of the chain is about as large as the frame's cores. In a core whose blocks differ much in size, the
   truncation loses the smaller ones to rounding. The last TT core of the result is multiplied by `s`;
2. recover `Ḋ` per group by the companion's clipped solve, which is exact on tied coordinates (its
   residual doubles as the safe-mode check that the tangent is tied);
3. put `[D_g; Ḋ]` at every mode of the group, as one array, and rebuild the coordinate block at the down
   width `nD` (the `Ḋ` slot), zero-padding singleton blocks;
4. replace the up core `U_i` by the companion's center `H_i`; the identity "`S_i`-absorbed `U_i` = `H_i`"
   makes this an exact rewrite of each Tucker term;
5. truncate back to the frame's ranks with the grouped `t3svd`.

## Warm starts (zero-padded): which tangent channels are alive

Rank continuation warm-starts by zero-padding, which puts the iterate on the stratum of lower shared
rank. The new factor directions carry no core mass, the corresponding rows of every `S_i` vanish, and the
new levels of `s_g` are exactly zero. The tied Tucker channel then has no first-order motion in the new
directions (the clipped pinv returns zero there, correctly). The way out is the untied TT-coordinate
channel: first-order mass in the new Tucker slots, paired with the deterministically completed factor
columns. It was measured to activate the new directions within two Newton steps; `κ_g` is large for a
while after, and the clipped solve handles it.

So the code relies on two things:

- **The projection solve is a clipped pseudoinverse.** A plain inverse fails at every restart.
- **Full shared rank is a diagnostic, not a precondition.** Checking it would reject every restart.
  (Inflating the new slots by ε is a documented fallback only.)

The exact Hessian's tied lift (`fv_tied_lift_factors`) is the same solve with a damped filter
`f(s_g) = s_g/(s_g² + ε²)`, clipped. The new levels filter to exactly 0, so the gated channel gets no
curvature either, and the per-bond TT lift, the way out, is untouched. It has to be the tied solve, not a
per-mode one: where a group's rank exceeds a member's own ceiling, that member's `S_iᵀ` is wide, and its
minimum-norm per-mode lift represents the tangent but is not a tied direction, so the curvature would
miss the shared manifold's own second fundamental form
([`curvature_internals.md`](curvature_internals.md#shared-factors)).

The continuation loop needs a Newton reference other than the deflated gradient of the zero-padded
start ([`../rank_continuation.md`](../rank_continuation.md)). The default `g0_reference` is the zero
tensor of each level's group ranks at the canonical zero-point frame, with one Haar factor per group
(`fv_zero_point_frame`), so it is exactly tied and taken in the shared geometry
(`test_end_to_end_continuation_reaches_true_shared_ranks`).

## The geometry's `precompute`

Recomputing the companion in every projection is cheap for one full-batch call, but it would put `2d`
small SVDs on every CG matvec. So a backend geometry has a `precompute(frame, centers)` that returns the
companion (`None` when unshared), and `backend.optimization.fitting.local_model` calls it once per Newton step, like the
`held` of `fit_variables`, and passes it back to `riesz` and `retract` as `aux=`. It is a leaf of the backend
`LocalModel` (`geom_aux`): it holds arrays, so it is traced data, never jit aux.

Sharing itself is the `groups` field of the backend geometry, so shared and unshared run one code path
([`parameters_not_closures.md`](parameters_not_closures.md)). The frontend shared geometries
(`SharedManifoldGeometry`, `CorewiseGeometry` with a `sharing`) are compared and hashed by value over the
partition, so geometries rebuilt equal are one jit cache key and a shared fit compiles once.

The regularizer uses the stored companion too: `Regularizer.gradient`, `hessian` and `quadratic` take
`aux=`, and the models pass their companion through
([`precompute_and_caching.md`](precompute_and_caching.md)). Its base-point tangent has zero Tucker
coordinates, which are trivially tied, so `point_norm_sq` and `point_tangent` need no change.

## The uniform mirror

Most of the uniform tangent layer masks and then delegates: the ragged companion, post-pass and solve
functions are polymorphic (`'...'` einsums, mode-axis indexing, concatenation), so the uniform twins mask
where needed and call them on supercore slices. The grouped `ut3svd` is the two-phase in scan and
supercore form: a scan over the TT bonds only, the centers by the polymorphic right sweep, and per-group
SVDs on concatenations gathered statically (`supercore[group]` and concatenate, no segment sums; masks
multiply, nothing is sliced). Its sizes come from the grouped multi-pass recurrence
`compute_raw_sweep_ranks(sharing=)`, which a test pins equal to the ragged grouped output ranks over
randomized structures and caps.

**The uniform companion masks the frame's supercores first.** The stored padding slots hold the
construction's arbitrary orthonormal completions, and these must not contract against each other. Masked
first, the padded rows and columns of `S_iᵀ` are exact zeros, and the companion is exact for a frame
built by either layer or converted between them.

**The padded group spectrum `s_g`.** The batched SVD of the zero-bordered `M_g` leaves roundoff in the
padded rows of `U_M` (up to about 2e-15 against the real levels, in a 300-point survey), and does not
guarantee exact zeros at the padded levels of `s_g` (exactly 0 in all but 5 of 1362, the rest
≤ 3e-17·s_1). So the uniform tied lift (`ufv_tied_lift_factors`):

- zeroes its damped filter on the padded levels **by the masks**; the relative clip alone would keep a
  padded level lifted above it by junk (in the survey the roundoff stayed below 5 % of the clip);
- clips at the group's real dimensions, `eps·max(Σ_i nU_i, n_g)`, as the ragged solve does; a clip at the
  padded dimensions is higher and can drop a real level the ragged solve keeps;
- reads only the real levels for `lift_sigma_min`, which would otherwise report a padded 0 for every
  varying-rank stack.

A zero-padded warm start's new level is a real level: it filters to 0 by the clip, and it is what
`lift_sigma_min` reports.

**Comparing the layers in a test.** Each layer's frame construction chooses its own SVD sign gauge
(padding changes LAPACK's choices), so compare the represented dense tangents and points and the group
spectrum, which are invariant, never raw coordinates. A trajectory comparison needs a tied, nonzero,
shared-minimal start: a zero start has an arbitrary orthogonal completion in its frame, and a
non-minimal start is reduced (`uniform_minimal`) on the uniform path only, so both make the layers
diverge legitimately.

`uniform_minimal` is sharing-aware: the per-mode reduction would clip a group rank that the group
ceiling admits (`(4,4,2) → (2,4,2)` on the canonical test structure), untying the group.

## Smaller decisions

- **The checker is a method.** `has_shared_tucker_factors` follows `has_minimal_ranks`: a property of
  the T3 together with a specification, not of two objects (so the free-function pattern of the weights
  does not apply), and the uniform twin is a method too. The root exports only the geometry
  constructor `shared`; `x.share(…)` is the frontend of
  `t3_share_tucker_factors`.
- **Spectra in continuation are compared with `array_equal`.** The grouped `t3svd` assigns one `s_g`
  array per group, so unequal spectra at the modes of a group mean the input is not a shared spectrum
  family: it raises rather than averaging.
- **`t3_share_tucker_factors` lives in `backend/algebra/t3_svd.py`**, not `sharing.py`, because
  `t3_svd` imports `sharing`.
