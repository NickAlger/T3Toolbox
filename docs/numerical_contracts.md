# Numerical contracts: what safe mode checks

The library's ambient **safety mode** (see the user guide's "Safe and unsafe mode") checks genuine
numerical **preconditions** and skips them under `safety.unsafe()` or a jax trace. This page is the
op-by-op reference: which operations check what, which properties are only *caveats*, and the
settled answer to "which operations need minimal ranks" (none — a reference result that does not
exist in the literature).

## The classification rule

- **Precondition** — the operation is *undefined or numerically wrong* without the property.
  **Safe mode checks it** and raises; unsafe mode / under-jit skips the check.
- **Caveat** — the operation is *valid and correct as computed*; the property only governs *what
  the result means* (e.g. "this coordinate inner product equals Hilbert–Schmidt"). **Never
  enforced** — enforcing it would reject legitimate use.

Some preconditions are read from shapes and not from the numbers; those raise in every mode. The one to know is
that a tensor projected onto a tangent space needs boundary legs of the sizes of the frame's
([boundary legs](boundary_legs.md#the-metric-counts-the-legs-in)). Why each function asks
for what it does, in one screen: [the tiers of the library](tiers_and_preconditions.md).

The classic example: orthogonality/gaugedness is a **caveat** for a raw coordinate inner product
(it is valid on any frame; the properties only make it *equal HS*) — which is why the semantic
`inner`/`norm` live on the `MANIFOLD` geometry (which gauges its operands, with orthogonality its
precondition) while `T3Tangent.coordinate_dot`/`coordinate_norm` are the raw coordinate ops (no HS
claim, no check).

## Equality is explicit

`==` is intentionally **not defined** on the runtime classes (`TuckerTensorTrain`, weights, frames,
coordinates, tangents, and their uniform twins): it raises a TypeError directing you to say which
equality you mean (`x == x` is True by identity; the classes are unhashable -- key caches by
`id(obj)` and keep the object alive). The reason is honesty, not laziness: the arithmetic operators
act on the represented tensors, but exact mathematical equality is not a well-posed floating-point
predicate for an implicit representation (two representations of the same tensor differ in the last
ulp), and a tolerance inside `==` would not be an equivalence relation. The named checks are:

- **`a.allclose(b, rtol=, atol=)`** -- numerical equality of what the objects *represent*, per
  stack element (reduce with `.all()`), via `‖a − b‖ ≤ atol + rtol·max(‖a‖, ‖b‖)` with the
  difference formed in the representation and its norm taken through orthogonalization (stable
  exactly when `a ≈ b`). For trains this is gauge- and padding-invariant tensor equality; for
  a `T3Frame` or `UT3Frame` it compares the cores (a base point's frame and centers) -- the
  same-FRAME / same-tangent-space question is `safety.frames_equal`; for tangents it checks the
  same-frame precondition first and compares the vectors (gauged first); for a `T3Cotangent`, the
  Riesz images. Default
  `rtol` is the ambient tolerance for the arrays' precision (`safety.comparison_rtol`).
- **`a.corewise_equal(b)`** (trains and weights, ragged and uniform; on frames, base points, tangents and
  cotangents of either layer, compare `.data` with `corewise.corewise_equal`) -- bitwise
  equality of the stored representation (shape, masks, and
  cores exactly; `False` on any mismatch, never raises). A uniform object's cores are compared on
  their real slots only: the padding is don't-care, so junk there does not count. To
  compare the padding too: `corewise.corewise_equal(a.supercores, b.supercores)`.

Value-based `hash`/`eq` exists exactly where jit requires it: the aux_data family (mask holders,
geometries, sampling kinds), whose equality decides compiled-program reuse
(`backend.base.common.ExplicitEquality` records the rule).

## The numerical properties and their checkers

| property | meaning | checker |
|---|---|---|
| **same-frame** (`FRAMES`) | two tangents share one tangent space — their frames are *numerically equal*: `‖A − B‖ ≤ rtol · max(‖A‖, ‖B‖)` for each core of each stack element (`safety.frames_equal`, with an object-identity fast path; a jit round-trip of the same frame passes) | built into the checked ops |
| **orthogonal** (`ORTH`) | the frame is orthonormal (D/U/L/R conditions) | `T3Frame.is_orthogonal(atol)` |
| **gauged** (`GAUGE`) | the coordinates satisfy the gauge conditions (47)–(48), relative to the tangent's own norm ([below](#the-gauge-check-relative-to-the-own-norm)) | `T3Tangent.is_gauged(atol)` |
| **minimal rank** | no stored rank is redundant | `has_minimal_ranks` (structural) / `has_numerically_minimal_ranks` (numerical) — **diagnostic only, never enforced** (see the verdict below) |
| **tied factors** (`TIED`) | the Tucker factors are numerically equal within each sharing group ([`sharing.md`](sharing.md)) | `has_shared_tucker_factors(sharing, rtol)` (ragged and uniform; the residual is `backend.algebra.sharing.tucker_sharing_residual` / `ut3_sharing_residual`) |

Checkers are **per stack element** (they return a verdict of shape `stack_shape`); a safe-mode
precondition requires **all** elements to pass. The checks are cheap in loops: the underlying
residual (`T3Frame.orthogonality_residual`) is cached on the frozen frame, so a fixed frame reused
across an inner loop is contracted once. The tolerance
follows the precision of the numbers: `rtol_single`, looser, when any operand has an array in float32 (jax's default),
else `rtol_double`.

### The gauge check: relative to the own norm

The gauge residual is **relative** — the gauge grams `D Vᵀ`, `Lᵀ H` over the tangent's own coordinate
norm — so a correctly gauged tangent passes at any magnitude and a tiny ungauged one fails. Nothing
in the frontend requires gauged coordinates: `MANIFOLD.inner` and `MANIFOLD.norm` gauge their
operands first. So the near-cancelling difference of two gauged tangents, `a − b` when they agree to
`1e-8` (the finite-difference check of a Hessian), which is gauged to `1e-16` of its operands but only
to `1e-8` of itself, has the right norm in safe mode. (The backend `tv_gauge_residual(frame, coordinates, scale=...)` takes a scale explicitly.)

```python
>>> import numpy as np
>>> import t3toolbox.tucker_tensor_train as t3
>>> import t3toolbox.manifold as t3m
>>> import t3toolbox.fitting as fitting
>>> import t3toolbox.backend.algebra.tv_operations as tvo
>>> M = t3m.MANIFOLD
>>> np.random.seed(0)
>>> shape, ranks = (4, 5, 6), ((2, 2, 2), (1, 2, 2, 1))
>>> ww, pp = [np.random.randn(20, N) for N in shape], [np.random.randn(20, N) for N in shape]
>>> derivatives = lambda t: fitting.probe_taylor_to_derivatives((1,), t.probe(fitting.affine_jet(ww, pp), (1,)))
>>> y = derivatives(t3.TuckerTensorTrain.randn(shape, *ranks))
>>> taylor_y, taylor_block, _ = fitting.prepare_probe_derivative_data((1,), y)       # Taylor coefficients
>>> batch = fitting.ProbeBatch((1,), fitting.affine_jet(ww, pp), taylor_y, block_weight=taylor_block)
>>> def model_at(x, hessian='gauss_newton'):
...     return fitting.local_model(M, batch, x, hessian=hessian)
>>> x0 = M.base_point(t3.TuckerTensorTrain.randn(shape, *ranks))
>>> model = fitting.local_model(M, batch, x0.to_t3(), hessian='exact', base_point=x0)
>>> p = M.randn(model.frame)
>>> p = p / float(M.norm(p))
>>> grad_at = lambda t: M.transport(M.riesz(model_at(M.retract(x0, p * t)).gradient), model.frame)
>>> h = 1e-5
>>> H_fd = (grad_at(h) - grad_at(-h)) / (2 * h)     # central difference of the Riemannian gradient
>>> Hp = M.riesz(model.hessian(p))                   # the covector H p, as the vector that represents it
>>> print(bool(M.norm(H_fd - Hp) < 1e-6 * M.norm(Hp)))   # the near-cancelling difference, in safe mode
True
>>> diff = H_fd - Hp
>>> print(bool(tvo.tv_gauge_residual(model.frame.data, diff.coordinates) > 1e-9))   # vs its own tiny norm
True
>>> print(bool(np.isclose(M.norm(diff), np.linalg.norm(diff.to_dense()))))          # the tensor's norm
True

```

## What each surface checks in safe mode

`—` = no numerical precondition (structural checks — shapes, ranks, pair consistency — still apply
always, in both modes).

### `T3Tangent`

| op | precondition | caveat (never checked) |
|---|---|---|
| `+`, `−` | **FRAMES** | |
| `* scalar`, `__neg__`, `normalized()` | — | |
| `allclose(other)` | **FRAMES + ORTH** (it gauges both) | |
| `gauged()` | **ORTH** | |
| `coordinate_dot(other)` | **FRAMES** | "= HS iff orthogonal + gauged" (that claim belongs to `MANIFOLD.inner`) |
| `coordinate_norm()` | — (unary) | "= HS iff orthogonal + gauged" |
| `T3Cotangent.pair(v)` | **FRAMES + ORTH** (it gauges `v`) | |
| `to_dense`, `to_t3` | — | realization is gauge-invariant, valid on any frame |
| `probe`/`apply`/`entries`, and the transposes on `T3Frame` (which return a `T3Cotangent`) | — | bare `𝒥`/`𝒥ᵀ` — gauge-invariant on any frame; the Riesz map `Π` is the geometry's, applied separately |
| `to_vector`/`from_vector`, `zeros`/`unit`/`zeros_like`, `reverse`, `sum_tangents` | — | |
| `stack_tangents` | **FRAMES** (all leaves) | |
| `stack_frame`, `unstack_*` | — | `stack_frame` deliberately stacks *different* bases |
| the checkers (`is_orthogonal`, `is_gauged`, `has_minimal_ranks`, …) | — | they *are* the checks; non-enforcing by design |

### The geometries (the semantic `inner`/`norm` live here)

| op | precondition | caveat |
|---|---|---|
| `MANIFOLD.inner(t1, t2)` | **FRAMES + ORTH** (it gauges both operands) | minimal (for *strict* HS exactness — see the verdict: not needed) |
| `MANIFOLD.norm(t)` | **ORTH** (unary — no FRAMES; it gauges) | minimal |
| `COREWISE.inner(t1, t2)` | — (the same core shapes, structural; Euclidean by design, no frame) | |
| `COREWISE.norm(t)` | — | |
| `MANIFOLD.riesz` (`Π`, on a covector) | **ORTH** | |
| `MANIFOLD.retract(x, v)` | **FRAMES** (`v` at `x`'s frame); it depends on the tensor `x + v` only, so any frame and gauge will do | minimal (strict rank preservation — without it, retract drops numerically-redundant rank) |
| `MANIFOLD.project_ambient(frame, grad)` | **ORTH** | — |
| `MANIFOLD.transport(v, new_frame)` | **ORTH** (the new frame) | — |
| `MANIFOLD.randn` | **ORTH** (via the Riesz map) | minimal (for a *true* Gaussian on `T_xM`) |
| `MANIFOLD.base_point`, `COREWISE.{base_point, randn, riesz, inner, norm, retract}` | — | `base_point` *produces* the orthonormal frame; the core space has no frame and no gauge |

### `t3svd(assume_orthogonal=True)`

The input is claimed to be right-orthogonal (`is_right_orthogonal`), so that the orthogonalization can be
skipped. Safe mode checks the claim, on both layers: on another input the truncation is poor and the
singular values are not the tensor's.

### `t3_orthogonal_representations(already_left_orthogonal=True)`

The input is claimed to be left-orthogonal (`is_left_orthogonal`), as `t3svd` returns, so that the left sweep can be
skipped. Safe mode checks the claim, on both layers: on another input the frame is not orthonormal.

### The shared (SF-T3) surface

The sharing partition itself is structural (validated always: lengths, hashable labels, equal mode
sizes and Tucker ranks within groups). The numerical precondition is **TIED** — grouped operations
assume the factors are already tied (they pick ONE basis per group; running them on untied input
would silently discard the differences), so safe mode checks it at the entry points:

| op | precondition | caveat (never checked) |
|---|---|---|
| `t3svd(sharing=…)`, `rank_adjustment_sweep(…, sharing=…)` (ragged and uniform); `resize(…, sharing=…)` (ragged) | **TIED** | |
| `continuation_ranks(sharing=…)` | **TIED** (via its internal grouped `t3svd`) | |
| `shared(…)`: `transport(v, new_point)` | **TIED** (the new point's factors) + the base geometry's preconditions | |
| `shared(…).base_point(x)` | none: it *ties* an untied `x` itself (quasi-optimally on the manifold, by the group mean on the core space) | |
| `shared(MANIFOLD).retract(x, v)` | **ORTH + TIED factors + TIED tangent coordinates** (the embedding's solve would silently tied-project an untied tangent; `v` is gauged first, on both layers) | minimal (the base retract's rank-preservation caveat) |
| `shared(COREWISE).retract(x, v)` | **TIED factors + TIED vector** (both layers; in unsafe mode the result is the tied point nearest `x + v`) | |
| `shared(…)`: `riesz`, `project_ambient`, `randn`, `project_tied` | the base geometry's preconditions only (they *produce* tied output) | |
| `shared(…).inner` / `norm` | the base geometry's (sharing never reweights the metric) | |
| `x.share(sharing, …)` | — (it is how you *enter* the format; untied input is the point) | |
| **full shared rank** (`s_{g,min} > 0`) | **never enforced** — a zero-padded warm start sits *on* the lower-rank stratum by construction ([`sharing.md`](sharing.md)); the projection solve is a clipped pseudoinverse, well-defined there | diagnostic via the group spectrum |

### `fitting.LocalModel`

| op | precondition |
|---|---|
| `gradient`, `gn_hessian(p)`, `jacobian(p)`, `gn_quadratic(p)`, `evaluate(p)` | **FRAMES** — `p` must live at the model's frame (checked numerically, identity fast path). The frame's orthogonality is a construction invariant (`geometry.base_point(x)` produces it), not a per-op check. Any coordinates of `p` will do (the model gauges them); on a shared manifold geometry `p` must be a tangent of the shared manifold (**TIED tangent coordinates**, checked in safe mode). On a corewise geometry `p` is a core-space vector of the point's core shapes (structural), tied on a shared one (**TIED**, safe mode). |
| `hessian(p)`, `quadratic(p)`, `curvature_hessian(p)`, `curvature_quadratic(p)`, `retract(p)` | **FRAMES** (the same check). `curvature_*` on a Gauss-Newton model is a **structural** error, as is building an exact model from a kind without `corewise_hessian` or a geometry without the four exact-mode members. `retract` adds the geometry's own preconditions. |

### The exact Hessian (`hessian='exact'`)

No new enforced precondition: every new error is structural (an unknown `hessian` / `step_control` /
`g0_reference` string; an option where it would have no effect — `curvature_damping` with Gauss-Newton or
on a corewise geometry, `tr_radius0` with the line search, `on_line_search_failure='accept'` with the trust
region; a non-positive `g0norm_*`). What the result *means* carries caveats, never checked:

| caveat | what it says |
|---|---|
| exactness vs damping | The Hessian is exact at `curvature_damping=0` on a numerically full-rank point. The default damping `ε = 1e-6·‖X‖_HS` leaves directions with lift singular value `σ ≫ ε` exact and damps those with `σ ≲ ε` toward Gauss-Newton (a zero-padded warm start's new directions get no curvature at all). |
| non-minimal frames | On every frame `t3_orthogonal_representations` builds — minimal or with Tucker / TT slack — the lift is an exact one-sided inverse, so the Hessian is exact there. Only a hand-built frame whose bond factor is *wide* gives a least-squares lift. |
| shared factors | On a shared manifold the tied lift is exact where the group spectrum `s_g > 0`; a zero `s_g` level (a padded shared restart) gets no curvature. |
| flat slots | The curvature term has no component on a slot at maximal rank, and none at all at `d = 1` (the representable set is flat there); the formula gives zero by itself, and the manifold `d = 1` model skips the work. |
| `objective_floor` | A resolution limit, not a convergence certificate: the predicted change of a rejected trust-region step fell below the objective's floating-point resolution. |
| the retraction | The exact model's `quadratic(p)` is the objective's second derivative along the T3-SVD retraction because that retraction is of second order wherever no singular value is zero inside the minimal ranks, redundant ranks or not ([proof](retraction_order.md); on a shared manifold, measured O(h²) rather than proven). |

### The optimizers' relative stop

| op | precondition | caveat (never checked) |
|---|---|---|
| `newton_cg` / `gradient_descent` with the zero reference (`g0_reference='zero'`, the default on the manifold geometries) | — (an explicit `'zero'` on a geometry with no zero-point frame, a vanishing explicit `'zero'`, and a non-positive `g0norm_*` are **structural** errors) | the zero reference is a **convention**: the gradient norm at the zero tensor of `x0`'s ranks, evaluated at the canonical zero-point frame (seeded Haar Tucker factors) — a deterministic data-gradient scale at these ranks, **good to an O(1) factor** (another seed or a rotation of the problem moved it by up to ~1.7× in the measured cases), not an intrinsic quantity; harmless for a relative stop ([`fitting_and_optimization.md`](fitting_and_optimization.md) §5) |
| the cone reference (`augmented_start` from the zero tensor, its gradient norm passed as `g0norm_newton`) | — (a non-positive `g0norm_newton` is a **structural** error) | the cone reference is measured at the zero tensor on the frame aligned with the data gradient there: a fixed point of the loop reached from a hint-free start (in the measurements, a **local** maximum of the loop's merit, one of many); `max_passes=0` evaluates at the zero tensor's hint-free start, a different frame from `'zero'`'s, so the two references differ ([`aligned_augmented_frame.md`](aligned_augmented_frame.md#continuing-a-fit-at-higher-ranks)) |

### The padded and aligned frames

| op | precondition | contract |
|---|---|---|
| `T3BasePoint.augmented` / `UT3BasePoint.augmented`, `augmented_start`; `fv_aligned_augmented_frame` / `uniform.aligned_augmented_frame` / `ufv_aligned_augmented_frame` | **TIED** for `x_old` under sharing (safe mode). **The loops' old frame need not be orthonormal**: `fv_aligned_augmented_frame` and `uniform.aligned_augmented_frame` make it so themselves (`T3Frame.orthonormalized`), and under sharing its down cores are **TIED** (safe mode). So does the ragged loop of the backend, which has neither of the two limitations that follow. `ufv_aligned_augmented_frame` and the uniform loop of the backend need it orthonormal and tied, and do not check it. Structural: the target ranks contain the old structure; store by store; the old frame has boundary legs of size 1 (a limitation) and any ranks; the loops and `augmented_start` take no stack (a limitation) | `x_old` keeps its ranks. The old block of every store is `x_old`'s orthonormal frame; the completions are orthonormal and **orthogonal to the old block**; the frame represents `x_old` zero-padded. The loops return an orthonormal frame, and **the space of the old frame is contained in the space of the returned one**; in the old block is the old frame, orthonormalized, which is the frame itself, up to rounding, if it is orthonormal. A store whose content (or seed) has no information gives an **arbitrary valid completion** there (degenerate content). The hint-free start depends on the representation of `x_old`'s frame, slot signs included; the aligned output does not, to `tol` |
| `uniform.tangent_align_augmented` / `UT3Tangent.align_augmented` | the tangent's frame is an augmented frame of the given old ranks (structural), its old vectors with no part in the new slots beside them (not checked). It need not be orthonormal, nor its vectors independent, and under sharing its down cores are **TIED** (safe mode); for `UT3Tangent.align_augmented`, as for its loop, both are needed and not checked | one pass; the frame returned is orthonormal, and its space contains that of the old blocks; a store not in `update` is transported. Output ranks below the frame's truncate, and **no transport is allowed with truncation** (structural error) |
| `newton_cg(start_base_point=P)` | **ORTH** of its frame and **P represents `x0`** (safe mode; numerical); its structure is checked always (`require_frame_structure`: integers and held masks) | iteration 0's local model is built at `P` |

### Precondition-free surfaces

| surface | why |
|---|---|
| `TuckerTensorTrain.inner`/`norm` | **exact HS for any cores** (`use_orthogonalization` is a stability option, not a correctness requirement) |
| `TuckerTensorTrain` arithmetic, sampling, `t3svd` (without `assume_orthogonal`), `rank_adjustment_sweep`, `t3m`, conversions, constructors | exact for any cores; only structural checks |
| `corewise.*` | the raw coordinate layer; structural shape-match only |
| the backend sampling machinery (`probing`/`apply`/`entries` sweeps and transposes) | bare `𝒥`/`𝒥ᵀ` contractions, frame/gauge-agnostic |
| `t3_orthogonal_representations`, the `T3Frame`/`T3BasePoint`/`T3Tangent`/`T3Cotangent` constructors | structural validation always (both modes); the orthogonal representation *produces* an orthonormal frame |

## Minimal ranks: the settled verdict

Minimal rank splits into **structural** (`has_minimal_ranks` — ranks equal the structural minimum;
cheap integer arithmetic) and **numerical** (`has_numerically_minimal_ranks` — no stored rank
numerically redundant). Which operations actually *need* minimal ranks was settled empirically
(each op compared on a minimal vs a non-minimal *orthogonal* frame against the dense oracle):

| op | needs minimal? | evidence |
|---|---|---|
| `MANIFOLD.inner`/`norm` | **NO** | the gauged coordinate inner product equals the dense HS value *exactly* on a non-minimal orthonormal frame — **orthogonal + gauged suffices** |
| `manifold_dim` / `T3Frame.tangent_space_dimension` | **NO** | `manifold_dim` reduces the ranks to minimal ones first, and is the dimension at the frame of any T3. `tangent_space_dimension` counts the span of the tangents from the frame's own four families of ranks, for a frame whose cores have full rank, orthonormal ones for example ([proof](tangent_space_dimension.md)); at a frame whose ranks are those of no T3's frame it can be larger than the manifold's |
| `MANIFOLD.retract` | **caveat only** | on a *structurally* non-minimal frame it is still a retraction of second order ([proof](retraction_order.md)), and may *drop* redundant rank (desirable cleanup) — minimal buys only strict rank preservation. At a *numerically rank-deficient* frame (zero singular values inside the minimal ranks: a zero-padded `resize` warm start, `x + x`) it is **not** first-order accurate (the finite-difference ladder stays flat at ~1e-1); warm starts rely on the first Newton steps to leave that point, which they do |
| `MANIFOLD.randn` / `T3Tangent.gauged` | **NO** | correct on any orthonormal frame |
| `MANIFOLD.riesz` / `project_ambient` / `transport`, the gauge projections | **NO** | orthogonality suffices |

**Verdict: minimal rank is not a correctness precondition for any verified operation**, so it is
never checked — a minimal-rank gate would reject legitimate rank-redundant frames for no
correctness reason. It survives as the `retract` rank-preservation caveat and as the diagnostic
checkers. Naming rule: bare `minimal_ranks` means the structural notion; `numerically_minimal` means
the SVD-grade notion.

**Why excess rank is inert** (the mechanism, worth knowing before you reach for a rank check): a frame
carries *four* rank stores — `down`/`up` and `left`/`right` — and an over-ranked request is absorbed as
slack between them rather than breaking any single core's orthonormality. So an orthonormal frame need
not be minimal: `t3_orthogonal_representations` does not guarantee it, and neither does
`T3Frame.random_orthogonal`, which happily returns `down_ranks=(4,4,4)` with `up_ranks=(2,4,2)` if you
ask for a Tucker rank the TT bonds cannot support. Such a frame is exactly orthogonal and every tangent
operation on it is exact — the tangent space, its dimension, and the HS identities are unchanged. Full
derivation and the measured numbers: [`frame_variations.md`](frame_variations.md). Build from a
minimal-rank point only if you need retraction to *preserve* the rank tuple.

---

*For contributors, which property is a precondition and which a caveat, and why, is in
[`contributor/numerical_contract_catalog.md`](contributor/numerical_contract_catalog.md).*
