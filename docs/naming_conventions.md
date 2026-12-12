# Naming conventions

How things are named in T3Toolbox, so you can predict a name you have never seen — and find the
function you want from the name alone. The conventions exist to help the reader; where a
convention would have hurt more than helped, we broke it deliberately, and the exceptions are
cataloged at the end. (What to know when *changing* names is in
[`contributor/naming_rules.md`](contributor/naming_rules.md).)

## The two layers

- **Frontend** (`t3toolbox/*.py`): thin object-oriented classes over frozen dataclasses.
  **Methods carry no family prefix — the class is the namespace** (`x.probe(...)`,
  `t.apply(...)`).
- **Backend** (`t3toolbox/backend/*/*.py`): stateless functions on raw `.data` tuples /
  supercores. **Public backend functions carry a family prefix** naming their primary operand's
  representation. Backend users import submodules explicitly
  (`from t3toolbox.backend.sampling import probing`); nothing is re-exported flat.

## The family prefix grammar

`[u]<family>_` — the **uniform** modifier precedes the family.

| Prefix | Operand | Example |
|---|---|---|
| `t3_` | ragged Tucker tensor train data `(tucker_cores, tt_cores)` | `t3_probe`, `t3_to_dense`, `t3_inner_product` |
| `ut3_` | uniform T3 data `(tucker_supercore, tt_supercore, shape, masks)` | `ut3_probe`, `ut3_squash_tails` |
| `tv_` | tangent vector: a `(frame, variations)` pair *treated as the sum of its terms* | `tv_apply`, `tv_retract`, `tv_to_t3` |
| `utv_` | uniform tangent vector | `utv_apply`, `utv_retract`, `utv_to_ut3` |
| `fv_` | frame / variations data as *indexed pieces* (coarse: frame-only and variations-only ops share it) | `fv_to_t3` (single indexed term), `fv_variations_zeros`, `fv_frame_reverse` |
| `ufv_` | uniform frame / variations | `ufv_apply_frame_masks`, `ufv_variations_reverse` |
| `tt_` | a bare TT core chain (no Tucker, no masks) | `tt_reverse`, `tt_squash_tails`, `tt_left_orthogonalize` |
| `dense_` | a dense (full) tensor operand | `dense_probe`, `dense_t3svd` |
| *(none)* | representation-agnostic infrastructure | `common`, `contractions`, `stacking`, `linalg`, `ranks`, `regularization`, `optimizer_display` |

The **weighted** layer has no prefix of its own: it names its operations inside the existing
families (`t3_absorb_weights` / `ut3_absorb_weights` / `fv_absorb_weights` / `ufv_absorb_weights`,
see below).

> **The fitting batch's weights are a different thing.** `LeastSquaresBatch`'s `block_weight` and
> `full_weight` scale the *measurements* ([`fitting_and_optimization.md`](fitting_and_optimization.md)
> §4.6). They have nothing to do with the weighted layer's edge weights, diagonal factors on a tensor's
> internal edges ([`weighting.md`](weighting.md)); the plural `weights` and the `*Weights` classes mean
> edge weights.

**Shared Tucker factors** work the same way —
`backend/algebra/sharing.py` is one module, but each function inside it carries the family prefix of the data
it operates on (`t3_sharing_residual`, `ut3_tucker_factors_shared`, `fv_shared_frame_data`,
`ufv_share_tucker_variations`). A *feature* is not a family.

What the prefix tells apart: `fv_to_t3(index, frame, variations)` materializes ONE indexed term
of the pair, while `tv_to_t3(frame, variations)` is the efficient SUM of all terms. Different
mathematics on the same data, told apart by the prefix alone.

## Polymorphism: two patterns

The backend serves the two layers in one of two ways.

- **One function for both layouts.** Some functions accept ragged **or** uniform operands and
  dispatch internally (`is_ndarray` on the input — a tuple of cores is ragged, one stacked supercore is
  uniform), under the unadorned ragged name with no `u`-twin. The `tt_` chain family is like this
  (`tt_reverse`, `tt_squash_tails`, `tt_left_orthogonalize` serve both layers — `utt_` is reserved but
  has no members). Next to such functions, a `u`-prefix signals **uniform-specific** logic (masks,
  supercore packing).
- **Typed twins over one engine.** The sampling functions come in pairs (`t3_probe` / `ut3_probe`,
  `t3_apply_corewise_transpose` / `ut3_apply_corewise_transpose`, …), each a named entry to the same
  sampling engine. Each refuses the other layout, with an error that names its twin.

## The backend's folders

The backend's modules are in five folders. A module imports only from its own folder and from the
folders before it in this table:

| Folder | Holds |
|---|---|
| `base` | supporting utilities: `common`, `contractions`, `linalg`, `corewise` |
| `algebra` | the tensor algebra: every module of the matrix in the next section, and `ranks`, `stacking`, `sharing`, `padded_frames`, `uniform_padded_frames` |
| `sampling` | sampling: `probing`, `apply`, `entries`, `ut3_sampling`, `utv_sampling`, their engine (`sampling_variables`, `sampling_steps`), and `jets`, `packing`, `data_preparation` |
| `optimization` | fitting and optimization: `geometry`, `optimizers`, `fitting`, `uniform_fitting`, `regularization`, `optimizer_display` |
| `reference` | dense definitions used as test oracles: `sampling_definitions` |

The folder is part of the import path and of nothing else: `t3_linalg` is
`t3toolbox.backend.algebra.t3_linalg`, and module and function names are as described below.

## The module map (family × operation kind)

Backend modules tile a matrix of (family) × (operation kind: constructors · conversions ·
operations · linalg · orthogonalization · svd · sampling · masking):

| | constructors | conversions | operations | linalg | orthogonalization | svd | masking |
|---|---|---|---|---|---|---|---|
| **t3** | `t3_constructors` | `t3_conversions` | `t3_operations` | `t3_linalg` | `t3_orthogonalization` | `t3_svd` | — |
| **ut3** | `ut3_constructors` | `ut3_conversions` | `ut3_operations` | `ut3_linalg` | `ut3_orthogonalization` | `ut3_svd` | `ut3_masking` |
| **tv / utv** | — | — | `tv_operations` / `utv_operations` | — | — | — | — |
| **fv / ufv** | — | `fv_conversions` / `ufv_conversions` | `fv_operations` / `ufv_operations` | — | — | — | `ufv_masking` |
| **tt** | — | — | `tt_operations` | — | `tt_orthogonalization` | — | — |

Outside the matrix: the unprefixed infrastructure (`common`, `contractions`, `stacking`,
`linalg`, `ranks`) and the fitting/optimization stack (`fitting`, `optimizers`,
`uniform_fitting`), which is organized by role, not by operand family.

**Sampling is the deliberate exception.** The *ragged* sampling modules are grouped by
**sampling kind**: `probing.py`, `apply.py`, `entries.py` each hold their kind's `t3_`, `tv_` and
`dense_` functions, with the transposes, tangents and Hessians. The *uniform* ones are grouped by
**object**: `ut3_sampling.py`, `utv_sampling.py`. Both are thin named entries to one engine
(`sampling_variables`, `sampling_steps`): each checks the layout and makes one call. The family axis
survives inside each file through the function prefixes (`t3_apply`, `tv_apply`, `dense_apply`, ...).

## Converters encode the operand type

Within the **uniform** classes, `t3`-flavored names mean "the ragged layer":
`UniformTuckerTensorTrain.from_t3(x, ...)` converts a *ragged* T3 to uniform, and
`UT3Frame.from_t3frame` / `UT3Tangent.to_t3tangent` are the cross-layer converters, while
`from_ut3`/`to_ut3` are same-layer. On the ragged classes there is no such ambiguity, so
`T3BasePoint.to_t3` and `T3Tangent.to_t3` are same-layer. The names carry the types.

Some frontend modules also export a **same-named function pair** with the backend: e.g.
`frame_variations_format.t3_orthogonal_representations` (returns a `T3BasePoint`) wraps `backend.algebra.fv_conversions.t3_orthogonal_representations` (returns raw data), and
likewise `ut3_orthogonal_representations`. Same name = same operation; the module tells you
which layer you are holding.

## Parameter names

- `x` — a T3's data; `xx` — a collection of them.
- `frame`/`variations` (frontend objects) vs `frame_data`/`variations_data` (raw tuples).
- `ww` — the input jets; `index` — entry indices.
- Batch blocks are single capital letters — `C` (frame stack), `W` (probe stack), `K` (tangent
  stack), frame-inner order `W+K+C` — and body locals encode their axis layout as a name suffix
  (`mu_WCa`, `C_aib`); see `docs/batching_and_stacking.md` and `docs/contributor/signature_style.md`.
- Frame store names are words (`down_*`, `up_*`, `left_*`, `right_*`); their letters `D`, `U`, `L`, `R` name them in
  `update`, diagrams and equations, and their widths are `nD`, `nU`, `rL`, `rR`
  ([Four rank stores](frame_variations.md#four-rank-stores--and-why-excess-rank-is-inert)).

## Semantic markers (load-bearing — you can trust them)

- **`corewise`** — coordinate-space math on the core arrays, never Hilbert–Schmidt / tensor
  space. `sum_stack` (true tensor sum; rank-growing) vs `sum_stack_corewise`
  (elementwise core sum; rank-preserving, NOT the tensor sum); `corewise_dot` /
  `utv_corewise_inner` (coordinate metric) vs `t3_inner_product` / `MANIFOLD.inner` (HS);
  `t3_corewise_randn` (iid core entries) vs `MANIFOLD.randn` (tangent-space Gaussian).
- **`numerically_`** — an SVD-grade numerical check, vs bare structural integer arithmetic
  (`has_minimal_ranks` vs `has_numerically_minimal_ranks`).
- **Checkers** — a non-enforcing predicate that reports a property, returning a verdict per stack
  element. Checkers never raise; safe mode raises at the *call site* that uses them. **The two tiers
  spell it differently, and that is deliberate:**
  - **Frontend: `is_` / `has_`, as a method or property on the object itself.** A checker asks a
    question *about that object*, so it belongs on it — `frame.is_orthogonal()`, `t.is_gauged()`,
    `x.has_shared_tucker_factors(sharing)`, `W.has_shared_tucker_weights(sharing)`. One that takes a
    tolerance or a spec argument is a **method**; a pure derived property (`has_minimal_ranks`) is a
    **property**.
  - **Backend: `<family>_<subject>_<predicate>`, adjective last.** The family prefix comes first
    (that is the whole grammar), so `t3_is_...` would read badly and bury the subject. Hence
    `t3_tucker_factors_shared`, `ut3_tucker_weights_shared`, `fv_weights_consistent`
    (`ranks.frame_has_minimal_ranks` is an exception). The paired *residual* — the continuous quantity the boolean
    thresholds — takes the same stem with `_residual` (`t3_sharing_residual`,
    `fv_tied_variations_residual`), and both keep the stack.
- **`_hessian`** — the derivative of the same-stem corewise transpose along raw core directions:
  `t3_<kind>_corewise_hessian` is `d/dθ̂` of `t3_<kind>_corewise_transpose` (`<kind>` = `probe` /
  `apply` / `entries`), and `t3_inner_product_corewise_hessian` of `t3_inner_product_corewise_transpose`.
  A `_from_sweep` tail (`t3_inner_product_corewise_hessian_from_sweep`, `ut3_inner_product_corewise_hessian_from_sweep`)
  reuses a precomputed frame sweep.
- **`_tangent` stem** — a directional derivative carries `_tangent` before its tail:
  `t3_probe_corewise_tangent` is the derivative of `t3_probe` along raw core directions, and
  `tt_zipper_tangent_left_to_right` of `tt_zipper_left_to_right`.
- **`lift`** — `tv_corewise_lift` maps gauged frame coordinates to raw core variations of the base point
  (`θ̂ = L v`), `tv_corewise_lift_transpose` is its exact adjoint; the per-frame factors are `LiftFactors`
  (`fv_lift_factors`, the tied `sharing.fv_tied_lift_factors`, uniform `ufv_*`).
- **Capability-honest tails** — `ut3_full_sum` (all modes only, vs ragged `t3_sum(axis=...)`),
  `ut3_norm_orthogonalized` (always orthogonalizes). The uniform twin is not renamed to match
  the ragged name when it genuinely supports less.

## Index letters: stacks vs derivative order

The batching convention ([`batching_and_stacking.md`](batching_and_stacking.md)) reserves the
UPPERCASE letters **`C`** (frame/core stack), **`W`** (probe stack) and **`K`** (tangent stack) for
the three batch blocks, and lowercase letters for single axes in contraction strings.

**`P`** is the group of jet axes (the jets on the box `F`, one axis per jet variable), leading every term that has it
(`jet_contract('PWCa,Caib,PWCi->PWCb', ...)`, `GroupLengths(P=m, W=..., K=..., C=...)`); **`Q`** is reserved for the
dual-jet axes. `J` is the Jacobian only (`J`, `Jp`, `JtJp`). In shape comments **a concrete shape spells the sizes**
(`F`, the box; `F_in_i`, the input jets' own sizes; `min(F_in_i, F)` for a leaf) and **a family of shapes spells the
group**: `P + W + [K] + C + (size,)`, where `[G]` marks a group present only for some variables or settings. Any
group may also be empty (zero axes).

**Derivative order has no letter: it is spelled `order`**, a tuple, the jet shape. Its box is
`F = tuple(n+1 for n in order)` and its axes are the group `P`, above. `K` means the tangent stack only.

The math note `docs/symmetric_probe_derivatives.tex` writes the max order as **$m$** (the jet-bundle
$J^m$ precedent) with running index $t = 0, \dots, m$ and binomial split $\binom{t}{r}$. ($j$ there is a plain mode dummy, and $r_i$ with a subscript is a TT rank, as everywhere.)

## Why "frame", not "basis"

The orthogonal representation of a tangent space (`T3Frame`, the `fv_`/`ufv_` families) is
deliberately **not** called a basis. "Basis" implies minimality — a linearly independent spanning
set — and the orthogonal representation does **not** require minimal ranks: at a non-minimal-rank
point it is *overcomplete*, and the library supports that on purpose: minimal rank is a
precondition of nothing
([`numerical_contracts.md`](numerical_contracts.md#minimal-ranks-the-settled-verdict)). "Frame" is
the idiomatic term in manifold optimization for exactly this kind of possibly-redundant orthogonal spanning system.

## Cataloged exceptions (deliberate)

- **Sampling modules are grouped by type**, not family (above).
- **Brand names**: `t3svd`, `t3m` (and compounds like `t3m_swap`) are algorithm names, exempt
  from prefix-position rules.
- **Chain helpers keep descriptive names**: `tt_zipper_left_to_right`,
  `tucker_change_core_shapes`, and the uniform supercore-pair workers
  (`up_orthogonalize_tt_supercores`, `ut3svd_supercores`) — the name states the operand
  better than a bare family prefix would.
- **Fitting/optimization is role-named**: `uniform_minimal` and `pack_batch` are fitting infrastructure, not family data ops; the
  packers and the form reader are `backend.sampling.packing`'s.
- **`MANIFOLD` / `COREWISE`** are the frontend geometry singletons, each serving both layers; the backend
  twins are the classes `ManifoldGeometryOps` / `CorewiseGeometryOps` in `backend/optimization/geometry.py`
  (with `Uniform`-prefixed versions carrying the fixed rank). The `Ops` suffix distinguishes the
  backend class from the frontend class of the same concept.
- **Frontend methods stay unprefixed** even when a same-named backend function exists at a
  different level (e.g. the method `x.rank_adjustment_sweep()` vs backend
  `t3_rank_adjustment_sweep`); the class namespace disambiguates.
- **Frontend *free* functions DO carry the family prefix** — they have no class namespace, so the
  prefix does that job instead. It is the same rule as the bullet above, not an exception to it:
  whatever disambiguates, disambiguates. Examples: `t3_orthogonal_representations` /
  `ut3_orthogonal_representations`, and the weighted layer's `t3_absorb_weights` /
  `ut3_absorb_weights` / `fv_absorb_weights` / `ufv_absorb_weights` (+ `t3_`/`ut3_weighted_norm`,
  `_weighted_inner`).
  - **Sharing a name with the backend twin is fine, and intended** — `t3_orthogonal_representations`
    exists in *both* `frame_variations_format` (objects) and `backend/algebra/fv_conversions` (raw `.data`).
    Same operation, two levels; the module namespace tells them apart, and the backend is never
    re-exported flat, so they never meet. Likewise the fitting pairs `fitting.LocalModel` /
    `backend.optimization.optimizers.LocalModel` and `fitting.LeastSquaresBatch` /
    `backend.optimization.fitting.LeastSquaresBatch`; where a page mentions both levels, qualify each.
  - **The prefix is what makes the root export possible.** Ragged/uniform × tensor/tangent gives
    **four** distinct "absorb the weights" operations; unprefixed they would all be `absorb_weights`
    and could not coexist in `t3toolbox/__init__.py` (the second import would silently shadow the
    first). The *classes* never had the problem — `T3Weights` / `UT3Weights` /
    `T3FrameWeights` / `UT3FrameWeights` are already distinct.
- **`require_concrete_masks`** is a jit guard (infrastructure), unprefixed by design — and lives in
  `backend/base/common.py` for the same reason, beside the `ValueHashedMasks` mixin and `prefix_mask`: those
  three are the uniform **mask-representation** contract (concrete host arrays · value-based hash/eq ·
  the canonical prefix form), which every uniform object's masks obey — plain, frame, variations, and
  weights. They are not part of any one object's `ut3_*`/`ufv_*` family.

## Intended asymmetries (uniform vs ragged)

Where a uniform class or method offers **less surface** than its ragged twin, the gap is a design
decision, not an unfinished port:

- **`UT3Tangent` has no `to_vector`/`from_vector`** (both exist on `T3Tangent`).
  A varying-rank uniform stack has no single flat-vector signature to reconstruct from; jax-native
  optimization works on the pytree directly, and flat-vector interop (e.g. scipy) routes through
  the ragged layer.
- **`UniformTuckerTensorTrain.sum_stack()` takes no `axis`** (ragged: `sum_stack(axis=None)`).
- **`UniformTuckerTensorTrain.to_dense()` takes no boundary arguments** (ragged: `left_boundary=`,
  `right_boundary=`).
- **`UniformTuckerTensorTrain.t3svd(...)` has no `rtol`/`atol`** — uniform truncation is
  structural (max-rank masks), never numerical; per-element numerical truncation could give
  different ranks per stack element, which the uniform shape cannot represent (see
  [`uniform_equivalence_contract.md`](uniform_equivalence_contract.md)).

The capability-honest-tails rule (above) is the same principle at the function level.
