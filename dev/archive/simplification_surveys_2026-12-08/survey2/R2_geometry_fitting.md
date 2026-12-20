# Lane R2: can a mathematician follow the fitting layer and the geometries?

Surveyor's report, 2026-12-08, branch `graded-messages`. Read-only. Paths are relative to
`/home/nick/repos/T3Toolbox/t3toolbox/` unless they start with `tests/` or `docs/`. Line counts marked "code" exclude
docstrings, comments and blank lines (counted with `survey2/r2_codelines.py`). One snippet was run, to confirm that
the regularizer's terms keep the stack axis (section 6).

Files: `backend/optimization/geometry.py`, `backend/optimization/fitting.py`, `backend/optimization/uniform_fitting.py`,
`backend/optimization/regularization.py`, frontend `fitting.py` and `optimizers.py`. The backend `LocalModel`
(`backend/optimization/optimizers.py:297-451`) is read where the trace of an operation passes through it; the
optimizers themselves are lane R1's.

---

## 1. Operations

"Openings" counts the other function definitions a reader must open to see what is computed, leaving out `contract`,
`get_backend`, numpy. "Engine" means the sampling engine's machinery (`sampling_variables.sampling_variables` and
what it calls), which is another lane's; where an operation goes through it I count the step functions it reaches.

| Operation | The mathematics | Entry point | Openings / depth | Verdict |
|---|---|---|---|---|
| Frame at a point (manifold) | orthonormal `(D,U,L,R)` with `X = (D,L)`, and the centers | `geometry.py:311` (ragged), `:869` (uniform) | 1 / 1 (the algebra function) | Reads as the mathematics: a name for `t3_orthogonal_representations` |
| Frame at a point (corewise) | the point `(B,G)` itself | `geometry.py:567`, `:1177` | 0 | Reads as the mathematics |
| Gauge projection Π (manifold) | `Π v`: the gauged representative; tied post-pass when shared | `geometry.py:356` ragged; `:902` uniform | ragged 1–2 (`tv_orthogonal_gauge_projection`, `precompute`); uniform 4 (`_variations` → `_var_masks_for` → `ufv_masking._masks_over_stack`; `utv_orthogonal_gauge_projection`) | Ragged reads as the mathematics; uniform followable with effort (masks re-attached through three helpers) |
| Projection (corewise) | identity, or per-group mean of tied factors | `geometry.py:598`, `:1206` | ragged 1; uniform 4 (`_variations` twice, `fv_share…`, `_select_real_slots`) | Ragged reads; uniform followable with effort |
| Retraction (manifold) | truncated T3-SVD of the doubled-rank embedding of `X + v` | `geometry.py:364`, `:913` | as the projection | as the projection |
| Retraction (corewise) | `θ ← θ + Π v` | `geometry.py:604`, `:1213` | ragged 3 (`base_point`, `project`, `corewise_add`; `t3_alias_tied_tucker_factors` when shared); uniform 4 (`_uniform_additive_retraction`, `_supercore_real_slots`, `project`, `base_point`) | Reads as the mathematics (ragged); followable (uniform) |
| Metric | `⟨a, b⟩` on coordinates, per element of `K+C` | `geometry.py:372`, `:924` | ragged 1; uniform 3 (`_variations` ×2, `utv_corewise_inner`) | Reads (ragged); followable (uniform) |
| `‖X‖²` for the regularizer | `‖X‖²_HS` (manifold), `Σ‖core‖²` (corewise) | `geometry.py:378`, `:929` | ragged 3 (`t3_left_orthogonalize`, `tt_squash_tails`, `t3_left_orthogonal_norm_sq`); uniform 6 (`frame`, `point_tangent`, `ufv_base_point_tangent`, `ufv_variation_shapes`, `inner`, `_variations`) | Reads, but the two layers compute it by **different algorithms** (section 6) |
| Curvature data | lift factors at damping `ε = c‖X‖`, `Z = grad f` as a doubled-rank T3, its inner-product sweep, `σ_min` | `geometry.py:490` ragged, `:1057` uniform | ragged 6 / 2 (`_manifold_curvature_data` → `fv_lift_factors` or `fv_tied_lift_factors`, `tv_to_t3`, `t3_precompute_inner_product_sweep`, `_lift_sigma_min`); uniform 9 / 3 (adds `ufv_variation_masks`, `ut3_apply_masks`, `_uniform_point`, `_uniform_lift_sigma_min` → `_real_group_levels`) | Ragged followable (body split off for a `d = 1` shortcut); uniform hard (mask counting for a diagnostic) |
| Lift `L`, `Lᵀ` | `θ̂ = L v`: raw core directions of `(D,L)`; and its adjoint | `geometry.py:527`, `:533`; `:1088`, `:1098` | ragged 1 each; uniform 2–3 (`ufv_variation_masks_over_stack` → `_masks_over_stack`; `_uniform_point`) | Ragged reads as the mathematics; uniform followable |
| Tangential curvature `K_{grad f} θ̂` | Hessian of `θ ↦ ⟨Z, Φ(θ)⟩` along `θ̂` | `geometry.py:537`, `:1106` | 1–2 | Reads as the mathematics |
| Data metric `M` | `M r = γ · b² · w² · r` | backend `fitting.py:195` | 2 (`jets.*_data_metric` → `jets._metric`) | Reads as the mathematics |
| Minibatch draw and scale | samples at `I ⊂ W`, `γ ← γ · n/|I|` | backend `fitting.py:322` | 5 (`_w_axes`, `_W`, `_flat_gather`, `_take_data_space`, `_take_W`) | Followable: the mathematics is line 383, the rest layout |
| Objective `f = ½⟨r, M r⟩` | `r = S(x) − y` | `LocalModel.misfit` → the build's `oracle.query('f')` (`optimizers.py:551`) | query, `_scale_tree`, engine (`xi/mu/nu/eta/z_step`, `r_step`, `f_step` → `_weighted_sum`) ≈ 10 | Followable with effort; `γ` applied outside the engine |
| Gradient `g = Π Jᵀ M r` | adjoint sweep seeded with `M r`, then `Π` | `optimizers.py:374` `LocalModel.gradient` | ≈ 23 outside the engine's machinery: `query`, `_scale_tree`, `computed_names`, `sampling_variables`, the rule table (`sampling_variables.py:404-485`), `w_tilde_step`, `_modes`, `_with_K`, `jets._metric`, seven adjoint steps (`xi_tilde … H_tilde`, `g_step`), six plain steps behind the held sweep, `geom.project`, `tv_orthogonal_gauge_projection`. `query` alone: depth 7, 58 private helpers in 7 modules (`entry_fragmentation.csv`) | Hard to follow (section 3A) |
| Gauss-Newton product `Π Jᵀ M J Π p` | `JtJp` at `Πp`, projected | `optimizers.py:398` | as the gradient, plus the dot rows; the `JtJp` rows are **generated** by renaming the `g` rows (`sampling_variables.py:672-673`), so a reader searching the table finds no `JtJp` row | Hard to follow inside the engine; `hvp` itself reads as the formula |
| Exact Hessian product | `Π[JᵀMJ Πp + Lᵀ(K_{AᵀMr} − K_{grad f}) L Πp]` | `optimizers.py:398-422` | lift, one query (`JtJp`, `Kp`), tangential curvature, `Lᵀ`: 4 members, each 1 call on the ragged layer | **Reads as the mathematics** at this level (a model, section 5) |
| Regularizer `ρ = ½λ‖X‖²` | value, `λ v_X`, `λ Π p`, `λ‖Πp‖²` | `regularization.py:74` | 1–2 each | Reads as the mathematics |
| Local model build | frame, one query, companion, (exact) `Πg` and curvature data | `optimizers.py:454` → `:526` | 1 forward (`local_model` is one call of `_local_model_phases`) | Reads, after the forward |
| Local model value `m(p)` | `f + ⟨g, Πp⟩ + ½⟨p, Hp⟩` | frontend `fitting.py:957` | 3 | Reads; but it is the only place this formula is written, and it is in the frontend |
| Frontend local model / optimizers | translation only | frontend `fitting.py:1137`, `optimizers.py:322` | `newton_cg` reaches 71 private helpers in 11 modules (`entry_fragmentation.csv`) | No mathematics to follow (section 3D) |

---

## 2. Helpers

Every private or nested function in the six files, plus four frontend functions without an underscore that their
docstrings call "private to the frontend". Callers from `helpers.csv`, corrected where the static count missed a
call through the class name.

### Backend `fitting.py`

| Helper | Line | Lines | Callers | What it does | Class | Name passes? |
|---|---|---|---|---|---|---|
| `_flat_gather` | 45 | 11 | 2 | flatten `W` axes of an array into one and gather positions | P | partly (array operation) |
| `_read_kind_and_order` | 70 | 22 | 2 (both batch classes) | check kind ∈ {probe, apply, entries}, order a tuple of ints, entries `()` | V | yes |
| `LeastSquaresBatch._w_axes` | 285 | 12 | 2 | where `W` starts in the sample, and how many axes | P | yes (library letter) |
| `LeastSquaresBatch._W` | 298 | 17 | 3 | read the sample stack `W` off the sample, by form | P | yes |
| `_same_leaves` | 399 | 11 | 1 | identity test: are two directions the same arrays | V | no (implementation role) |
| `_scale_tree` | 412 | 7 | 1 | multiply nested tuples by `γ` | **F** (the `γ` factor of `M`) | no |
| `_y_metric_y_terms` | 421 | 72 | 1 | check `y` and weights against `z`'s shape, broadcast, mask, then `y ⊙ M y` | **F** (V+P around 4 lines of mathematics) | partly |
| `_check_data_space` | 495 | 17 | 1 | `y` or full weight against `z`'s shapes | V | partly |
| `_selected` | 514 | 10 | 1 | mask the padding of a packed array | P | no |
| `_take_W` | 526 | 20 | 1 | draw one array of `y` or the full weight | P | yes |
| `_take_data_space` | 548 | 16 | 1 | draw `y` or the full weight, by form | P | yes |
| pytree lambdas | 393-396 | 4 | — | jax registration | P | — |

### `geometry.py`

| Helper | Line | Lines | Callers | What it does | Class | Name passes? |
|---|---|---|---|---|---|---|
| `_lift_sigma_min` | 198 | 19 | 1 | smallest singular value the lift inverts | M (a diagnostic) | yes |
| `_manifold_curvature_data` | 219 | 18 | 1 (+ `tests/backend/test_curvature.py:1876`) | `curvature_precompute`'s body without the `d = 1` shortcut | **F** | no ("data") |
| `_sharing_labels` | 242 | 12 | 2 | partition → per-mode labels | P | yes |
| `_structurally_zero` | 256 | 11 | 2 | is some Tucker or interior TT rank 0 | M/V | yes |
| `_require_frame_form` | 269 | 18 | 6 | refuse a frame of another form | V | yes |
| `_var_masks_for` | 665 | 11 | 2 | held variation masks broadcast over `K` | P | no |
| `_uniform_point` | 678 | 7 | 3 | the base point `(D,L)` as UT3 `.data` with the **frame's** masks | P | no (does not say "with the frame's masks") |
| `_uniform_lift_sigma_min` | 687 | 31 | 1 | uniform twin of `_lift_sigma_min`: counts real singular values from host masks | M (twin) | yes |
| `_uniform_manifold_curvature_data` | 720 | 22 | 1 | uniform `curvature_precompute` body | **F** | no |
| `_ufv_padded_centers` | 744 | 32 | 1 | old centers in the leading real slots, zero elsewhere | M | yes |
| `UniformManifoldGeometryOps._variations` | 864 | 4 | 3 | bare pair → variations `.data` with held masks | P | no |
| `_uniform_additive_retraction` | 1114 | 15 | 1 | `θ + θ̇` on supercores with a `K` stack, masked | M | yes |
| `UniformCorewiseGeometryOps._variations` | 1174 | 2 | 2 | as above | P | no |
| nested `first`, `take` | 768-769 | 2 | 1 | real slots first; gather | P | no |
| nested `lift` | 1125 | 1 | 1 | insert `|K|` size-1 axes | P | **misleading**: the geometry's `lift` is a mathematical map |
| `_flatten/_unflatten_curvature_data` | 1272-1276 | 4 | — | jax registration | P | yes |

### Frontend `fitting.py`

| Helper | Line | Lines | Callers | What it does | Class | Name passes? |
|---|---|---|---|---|---|---|
| `_member_form` | 141 | 29 | 2 | form of one batch member, or raise | V | partly |
| `_unwrapped` | 172 | 5 | 1 | `PackedVectors` → its array | P | no |
| `LeastSquaresBatch._form` | 301 | 3 | 5 | ragged / packed / none | P | no |
| `LeastSquaresBatch._mode_sizes` | 305 | 6 | 4 | mode sizes and `N` of a packed member | P | yes |
| `LeastSquaresBatch._from_data` | 327 | 14 | 3 (pack 373, take 440, `LocalModel.batch` 872; csv says 0) | backend batch → frontend batch | P | no |
| `_from_data.wrap` | 334 | 4 | 1 | wrap one member | P | no |
| `unpack.ragged` | 421 | 6 | 1 | unwrap one member | P | partly |
| `_sample_widths` | 492 | 11 | 2 | mode sizes of a ragged sample, checked | V | yes |
| `_is_uniform_frame` | 682 | 2 | 4 | `isinstance(frame, UT3Frame)` | P | yes |
| `_require_at_frame` | 686 | 29 | 2 | same-frame guard | V | yes |
| `_tangent_at` | 717 | 14 | 1 | raw coordinates → `T3Tangent` / `UT3Tangent` | P | yes |
| `_coordinates_of` | 733 | 3 | 1 | tangent → raw coordinates | P | yes |
| `LocalModel._require_exact` | 891 | 4 | 2 | refuse in Gauss-Newton mode | V | yes |
| `LocalModel._coordinates` | 896 | 3 | 8 | guard, then `_coordinates_of` | P | partly (hides the guard) |
| `LocalModel._per_mode` | 900 | 6 | 2 | wrap a probe value as `PackedVectors` | P | no |
| `LocalModel._tangent` | 907 | 2 | 5 | forwards to `_tangent_at` | P (D) | yes |
| `_frontend_frame` | 970 | 14 | 1 | backend frame → `T3Frame` / `UT3Frame` | P | yes |
| `_require_layer` | 986 | 18 | 4 | geometry's layer matches the point's | V | yes |
| `_is_manifold` | 1006 | 5 | 5 | identity test on the singletons | P | yes |
| `_sharing_of` | 1013 | 2 | 5 | a shared wrapper's labels | P | yes |
| `_tied` | 1037 | 11 | 1 | tie `x`'s Tucker factors by the geometry's sharing | P (around an algebra M) | partly |
| `ragged_backend_geometry` | 738 | 16 | 1 | identity table → backend geometry | P | yes |
| `backend_geometry` | 1017 | 18 | 3 | layer check + the above + uniform constructors | P | yes |
| `prepare_batch` | 1050 | 49 | 4+ | batch form, sizes, `N`, check, `.data` | V+P | yes |
| `check_given_frame` | 1101 | 34 | 2 | numerical checks of a user frame | V | yes |

### Frontend `optimizers.py`

| Helper | Line | Lines | Callers | What it does | Class | Name passes? |
|---|---|---|---|---|---|---|
| `_ragged_minimal` | 71 | 11 | 2 | reduce to minimal ranks (the same tensor) | M (D of `uniform_minimal`) | yes |
| `_Setup.rewrap` | 91 | 4 | 5 | backend cores → frontend point | P | no |
| `_setup` | 97 | 12 | 4 | layer check, batch, minimal reduction, backend geometry | P | no |
| `_same_kind_and_order` | 111 | 12 | 3 | second batch has the fit's kind and order | V | yes |
| `_frontend_draw` | 125 | 16 | 2 | wrap a user's draw with checks | P | partly |
| `_frontend_draw.checked` | 135 | 5 | 1 | the wrapped draw | P | no |
| `_refuse_the_old_form` | 146 | 9 | 4 | refuse the 2026.5.0 call form | V (compatibility only) | yes |
| `_padded_start_keywords` | 262 | 27 | 1 | check and convert `start_frame`, `padded_from`, collect set options | P+V | no |
| `_old_point_data` | 291 | 29 | 1 | check `padded_from` against `x0`, reduce it | V | no |

**Counts** (54 helpers, primary class): M 6, F 4, P 32, V 12, D 0 as a primary class (2 secondary: `LocalModel._tangent`,
`_ragged_minimal`), I 0, X 0. Names: 28 pass, 7 partly, 19 fail. `regularization.py` and `uniform_fitting.py` have no
private helpers.

The four F helpers all sit on the two hardest operations: the oracle's data metric (`_scale_tree`,
`_y_metric_y_terms`) and the curvature data (`_manifold_curvature_data`, `_uniform_manifold_curvature_data`).

---

## 3. The hardest cases

### 3A. The gradient `g = Π Jᵀ M r` through `LeastSquaresOracle.query`

**The mathematics.** With `r = S(x) − y` and `M = γ · b² · w²` (minibatch scale, block weight, full weight):

    f = ½⟨r, M r⟩,     g = Π Jᵀ (M r),     JᵀMJp,     ⟨Jp, M Jp⟩,     Kp = ∂²_θ ⟨M r, S(Φ(θ))⟩ θ̂

Every output carries exactly one `M`.

**What the reader opens.** `LocalModel.gradient` (`backend/optimization/optimizers.py:374-384`) reads as the formula:

```python
(g,), _ = self.oracle.query(self.frame, self.batch, ('g',), Vc=self._Vc, held=self.held)
g = self.geom.project(self.frame, g, aux=self.geom_aux)
```

Then `query` (`backend/optimization/fitting.py:650-730`, 76 code lines). Its lines by what they do:

| Lines | Code lines | What |
|---|---|---|
| 666-675 | 9 | on a corewise point, reconcile `variations` and `core_directions` into one direction (with `_same_leaves`) |
| 676-681 | 6 | split `want` into engine names and the oracle's own sums; add `f` if `f_resolution` is wanted |
| 682-692 | 9 | **the engine call**, plus the hold-list bookkeeping (`computed_names`, `extras`, `kept`) |
| 693-699 | 6 | two refusals (`y` is `None`) |
| 700-724 | 25 | the data's own sums `y_block_sumsq` and `f_resolution`: two engine-argument checks, `_y_metric_y_terms` (72 lines, with `_check_data_space`, `_selected`), axis bookkeeping |
| 725-729 | 5 | **`γ`**, applied after the fact to the outputs named in `_SCALED` (`:66`), through `_scale_tree` |

```python
# backend/optimization/fitting.py:685-692
args = dict(order=batch.order, y=batch.y, block_weight=batch.block_weight, full_weight=batch.full_weight,
            variations=variations, core_directions=core_directions, Vc=Vc, held=held)
free = sampling_variables.computed_names(batch.kind, frame, batch.sample, engine_want, **args)
extras = tuple(name for name in _HOLD_LIST if name in free and name not in engine_want)
outs = sampling_variables.sampling_variables(batch.kind, frame, batch.sample, engine_want + extras, **args)
...
# :725-729
scale = batch.minibatch_scale
if scale is not None:
    for name in _SCALED + ('y_block_sumsq', 'f_resolution'):
        if name in values and name in want:
            values[name] = _scale_tree(values[name], scale)
```

Inside the engine, `M r` appears in `w_tilde_step` at `γ = 1`:

```python
# backend/sampling/sampling_steps.py:997
seed = [jets._metric(array, block, full, None, xnp)[(slice(None),) * lead + (slice(None, None, -1),) * lens.P]
        for array, block, full, _, lead in _modes(kind, r, block_weight, _with_K(full_weight, kind, lens), xnp)]
```

`jets._metric` takes `gamma` (`jets.py:1027-1066`, "the data metric's one formula"), and every engine caller passes `None`.

**What makes it hard.**

- *Test 7, one object in two places.* The Riesz map `M` is split: `b² w²` inside the engine (`w_tilde_step`, `f_step`,
  `Jp_norm_sq_step`, `r_block_sumsq_step`), `γ` in the oracle after the engine returns, chosen by a list of output
  names (`_SCALED`). A reader looking for `Jᵀ M r` finds `Jᵀ (b² w² r)` in one module and `γ ·` in another, and has to
  know that every scaled output is linear in `M` to see that this is the same thing. A new output must be added to
  `_SCALED` by hand or it is silently unscaled.
- *Test 5, interleaving.* The engine call is 9 of 76 code lines. The other 67 are the corewise direction
  reconciliation, the hold list, and above all the data's own sums, which re-read and re-check `y` and the weights
  against `z`'s shape outside the engine (`_y_metric_y_terms`, 72 lines; its docstring at `:429-451` is mostly about
  which error each wrong input raises).
- *Test 2.* About 23 openings outside the engine's machinery; `query` alone reaches 58 private helpers in 7 modules.
  Much of that is the engine, which is a declared interpreter, and reading its rule table is the designed way in. But
  `JtJp` has no row of its own: its rows are made by renaming the `g` rows (`sampling_variables.py:672-673`).
- *Test 7, the data sums.* `⟨y, M y⟩` per element of `C` and per block are mathematically `2f` and `r_block_sumsq` at the
  zero tensor (where `r = −y`). The code computes them by a parallel route (`_y_metric_y_terms`) rather than by the
  step functions that compute `f` and `r_block_sumsq`.

**A rewrite sketch.** Two changes: `γ` goes into the engine with the weights, so `M` is applied once where the
mathematics applies it; and the data's sums are the residual's sums of `−y`, computed by the same step functions.

```python
_KINDS = ('probe', 'apply', 'entries')
_HOLD_LIST = ('xi', 'mu', 'nu', 'eta', 'r')

def query(self, frame, batch, want, Vc=None, variations=None, core_directions=None, held=None):
    '''The values `want` at `frame` on `batch`, and what to hold for a later query here.'''
    want = tuple(want)
    _, call = sampling_variables.frame_form(frame)
    if call == 'corewise' and variations is not None:          # a corewise point has one form of a direction
        if core_directions is not None and not _same_leaves(variations, core_directions):
            raise ValueError('LeastSquaresOracle.query: variations and core_directions are two directions')
        variations, core_directions = None, variations if core_directions is None else core_directions

    data_sums = ('y_block_sumsq', 'f_resolution')
    engine_want = tuple(n for n in want if n not in data_sums) + (('f',) if 'f_resolution' in want else ())
    args = dict(order=batch.order, y=batch.y, block_weight=batch.block_weight, full_weight=batch.full_weight,
                minibatch_scale=batch.minibatch_scale,          # M = γ b² w², applied once, by jets._metric
                variations=variations, core_directions=core_directions, Vc=Vc, held=held)
    held_out = held if held is not None else sampling_variables.HeldVariables()
    values = {}
    if engine_want:
        free = sampling_variables.computed_names(batch.kind, frame, batch.sample, engine_want, **args)
        extras = tuple(n for n in _HOLD_LIST if n in free and n not in engine_want)
        outs = sampling_variables.sampling_variables(batch.kind, frame, batch.sample, engine_want + extras, **args)
        values = dict(zip(engine_want + extras, outs))
        held_out = held_out.with_values(**{n: values[n] for n in _HOLD_LIST if n in free})

    if any(n in want for n in data_sums):                      # the data's own sums: r = −y, the zero tensor's residual
        if batch.y is None:
            raise ValueError('LeastSquaresOracle.query: %s needs the batch\'s data y' % ', '.join(data_sums))
        yMy_C, yMy_blocks = _y_metric_y(batch, frame)          # 2 f(0) per element of C; r_block_sumsq(0)
        if 'y_block_sumsq' in want:
            values['y_block_sumsq'] = yMy_blocks
        if 'f_resolution' in want:
            f = values['f']
            eps = float(np.finfo(np.dtype(f.dtype)).eps)
            values['f_resolution'] = eps * (np.sqrt(yMy_C) * np.sqrt(2.0 * f) + np.abs(f))   # xnp in the real code
    return tuple(values[n] for n in want), held_out
```

with `_y_metric_y(batch, frame)` the engine's two step functions applied to `−y` broadcast to `z`'s shape
(`2 * f_step(-y_z, ...)` and `r_block_sumsq_step(-y_z, ...)`), after the engine's own entry checks of `y` and the weights.
`_SCALED`, `_scale_tree`, `_check_data_space` and `_selected` go; `_y_metric_y_terms` shrinks to the broadcast. Every
option, output and refusal is kept, and so is the held record.

**The honest cost.**
- The engine gains an argument (`minibatch_scale`) and its metric-reading rows (`f`, `w_tilde`, `Jp_norm_sq`,
  `r_block_sumsq`) read it. `minibatch_scale` is already a pytree leaf of the batch (`fitting.py:390`), so the compile
  key should not change; I have not checked how the engine declares a new input. That is lane R1's or the engine
  lane's to confirm.
- Rounding differs (`γ` multiplied before the sweep rather than after); bitwise equality is don't-care.
- Not determined: the step functions take `lens` and `form`, which the engine computes. Whether `_y_metric_y` can
  get them without a second engine entry is open. Equally open: whether a `y` with size-1 `C` axes (data shared by
  a stack) is handled the same way when it is broadcast to `z`'s shape before `f_step`; today's code broadcasts first
  (`:466`, `:476`, `:490`) and the sketch keeps that.

### 3B. The uniform manifold geometry beside the ragged one

**The mathematics** of each method is the same on both layers. The uniform one must also attach the real-slot pattern
(the masks) to bare supercores.

| Member | Ragged (`ManifoldGeometryOps`) | Uniform (`UniformManifoldGeometryOps`) | Uniform: mathematics / plumbing |
|---|---|---|---|
| `frame` | `:324-325`, one call | `:879-881`: attach `shape, masks`; call; keep 2 of 4 outputs | 1 / 2 |
| `stack_shape` | `[0][0].shape[:-2]` | `[0].shape[1:-2]` | layout |
| `base_point` | `:342-343` | `:892-893` | the same |
| `precompute` | `:352-354` | `:898-900` | the same |
| `project` | `:359-362`: `if not groups: f(x) else f(x, shared_data=…)` | `:904-911`: `_variations` (→ `_var_masks_for`), the same `if`, `[:2]` | 1 / 4 |
| `retract` | `:367-370`, the same `if` | `:915-922`, the same pattern | 1 / 4 |
| `inner` | `:376`, `corewise_stack_dot` | `:927`, `_variations` twice | 1 / 2 |
| `point_norm_sq` | `:384-386`: left-orthogonalize, `‖last core‖²` | `:931-932`: frame, `v_X`, `⟨v_X, v_X⟩` | **another algorithm** |
| `point_tangent` | `:391-392` | `:937-938` | the same |
| `point_data` | returns `x` | attaches `shape, masks` | P |
| `with_frame` | returns `self` | `:965`, `from_frame` + `replace` | P |
| `aligned_padded_frame` | `:450-467`, 17 code lines | `:1000-1021`, 21 code lines | mostly P around one private call each (`padded_frames._fv_aligned_padded_frame`, `uniform_padded_frames._ufv_aligned_padded_frame`) |
| `require_frame_structure` | 19 lines | 32 lines | V |
| `curvature_precompute` | `:516-525`: damping check, `d = 1`, `if groups` | `:1077-1086`: the same three, verbatim but for `len(frame[0])` vs `frame_data[0].shape[0]` | duplicated V |
| `lift` | `:531`, one call | `:1092-1096`: masks **from the frame** (`ufv_variation_masks_over_stack(frame_data[5], …)`) | 1 / 4 |
| `lift_transpose` | `:535` | `:1101-1104`: `_uniform_point(frame_data)[2:]` as shape and masks | 1 / 3 |
| `tangential_curvature` | `:541-542` | `:1110-1111`, `_uniform_point` | 1 / 1 |

Code lines: ragged class 146, uniform class 213 (+77 for its module-level helpers `:662-777`).

**What makes it hard.**

- *Test 6, two computations interleaved by `if`.* `if not self.groups: f(frame, v) else: f(frame, v,
  shared_data=aux if aux is not None else self.precompute(frame))` appears six times (`:359`, `:367`, `:522`, `:905`,
  `:916`, `:1083`). The called functions already take `shared_data=None` as the unshared case
  (`tv_operations.py:89`, `:855`; `utv_operations.py:333`, `:449`), and `precompute` returns `None` when unshared
  (`:352`, `:898`), so the branch selects nothing.
- *Test 7, one object in several forms.* The real-slot pattern of a direction has three sources on this class: the
  held `var_masks` (`project`, `retract`, `inner`, through `_variations` → `_var_masks_for`); the frame's masks
  (`lift` through `ufv_variation_masks_over_stack`, `curvature_precompute` through `ufv_variation_masks`); and the base
  point's `(down, left)` masks taken from the frame (`_uniform_point`, for `lift_transpose` and
  `tangential_curvature`). `docs/contributor/curvature_internals.md` ("Masking from the frame") says the frame's masks
  are the right ones. Broadcasting masks over `K` is itself written twice: `ufv_masking._masks_over_stack`
  (`backend/algebra/ufv_masking.py:209`) and `uniform_manifold._broadcast_variation_masks_over_K`
  (`uniform_manifold.py:53`), the same three lines.
- *Test 4.* `_variations` returns variations *data* (arrays plus shape plus masks) from a bare pair; `_uniform_point`
  returns the base point with the frame's masks, not "the uniform point".

**A rewrite sketch** for the sharing branch (both classes) and the curvature body:

```python
@dc.dataclass(frozen=True, eq=False)
class ManifoldGeometryOps(ValueHashedFields):
    groups:  typ.Tuple[typ.Tuple[int, ...], ...] = ()   # sharing partition; () = unshared

    def precompute(self, frame):                  # the SF-T3 companion when tied, None unshared
        return sharing_module.fv_shared_frame_data(frame, self.groups) if self.groups else None

    def _companion(self, frame, aux):             # this frame's companion: the one given, else computed
        return aux if aux is not None else self.precompute(frame)

    def project(self, frame, variations, aux=None):                       # Π
        return tops.tv_orthogonal_gauge_projection(frame, variations, shared_data=self._companion(frame, aux))

    def retract(self, frame, variations, aux=None):                       # truncated T3-SVD of X + v
        return tops.tv_retract(frame, variations, shared_data=self._companion(frame, aux))
```

and in the uniform class, with the mask source named once:

```python
    def _with_masks(self, var_sc):                # a bare pair as variations .data: our shape, our masks over K + C
        return (var_sc[0], var_sc[1], self.shape, _var_masks_for(self.var_masks, var_sc))

    def project(self, frame_data, var_sc, aux=None):
        V = utv_ops.utv_orthogonal_gauge_projection(frame_data, self._with_masks(var_sc),
                                                    shared_data=self._companion(frame_data, aux))
        return V[0], V[1]
```

Behaviour, options and the shared case are kept. Which masks `lift` should use, and whether the held `var_masks`
equal the frame's at every call site, I could not settle (section 7); the sketch does not change it.

**The honest cost.** None on performance: the same calls with the same arguments. One more one-line method per class.

### 3C. The curvature code against `docs/contributor/curvature_internals.md`

**The mathematics** (`curvature_internals.md`, "The formula"):
`H p = Π 𝒥ᵀM𝒥 Π p + Π Lᵀ (K_{AᵀMr} − K_{grad f}) L Π p`, with per-frame data: the lift factors, `Z = grad f` as a
doubled-rank T3, its sweep.

**The ragged code reads against the doc.** The doc's table names `fv_lift_factors`, `tv_corewise_lift`,
`tv_corewise_lift_transpose`, `tv_to_t3`, `t3_inner_product_corewise_hessian_from_sweep`; `lift` (`:531`),
`lift_transpose` (`:535`) and `tangential_curvature` (`:541-542`) are each one call of exactly these. The model's
side, `LocalModel._curvature_from` (`optimizers.py:414-422`), is the doc's four calls in order.

**What makes it hard.**

- *Test 3, F.* `curvature_precompute` (`:516-525`) validates the damping, takes the `d = 1` shortcut and branches on
  `groups`; the computation itself is in `_manifold_curvature_data` (`:219-236`), split off so that a test
  (`tests/backend/test_curvature.py:1876`) can bypass the shortcut. The uniform twin repeats the split
  (`:1077-1086`, `:720-741`).
- *Test 6, sentinels that stand for mathematics.* Three values mean three things:
  - `None` from the manifold's `curvature_precompute` at `d = 1` (`:520-521`, `:1081-1082`): "the term is zero
    here". The doc says "the formula needs no special case… returns `None` at `d = 1` only to save the cost". It costs
    three branches in the model: `hvp` (`optimizers.py:400`), `curvature_hvp` (`:433`), `curvature_quadratic`
    (`:446`), plus `_has_curvature_term` (`:345`).
  - `()` from the corewise geometries' `curvature_precompute` (`:647`, `:1250`): "the term is present and needs no
    data".
  - `None` from the corewise `tangential_curvature` (`:659`, `:1262`): "no tangential term", tested at
    `optimizers.py:421`.
  A reader has to learn that `None` and `()` differ in meaning, and that the corewise geometries carry four members
  (`curvature_precompute`, `lift`, `lift_transpose`, `tangential_curvature`) that return constants.
- *The uniform twin.* `_uniform_lift_sigma_min` (`:687-717`, 31 lines) counts real singular values from host masks
  for a diagnostic (`ManifoldCurvatureData.sigma_min`, "a diagnostic", `:191`, `:194`). `_uniform_manifold_curvature_data`
  rebuilds the variations' masks (`:736-737`), masks `z` (`:739`) and builds the base point with the frame's masks
  (`_uniform_point`). The doc explains why ("Masking from the frame"), so the reason is findable; the code itself
  does not say it.

**A rewrite sketch** (ragged; the uniform one follows the same shape):

```python
    def curvature_precompute(
            self,
            frame:              typ.Tuple,               # (D, U, L, R)
            misfit_gradient:    typ.Tuple,               # Π Jᵀ M r: the model's one misfit transpose
            aux:                typ.Any,                 # self.precompute(frame)
            curvature_damping:  typ.Optional[float],     # relative to ‖X‖_HS; None -> DEFAULT_CURVATURE_DAMPING
    ) -> ManifoldCurvatureData:
        c = DEFAULT_CURVATURE_DAMPING if curvature_damping is None else float(curvature_damping)
        if not c >= 0.0:
            raise ValueError('curvature_damping must be >= 0 (it is relative to ||X||_HS); got %r' % (curvature_damping,))
        shared = self._companion(frame, aux)
        if shared is None:
            lift_factors = fv_operations.fv_lift_factors(frame, c)                       # L, damped
        else:
            lift_factors = sharing_module.fv_tied_lift_factors(frame, c, shared)        # L, tied
        Z = tops.tv_to_t3(frame, misfit_gradient)                                         # grad f, doubled rank
        Z_sweep = t3_linalg.t3_precompute_inner_product_sweep(Z, self.base_point(frame))
        return ManifoldCurvatureData(lift_factors, Z, Z_sweep, _lift_sigma_min(lift_factors))
```

With the `d = 1` shortcut gone, `geometry_data` is never `None` on a manifold, `_has_curvature_term` equals
`is_exact`, and the three `None` branches in the model go. The test at `test_curvature.py:1876` calls the method.

**The honest cost.** An exact model at `d = 1` (one mode: a vector of length `N`) does the `Z` build, one sweep, one
small SVD and one `Kp` per product, and gets roundoff where it now gets an exact zero. The doc says a test already
checks that the formula gives zero there. If Nick wants the shortcut kept, it can stay as a line in
`curvature_precompute` that returns data whose terms are zero, rather than `None`; I have not sketched that. The
corewise sentinels (`()`, the identity lift, `None`) are untouched by the sketch: making them uniform (a zero
tangential term) would cost a zeros allocation per product.

### 3D. The frontend: translation spread over two modules

**The mathematics:** none. Frontend `fitting.py` has 596 code lines; the only mathematics in it is
`LocalModel.evaluate` (`fitting.py:957-961`), `m(p) = f + ⟨g, Πp⟩ + ½⟨p, Hp⟩`, which has no backend counterpart. The
rest:

| Section | Code lines | What |
|---|---|---|
| `:1-133` | 63 | imports and re-exports |
| `:134-490` | 206 | the frontend `LeastSquaresBatch`: the backend's fields with `PackedVectors`; forms, packing, unpacking, wrapping |
| `:491-674` | 38 | checks around two backend functions (`probe_`/`apply_rescale_coordinates`) |
| `:675-755` | 41 | layer dispatch, wrapping tangents, the ragged identity table |
| `:756-969` | 80 | `LocalModel`: each method guard → backend → wrap |
| `:970-1136` | 124 | frame wrapping, layer check, identity tests, backend geometry, tying, batch preparation, frame checks |
| `:1137-1208` | 33 | `local_model` |

**How the translation is organised.** The per-method pattern in `LocalModel` is uniform and easy to see (`_coordinates`
in, `_tangent` out). What is spread is the setup: deciding the layer, the kind and the sharing of a frontend geometry
is done by identity tests in three functions (`_require_layer` `:986`, `_is_manifold` `:1006`,
`ragged_backend_geometry` `:738`) and `_sharing_of` `:1013`. `optimizers.py` reaches into these private functions
(`_fitting._require_layer`, `_fitting._is_manifold`, `_fitting._sharing_of`: `optimizers.py:101-106`, `:248`, `:274`,
`:278`, `:723`). The reduction to minimal ranks is written twice with the same body: `_ragged_minimal`
(`optimizers.py:71-81`) and the backend `uniform_minimal` (`backend/optimization/uniform_fitting.py:141-173`), which
takes a frontend `UniformTuckerTensorTrain` and calls its methods. `local_model` ties `x` (`_tied`, `fitting.py:1193`);
the optimizers do not call `_tied`.

**The frontend `newton_cg` body** (`optimizers.py:718-754`; signature `:322-377`, docstring `:378-717`, 340 lines):

| Lines | What | Class |
|---|---|---|
| 718-721 | `hessian`, `switch_*`, `timing` checks (the backend repeats the first two at `backend/optimization/optimizers.py:2254-2255`) | V |
| 722-726 | validation batch: layer check (repeated in `_setup`), `prepare_batch`, kind and order | V+P |
| 727 | refuse the 2026.5.0 call form | V (compatibility) |
| 728 | `_setup`: layer, batch, minimal reduction, backend geometry | P |
| 729-732 | convert to jax for `use_jit` | P |
| 733-735 | the display callback | I |
| 736-740 | `_padded_start_keywords`: twelve options packed into a dict, checked, converted | P+V |
| 741-744 | forward `timing` and `switch_*` only when set | P |
| 745-751 | the backend call | — |
| 752-754 | diagnostics, rewrap | P |

**A rewrite sketch**: one table and one function for the setup, in `fitting.py`, shared by `local_model` and the four
optimizers.

```python
def _geometry_parts(geometry):                     # (layer, kind, sharing) of a frontend geometry
    base, sharing = (geometry.base, geometry.sharing) if isinstance(geometry, sg.SharedGeometry) else (geometry, None)
    for g, layer, kind in ((t3m.MANIFOLD, 'ragged', 'manifold'), (t3m.COREWISE, 'ragged', 'corewise'),
                           (ut3m.UNIFORM_MANIFOLD, 'uniform', 'manifold'),
                           (ut3m.UNIFORM_COREWISE, 'uniform', 'corewise')):
        if base is g:
            return layer, kind, sharing
    raise TypeError('not a geometry of t3toolbox: %s' % type(geometry).__name__)


def backend_geometry(geometry, x, frame_data=None):
    layer, kind, sharing = _geometry_parts(geometry)
    x_layer = 'uniform' if isinstance(x, ut3.UniformTuckerTensorTrain) else 'ragged'
    if layer != x_layer:
        raise ValueError('a %s requires a %s geometry' % (type(x).__name__, x_layer))   # today's words, abbreviated
    if layer == 'ragged':
        G = bgeo.ManifoldGeometryOps() if kind == 'manifold' else bgeo.CorewiseGeometryOps()
        return G.with_sharing(sharing, x.shape)
    if kind == 'corewise':
        return bgeo.UniformCorewiseGeometryOps.from_point(x.data, sharing)
    if frame_data is not None:
        return bgeo.UniformManifoldGeometryOps.from_frame(frame_data, x.masks.data, sharing)
    return bgeo.UniformManifoldGeometryOps.from_point(x.data, sharing)


def minimal(x, sharing):                           # the same tensor at minimal ranks; x itself if already minimal
    tucker, tt = ranks.compute_minimal_ranks(x.shape, np.asarray(x.tucker_ranks), np.asarray(x.tt_ranks),
                                             sharing=sharing)
    if np.array_equal(x.tucker_ranks, tucker) and np.array_equal(x.tt_ranks, tt):
        return x
    left_orthogonal, _, _ = x.t3svd(sharing=sharing)
    return left_orthogonal.rank_adjustment_sweep('right_to_left', sharing=sharing)
```

`_require_layer`, `_is_manifold`, `_sharing_of` and `ragged_backend_geometry` become reads of `_geometry_parts`;
`_ragged_minimal` and the body of `uniform_minimal` become `minimal` (the backend `uniform_minimal` stays public and
can call it). `with_sharing(None, shape)` gives the unshared geometry back (`geometry.py:307-309`).

**The honest cost.** The error messages of `_require_layer` must be kept word for word; the sketch abbreviates them.
`_geometry_parts` reads `SharedGeometry.base`, which `ragged_backend_geometry` already does (`fitting.py:751`).
`uniform_minimal` delegating to a frontend function would make a backend module import the frontend, which the
import graph forbids; so `minimal` would live in the backend beside `uniform_minimal`, taking a frontend object as
`uniform_minimal` already does (section 6).

---

## 4. Habits

1. **The body of an operation moved to a private function to make room for a shortcut, a clock or a forward.**
   `curvature_precompute` → `_manifold_curvature_data` (`geometry.py:520-525`, `:219`); the uniform twin (`:1081`,
   `:720`); backend `local_model` → `_local_model_phases` (`optimizers.py:522`, `:526`) for a timing clock;
   `LocalModel._tangent` → `_tangent_at` and `_coordinates` → `_coordinates_of` (`fitting.py:896-908`). *Guide:* keep
   the mathematics in the function named for the operation; a shortcut or a clock is a line there, and a test that
   needs to bypass a shortcut calls the operation on an input where the shortcut does not fire.

2. **Two calls of one function interleaved by `if`, when the function already takes the optional argument.**
   `if not self.groups: f(x) else f(x, shared_data=…)` at `geometry.py:359`, `:367`, `:522`, `:905`, `:916`, `:1083`.
   *Guide:* pass the optional companion as it is, `None` when absent, and let the one function decide.

3. **One mathematical object re-attached from several sources.** The uniform tangent space's real-slot pattern:
   held `var_masks`, the frame's masks, the base point's masks (`geometry.py:864-867`, `:1092-1094`, `:678-684`);
   broadcast over `K` by two copies (`ufv_masking.py:209`, `uniform_manifold.py:53`) and a third wrapper
   (`_var_masks_for`). The data metric `M`: `b² w²` in the engine, `γ` in the oracle (`fitting.py:725-729`).
   *Guide:* give each mathematical object one source and one place where it is applied.

4. **Sentinel return values in place of mathematical values.** `None` for "the curvature term is zero" (`d = 1`),
   `()` for "no per-frame data", `None` for "no tangential term"; each costs a branch in the consumer
   (`optimizers.py:345`, `:400`, `:421`, `:433`, `:446`). *Guide:* return the mathematical object (a zero, an
   identity) unless the cost is measured to matter, and if a sentinel is kept, one sentinel means one thing.

5. **Correction after the fact, selected by name.** `_SCALED` and `_scale_tree` (`fitting.py:66`, `:725-729`); the
   frontend's `_per_mode` re-wraps outputs as `PackedVectors` by kind (`fitting.py:900-905`); the frontend
   `data_metric` masks after the backend metric (`fitting.py:459-460`). *Guide:* apply an operator where the
   mathematics applies it, so a new output cannot miss it.

6. **Setup translation spread across modules and done by identity tests in several functions.**
   `fitting.py:738-753`, `:986-1014`; `optimizers.py:97-108` reading `fitting`'s private functions. *Guide:* one
   table of what each frontend object is in the backend, read by every entry.

---

## 5. Models

- **The backend `LocalModel`** (`backend/optimization/optimizers.py:297-451`). `gradient` (`:374-384`), `hvp`
  (`:398-412`), `_curvature_from` (`:414-422`), `gn_quadratic`, `curvature_quadratic` are each the formula in their
  trailing comment, written as calls to the geometry and the oracle in the order the formula reads. What they do
  right: one line per term, the projection visible at each end, no layout.
- **`IdentityRegularizer`** (`regularization.py:74-98`): four one-line methods, each with its formula in a comment
  (`λ v_X`, `λ Π p`, `λ‖Πp‖²`), using only the geometry's members.
- **The ragged `lift`, `lift_transpose`, `tangential_curvature`** (`geometry.py:527-542`): each one call to the function
  `curvature_internals.md` names for it.
- **`fv_base_point_tangent`** (`geometry.py:121-135`) and **`t3_left_orthogonal_norm_sq`** (`:106-118`): the
  mathematical fact in the docstring, a few lines of code.
- **`LeastSquaresBatch.data_metric`** (backend `fitting.py:195-225`): `M r` by kind, in three lines.
- **`CorewiseGeometryOps.retract`** (`geometry.py:604-610`): `θ + Πv`, then alias the tied factors.
- **`_local_model_phases`** (`optimizers.py:526-569`), with the clock calls read past: frame, one query, companion,
  `Πg`, curvature data, in that order.

---

## 6. Deviations from a clean specification

- **`M` applied in two places** (3A): `b² w²` inside the engine with `γ = None` (`sampling_steps.py:997`), `γ` by the
  oracle afterwards (`fitting.py:725-729`), although `jets._metric` takes `γ` (`jets.py:1027`).
- **The data's sums by a parallel route** (`fitting.py:421-493`): `⟨y, M y⟩` and its block sums re-read and re-check
  `y` outside the engine, where they are the residual's sums at the zero tensor.
- **`JtJp` has no row of its own** in the rule table: it is generated from the `g` rows by renaming
  (`sampling_variables.py:672-673`).
- **`‖X‖²` by two algorithms** (`geometry.py:384-386` ragged: left-orthogonalize then the last core; `:931-932`
  uniform: a full frame, then `⟨v_X, v_X⟩`). The same quantity; the uniform one orthogonalizes both ways.
- **Three sentinel meanings** in the curvature members (3C), and a `d = 1` special case the doc says the formula does
  not need.
- **Two sources for a uniform direction's masks** (3B): the held `var_masks` in `project`/`retract`/`inner`, the
  frame's in `lift` and `curvature_precompute`.
- **Two geometry hierarchies for one chart.** The frontend `LocalModel.retract` calls the *frontend* geometry's
  `retract` (`fitting.py:963-967`; `manifold.py:1297-1317`, which calls `tv_retract` itself), while the backend
  model's `retract` calls `ManifoldGeometryOps.retract`. Lane R11 covers the architecture.
- **The quadratic model `m(p)` exists only in the frontend** (`fitting.py:957-961`); the backend model has
  `quadratic` but no `evaluate`.
- **A backend function on a frontend object**: `uniform_minimal` (`backend/optimization/uniform_fitting.py:141`)
  takes a `UniformTuckerTensorTrain` and calls its `t3svd` and `rank_adjustment_sweep`. Its ragged twin
  `_ragged_minimal` lives in the frontend (`optimizers.py:71`).
- **The frontend `LeastSquaresBatch` is the backend one with `PackedVectors`** (206 code lines,
  `fitting.py:134-490`); one object (the measurements) in two classes.
- **The regularizer's stack guard gives a reason the code no longer has.** `require_unstacked_for_regularizer`
  (`regularization.py:24-46`) says `point_norm_sq` and `inner` "sum every axis", so the regularizer would collapse
  `C`. They are per element of `C` today (`geometry.py:374`, `:380`); I ran both ragged geometries on a stack
  `C = (3,)` and `point_norm_sq`, `IdentityRegularizer.value` and `inner(v_X, v_X)` each returned shape `(3,)`.
- **Code for compatibility, which is don't-care:** `_refuse_the_old_form` (`optimizers.py:146-154`, called four
  times).
- **Option checks repeated across the layers:** `_check_hessian` and `_check_switch_options` in the frontend
  `newton_cg` (`optimizers.py:718-719`) and again in the backend (`backend/optimization/optimizers.py:2254-2255`);
  the curvature damping check verbatim in both manifold classes (`geometry.py:516-519`, `:1077-1080`).
- **A nested lambda named `lift`** in `_uniform_additive_retraction` (`geometry.py:1125`) inserts size-1 axes; in the
  same module `lift` is the curvature map.
- **`CorewiseGeometryOps.frame` and `point_data`** return the same point in two members (`geometry.py:575-576`,
  `:632`).

---

## 7. Not determined

- Whether the engine can take `γ` with the weights without changing a compile key or the engine's declared inputs
  (3A). `minibatch_scale` is a batch leaf, which suggests not.
- Whether the step functions `f_step` and `r_block_sumsq_step` can be called on `−y` outside the engine (they take
  `lens` and `form`), and whether a `y` with size-1 `C` axes and the masking of packed `y` would come out the same (3A).
- Whether the held `var_masks` of `UniformManifoldGeometryOps` equal the frame's variation masks at every call site of
  `project`, `retract`, `inner` (they are built from the same point in `from_point` and `from_frame`, and `with_frame`
  rebuilds them for the padded start). If they always do, one source suffices; if not, the doc's rule says the frame's.
- Whether the optimizers can receive an untied but minimal `x0` with a shared geometry: `_ragged_minimal` and
  `uniform_minimal` return `x0` unchanged when it is already minimal, and only `local_model` calls `_tied`
  (`fitting.py:1193`). I did not trace whether the backend ties it.
- Whether `require_unstacked_for_regularizer` still guards a real inconsistency, given that its stated reason no
  longer holds (section 6). Lifting it would add a capability, not remove one.
- `helpers.csv` reports `LeastSquaresBatch._from_data` with 0 callers; it has three, through the class name
  (`fitting.py:373`, `:440`, `:872`). Other counts for methods called through a class name may be low too.
