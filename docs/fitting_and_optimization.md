# Fitting & optimization

How T3Toolbox fits a fixed-rank Tucker tensor train to **sampled** data — applies, entries, probes,
and their symmetric directional derivatives — by minimizing the least-squares misfit `½‖S(x) − y‖²`.
This is the user reference: the structure (what the pieces are), the usage (how to drive it), and
the design properties you can rely on. (The implementation-side rationale — memory tradeoffs,
regularization, deferred work — is [`contributor/fitting_internals.md`](contributor/fitting_internals.md).)

---

## 1. The one idea: a fit factors into four orthogonal axes

Every fit is a choice along **four independent axes**, and any choice on one goes with any choice on the others:

| axis | what it answers | how you say it |
|---|---|---|
| **data** | *what* you measured | a batch: `ProbeBatch`, `ApplyBatch` or `EntriesBatch`, with the sample, the data `y` and the weights |
| **geometry** | *where* you optimize | `MANIFOLD`, `COREWISE`, or `shared(...)` of one |
| **draw** | *how* you subsample | a function `draw(rng) → (a smaller batch, its scale)` |
| **optimizer** | *how* you step | `gradient_descent`, `mc_sgd`, `adam`, `newton_cg` |

The first two meet in the **local model**: the least-squares objective near a point, `m(p) = c + ⟨g, p⟩ + ½⟨H p, p⟩`.
An optimizer sees a fit only through it. Minimizing `m` is the **Newton system** `H p = −g`, with `H = 𝒥ᵀω²𝒥: T → T*`
and `g = 𝒥ᵀω²r` in `T*`: the gradient and the Hessian products are covectors. The **geometry** supplies the Riesz map
`Π: T* → T`, which turns a covector into a direction (the Riemannian gradient is `Π g`); Newton-CG applies it twice per
CG iteration.

---

## 2. How to use it

There are three entry points, from highest-level to lowest.

### 2.1 Drive a library optimizer (the common case)

A small end-to-end problem to drive — a rank-`(2,2,2)`/`(1,2,2,1)` tensor `A` we pretend not to know,
measured 120 times by each sampling kind (normalizing every measurement row to unit norm is what keeps
the least-squares well conditioned):

```python
>>> import numpy as np
>>> import t3toolbox.tucker_tensor_train as t3
>>> import t3toolbox.manifold as t3m
>>> import t3toolbox.optimizers as topt
>>> np.random.seed(0)
>>> shape, tucker_ranks, tt_ranks = (6, 7, 8), (2, 2, 2), (1, 2, 2, 1)
>>> A = t3.TuckerTensorTrain.randn(shape, tucker_ranks, tt_ranks)
>>> ww = [np.random.randn(120, N) for N in shape]                    # probe vectors, len=d
>>> ww = [w / np.linalg.norm(w, axis=1, keepdims=True) for w in ww]  # unit-norm rows
>>> pp = [np.random.randn(120, N) for N in shape]                    # perturbation directions
>>> pp = [p / np.linalg.norm(p, axis=1, keepdims=True) for p in pp]
>>> order, rng = 2, np.random.default_rng(0)
>>> data  = A.apply(ww)                          # the apply measurements,        shape W
>>> pdata = A.probe(ww)                          # the probe measurements,        len=d
>>> from t3toolbox.fitting import affine_jet, apply_taylor_to_derivatives, probe_taylor_to_derivatives
>>> to_derivatives = {'apply': apply_taylor_to_derivatives, 'probe': probe_taylor_to_derivatives}
>>> derivative_data = lambda kind, X, ww, pp, n: to_derivatives[kind](       # the derivatives along w + s p,
...     (n,), getattr(X, kind)(affine_jet(ww, pp), (n,)))                    #   the old optimizers' data form
>>> jets  = derivative_data('apply', A, ww, pp, order)   # the apply-derivative jets, shape (order+1,)+W
>>> x0 = t3.TuckerTensorTrain.zeros(shape, tucker_ranks, tt_ranks)
>>> from t3toolbox.fitting import ProbeBatch, ApplyBatch
>>> from t3toolbox.fitting import prepare_apply_derivative_data, prepare_probe_derivative_data

```

Every fit is then one call:

```python
>>> # fit from applies, on the fixed-rank manifold, by Newton-CG (zero start is fine on the manifold):
>>> apply_batch = ApplyBatch((), ww, data)
>>> x_opt, stats = topt.newton_cg(t3m.MANIFOLD, apply_batch, x0, max_newton=30)
>>> bool(np.linalg.norm(x_opt.to_dense() - A.to_dense()) < 1e-8 * np.linalg.norm(A.to_dense()))
True

>>> # fit from probes, on the raw cores (corewise), by Adam (corewise needs a NONZERO start):
>>> x0c = t3.TuckerTensorTrain.randn(shape, tucker_ranks, tt_ranks)
>>> x_ad, stats = topt.adam(t3m.COREWISE, ProbeBatch((), ww, pdata), x0c, rng, 20, max_iter=50)
>>> misfit = lambda z: float(sum(np.sum((zi - yi) ** 2) for zi, yi in zip(z.probe(ww), pdata)))
>>> bool(misfit(x_ad) < misfit(x0c))                    # 50 Adam steps descend
True

>>> # fit from apply-DERIVATIVE jets, by Manifold Cauchy SGD, with a per-order weight ω (§2.3 adds a draw):
>>> w_order = [1.0, 0.5, 0.25]                          # ω, shape (order+1,) -- per order
>>> y_jets, block_jets, _ = prepare_apply_derivative_data((order,), jets, np.array(w_order))   # in Taylor coordinates
>>> jet_batch = ApplyBatch((order,), affine_jet(ww, pp), y_jets, block_weight=block_jets)
>>> x_mc, stats = topt.mc_sgd(t3m.MANIFOLD, jet_batch, x0,
...                           rng, 20, max_iter=60, check_every=20)
>>> bool(stats['losses'][-1] < stats['losses'][0])      # the (EMA-smoothed) full-batch loss checks descend
True

>>> # fit from probes with a PER-MODE weight (discount a noisier mode; probe-only, see §4.6):
>>> w_mode = [1.0, 1.0, 0.5]                            # a block weight, shape (d,)
>>> mode_batch = ProbeBatch((), ww, pdata, block_weight=np.array(w_mode))
>>> x_pm, stats = topt.newton_cg(t3m.MANIFOLD, mode_batch, x0, max_newton=20)
>>> bool(np.linalg.norm(x_pm.to_dense() - A.to_dense()) < 1e-6 * np.linalg.norm(A.to_dense()))
True

>>> # add identity (Tikhonov) regularization ½λ‖x‖² to any fit (any optimizer/geometry/kind, see §4.9):
>>> x_rg, stats = topt.newton_cg(t3m.MANIFOLD, apply_batch, x0,
...                              regularizer=topt.IdentityRegularizer(1e-3), max_newton=10)
>>> last = stats['history'][-1]                         # the objective splits as misfit + reg
>>> bool(np.allclose(last['objective'], last['misfit'] + last['regularization']))
True

```

- **Optimizers:** `gradient_descent` (Cauchy + Armijo), `mc_sgd` (Manifold Cauchy SGD — tuning-free
  stochastic), `adam` (corewise first-order; on a manifold geometry it runs with a warning, ill-advised and
  unsupported), `newton_cg` (inexact Riemannian, 2nd-order). All return
  `(x_opt: TuckerTensorTrain, stats: dict)`. `newton_cg`'s `stats`:

  | key | meaning |
  |---|---|
  | `losses` | the objective at each iterate (`losses[k] == history[k]['objective']`) |
  | `newton_steps` | CG solves — the history rows that took a step, rejected trust-region trials included (named `newton` before 2026.3.0) |
  | `newton_accepted` | steps taken: `newton_steps` minus the rejections (an Armijo-exhausted step under `on_line_search_failure='stop'`, or a rejected trust-region trial) |
  | `stop_reason` | `'gradient'` (the relative stop fired), `'max_newton'` (the cap), `'line_search'` (Armijo exhausted), or — trust region only, §4.12 — `'objective_floor'` (the attainable accuracy is reached: **not a failure**) / `'trust_region_floor'` (the radius collapsed) |
  | `history` | one scalar row per iteration (`backend.optimization.optimizers.NewtonInfo`), including the reference kinds `g0_reference` / `cg_reference` (§5), `hessian`, `step_control`, the trust-region fields (`tr_radius`, `tr_accepted`, `cg_boundary`), the exact-mode diagnostics (`pKp`, `lift_sigma_min`, `lift_eps`; §4.12), and `stop_reason` on the last row |

- **Live diagnostics (`newton_cg`):** `newton_cg(..., verbose=True)` prints a per-iteration block —
  objective / gradient norm, CG iterations / tolerance / status, line search, the actual-vs-predicted
  reduction `ρ`, and a per-`(mode, order)` **relative-error table** (`‖S(x)_ij − y_ij‖/‖y_ij‖`); pass
  `val_batch` to add a validation column. The records are also returned in
  `stats['diagnostics']`. The table layout follows the kind's axes — plain probe has modes in columns,
  `probe_derivatives` has modes × orders. Worked demo (both layouts): `examples/fit_probe_display.py`.
  An exact-Hessian run adds its trust-region and curvature columns (§4.12), a `hessian='switch'` run an `sw` segment
  on its Gauss-Newton-phase rows (§4.14), and `timing=True` a `time` line per row and a closing table (§4.13).
  Backend users get the identical display via
  `backend.optimization.optimizer_display.make_newton_display` + `backend.optimization.optimizers.newton_cg(..., callback=...)`.
- **The batch** says what was measured: `ApplyBatch(order, ww, y)`, `ProbeBatch(order, ww, y)` or
  `EntriesBatch(index, y)`. `ww` holds the vectors, `d` arrays `W + (Nᵢ,)`; `index` is numpy's multi-index, `d` integer
  arrays of shape `W`; `y` is the observed data, raw (the weights are applied inside the fit).
- **Derivatives** along directions are the same two classes at a jet shape: `order=(k,)` and the input jets
  `affine_jet(ww, pp)`, with the data as Taylor coefficients (`prepare_probe_derivative_data`,
  `prepare_apply_derivative_data`). A derivative of entries is an `ApplyBatch` at the one-hot jet
  (`index_to_one_hot`).
- **`block_weight`, `full_weight`** (optional, fields of the batch, §4.6): one number per block (a mode at
  a jet slot for probe), and one per measured number of one sample; they multiply in the misfit `½ Σ b² f² r²`.
- **`regularizer`** (optional, see §4.9) adds a term `ρ(x)` to the objective; `IdentityRegularizer(λ)`
  is `½λ‖x‖²`, and composes with every optimizer / geometry / kind.
- **`draw`** (`mc_sgd`, `adam`): your own minibatches (§2.3).
- **`plan`**: how the engine runs the fit, to save memory (§2.5).
- **`hessian='exact'`** (`newton_cg` only) solves with the exact Riemannian Hessian under a trust region
  instead of Gauss-Newton under a line search — the superlinear Newton tail on a nonzero-residual fit
  (§4.12).
- **`hessian='switch'`** (`newton_cg` only) starts with Gauss-Newton and switches to the exact Hessian inside the
  run, once the exact model has predicted the objective clearly better (§4.14).

### 2.2 Build the local model (roll your own optimizer)

If you want to write your own iteration (a custom trust region, a different line search), grab the model:

```python
>>> import t3toolbox.fitting as fitting
>>> x = t3.TuckerTensorTrain.randn(shape, tucker_ranks, tt_ranks)   # the current point
>>> batch = fitting.ApplyBatch((), ww, data)         # its data: apply at no jets
>>> model = fitting.local_model(t3m.MANIFOLD, batch, x)
>>> g  = model.gradient                   # 𝒥ᵀr, a covector (T3Cotangent)
>>> v  = t3m.MANIFOLD.randn(model.frame)  # any tangent at the model's frame
>>> Hv = model.gn_hessian(v)              # 𝒥ᵀ𝒥 v, a covector (the GN normal operator; symmetric PSD)
>>> q  = model.gn_quadratic(v)            # ‖Jv‖²   (ONE forward — the cheap Cauchy/line-search denominator)
>>> bool(np.allclose(float(q), float(Hv.pair(v))))                  # ⟨Hv, v⟩ = ‖Jv‖², one forward vs two
True
>>> d  = t3m.MANIFOLD.riesz(g)            # the Riemannian gradient, a gauged T3Tangent
>>> α  = float(t3m.MANIFOLD.inner(d, d)) / float(model.gn_quadratic(d))  # the Cauchy step length
>>> x_new = model.retract(-α * d)
>>> bool(0.5 * np.sum((x_new.apply(ww) - data) ** 2) < float(model.objective_value))
True

```

`fitting.local_model(geometry, batch, x)` takes a batch of any kind.
The model is generic over the geometry — pass `t3m.MANIFOLD` or `t3m.COREWISE`. On a manifold geometry steps are
`T3Tangent`s at `model.frame` and the gradient and the Hessian products are `T3Cotangent`s there (each member that
takes a step reads the vector, whatever coordinates represent it); on a corewise one `model.base_point` is the point (the model has no frame), steps
are `T3CorewiseTangent`s and the gradient and the Hessian products `T3CorewiseCotangent`s. The build
makes one sweep over the sample and keeps what it computed, so an inner CG does not repeat the sweep per matvec.

`local_model` also takes `hessian='gauss_newton'` (the default) or `'exact'`, and the model it returns is a
`fitting.LocalModel` in that **mode** — derived, never stored: `model.is_exact`. The exact model adds the
curvature term of §4.12 to the Hessian actions and leaves everything else as it was:

| member | Gauss-Newton model | exact model (`hessian='exact'`) |
|---|---|---|
| `objective_value`, `gradient`, `jacobian(p)` | `½‖ω⊙r‖²` (+ `ρ`), `𝒥ᵀω²r` (+ `g_R`, a covector), `𝒥p` | the same |
| `gn_hessian(p)`, `gn_quadratic(p)` | the Gauss-Newton action / form | the same — the Gauss-Newton term alone |
| `hessian(p)`, `quadratic(p)` | `gn_hessian(p)`, `gn_quadratic(p)` | plus the curvature term: the exact Riemannian Hessian |
| `curvature_hessian(p)`, `curvature_quadratic(p)` | raise (structural) | the curvature term alone (it can be negative) |
| `evaluate(p)` | `c + ⟨g, p⟩ + ½ gn_quadratic(p)` | `c + ⟨g, p⟩ + ½ quadratic(p)` |
| `retract(p)` | `geometry.retract(p)` at the model's frame | the same |

```python
>>> emodel = fitting.local_model(t3m.MANIFOLD, batch, x, hessian='exact')
>>> emodel.is_exact, model.is_exact
(True, False)
>>> bool(np.allclose(float(emodel.quadratic(v)),                    # exact = Gauss-Newton + curvature
...                  float(emodel.gn_quadratic(v) + emodel.curvature_quadratic(v))))
True
>>> bool(np.allclose(float(emodel.quadratic(v)), float(emodel.hessian(v).pair(v))))
True

```

### 2.3 Custom minibatching — the `draw`

Stochastic optimizers (`mc_sgd`, `adam`) draw a fresh minibatch each step. You can hand them **any**
function that returns a random sub-batch of the measurements and the scale of its estimate:

```python
>>> def my_draw(rng):
...     idx = rng.choice(120, size=16, replace=False)   # any index expression on YOUR arrays
...     return apply_batch.take(idx), 120 / 16                # the restricted batch, and n / b
>>> x_mb, stats = topt.mc_sgd(t3m.MANIFOLD, apply_batch, x0,
...                           rng, 16, draw=my_draw, max_iter=60, check_every=20)
>>> bool(stats['losses'][-1] < stats['losses'][0])
True

```

`draw(rng) → (batch_B, γ)` returns the subset of probe vectors **and** their measured values, as a batch, and
`γ`, the factor the optimizer multiplies the drawn misfit by so that it estimates the full one at the same magnitude
(`n / b` for a uniform draw of `b` of `n` samples; the regularizer is not scaled). The batch's data metric stays the
weights you gave it: the scale is the estimator's, not the data's.
*Every* slicing scheme — flat random pairs, slice-on-X, slice-on-P — is just a different index expression
*you* write, on *your* arrays. **If you don't pass one, you get the flat default** (`flat_draw`: a uniform
random subset across the whole flattened probe stack `W`). The optimizer never compiles the draw, so it's
unconstrained Python/numpy — or write it in jax on device-resident data to keep the minibatch on the GPU
(only the per-step *kernel* is jitted; see §4.5).

### 2.4 Choosing a geometry

| | **`MANIFOLD`** | **`COREWISE`** |
|---|---|---|
| optimizes | on the fixed-rank manifold (the Riesz map `Π` turns `g` into the Riemannian gradient) | the raw cores `(B, G)`, Euclidean metric |
| retraction | implicit truncated T3-SVD | additive (`cores += step`) |
| start `x0` | the **zero** tensor (orthonormal frame completion makes `J≠0`) | **nonzero** small random (zero cores ⇒ `J=0`) |
| pairs with | `newton_cg`, `mc_sgd` (the gauged `H` is PD) | `adam`, scipy/optax bridges. `newton_cg` runs too, with or without a regularizer: the corewise `H` is gauge-singular, which CG copes with, but expect more steps than on `MANIFOLD` |

`adam` belongs to the corewise geometry. On a manifold geometry it runs, with a warning that it is ill-advised and
unsupported: its per-coordinate moments are taken over the entries of the core representation, which depend on the
gauge and have no meaning on the manifold. It raises `ValueError` where the gradient's arrays do not have the shapes of the
cores, as where a rank of the frame is lower than the start's.

The geometry is **structural, never a flag** — `MANIFOLD ⟺ Π`, `COREWISE ⟺ no Π` is bundled in the
geometry object. Mixing them silently corrupts the result, so they cannot be mixed by accident.

`MANIFOLD` and `COREWISE` each serve a ragged and a uniform `x0`. **Either can be shared** to constrain the Tucker
factors equal within groups of modes: `shared(MANIFOLD, sharing)` restricts the search to the shared-factor
submanifold, `shared(COREWISE, sharing)` to tied cores, and every optimizer works on them unchanged. See
[`sharing.md`](sharing.md).

### 2.5 Many samples in little memory

The working memory of a fit grows with the number of samples it contracts at once. To bound it, chunk the batch and pass
a plan:

```python
>>> chunks = apply_batch.chunked(50)                    # 120 samples as W = (3, 50), 50 at a time
>>> print(chunks.sample[0].shape, chunks.y.shape)
(3, 50, 6) (3, 50)
>>> x_ch, stats = topt.newton_cg(t3m.MANIFOLD, chunks, x0, max_newton=30, plan=fitting.Plan(chunk_ndim=1))
>>> bool(np.linalg.norm(x_ch.to_dense() - A.to_dense()) < 1e-8 * np.linalg.norm(A.to_dense()))
True

```

`batch.chunked(B)` gives the sample stack the shape `(A, B)`, and `Plan(chunk_ndim=1)` says that only the last of its axes is
contracted at once; the `A` chunks run one after another. It is the same fit, to rounding. For the uniform layer:
`batch.pack().chunked(B)`.

The plan reaches every query of the fit: the model, CG, the trial steps, and the display with its validation batch.
Each batch is run by its own shape, so with the same plan a validation batch or a minibatch with one sample axis is
contracted all at once; chunk the validation batch too if it is large. `local_model` and `augmented_start` take `plan=` as
well.

When `B` does not divide the number of samples, the last chunk is filled up with zero samples: zero vectors, whose measured
value is zero, and zero data. They add zero to the objective and its derivatives:

```python
>>> print(chunks.n_measurements, chunks.y[2, 18:23] == 0)
150 [False False  True  True  True]
>>> r = fitting.local_model(t3m.MANIFOLD, chunks, x_ch).residual    # one number per sample, padding included
>>> print(r.shape, r.reshape(-1)[:120].shape)
(3, 50) (120,)

```

- **Entries, and probes of a tensor with one mode**, have no zero sample: there `B` must divide the number of samples, a
  limitation, and `chunked` raises otherwise.
- **Minibatches** may be drawn from a chunked batch. `batch.take(indices)` returns one sample axis, and with
  `n = batch.n_measurements`, padding included, `n / b` keeps the estimate unbiased.
- **What is not bounded:** the batch itself, and what a model holds for each sample, stay in memory. `Plan(hold=())` holds
  nothing, and each product then computes it again.
- **Which `B`:** [`plan_within`](#27-the-chunk-size-and-the-hold-list-for-the-memory-you-have) chooses it for a memory budget, and
  [`measured_plan`](#27-the-chunk-size-and-the-hold-list-for-the-memory-you-have) by timing.

### 2.6 The settings of a plan

(Task by task, with programs to copy: [How do I control the memory and speed of a fit?](howdoi/plans.md))

A plan says how a fit is computed, and never what: every setting gives the same numbers, to rounding.

| Field | What it chooses | Default | A reason to change it |
|---|---|---|---|
| `chunk_ndim` | a chunk is the last `chunk_ndim` sample axes, contracted at once | all | memory (above) |
| `hold` | the [engine's variables](sampling_variables.md) that a model computes once, when it is built, and gives back to every later query | `('xi', 'mu', 'nu', 'eta', 'r')` | longer: faster exact Hessian products; shorter: less memory |
| `first_pairs` | [which two operands a step contracts first](sampling_variables.md#which-two-operands-are-contracted-first) | the smallest intermediate result | speed, where you have measured it |
| `over_orders` | [how jets are multiplied](sampling_variables.md#loops-over-the-jet-orders-and-over-the-sites): `'loop'` or `'scan'` | by layout | jets on a uniform fit: run time against compile time |
| `sites_at_once` | [per-site work all at once](sampling_variables.md#loops-over-the-jet-orders-and-over-the-sites), on the uniform layer with jax | no | speed, for more working memory |
| `compiled` | [each query on jax as one compiled program](sampling_variables.md#on-jax-a-call-is-one-compiled-program), and in `newton_cg(use_jit=True)` each part of a step around CG as one, or operation by operation (CG is one program under `use_jit` either way) | yes | a ragged fit with many modes whose ranks keep changing (compile time), or one whose whole batch at once must fit in memory |
| `mesh` | [the devices over which the samples are split](#28-a-fit-on-several-devices) | none | several GPUs |

The default `hold` is enough for a Gauss-Newton product. An exact Hessian product also reads variables that do not depend on its
direction and are not on the list, so CG computes them again in every iteration. `recomputed_names` lists them, with the numbers
each would hold per sample:

```python
>>> model = fitting.local_model(t3m.MANIFOLD, chunks, x_ch, hessian='exact')
>>> more = fitting.recomputed_names(model)
>>> print(more)
{'w_tilde': 1, 'nu_L_tilde': 5}
>>> plan = fitting.Plan(chunk_ndim=1, hold=fitting.Plan().hold + tuple(more))
>>> x_ex, stats = topt.newton_cg(t3m.MANIFOLD, chunks, x0, max_newton=30, hessian='exact', plan=plan)
>>> bool(np.linalg.norm(x_ex.to_dense() - A.to_dense()) < 1e-8 * np.linalg.norm(A.to_dense()))
True

```

A name is skipped where it would not help: the kind or the geometry does not have it, it depends on a direction, or neither the
model's gradient nor its Hessian product reads it. So one list serves probes, applies and entries, and both phases of
`hessian='switch'`. A name that is no variable of the engine raises.

### 2.7 The chunk size and the hold list for the memory you have

`plan_within` chooses both, for a budget in bytes:

```python
>>> lots = fitting.ApplyBatch((), [np.random.randn(100000, N) for N in A.shape], np.random.randn(100000))
>>> plan, B, account = fitting.plan_within(t3m.MANIFOLD, lots, x0, memory=40e6)
>>> print(B is not None, account['total'] <= 40e6)
True True
>>> chunks = lots.chunked(B)                                         # then newton_cg(t3m.MANIFOLD, chunks, x0, plan=plan)

```

Give it what the fit will be given: the geometry, the start, the regularizer and the `hessian=` mode. `plan=` is where to start: its
`hold` is kept if there is room, its other settings always. `B` is `None` when the whole batch fits at once; then fit the batch as
it is. If nothing fits, it raises, with the memory of the batch alone, of its padding and of the smallest plan. For a batch that cannot be
padded (§2.5) it tries only the chunk sizes that divide its number of samples. It returns no chunk smaller than
the smallest it measures, 256 samples on jax and 16 on numpy: small chunks are slow (on an NVIDIA A100, one Gauss-Newton product
with jets took 2394 ms one sample at a time, 28 ms at 256 and 7 ms at 4,096).

`B` is the largest that fits. The hold list is given up (`hold=()`) before the chunk shrinks: on a GPU, holding
nothing made a Gauss-Newton product about a sixth slower, and a small chunk made it several times slower. `B` stops growing where the
working memory reaches `enough`, 4 GB by default, since larger chunks were no faster. That was measured on one kind of GPU, an NVIDIA A100;
`enough=None` removes the limit.

The account is the prediction, in bytes:

| Entry | What it counts |
|---|---|
| `'batch'` | the batch in its chunks, with its padding |
| `'held'` | what a model holds: `plan.hold`, for every sample |
| `'working'` | the most that one query takes besides: building the model, the gradient, or a Hessian product |
| `'total'` | `batch + held + working`; an optimizer frees a model before it builds the next |
| `'hold_given_up'` | 1 if the hold list was given up, else 0 |

The batch and what is held are exact. The working memory is an estimate. **On jax arrays** the queries are compiled and not run, at two
small chunk sizes and then at the one chosen, and XLA says what memory each needs; on a GPU its figures came within 7% of the real peak.
They are the figures of compiled queries also where the plan has `compiled=False`. **On numpy arrays** they are run on
a few samples and their peak is measured. For a fit with `use_jit=True`, pass jax arrays. A call takes from seconds to a minute.

What the account leaves out, and the budget should leave room for:

- your other arrays, the batch before it was chunked among them, if you keep it;
- the models that a `callback` of yours keeps (`info`, or `info.lm`): each holds `'held'` bytes for as long as it is kept;
- arrays of the size of the point: its frame, and the vectors of CG;
- other devices: it sizes one, with the whole batch on it;
- jax's own reserve. By default jax takes most of a GPU's memory at the start, whatever the fit needs; that is
  [jax's setting](https://docs.jax.dev/en/latest/gpu_memory_allocation.html), and yours to change.

#### A plan chosen by timing

Most fits do not need this. The defaults, the smallest intermediate result and a chunk from the memory budget, do well on many problems.
`measured_plan` is for the last speed on a particular one, before a long fit, and can take many minutes (the costs are below). It starts
from `plan_within`'s answer and times the fit's own Hessian product under other settings, one setting at a time. It takes the same arguments,
and its plan and `B` are used the same way:

```python
>>> some = fitting.ApplyBatch((), [np.random.randn(1000, N) for N in A.shape], np.random.randn(1000))
>>> plan, B, table = fitting.measured_plan(t3m.MANIFOLD, some, x0, memory=40e6, hessian='exact', pairs=False)
>>> print(plan.over_orders, plan.sites_at_once, plan.compiled)       # no jets, and not uniform: nothing to try
None False True
>>> print(len(table), list(table[0]))
4 ['setting', 'value', 'seconds', 'memory', 'kept']
>>> print([row['setting'] for row in table])
['start', 'chunk', 'chunk', 'hold']
>>> chunks = some if B is None else some.chunked(B)                  # then newton_cg(..., hessian='exact', plan=plan)

```

It tries, in this order:

| Setting | What is tried | When |
|---|---|---|
| `chunk` | a quarter, half, double and four times `B` | where the batch allows the size |
| `over_orders` | the other of `'loop'` and `'scan'` | with jets |
| `sites_at_once` | the other value | uniform, on jax |
| `hold` | the plan's list with what `recomputed_names` adds | if it adds anything; also the plan's own list, if `plan_within` gave it up |
| `first_pairs` | every pair at each step of three operands | unless `pairs=False` |

A candidate that does not fit in `memory`, by the account above, is not run. A change is kept if it saves more than `margin` of the
time, 3% by default; repeated timings differ by a percent or two. Each row of the table is one candidate: the seconds of one product, the
memory in bytes, and whether it is in the plan returned. With `hessian='switch'` the exact product is timed.

- **The search over pairs is the slow part**, and `pairs=False` skips it. On jax a candidate takes about four compiled programs, three for XLA's
  figures of its memory and the product, and there are three candidates at each step of three operands: 6 steps in an apply Gauss-Newton product, 24 in an
  exact one of probes with jets. Some pairs took XLA minutes to compile on a GPU, and a compile cannot be interrupted from inside the process.
- **What it costs, and what it gained.** On an NVIDIA A100:

  | Call | Problem | Time of the call | The product became |
  |---|---|---|---|
  | the default | medium, applies, Gauss-Newton | 190 s, 102 programs | 1.47 times faster, by the pairs alone |
  | the default | medium, probes with jets, exact | stopped at 20 minutes, at the last of the 24 steps | no pair had gained 3% |
  | `pairs=False` | eight large ones, of both kinds | 23 to 197 s, 31 to 43 programs | 1.06 to 1.68 times faster |

  (Medium: `d = 6`, mode size 64, ranks 8. Large: `d = 8`, mode size 128, ranks 16. Measured before the quarter-size chunk was added, one candidate more.) On a
  CPU with four cores, ten calls with `pairs=False` on small problems (`d = 6`, mode size 40, ranks 6) took 22 to 51 programs and 10 to 110 s.
- **When it is worth it.** Before a long fit, or for the top level of a rank ladder. For a short fit, use `plan_within`.
- **Leave room for a second batch.** Timing puts a copy of the batch, in its chunks, beside the one you gave, and the account does not count it. Give a
  numpy batch with a jax start (`x0.to_jax()`), and only the copy is on the GPU.
- **Set XLA's flag first.** [The setting for jets](howdoi/gpu.md#an-xla-setting-for-jets) changes which chunk is fastest, and jax reads it when it
  starts, so `measured_plan` cannot try it.

### 2.8 A fit on several devices

Split the samples of the batch over the devices with jax, and name the mesh in the plan:

```text
from jax.sharding import Mesh, NamedSharding, PartitionSpec

mesh = Mesh(np.array(jax.devices()), ('w',))                      # say, 4 GPUs
m = len(batch.order)                                              # the jet axes come before the samples
split = NamedSharding(mesh, PartitionSpec(*[None] * m, 'w'))
batch = batch.chunked(1000)                                       # W = (A, 1000): A must be a multiple of 4
batch = dataclasses.replace(batch, sample=[jax.device_put(w, split) for w in batch.sample],
                            y=jax.device_put(batch.y, split))     # for probes, y is a list too; the weights stay as they are
x, stats = newton_cg(MANIFOLD, batch, x0, use_jit=True, plan=Plan(chunk_ndim=1, mesh=mesh))
```

Each device works on its own samples (here `A / 4` chunks, one after another), and what the model holds for a sample stays with
it. The tensor and the sums are on every device. It is the same fit, to rounding. The rules are those of
[the engine](sampling_variables.md#samples-on-several-devices).

- **Pack and chunk first, then split.** Packed vectors have the modes in front, so their sample axis is one later.
- **`plan_within` plans for one device**, a limitation: with a mesh in its `plan` it raises. Call it without the mesh, on one device's share of
  the batch and that device's memory; then put the mesh on the plan it returns, and split a number of chunks that is a multiple of the number of devices.
- **Every batch of the fit is split**, a validation batch included: its first sample axis is a multiple of the number of devices.
- **Minibatches are not supported.** A draw picks samples by their number in the whole batch, which moves them between devices.

---

## 3. The pieces (structure)

Fitting is below, the optimizers above: the fitting side holds the data and the model at a point, and an optimizer is an
algorithm that drives that model.

```
   t3toolbox/optimizers.py      gradient_descent, mc_sgd, adam, newton_cg     (frontend objects in and out)
   t3toolbox/fitting.py         the batches, local_model, augmented_start
   t3toolbox/manifold.py        MANIFOLD, COREWISE, shared(...)
   ───────────────────────────  below, the same on raw .data: what the frontend calls ───────────────────
   backend/optimization/
       optimizers.py            the algorithms; no T3 algebra
       fitting.py               the batches, fit_variables, local_model, point_objective, flat_draw, augmented_start
       geometry.py              GeometryOps: the manifold and corewise geometries, ragged and uniform
       regularization.py        Regularizer, IdentityRegularizer
   backend/sampling/            the engine: every quantity of the fit, from one sweep over the sample
```

- **A batch** is the measurements: the sample, the data `y` and the two weights (§4.6). It checks that its fields fit
  together when it is made, and it is checked against the point where the two meet. Ragged for a `TuckerTensorTrain`; for a
  `UniformTuckerTensorTrain`, pack it once with `batch.pack(N=x.N)`. `batch.take(indices)` is the batch of some of its
  samples.
- **A geometry** has the point's frame, the Riesz map, the retraction and the inner product.
  [`GeometryOps`](#t3toolbox.backend.optimization.geometry.GeometryOps) lists every member. What a geometry can compute
  once per frame and reuse (the shared-factor companion) it returns from `precompute`, and the model keeps it
  ([`contributor/precompute_and_caching.md`](contributor/precompute_and_caching.md)).
- **The local model** is built by `local_model(geometry, batch, x)` and does not change after: its value, gradient,
  Hessian products and retraction (§2.2). The frontend and the backend have one each, of the same name. The backend's
  members that take a vector read gauged coordinates (tied on a shared geometry), as CG's iterates are; the frontend's
  gauges a tangent before handing it down.
- **An optimizer** takes a geometry, a batch and a start. `mc_sgd` and `adam` also take a `draw`; the default is
  `flat_draw(batch, batch_size)`.

---

## 4. Design properties you can rely on

### 4.1 Geometry is a bundle, not a flag

`MANIFOLD ⟺ gauge Π`, `COREWISE ⟺ no Π` is **structural** — bundled in the geometry object, never a
boolean. The gauge projection is not an option you toggle; it *defines* whether you're optimizing on
the manifold or the raw cores. A flag would invite mixing the gauged gradient with the ungauged
Hessian, which silently corrupts the result; bundling makes that unrepresentable. One
geometry-generic model serves both, so every optimizer works with either geometry.

### 4.2 The Gauss-Newton model is *exact*, not an approximation

The sampling forwards (`apply`/`entries`/`probe` and their jets) are **linear in the ambient
tensor**, so the least-squares objective `φ(T) = ½‖A·T − y‖²` is *exactly quadratic*, and its
Gauss-Newton Hessian **is** the true ambient Hessian — the second-order term Gauss-Newton normally
drops is identically zero. The model `m(p)` is therefore the **exact** restriction of the objective
to the affine tangent space `x + T_xM`, not a second-order approximation. Two practical
consequences: the only approximation in a Newton-CG fit is the manifold linearization itself (the
model is trustworthy at any step size the retraction tolerates), and dense ground-truth oracles can
check the model to machine precision (~1e-13) — which is how the fitting layer is verified.

**The qualifier:** the Gauss-Newton model is exact on the *affine tangent space*, not on the manifold. The
manifold curves away from its tangent space, and where the residual is nonzero that curvature is a
genuine second-order term of the objective along the retraction; Gauss-Newton drops it, and converges
linearly at a rate it sets. `hessian='exact'` adds it (§4.12).

### 4.3 Frame-sweep reuse: inner iterations are cheap

The Jacobian's expensive, `W`-scaling part — the **frame edge variables** (`xi`/`mu`/`nu`/`eta`, and
their order-jets for derivatives) — depends only on the frame + the sample vectors, **not** on the
tangent direction or the residual. So it is computed **once per frame**, when the model is built, and handed back to
every later `J`/`Jᵀ` (`model.held`; in the backend, the `held=` argument). An inner CG solve fixes the frame
across many matvecs, so it pays for the sweep once, not per matvec. What is kept is
lean (apply/entries) or full (probe) — a deliberate memory tradeoff; the reasoning is in
[`contributor/fitting_internals.md`](contributor/fitting_internals.md). A plan's `hold` changes what is kept
([§2.6](#26-the-settings-of-a-plan)).

### 4.4 Minibatching is your function, not library policy

A stochastic step needs, each iteration, a random *sub-problem* (a subset of the measurements +
their data), and the most flexible way to produce one is to let you index your own arrays.
Slice-on-X, slice-on-P, flat random pairs — all are one-line index expressions you control; the
library needs **zero** knowledge of your data layout. `batch.take(indices)` serves the common case, a flat choice of
samples, and is what the default draw uses; a draw that builds its own smaller batch bypasses it entirely.

### 4.5 jit composes for free; the draw stays outside the compiled kernel

The numpy/jax dispatch is inferred from the input array types at the lowest level (no `use_jax`
threading), so a single kernel runs numpy-eager, jax-eager, or jit-compiled. **`use_jit=True`** (on
`mc_sgd`/`adam`/`newton_cg`) compiles the per-step kernel — gradient → step → retract — as one program; in `newton_cg`
it compiles the inner CG loop as one `lax.while_loop`, and each other part of a step (the frame at the new point, the
Riesz map, the retraction, ...) as one program too, unless the plan says [`compiled=False`](#26-the-settings-of-a-plan). Asking for jit is opting into "jax world": the optimizer
**auto-converts** the inputs (`x0` and the batch) onto jax, so a `use_jit=True` call on numpy
data **returns a jax-backed result** in jax's default **float32** (enable `jax.config.update(
"jax_enable_x64", True)` first if you need float64), and, if jax is not installed, **warns and runs eager on numpy** — the
request is honored or explained, never silently dropped. On some GPUs jax's default computes float32 matrix products to
about three digits; a float32 fit on a GPU warns while that default is in place, and
[How do I run on a GPU?](howdoi/gpu.md#float32-on-a-gpu) says what to set. (Passing jax inputs yourself is equivalent;
the convert is a no-op.) **The draw runs *outside* the compiled kernel** — its fixed-size minibatch arrays flow in
as the kernel's inputs, so the kernel compiles **once** (constant shapes) and is reused. This keeps
your draw unconstrained (any numpy/jax indexing, never compiled) while the heavy kernel is jitted.
For GPU scale: keep the data resident on device and write the draw in jax → the minibatch is
produced on-device and consumed on-device, with no per-step host↔device transfer (only a random key
crosses).

### 4.6 The weights: a block weight and a full weight

The misfit weighs the residual `r = S(x) − y` with two optional weights, fields of the batch
(`ProbeBatch(order, sample, y, block_weight=b, full_weight=f)`), which multiply:
`½ Σ b² f² r²`, and the gradient is `𝒥ᵀ b² f² r`. The forward and the data stay raw, in a minibatch too:
the weights enter only the misfit and its derivatives. With no weight (`None`) every factor is one. Elsewhere on
this page `ω` stands for the two together, `ω = b f`.

| | one number per | its shape, exactly: probe | apply | entries |
|---|---|---|---|---|
| **block weight** `b` | block: a mode at a jet slot (probe), a jet slot (apply), all of the data (entries) | `(d,) + F` | `F` | `()` |
| **full weight** `f` | measured number of one sample: the shape of `z` without `W` | `d` arrays, `F + C + (Nᵢ,)` | `F + C` | `C` |

`F` is the box of jet slots (`order` plus one on each axis), `W` the samples, `C` the stack of base points
(§4.10). The weights define an inner product on the data of one sample, the same for every sample. Each axis of `C`
in a full weight may be its size or 1, meaning the same for every model of the stack. The mode, the jet slots
and the mode edge are the parts of one measurement: a size of 1 there is refused, since a weight per mode or per slot
is a block weight. A probe full weight's `d` arrays share one pattern of 1s, so that they pack into one array: a
limitation of packing, not of the mathematics (write a shared axis out with `np.broadcast_to`).

**The block weight** is what the library's own scaling builds: `equalizing_weight` (every mode and order
counts about equally), the `k!` factors of derivative data (`prepare_probe_derivative_data`,
`prepare_apply_derivative_data`), a noise level per mode. Derivative orders span many decades, which wrecks
the Gauss-Newton conditioning, and a weight per order rebalances them; a weight per order shared by every
mode of a probe is tiled to the block shape, `np.tile(per_order, (d, 1))`. A weight per mode is the
inverse-noise weight `1/σᵢ` when the modes are measured at very different precisions; see
[`examples/fit_per_mode_weight_probes.py`](https://github.com/NickAlger/T3Toolbox/blob/main/examples/fit_per_mode_weight_probes.py).

**The full weight** weighs each measured number of a sample: a weight per coordinate of a mode is
`F + (1,)*len(C) + (Nᵢ,)`.

```python
>>> # probe_derivatives: down-weight the noisy high orders AND discount a coarse mode, independently:
>>> ww3, pp3 = [w[:20] for w in ww], [p[:20] for p in pp]                      # 20 probes is plenty here
>>> y3 = derivative_data('probe', A, ww3, pp3, 3)                              # derivatives, len=d, (order+1)+W+(Ni,)
>>> mode_w, order_w = [1.0, 0.6, 0.3], [1.0, 0.5, 0.3, 0.2]                    # (d=3,) and (order+1=4,)
>>> blocks = np.outer(mode_w, order_w)                                          # one per (mode, order), (3, 4)
>>> y, block, _ = fitting.prepare_probe_derivative_data((3,), y3, blocks)      # the Taylor block weight, k! blocks
>>> batch = fitting.ProbeBatch((3,), affine_jet(ww3, pp3), y, block_weight=block)
>>> model = fitting.local_model(t3m.MANIFOLD, batch, x)
>>> np.shape(block)                                                             # the block shape (d,) + F
(3, 4)
>>> # plain probe: a block weight of one number per mode, and a full weight of one per coordinate:
>>> b = np.array([0.5, 1.0, 2.0])                                               # (d,)
>>> f = [np.linspace(1.0, 2.0, N) for N in shape]                               # (Ni,): the same for every sample
>>> batch = fitting.ProbeBatch((), ww, pdata, block_weight=b, full_weight=f)
>>> model = fitting.local_model(t3m.MANIFOLD, batch, x)
>>> r = [zi - yi for zi, yi in zip(x.probe(ww), pdata)]
>>> bool(np.isclose(float(model.objective_value), 0.5 * sum(np.sum((b[i] * f[i] * r[i]) ** 2) for i in range(3))))
True

```

A batch checks itself when it is made, before there is a tensor: the data and the weights against the sample. The
refusal names the two fields and the axis:

```python
>>> per_mode = [np.ones(1) for N in shape]                                      # an edge of 1: refused
>>> fitting.ProbeBatch((), ww, pdata, full_weight=per_mode)                     # doctest: +ELLIPSIS
Traceback (most recent call last):
    ...
ValueError: ProbeBatch: self.full_weight[0] and self.sample[0] disagree on N[0].
...

```

#### A weight on a sample: rescale the sample

No weight of a batch depends on the sample. A weight `s ≥ 0` on a sample is that sample rescaled, since the measured value is
linear in each of its vectors:

| | multiply the vectors by | multiply the data by |
|---|---|---|
| **apply** | `s`, one of them (or `s^(1/d)`, each) | `s` |
| **probe**, `d ≥ 2` | `s^(1/(d-1))`, each | `s` |

The residual of the sample is then multiplied by `s`, so the objective, the gradient and the Hessian products are those of
the weighted misfit `½ Σ_w s_w² ‖r_w‖²`. With jets, multiply every slot of the vector's jet, and every slot of the data.

```python
>>> s = np.random.rand(120)                                                     # a weight for each sample ...
>>> s[:20] = 0.0                                                                # ... and 20 samples left out
>>> T = x.to_dense()                                                            # the weighted misfits, written out:
>>> r = np.einsum('ijk,wi,wj,wk->w', T, *ww) - data
>>> f_apply = 0.5 * np.sum(s ** 2 * r ** 2)
>>> r = [np.einsum('ijk,wj,wk->wi', T, ww[1], ww[2]) - pdata[0],
...      np.einsum('ijk,wi,wk->wj', T, ww[0], ww[2]) - pdata[1],
...      np.einsum('ijk,wi,wj->wk', T, ww[0], ww[1]) - pdata[2]]
>>> f_probe = 0.5 * sum(np.sum((s[:, None] * ri) ** 2) for ri in r)
>>> batch = fitting.ApplyBatch((), [s[:, None] * ww[0], ww[1], ww[2]], s * data)
>>> bool(np.isclose(fitting.local_model(t3m.MANIFOLD, batch, x).objective_value, f_apply))
True
>>> batch = fitting.ProbeBatch((), [s[:, None] ** (1 / 2) * w for w in ww],     # d - 1 = 2
...                            [s[:, None] * yi for yi in pdata])
>>> bool(np.isclose(fitting.local_model(t3m.MANIFOLD, batch, x).objective_value, f_probe))
True

```

What keeps the sample axes, such as the model's `residual`, comes out multiplied by `s`. For applies, `s = 1 / abs(y)` gives the
relative misfit. Not available this way: a weight on an entry, whose sample is an index; on a probe of a tensor with one
mode, which does not depend on the sample; and a weight that varies from sample to sample within one probed vector, or
between the jet slots.

### 4.7 The corewise gradient is hand-rolled — and outperforms autodiff

A natural question: why does the library hand-code the corewise (Euclidean) gradient instead of
just using `jax.grad`? Because the hand-rolled sweeping/probing contractions, jit-compiled,
**outperformed `jax.grad` for the corewise gradient in the maintainer's benchmarks — sometimes
substantially** (frame-sweep reuse plus no autodiff-graph overhead). As with all performance
statements in this library, treat it as regime-dependent rather than absolute — but corewise is not
a "just use autodiff" stand-in. It also gives you a matrix-free Gauss-Newton operator
(`JᵀJ`-vector products, awkward for autodiff via double-backprop) and an autodiff-free numpy path,
inside the same geometry framework as the manifold.

### 4.8 Where's L-BFGS?

Deliberately not a library optimizer. For a *Euclidean* (corewise) L-BFGS, the value is scipy's
battle-tested Wolfe line search — so the intended pattern is the **scipy bridge**
(`examples/fit_hilbert_from_entries_lbfgs.py`: the corewise gradient feeds
`scipy.optimize.minimize(method='L-BFGS-B')` directly). A *Riemannian* L-BFGS (with vector
transport — the quasi-Newton method only this library could provide) is deferred.

### 4.9 Regularization: an optional objective term

Any fit takes an optional **regularizer** that adds a term `ρ(x)` to the objective:
`½‖ω⊙(S(x) − y)‖² + ρ(x)`. Pass it as `regularizer=` to any optimizer — it composes with every
geometry, sampling kind, and the ragged/uniform layers, because it acts on `x`, not on the
measurements. The one shipped regularizer is **identity (Tikhonov)**, `ρ(x) = ½λ‖x‖²`:

```python
>>> x_opt, stats = topt.newton_cg(t3m.MANIFOLD, apply_batch, x0, max_newton=10,
...                               regularizer=topt.IdentityRegularizer(1e-3))   # λ = 1e-3
>>> last = stats['history'][-1]
>>> sorted(k for k in last if k in ('objective', 'misfit', 'regularization'))
['misfit', 'objective', 'regularization']
>>> bool(last['regularization'] > 0.0)          # λ‖x‖²/2 -- the term λ contributes
True

```

`ρ` is measured in the **geometry's own metric**: on `MANIFOLD` it is the Hilbert–Schmidt ridge
`½λ‖x‖²_HS` (its Gauss–Newton term is exactly `+λI`, conditioning the poorly-determined tangent
directions); on `COREWISE` it is weight decay `½λ Σ_c ‖core_c‖²`.

- **Choosing λ.** There is no universal value — sweep it and pick by a **held-out validation** set
  (the training misfit only ever prefers `λ = 0`, so it can't choose λ). Worked recipe:
  [`examples/fit_hilbert_regularized.py`](https://github.com/NickAlger/T3Toolbox/blob/main/examples/fit_hilbert_regularized.py).
- **Watching it.** `newton_cg(..., verbose=True)` prints the objective split `obj = misfit + reg` each
  iteration; the same `misfit` / `regularization` fields ride along in `stats['history']`
  (`regularization` is `None` when no regularizer is attached) — read them to see how hard λ is pulling.
- **Stochastic optimizers.** `mc_sgd` / `adam` scale the drawn batch's misfit by the draw's `γ = n / b` and leave
  `ρ` unscaled, so the step objective estimates the full objective and λ keeps the same meaning whatever batch size you
  use — you do **not** rescale λ by hand.
- **Custom regularizers.** `IdentityRegularizer` is one subclass of `Regularizer`
  (`backend.optimization.regularization`); your own subclass supplies the term's value, gradient, Hessian product and
  quadratic form, and drops into the same slot. (An inverse-singular-value prior on the matricizations and unfoldings, after
  Grasedyck–Kramer, is future work.)

---

### 4.10 Stacked points: build the model, not the fit

A **stacked** point carries a batch of base points `C`, and every objective is then an array of shape
`C` — one value per element. The Gauss-Newton model handles that fine: `local_model`
accepts a stacked point and returns a model with a shape-`C` objective and a matching
per-element gradient, so **driving your own loop over a stacked fit works**. The data `y` have the stack's axes too, each
its size or 1 (data shared by the stack).

The four library optimizers do **not** support it, and raise `NotImplementedError` if you try. Their
convergence tests, Armijo line searches, and plateau detection all reduce the objective with a Python
`float()`, which a shape-`C` array cannot satisfy. Fit the elements separately
(`backend.algebra.stacking.unstack`) or roll your own loop. Stacked optimization is a possible future feature.

A regularizer keeps the stack too: the model of a stacked point has one objective, gradient and Hessian for each element,
each with its own regularization term.

---

### 4.11 A zero start makes the ragged and uniform layers diverge

A zero point has no preferred orthonormal frame, so the completion the two layers pick differs — same
objective, different gradient, and from there different iterates. On a well-conditioned `apply` fit both
still converge to the same answer; on an ill-conditioned `entries` fit they need not (measured: from
zero, ragged reached `8.8e-16` where uniform stalled at `8.49`; from a small random start both reached
`~2e-10`). The layers agree to ~1e-14 per step from **any nonzero** start.

So "a zero start is fine on the manifold" — true, and still the simplest thing to do — is a statement
about one layer at a time, not a promise that the two layers will track each other. If you are comparing
representations, start nonzero. (The optimizers' *reference* `‖g₀‖` is not part of this divergence: it
is evaluated at a canonical zero-point frame whose real blocks are the same on both layers — §5.)

### 4.12 The exact Hessian and the trust region

`newton_cg(..., hessian='exact')` solves each Newton step with the **exact Riemannian Hessian**,

```
H p = 𝒥ᵀω²𝒥 p  +  Lᵀ(K_{Aᵀω²r} − K_{grad f}) L p  (+ H_R p)        a covector, for p in gauged coordinates
```

the Gauss-Newton term plus the manifold's curvature (the Weingarten term of Absil, Mahony & Trumpf 2013):
`L` lifts the gauged frame coordinates to raw core directions, `K_{Aᵀω²r}` is the kind's
`corewise_hessian` (the derivative of its corewise transpose at the fixed weighted residual) and
`K_{grad f}` the same second derivative of `⟨grad f, Φ(θ)⟩` at the misfit gradient — together, the
residual's normal part paired with the manifold's second fundamental form. On a corewise geometry it is
the plain Hessian of `f ∘ Φ` in the cores (no lift, no gradient term). Every sampling kind implements it,
on every geometry and representation — `MANIFOLD` / `COREWISE` and `shared(...)` of each, on both layers. The same `hessian='exact'` builds an exact local model
(`local_model`, §2.2). The derivation is the math note
[`exact_hessian_two_hole.pdf`](exact_hessian_two_hole.pdf); the design record is
[`contributor/curvature_internals.md`](contributor/curvature_internals.md).

**When it helps.** On a **nonzero-residual** fit — noisy data, or a target the ranks cannot represent —
Gauss-Newton converges linearly, at a rate set by the term it drops (on the history rows, `|1 − ρ|` and the
ratio of successive gradient norms both measure it), while the exact Hessian gives the Newton tail. On a
probe-derivative fit from a zero-padded warm start (orders 0–2, 5 % noise, rank 2 → 3), Gauss-Newton with its line
search took 39 steps and 130 Hessian-applies, the exact Hessian with its trust region 10 and 28; on a
seeded set of shared and unshared restarts of one such problem, 3.5–5× fewer outer steps and 5–6.6× fewer
CG iterations, 1.6–2× less wall time. Where the residual vanishes at the solution (noise-free data at the
true ranks) Gauss-Newton is already fast and the curvature term only adds cost. Far from a minimizer — a
cold zero start, or the first steps after a zero-padded warm start — the exact Hessian can be indefinite, so
the trust region limits the early steps, and it can settle in a different local minimum than Gauss-Newton
would (measured downstream from a zero-padded warm start: a verified minimum about 12 % above Gauss-Newton's).
A Gauss-Newton warm start followed by exact steps is the natural pattern — the schedule is yours to choose
(every knob is a `newton_cg` keyword, per call), or `hessian='switch'` picks the moment to change inside one call
(§4.14).

```python
>>> np.random.seed(1)
>>> target = t3.TuckerTensorTrain.randn(shape, (3, 3, 3), (1, 3, 3, 1))     # rank 3: our rank-2 fit cannot match it
>>> y = [z + 0.01 * np.random.randn(*z.shape) for z in derivative_data('probe', target, ww3, pp3, 1)]
>>> y_taylor, block_taylor, _ = prepare_probe_derivative_data((1,), y)
>>> pd_batch = ProbeBatch((1,), affine_jet(ww3, pp3), y_taylor, block_weight=block_taylor)
>>> xw, _ = topt.newton_cg(t3m.MANIFOLD, pd_batch, x0, max_newton=8)
>>> kw = dict(max_newton=60, gtol_rel=1e-10, g0_reference='warm_start')   # a tight stop, from xw
>>> _, gn = topt.newton_cg(t3m.MANIFOLD, pd_batch, xw, **kw)
>>> _, ex = topt.newton_cg(t3m.MANIFOLD, pd_batch, xw, hessian='exact',
...                        cg_forcing_power=1.0, **kw)
>>> ex['stop_reason'] in ('gradient', 'objective_floor')    # exact converges to the resolution floor ...
True
>>> ex['newton_steps'] <= 10 and ex['newton_steps'] < gn['newton_steps']    # ... in fewer steps ...
True
>>> rel = lambda st, k: st['history'][k]['gnorm'] / st['history'][0]['gnorm']
>>> rel(ex, 5) < 1e-8 < rel(gn, 5)    # ... because GN is linear to the end: five steps in, exact is at the floor
True
>>> row = ex['history'][0]
>>> row['hessian'], row['step_control'], row['tr_accepted']
('exact', 'trust_region', True)

```

**The API.** Four `newton_cg` keywords, the same on the frontend and the backend:

| keyword | default | meaning |
|---|---|---|
| `hessian` | `'gauss_newton'` | `'exact'` for the exact Riemannian Hessian (case-insensitive) |
| `step_control` | `None` | `'line_search'` (Armijo along the retraction; the Gauss-Newton default) or `'trust_region'` (the exact default, since the exact Hessian is indefinite away from a minimizer); either works with either Hessian |
| `tr_radius0` | `None` | the initial trust radius `Δ0`; `None` is 1.1 times the Gauss-Newton Cauchy step length `‖g‖³/⟨g, H_GN g⟩`: a little more, so that the first Gauss-Newton CG step is inside the region and not on its edge by rounding |
| `curvature_damping` | `None` | the lift's damping `ε`, relative to `‖X‖_HS`; `None` is the geometry's default `1e-6` |

An option where it would have no effect raises (structural): `tr_radius0` with the line search,
`on_line_search_failure='accept'` with the trust region, `curvature_damping` with Gauss-Newton or on a
corewise geometry. The trust region is Steihaug–Toint: CG (on the sandwiched system `Π H Π p = −Π g`, `Π` the geometry's Riesz map,
so its iterates are gauged and `‖p‖` is the geometry's norm) inside `‖p‖ ≤ Δ` steps to the boundary on
nonpositive curvature or when it would leave the region, then **one** trial retraction is accepted iff
the actual-over-predicted decrease `ρ > 0.1`; `Δ` shrinks to `¼‖p‖` when `ρ < 0.25` and doubles (capped at
`10⁴·Δ0`) when `ρ > 0.75` on a boundary step. A rejected trial keeps `x` and its local model, and counts
toward `max_newton`.

**The forcing power.** `cg_forcing_power` is `0.5` by default in **both** modes. With `hessian='exact'`,
`cg_forcing_power=1.0` gives the **q-quadratic** tail (measured: `e_{k+1} ≤ 0.92·e_k²` over the asymptotic
steps), and `0.5` a superlinear one of order about 1.5 — less CG per step, a step or two more.

**Cost.** An exact Hessian-apply costs about 3–4× a Gauss-Newton one (measured 2.8–3.9× on numpy CPU
across the six kinds and two problem sizes; 1.9–3.5× on downstream probe-derivative fits); its memory peak
is about twice the Gauss-Newton transpose's. Per Newton step the model does **one** misfit transpose
(shared by the gradient and the curvature term) plus one small T3-to-T3 sweep and `2d − 1` small SVDs (the
lift's `d` Tucker and `d − 1` bond pseudo-inverses); it adds no `W`-sized state. Under `use_jit=True` the
exact CG compiles once per run, like Gauss-Newton's (about 1.5× the compile time).

**Restarts need nothing special.** From a zero-padded warm start ([`rank_continuation.md`](rank_continuation.md))
the new directions have zero singular values; the lift's clipped pseudo-inverse drops them (the Hessian
is Gauss-Newton in those directions, while the gradient still moves along them) and the trust region
bounds the step, so exact mode runs from the restart as from any other point (on a shared geometry, see
[`sharing.md`](sharing.md)); it can still settle in a different local minimum than Gauss-Newton from
there ("When it helps" above). The exact model is also exact at frames that are not minimal (Tucker or TT
slack), and the backend `newton_cg` runs from them without reducing them (the frontend reduces a ragged
manifold `x0` to minimal ranks first, in either mode).

**Reading the display.** With `verbose=True` an exact trust-region row prints its step segment as
`TR Δ … ✓` (accepted) or `✗` (rejected — the next row starts from the same point), CG's status `∂` for a
boundary stop, and appends `κ σ ε`:

- `κ = pKp / (pHp − pKp)` — the curvature term's curvature along the step relative to the Gauss-Newton
  term's (`pKp` in the history; `pHp − pKp` is the Gauss-Newton part). Near 0, Gauss-Newton would have predicted the step well; `|κ|` of order 1 or more is where
  the exact Hessian earns its cost.
- `σ` (`lift_sigma_min`) — the smallest singular value the lift inverts (the bond and Tucker spectra; a
  shared group's spectrum `s_g` in place of its modes' own). The curvature term carries `1/σ`, so the
  quadratic model's validity radius is about `σ`: a small `σ` means a nearly rank-deficient point, where
  the Hessian is strongly indefinite and the trust region stays small.
- `ε` (`lift_eps`) — the absolute lift damping, `curvature_damping · ‖X‖_HS`: the Hessian is exact in the
  directions with `σ ≫ ε` and damped toward Gauss-Newton in those with `σ ≲ ε`.

The last row reads `| stop: <reason>` when the run did not end on the gradient test. **`objective_floor`
is not a failure**: a rejected trial predicted a change below the objective's floating-point resolution,
so the attainable accuracy is reached (the gradient test simply cannot fire at that tolerance);
`trust_region_floor` means rejections drove `Δ` below `10⁻¹²·Δ0`.

**Where the curvature vanishes.** The curvature term lives where the representable set is curved. At a
slot of **maximal** rank (a Tucker rank equal to its mode size, a TT rank equal to the product of its
neighbours) the set is flat in that slot's directions and the term has no component there; at `d = 1`
every slot is maximal, so on the manifold geometries the exact model *is* Gauss-Newton (it skips the
work), while the corewise `d = 1` exact Hessian is still the plain Hessian of `f ∘ Φ`. No special case
is needed in between: the formula gives zero there by itself.

### 4.13 Timing a Newton run

`newton_cg(..., timing=True)` records where a run's time goes. Each history row's `wall_time` window is split into
**phases**, with jax's compile wait beside each phase on a jax run, and the run's one-off costs are recorded beside
them. It answers questions like: is CG the cost, or the model build? the retraction or the line search's extra trials?
the compiler? It changes no number: `x` and every other `stats` field are
those of the untimed run, the `wall_time` clock readings aside. It is off by default, and the frontend and the backend
take the same keyword.

A worked example, one level of a rank continuation: a noisy probe-derivative fit at rank 2, continued at rank 3 from
its augmented start (`augmented_start`, [`aligned_augmented_frame.md`](aligned_augmented_frame.md), which reports its own seconds)
with the exact Hessian:

```python
>>> np.random.seed(0)
>>> rng = np.random.default_rng(0)
>>> probes = tuple([rng.standard_normal((40, 5)) for _ in range(3)] for _ in range(2))   # (ww, pp), d = 3
>>> truth = t3.TuckerTensorTrain.randn((5, 5, 5), (3, 3, 3), (1, 3, 3, 1))
>>> noisy = [z + 0.01 * rng.standard_normal(z.shape) for z in derivative_data('probe', truth, *probes, 1)]
>>> y_taylor, block_taylor, _ = prepare_probe_derivative_data((1,), noisy)
>>> pd_batch = ProbeBatch((1,), affine_jet(*probes), y_taylor, block_weight=block_taylor)
>>> x_old, _ = topt.newton_cg(t3m.MANIFOLD, pd_batch,
...                           t3.TuckerTensorTrain.randn((5, 5, 5), (2, 2, 2), (1, 2, 2, 1)), max_newton=5)
>>> start, _, _ = fitting.augmented_start(t3m.MANIFOLD, pd_batch, x_old, (3, 3, 3), (1, 3, 3, 1))
>>> x_new = start.to_t3()                                       # the next level: x_old zero-padded
>>> level = dict(max_newton=40, hessian='exact', cg_forcing_power=1.0, start_base_point=start)
>>> _, st = topt.newton_cg(t3m.MANIFOLD, pd_batch, x_new, timing=True, **level)
>>> T = st['timing']
>>> list(T)
['total', 'setup', 'last_callback', 'phases', 'compile', 'cg_per_iteration', 'rows']
>>> rows = T['rows']                                           # one record per history row
>>> len(rows) == len(st['history'])
True
>>> all(abs(sum(s for s in row['seconds'].values() if s is not None) - row['window']) < 1e-9 for row in rows)
True
>>> all(row['window'] == h['wall_time'] for row, h in zip(rows, st['history']) if h['wall_time'] is not None)
True
>>> abs(T['total'] - (T['setup'] + sum(row['window'] for row in rows) + T['last_callback'])) < 1e-6
True
>>> T['compile'] is None                                       # numpy: no compiler to time
True
>>> _, plain = topt.newton_cg(t3m.MANIFOLD, pd_batch, x_new, **level)
>>> 'timing' in plain, plain['losses'] == st['losses']        # the same run, untimed
(False, True)

```

The phases of one row tile its window (the second check above) and the windows, the setup and the last callback tile
the run (the fourth); the window is the same float as the row's `wall_time` (the third).

**The phases** (`backend.optimization.optimizers.PhaseSeconds`, in run order; `None` when the phase did not run on that row):

| phase | what it covers | `None` when |
|---|---|---|
| `previous_callback` | the previous row's record, its `callback` (a display) and its history append | row 0 |
| `frame` | the orthonormal frame of the point and its centers (`geom.base_point`), or the start frame's structure check | the row reuses the model (after a rejected trust-region trial) |
| `sweep` | the sampling kind's sweep at the frame (`kind.precompute`) | as `frame` |
| `companion` | the geometry's per-frame data (`geom.precompute`) | as `frame` |
| `residual` | the residual `S(x) − y` | as `frame` |
| `curvature` | the exact Hessian's curvature data (`geom.curvature_precompute`): with `hessian='exact'`, and with `'switch'` on every build, the Gauss-Newton phase's included (§4.14) | `hessian='gauss_newton'`; as `frame` |
| `gradient` | the misfit transpose `𝒥ᵀ r` and its Riesz image (in every mode; exact and switch mode run them inside the build), the objective's parts, the gradient, `‖g‖`, the lift diagnostics | as `frame` |
| `reference` | the reference `‖g0‖` (`g0_reference`): one sweep and transpose for `'zero'` | every row but row 0 |
| `cg` | the CG solve (under `use_jit`, one compiled call) | the converged row |
| `forms` | the step's scalars: the first trust radius, the slope, the descent fallback, `pᵀHp`, `‖p‖` | the converged row |
| `trial_retraction` | every trial's retraction (the line search may try several; the trust region tries one) | the converged row |
| `trial_objective` | every trial's objective | the converged row |
| `tracking` | `hessian='switch'`: the tracking product `⟨p, Lᵀ K_N L p⟩` on a tracked Gauss-Newton-phase row (its `switch_pKp`, §4.14) | every other row |
| `remainder` | what no phase covers: the forcing term, `‖x‖`, the trust region's data norm, bookkeeping | never |

A row's record (`NewtonInfo.timing`, a `NewtonTiming`; `stats['timing']['rows']` holds them as dicts) adds `window`,
`compile_seconds` (the same phases, jax's compile wait), `trials` (the retractions tried) and `accepted_retraction`
(the accepted trial's share of `trial_retraction`, `None` on a rejection). Row 0 also carries the run's **one-off**,
which no window contains: `setup` (from the call to the loop: validation, the jax conversion, the start frame's
bookkeeping) with its compile wait.

**`stats['timing']`** is a plain dict:

| key | what |
|---|---|
| `total` | the call's entry to the loop's exit: `setup + Σ window + last_callback` |
| `setup` | the one-off, as row 0 carries it |
| `last_callback` | the last row's callback, which is in no window |
| `phases` | each phase summed over the rows |
| `compile` | the same for the compile wait, with `setup` and `last_callback`; `None` when not measured |
| `cg_per_iteration` | CG's seconds less its compile wait, per CG iteration |
| `rows` | every row's record, as a dict |

**The display.** With `verbose=True` (or `make_newton_display` as the backend callback) each timed row prints a
`time` line under its header, and the run ends with a closing table. The example's run on the maintainer's laptop
(numpy; timings vary run to run, so this block is not checked):

```
iter  0 | obj 2.547e+05  ‖g‖ 1.26e+04 (3.1e-01·g₀) | CG 1/200 tol 3.9e+03 resid 4.9e+03 ∂ | TR Δ 3.46e+01 ✓ ‖Δx‖/‖x‖ 2.6e-01 | Δf -2.19e+05 ρ 1.00 | 0.20s | κ -1.2e-03 σ 0.0e+00 ε 1.3e-04
  time  model 1.6e-02 [frame 2.6e-04 fit_variables 1.1e-02 comp 4.2e-05 curv 5.7e-03] | grad 6.1e-04 | ref 2.3e-02 | cg 8.3e-02 (8.3e-02/it) | forms 6.6e-02 | trials 6.6e-03 ×1 [retr 3.1e-03 obj 3.5e-03] | rest 2.4e-04 | setup 1.8e-04
  rel err  rows=mode  cols=order
           ord0     ord1
    m0  3.7e-01  1.9e-01
    m1  2.7e-01  2.8e-01
    m2  2.8e-01  2.6e-01
iter  1 | obj 3.617e+04  ‖g‖ 4.79e+03 (1.2e-01·g₀) | CG 3/200 tol 5.5e+02 resid 2.3e+02 ✓ | TR Δ 6.92e+01 ✓ ‖Δx‖/‖x‖ 1.2e-01 | Δf -3.57e+04 ρ 1.01 | 0.20s | κ +3.6e-03 σ 1.3e+01 ε 1.4e-04
  time  model 1.3e-02 [frame 1.1e-03 fit_variables 1.0e-02 comp 3.9e-05 curv 1.8e-03] | grad 4.2e-04 | cg 1.4e-01 (4.6e-02/it) | forms 3.9e-02 | trials 4.7e-03 ×1 [retr 1.3e-03 obj 3.4e-03] | cb 1.6e-03 | rest 2.0e-04
  rel err  rows=mode  cols=order
           ord0     ord1
    m0  1.1e-01  8.9e-02
    m1  1.2e-01  1.1e-01
    m2  1.1e-01  8.3e-02
…
iter  5 | obj 6.024e-02  ‖g‖ 2.64e-08 (6.4e-13·g₀) | converged (‖g‖ ≤ gtol·‖g₀‖, g₀ = zero tensor)
  time  model 1.2e-02 [frame 8.7e-04 fit_variables 9.4e-03 comp 3.4e-05 curv 1.7e-03] | grad 4.2e-04 | cb 8.5e-04 | rest 2.2e-05
  rel err  rows=mode  cols=order
           ord0     ord1
    m0  1.6e-04  9.5e-05
    m1  1.9e-04  1.2e-04
    m2  1.8e-04  1.0e-04
  timing  6 rows, Σ window 1.9e+00 s (the last row's callback is not in it)
                       seconds  % window  compile  mean/row
    previous_callback  5.4e-03       0.3        —   1.1e-03
    frame              5.1e-03       0.3        —   8.5e-04
    fit_variables      6.0e-02       3.2        —   1.0e-02
    companion          2.3e-04       0.0        —   3.9e-05
    curvature          1.4e-02       0.8        —   2.4e-03
    gradient           2.7e-03       0.1        —   4.5e-04
    reference          2.3e-02       1.2        —   2.3e-02
    cg                 1.5e+00      80.7        —   3.0e-01
    forms              2.3e-01      12.1        —   4.6e-02
    trial_retraction   8.2e-03       0.4        —   1.6e-03
    trial_objective    1.7e-02       0.9        —   3.3e-03
    remainder          1.0e-03       0.1        —   1.7e-04
    setup              1.8e-04         —        —         —
    cg 4.9e-02 s per CG iteration
```

`model` is the build with its parts in brackets, `grad` the gradient phase, `ref` the reference, `cg` its seconds and
its seconds per CG iteration, `trials` the retractions and objectives with the trial count (on a backtracked row,
`accepted` is the accepted trial's retraction), `track` the switch's tracking product (§4.14), `cb` the previous row's
callback, `rest` the remainder; row 0 adds `setup`, and a jax run a `compile` cell (the phases that compiled, or `0`).
In this run CG took four fifths of the rows' time.

**What it costs.** Every phase ends by waiting for its results (`common.tree_block_until_ready`), because jax
dispatches asynchronously: without the wait, a phase's work would be charged to whichever later phase first needed
its result. On numpy nothing is asynchronous and the waits are free. On jax they **serialize the run**: the host can
no longer queue the next phase while the device works, so a timed jax run is slower than an untimed one, and its
times describe the serialized run. Measured, timing on against off, in seconds per call (the median of 3 interleaved
pairs after a warm-up, 7 on numpy; the maintainer's laptop: AMD Ryzen 7 3700U, 4 cores, 13 GB, CPU only; Python 3.11,
numpy 2.4, jax 0.10.2 in x64):

| case | layer | numpy | jax, `use_jit` | jax, eager |
|---|---|---|---|---|
| d = 6: shape `(8,)*6`, 200 probes, order 1, rank 3, the default Gauss-Newton from a random start (10 rows, 27 CG iterations) | ragged | 0.81 → 0.81 (+0.2 %) | 3.96 → 3.97 (+0.3 %) | 9.64 → 9.68 (+0.4 %) |
| | uniform | 1.02 → 1.02 (+0.1 %) | 0.95 → 0.91 (−3.6 %) | 1.27 → 1.28 (+1.0 %) |

Every difference is within the run-to-run spread (single runs of one numpy call varied by up to 15 %): on this CPU,
timing costs nothing measurable. The waits themselves cost about 0.1 % of a numpy run (waits of 10–13 µs), and on a
CPU, jax's dispatch of these small operations overlaps little with the host's work, so there is
little to lose.

On a GPU (an A100-SXM4-80GB, jax 0.10.2 in x64, the same protocol) the case above and one level of a downstream fit
(dof 12,352) measured within −1.4 % to +3.1 %, jit and eager, each within its run-to-run spread (up to 10 %): the
waits cost nothing measurable there either. Small cases are dispatch-bound on the GPU and run slower than on the
laptop, with CG at 1–4 ms per iteration and the eager phases around it dominating the split, while on the downstream
level CG takes 66 % of the rows' time.

**Jit or eager, as the compile column shows it.** On a cold run (empty program caches) the compile wait is most of the
run, and where it sits tells jit from eager.

- **`use_jit=True`**: CG is one program, compiled on its first call, so row 0's `cg` carries it and a second run at
  the same structure compiles nothing (`compile 0` on every row). The phases around CG are a few programs, one for each
  part, compiled the first time they run: mostly on row 0, but also later (row 1's first `geom.base_point` when row 0
  started from a given frame, and the display's first error table in `cb`). With `Plan(compiled=False)` they run operation by
  operation, and compile as eager jax does.
- **Eager jax** compiles every operation of a new structure on first use, spread over the phases that run them; a
  rerun at the same structure compiles nothing, but every operation is dispatched one by one.

The cold runs, in seconds, measured when only CG was one program, as with `Plan(compiled=False)` now (compile = the sum of the compile column, its four largest cells beside it, then `cg`'s
when it is not among them), and the same call again at the same structure:

| case | layer | backend | cold run | compile | the four largest compile cells; `cg` | rerun |
|---|---|---|---|---|---|---|
| d = 6 | ragged | `use_jit` | 17 | 12 | `gradient` 3.8, `trial_retraction` 2.7, `cg` 2.1, `sweep` 1.4 | 4.0 |
| | uniform | `use_jit` | 17 | 15 | `trial_retraction` 5.4, `frame` 5.4, `gradient` 1.4, `reference` 1.1; `cg` 0.8 | 0.95 |
| | ragged | eager | 21 | 11 | `gradient` 3.7, `trial_retraction` 2.7, `frame` 1.4, `sweep` 1.4; `cg` 1.0 | 9.6 |
| | uniform | eager | 18 | 16 | `frame` 5.5, `trial_retraction` 5.5, `gradient` 1.4, `reference` 1.2; `cg` 1.1 | 1.3 |

The warm split is what the timing is for: at small sizes the phases around a compiled CG can cost more on jax than
on numpy. An augmented start's alignment is outside the run and reports its own seconds; see
[Jit or eager](aligned_augmented_frame.md#jit-or-eager) for its compiles and memory.

**Caveats.**

- The compile column is `None` on a numpy run, and on a jax whose `jax.monitoring` cannot unregister a listener (the
  jax 0.4.30 floor): the listener is registered for the call and must be removed after it.
- The listener is process-global: compiles in other threads, or in a timed run nested inside a callback, are counted
  too.
- A callback runs between two windows, so its time is the **next** row's `previous_callback` (the last row's is
  `last_callback`): a heavy display appears a row late.
- Work dispatched without a wait is charged to the next phase that waits for it: `-g`, dispatched in the remainder,
  finishes inside `cg` (tiny), and so does any jax work a callback starts without waiting.
- The frontend's own setup (checking the batch, reducing `x0` to minimal ranks, building the
  display) runs before the backend's clock starts: `stats['timing']` describes the backend call, the same for a
  raw-`.data` user.

### 4.14 Starting with Gauss-Newton and switching to the exact Hessian

Gauss-Newton is cheap per step but converges only linearly on a nonzero-residual fit; the exact Hessian (§4.12) gives
the superlinear tail but costs 3–4× per apply and is indefinite far from a minimizer. A Gauss-Newton start followed by
exact steps is the natural pattern, and `newton_cg(..., hessian='switch')` picks the moment inside one call: it starts
with Gauss-Newton, checks after each clean step whether the exact model would have predicted the actual change of the
objective better, and switches to the exact Hessian for good once it clearly would have. The frontend and the backend
take the same keywords.

**The two models.** Along a step `s` from `x` (`s = αp` on the line search, `s = p` in the trust region, where
`α = 1`), each quadratic model predicts the change of the objective:

```
Δf       = f(R_x(s)) − f(x)                    the actual change                (the row's delta_f)
m_GN(s)  = ⟨g, s⟩ + ½⟨H_GN s, s⟩               Gauss-Newton's predicted change  (the row's α·slope + ½α²·pHp)
m_N(s)   = m_GN(s) + ½⟨Lᵀ K_N L s, s⟩          the exact model's                (one curvature product)
```

with `K_N = K_{Aᵀω²r} − K_{grad f}` and `L` the lift of §4.12 (on a corewise geometry `L = I` and
`K_N = K_{Aᵀω²r}`). Gauss-Newton's prediction is already on the history row; the exact model's costs one curvature
product, the **tracking product**.

**The rule.**

```
e_GN   = |Δf − m_GN(s)|                        how far Gauss-Newton missed
e_N    = |Δf − m_N(s)|                         how far the exact model missed
hit    : e_N < τ·e_GN on a countable step      τ = switch_tau, default 0.25
switch : k consecutive hits                    k = switch_k, default 2; for good, from the next point on
```

In words, with the defaults: **the exact model must have predicted the objective at least four times better than
Gauss-Newton, on two clean steps in a row.** Why it works: near a minimizer with a nonzero residual, along a
second-order retraction, `e_GN = ½|⟨Lᵀ K_N L s, s⟩| + O(‖s‖³)` (the term Gauss-Newton drops) while
`e_N = O(‖s‖³)`, so `e_N / e_GN → 0`; in the transient far from it the ratio is about 1 or more, and a threshold well
below 1, required on consecutive steps, rarely fires early. Equivalently, with `δ = Δf − m_GN(s)` (Gauss-Newton's
signed miss) and `c = m_N(s) − m_GN(s)` (the curvature term's prediction of it), a hit is `|δ − c| < τ·|δ|`: the
curvature term predicted Gauss-Newton's own error to a relative accuracy `τ`.

**What counts, what resets.** A Gauss-Newton-phase step is **countable** iff it took the full model step: accepted,
not the `−g` fallback, and either an accepted trust-region trial or an Armijo step with `α = 1`. Only countable steps
add to the count; anything that suggests the local quadratic model went wrong starts the evidence over:

| row | the count |
|---|---|
| countable, a hit | plus one |
| countable, a miss, or both errors at the rounding floor (below) | reset to 0 |
| a rejected trust-region trial; a line-search backtrack (`α < 1`); the `−g` fallback (CG's step was not a descent direction); a step forced by `on_line_search_failure='accept'` | reset to 0 (by default without a tracking product) |
| CG stopped on the trust region's boundary, truncated, or at its iteration cap | counted like any step: both models are judged at the step actually taken |
| the converged row | unchanged (no step) |

Tracking starts at iteration 0, with no delay.

**The rounding gate.** `Δf` is a difference of two objective values, so below the objective's floating-point
resolution neither error can be measured. The gate's floor is a hundred times the trust region's `objective_floor`
threshold (§4.12):

```
resolution  = ε·(‖ω⊙y‖·‖ω⊙r‖ + |f|)          ε: the residual dtype's machine epsilon
floor       = 100 · 10 · resolution          the trust region's objective_floor is at 10 · resolution
informative = e_GN and e_N finite, and max(e_GN, e_N) > floor
hit         = informative and e_N < τ·e_GN
```

Both errors at the floor is uninformative, a reset; `e_GN` at the floor with `e_N` above it is a miss, also a reset;
`e_N` at the floor with `e_GN` well above it is a hit. In float32 (`use_jit=True` without jax x64) the floor is
`1.2e-4·(‖ω⊙y‖·‖ω⊙r‖ + |f|)`, so only large early steps are informative and the switch rarely fires: **enable jax x64
with `hessian='switch'`.**

**At and after the switch.** The switch is one-way and lands on a fresh linearization: only accepted steps count, so
the row that switches is followed by a new point, which is built in exact mode (no model changes in the middle of a
point). Before the switch the run is the Gauss-Newton run with the same step control, step for step (`ρ` and the
radius rules read `m_GN`); from the switch on it is the exact run resumed at that point (`ρ` reads `m_N`). The trust
radius carries over, `Δ0` and the cap `10⁴·Δ0` stay iteration 0's, and the references `‖g0‖` are resolved once, at
iteration 0, for both phases (§5). The CG forcing power is `cg_forcing_power` (default `0.5`) before the switch and
`switch_cg_forcing_power` (default `1.0`, the exact Hessian's q-quadratic tail) after it. Each `newton_cg` call starts
in Gauss-Newton with a count of 0: nothing carries across calls.

**The options.** Four keyword-only options after `timing`, each `None` by default and each a structural error, raised
before any work, when set without `hessian='switch'`:

| keyword | default | meaning |
|---|---|---|
| `hessian` | `'gauss_newton'` | `'switch'` (case-insensitive): Gauss-Newton, then the exact Hessian |
| `switch_tau` | `None` = `0.25` | the hit threshold `τ`, a number in `[0, 1)`; `0` tracks and never switches (the Gauss-Newton run with the same step control, plus the tracking) |
| `switch_k` | `None` = `2` | the consecutive hits `k` that switch, an int `≥ 0`; `0` is exact from iteration 0 (the exact run with `cg_forcing_power=switch_cg_forcing_power`) |
| `switch_cg_forcing_power` | `None` = `1.0` | the CG forcing power from the switch on; `cg_forcing_power` stays the Gauss-Newton phase's |
| `switch_track` | `None` = `'countable'` | the steps the tracking product runs on: the countable ones, or `'all'` (case-insensitive), every Gauss-Newton-phase step, which reports `e_N` on the non-countable steps too, at one product each, and moves no count, so the switch fires at the same row |

An option the run would not read raises too: `switch_tau` or `switch_track` with `switch_k=0` (nothing is tracked),
`switch_k` or `switch_cg_forcing_power` with `switch_tau=0` (nothing switches). The rest is exact mode's: the kind and
the geometry must implement the exact Hessian (checked at the call), the default step control is the trust region
(the line search works too), `curvature_damping` applies to every exact build, the tracking ones included, and
`tr_radius0` sets the first radius. A local model has one Hessian, so `local_model` does
not take `'switch'`.

**A worked run.** §4.13's problem at rank 2 (a noisy rank-3 target, probe derivatives of order 1; `x_old` is five
Gauss-Newton steps from a random start), with the warm-start reference, so the stop is relative to `x_old`'s own
gradient:

```python
>>> warm = dict(max_newton=40, g0_reference='warm_start')
>>> _, sw = topt.newton_cg(t3m.MANIFOLD, pd_batch, x_old, hessian='switch', **warm)
>>> sw['hessian'], sw['switch_track'], sw['stop_reason'] in ('gradient', 'objective_floor')
('switch', 'countable', True)
>>> j = sw['switched_at']                                     # the first row whose model is exact
>>> [row['hessian'] for row in sw['history'][j - 1:j + 1]]    # the row that switched, and the next
['gauss_newton', 'exact']
>>> fired = sw['history'][j - 1]
>>> fired['switch_fired'], fired['switch_count'], fired['switch_e_n'] < 0.25 * fired['switch_e_gn']
(True, 2, True)
>>> fired['pKp'], fired['switch_pKp'] is not None             # the tracking product is not in the row's pHp
(None, True)
>>> _, gntr = topt.newton_cg(t3m.MANIFOLD, pd_batch, x_old, step_control='trust_region',
...                          **warm)                          # Gauss-Newton under the same step control
>>> sw['newton_steps'] < gntr['newton_steps'] / 2
True

```

The same run with `verbose=True` on the maintainer's laptop (numpy; the header lines only, the error tables left out;
this block is not checked):

```
iter  0 | obj 2.547e+05  ‖g‖ 9.84e+02 (1.0e+00·g₀) | CG 1/200 tol 4.9e+02 resid 2.3e+02 ✓ | TR Δ 2.51e+00 ✓ ‖Δx‖/‖x‖ 1.9e-02 | Δf -1.07e+03 ρ 0.86 | 0.03s | sw 1.3e-02 ×1
iter  1 | obj 2.537e+05  ‖g‖ 4.17e+02 (4.2e-01·g₀) | CG 1/200 tol 2.1e+02 resid 1.2e+02 ✓ | TR Δ 2.51e+00 ✓ ‖Δx‖/‖x‖ 8.7e-03 | Δf -2.03e+02 ρ 0.85 | 0.03s | sw 3.0e-03 ×2 ⇒ exact
iter  2 | obj 2.535e+05  ‖g‖ 2.43e+02 (2.5e-01·g₀) | CG 2/200 tol 6.0e+01 resid 1.9e+01 ✓ | TR Δ 2.51e+00 ✓ ‖Δx‖/‖x‖ 7.2e-03 | Δf -9.75e+01 ρ 1.00 | 0.05s | κ -3.5e-01 σ 5.8e+01 ε 1.3e-04
iter  3 | obj 2.534e+05  ‖g‖ 1.87e+01 (1.9e-02·g₀) | CG 4/200 tol 3.5e-01 resid 1.9e-01 ✓ | TR Δ 2.51e+00 ✓ ‖Δx‖/‖x‖ 3.9e-04 | Δf -4.24e-01 ρ 1.00 | 0.08s | κ -1.7e-02 σ 5.8e+01 ε 1.3e-04
iter  4 | obj 2.534e+05  ‖g‖ 1.91e-01 (1.9e-04·g₀) | CG 8/200 tol 3.7e-05 resid 2.8e-05 ✓ | TR Δ 2.51e+00 ✓ ‖Δx‖/‖x‖ 5.7e-06 | Δf -6.38e-05 ρ 1.00 | 0.14s | κ -3.0e-01 σ 5.8e+01 ε 1.3e-04
iter  5 | obj 2.534e+05  ‖g‖ 2.82e-05 (2.9e-08·g₀) | CG 14/200 tol 8.1e-13 resid 5.3e-13 ✓ | TR Δ 2.51e+00 ✓ ‖Δx‖/‖x‖ 6.4e-10 | Δf -2.91e-11 ρ 26.73 | 0.23s | κ -1.4e-02 σ 5.8e+01 ε 1.3e-04
iter  6 | obj 2.534e+05  ‖g‖ 1.97e-10 (2.0e-13·g₀) | converged (‖g‖ ≤ gtol·‖g₀‖, g₀ = warm start)
```

The exact model's miss was 78 times smaller than Gauss-Newton's on row 0 (`sw 1.3e-02 ×1`, a hit) and 337 times
smaller on row 1 (`sw 3.0e-03 ×2 ⇒ exact`), so row 2 is the first exact row (`switched_at = 2`) and shows exact mode's
`κ σ ε` cells. The run took 6 Newton steps and 30 CG iterations, against 25 steps and 90 CG iterations for
Gauss-Newton with the same trust region (29 steps with its line search) and 5 steps and 27 CG iterations for the exact
Hessian at power 1.0 from the start: one Newton step and two tracking products more than choosing the exact Hessian
in advance. From the random rank-2 start that `x_old`'s five steps began at, the Gauss-Newton phase is longer: in the
transient the exact model's miss was 3.5–9.6 times *larger* (`sw 9.6e+00 ×0`: three misses), then came two hits (the
run used `switch_track='all'`; every Gauss-Newton-phase row here is countable, so the default prints the same; row 0's
CG stopped on the boundary, `∂`, and counted like any step):

```
iter  0 | obj 3.707e+06  ‖g‖ 1.85e+04 (1.0e+00·g₀) | CG 1/200 tol 9.3e+03 resid 5.2e+03 ∂ | TR Δ 5.13e+01 ✓ ‖Δx‖/‖x‖ 7.4e+00 | Δf -3.62e+05 ρ 0.76 | 0.03s | sw 9.6e+00 ×0
iter  1 | obj 3.345e+06  ‖g‖ 3.17e+04 (1.7e+00·g₀) | CG 1/200 tol 1.6e+04 resid 8.1e+03 ✓ | TR Δ 1.03e+02 ✓ ‖Δx‖/‖x‖ 1.8e+00 | Δf -1.27e+06 ρ 1.07 | 0.03s | sw 8.1e+00 ×0
iter  2 | obj 2.080e+06  ‖g‖ 3.17e+04 (1.7e+00·g₀) | CG 1/200 tol 1.6e+04 resid 7.4e+03 ✓ | TR Δ 1.03e+02 ✓ ‖Δx‖/‖x‖ 9.9e-01 | Δf -1.52e+06 ρ 1.15 | 0.02s | sw 3.5e+00 ×0
iter  3 | obj 5.621e+05  ‖g‖ 1.37e+04 (7.4e-01·g₀) | CG 1/200 tol 6.9e+03 resid 3.5e+03 ✓ | TR Δ 1.03e+02 ✓ ‖Δx‖/‖x‖ 3.4e-01 | Δf -2.89e+05 ρ 1.07 | 0.03s | sw 8.1e-02 ×1
iter  4 | obj 2.727e+05  ‖g‖ 3.17e+03 (1.7e-01·g₀) | CG 1/200 tol 1.3e+03 resid 1.2e+03 ✓ | TR Δ 1.03e+02 ✓ ‖Δx‖/‖x‖ 8.5e-02 | Δf -1.64e+04 ρ 0.96 | 0.03s | sw 8.9e-02 ×2 ⇒ exact
iter  5 | obj 2.562e+05  ‖g‖ 1.48e+03 (8.0e-02·g₀) | CG 3/200 tol 1.2e+02 resid 5.7e+01 ✓ | TR Δ 1.03e+02 ✓ ‖Δx‖/‖x‖ 3.3e-02 | Δf -2.84e+03 ρ 1.00 | 0.06s | κ -2.1e-01 σ 5.8e+01 ε 1.3e-04
iter  6 | obj 2.534e+05  ‖g‖ 6.22e+01 (3.4e-03·g₀) | CG 6/200 tol 2.1e-01 resid 7.3e-02 ✓ | TR Δ 1.03e+02 ✓ ‖Δx‖/‖x‖ 1.9e-03 | Δf -7.16e+00 ρ 1.00 | 0.12s | κ -1.7e-01 σ 5.8e+01 ε 1.3e-04
iter  7 | obj 2.534e+05  ‖g‖ 9.10e-02 (4.9e-06·g₀) | CG 11/200 tol 4.5e-07 resid 2.0e-07 ✓ | TR Δ 1.03e+02 ✓ ‖Δx‖/‖x‖ 2.6e-06 | Δf -1.37e-05 ρ 1.00 | 0.19s | κ -1.1e-01 σ 5.8e+01 ε 1.3e-04
iter  8 | obj 2.534e+05  ‖g‖ 2.32e-07 (1.2e-11·g₀) | converged (‖g‖ ≤ gtol·‖g₀‖, g₀ = warm start)
```

**What it reports.** The history rows (`backend.optimization.optimizers.NewtonInfo`):

| field | on | value |
|---|---|---|
| `hessian` | every row | the model that solved the row's step: `'gauss_newton'` before the switch, `'exact'` from it on (outside switch mode, the run's mode, as before) |
| `switch_e_gn` | Gauss-Newton-phase rows with a step | `e_GN` |
| `switch_pKp` | tracked rows | the tracking product `⟨p, Lᵀ K_N L p⟩`; not part of the row's `pHp`, which stays Gauss-Newton's |
| `switch_e_n` | tracked rows | `e_N`, with `m_N(s) = m_GN(s) + ½α²·switch_pKp` |
| `switch_count` | Gauss-Newton-phase rows | the count after this row (0: a reset); the converged row carries it |
| `switch_fired` | every row of a switch run | `True` on the row whose count reached `k`, else `False` |

The five `switch_*` fields are `None` outside switch mode and appear in `stats['history']` only in switch mode, so the
rows of every other mode keep their keys. On an exact-phase row `switch_fired` is `False` and the other four `None`;
the row carries exact mode's `pKp`, `lift_sigma_min` and `lift_eps`. On a Gauss-Newton-phase row those three are
`None` and the callback's `info.lm` is the Gauss-Newton view of the point's exact build: such a row equals the pure
Gauss-Newton run's row apart from the `switch_*` fields and `wall_time`. (The view's `gradient` recomputes the misfit
transpose; the loop itself reads the exact build's.)

`stats` gains three keys, in switch mode only: `hessian` (`'switch'`), `switch_track` (the resolved `'countable'` or
`'all'`; `None` with `switch_k=0`) and `switched_at`, the index of the first row whose model is exact (`len(history)`
when the switch fired on the last row; `0` with `switch_k=0`; `None` if it never fired).

**The display.** With `verbose=True` (or `make_newton_display` as the backend callback) each Gauss-Newton-phase step
row's header ends with `sw`, the ratio `e_N / e_GN` (`—` where no product ran, as on a reset row under the default
`switch_track`), then `×` and the count; the switching row adds `⇒ exact`, and a last row's `stop:` comes after it.
The exact-phase rows show `κ σ ε` (§4.12), and every other mode prints as before. With `timing=True` (§4.13) the
tracking product is its own phase, `tracking` (the `track` cell of the `time` line), and every build of a switch run
times its curvature data under `curvature`, the Gauss-Newton phase's included: a Gauss-Newton-phase row's tracking
overhead is `curvature + tracking`, with their compile twins on jax.

**What it costs.** Each Gauss-Newton-phase point is linearized once, in exact mode: one misfit transpose, as in either
pure mode, plus the geometry's curvature data (on the manifold `2d − 1` small SVDs and one small T3-to-T3 sweep,
nothing `W`-sized). CG, the step control and the row use its Gauss-Newton view, so the steps are Gauss-Newton's.
Each tracked step adds one tracking product, about an exact Hessian-apply less a Gauss-Newton one: two to three
Gauss-Newton applies, by §4.12's 3–4×. Against a Gauss-Newton step, which costs one apply per CG iteration plus a
transpose, the trial retractions and their objectives, that is a few percent when CG runs many iterations per step and
a large fraction when it runs one or two (as in the worked run's Gauss-Newton phase). Under `use_jit` CG compiles at
most two programs per call: the Gauss-Newton one, which the Gauss-Newton phase shares with a pure Gauss-Newton run at
the same structure, and the exact one when the switch fires (measured: two at each level of a zero-padded
continuation, none when a level is run again). The per-point build and the tracking product run eagerly in the host
loop, like exact mode's build and `pᵀHp`, so on a small jax problem their dispatch, not their arithmetic, can dominate
their time.

**Measured downstream.** A rank continuation of a Darcy-flow surrogate (directional derivatives up to order 4 at 10
points × 100 directions, six levels to rank 24, `‖g‖ ≤ 10⁻³·‖g0‖` on the zero reference, at most 300 steps a level;
jax x64, `use_jit`, an A100 GPU). Ladder totals, apply-equivalents in Gauss-Newton applies at measured cost:

| `newton_cg` | Newton steps | CG iterations | apply-equivalents | wall s, less compile and display | levels at the cap |
|---|---|---|---|---|---|
| Gauss-Newton, line search (the default) | 1,625 | 24,682 | 24,682 | 427 | 4 of 6 |
| Gauss-Newton, trust region | 1,618 | 27,023 | 27,023 | 436 | 4 of 6 |
| `hessian='exact'` | 267 | 10,751 | 33,309 | 275 | 0 |
| `hessian='switch'` | 223 | 6,303 | 19,794 | 177 | 0 |

The switch fired on every level after 5–8 Gauss-Newton steps, its tracking took 3 % of its time, and at the rank level
the validation error selected its errors were no worse than Gauss-Newton's. Restarted from the aligned frame
(`augmented_start`) it fired everywhere too, but took 303 Newton steps to the exact Hessian's 231; on a 20 × 1000 ladder
of 11 levels the two were even, at both starts.

**When to use it, and when not.**

- **Use it** on a nonzero-residual fit (noisy data, or a target the ranks cannot represent) when you would otherwise
  run Gauss-Newton first and then the exact Hessian, and do not know when to change.
- **Each call starts in Gauss-Newton**, by design: after a rank increase the run may have left the quadratic basin.
  So in a rank continuation every level pays for at least `k` tracked Gauss-Newton steps, with their exact-mode
  builds, before it switches. Where the exact Hessian is known to pay off from a level's first step (a warm-started
  level near its minimizer), `hessian='exact'` saves them: in the worked run, 5 steps against 6.
- **It may never fire**, and then the run is Gauss-Newton plus the tracking cost: safe, but not free. That happens
  where the curvature term vanishes (the manifold at `d = 1`, where every slot is flat, §4.12, and `e_N = e_GN`);
  where the residual is zero at the solution (noise-free data at the true ranks: both errors shrink to the floor
  together, and Gauss-Newton is fast there anyway); where the retraction is only first order at the point (near small
  singular values, and at a zero-padded start, whose new directions the lift drops: `e_N` keeps an `O(‖s‖²)` part, and
  the switch can hold off until the new singular values have grown, though on the downstream ladders above it fired
  on every zero-padded level); and in float32 (the gate above). The rows cannot say which: the lift diagnostics are
  `None` on Gauss-Newton-phase rows, the price of those rows equalling the pure Gauss-Newton run's.

**Where the rule comes from.** The rule, its defaults and the name `'switch'` come from the maintainer's
[`nicks-optimizers`](https://github.com/NickAlger/nicks-optimizers) (`hessian="switch"` in its trust-region and
line-search Newton solvers, as of commit `1ab10dc`, 2026-11-11; its experiments are in `experiments/gn_newton_switch/`).
Here it differs in six ways:

- The rounding gate is dtype-aware and tests both errors. The source's is float64's `100·10·ε·max(1, |f|)`, tested on
  `e_GN` alone; testing both moves the count exactly as testing `e_GN` alone would.
- The forcing power after the switch defaults to `1.0`, for the exact Hessian's q-quadratic tail (§4.12); the source
  settled on `0.5` after its experiments (`switch_cg_forcing_power=0.5` gives that).
- Two more kinds of row reset the count: a line-search backtrack and a step forced by `on_line_search_failure='accept'`
  (which the source does not have). The `−g` fallback resets in both.
- By default the tracking product runs on countable steps only; the source runs it on every Gauss-Newton-phase
  iteration, rejected trials included, as `switch_track='all'` does.
- `switch_tau = 0` and `switch_k = 0` are allowed (the source requires `0 < τ < 1` and `k ≥ 1`).
- There is no resume state: each call starts in Gauss-Newton.

---

## 5. Practical guidance from the field

Distilled from fitting studies with the library (the studies themselves live in a separate research
repo, maintainer-local):

- **On ill-conditioned, high-rank fits, prefer `newton_cg`.** The SGD-family's first-order
  convergence is slow there, and an under-converged iterate is *tilted toward the function-space
  metric* — good function error, poor Frobenius error / poor tensor recovery — whereas Newton-CG
  recovers the true tensor, balanced across norms.
- **Rank continuation alone suffices** (constant seed, rank-1-first, warm-started by zero-padding —
  see [`rank_continuation.md`](rank_continuation.md)); order continuation added nothing in the
  studies.
- **The relative stop is referenced to the zero tensor of the level's ranks.** `newton_cg`'s Newton stop
  (`‖g‖ ≤ gtol_rel·‖g₀‖`) and CG forcing term (`η = min(0.5, (‖g‖/‖g₀‖)**cg_forcing_power)`) are both
  *relative* to a reference `‖g₀‖`, chosen by `g0_reference` (`gradient_descent` takes it too):

  | `g0_reference` | the reference `‖g₀‖` |
  |---|---|
  | `None` (default) | the geometry's own: `'zero'` on `MANIFOLD` and its shared wrappers, `'warm_start'` on the corewise geometries |
  | `'zero'` | the gradient norm at the **zero tensor of `x0`'s ranks** (one extra sweep and transpose per run) |
  | `'warm_start'` | the initial gradient norm `‖g(x0)‖` — the 2026.2.0 default; with a start base point (`start_base_point`), `‖g‖` at its frame |

  A third reference, the **cone reference**, is the gradient norm at the zero tensor of `x0`'s ranks on the frame
  **aligned with the data gradient there**, like-for-like with the gradient norms the stop compares; use it with a
  looser `gtol_rel` (about `1e-4`). It is computed before the run, from `augmented_start` at the zero tensor, and passed
  as `g0norm_newton` ([`aligned_augmented_frame.md`](aligned_augmented_frame.md#continuing-a-fit-at-higher-ranks)).

  *Why the zero tensor.* After a warm start — a zero-padded `resize` in rank continuation — the initial
  gradient is already small (the guess is near the solution), so a warm-start reference over-tightens
  the Newton stop (the default `gtol_rel = 1e-8` becomes unreachable and every level runs to
  `max_newton`) and slackens CG. The zero-tensor gradient measures the data's pull at the level's ranks
  regardless of how good the guess is, and it grows with the ranks, so ratios against it are comparable
  across continuation levels. On a corewise geometry the zero cores are a critical point (the gradient
  there is exactly 0), so the default stays the warm start there, and an explicit `'zero'` raises.

  *What exactly the reference is: a convention.* At `X = 0` every orthonormal frame completion is valid,
  and the gradient's norm depends on which one is chosen. The library fixes the choice — the **canonical
  zero-point frame** (`backend.algebra.fv_operations.fv_zero_point_frame`): seeded Haar-random Tucker factors, one
  per sharing group, drawn from a stream keyed by the group's first mode with the fixed seed
  `ZERO_FRAME_SEED = 0`, and identity-prefix TT cores. So the zero reference is a deterministic
  data-gradient scale at these ranks, **good to an O(1) factor** (another seed, or a rotation of the
  problem, moved it by up to ~1.7× in the measured cases) — harmless for a relative stop, but not an
  intrinsic property of the problem. Three properties make it a good convention:
  - **It is not coordinate-aligned.** A coordinate-aligned completion — an identity prefix, or LAPACK's
    completion of a zero core — gives a reference of **exactly 0** whenever the data have no energy on
    its leading coordinates. A Haar completion is generic (the exact-zero trap does not occur).
  - **It is identical on the ragged and uniform layers.** The uniform frame has the same real blocks, so
    a ragged fit and its uniform twin are referenced to the same number (the start's own frame at a zero
    `x0` is another matter, §4.11).
  - **It is nested across rank-continuation levels.** A mode's factor at rank `r` is the leading block of
    its factor at rank `r + 1`, and is unchanged when another mode's rank grows.

  *The start frame after a rank increase.* `augmented_start` builds `x0` (`x_old` zero-padded) as a base point whose
  new directions are aligned with the misfit gradient, and `newton_cg(..., start_base_point=start)` starts there;
  `max_passes=0` gives the hint-free augmented frame instead. The cone reference with zero passes is measured at a
  different frame from `'zero'`'s, so the two differ. See [`aligned_augmented_frame.md`](aligned_augmented_frame.md).

  A **vanishing** zero reference (e.g. all-zero data) is never replaced silently: by default it falls
  back to the warm start with a `RuntimeWarning`, and an explicit `'zero'` raises. Every history row
  records which reference was used:

  ```python
  >>> _, st = topt.newton_cg(t3m.MANIFOLD, apply_batch, x0, max_newton=30)
  >>> st['history'][0]['g0_reference'], st['stop_reason']     # the default on the manifold
  ('zero', 'gradient')
  >>> _, st = topt.newton_cg(t3m.COREWISE, apply_batch, x0c, max_newton=2)
  >>> st['history'][0]['g0_reference']                        # ... and on corewise
  'warm_start'

  ```

  *Overriding it.* `g0norm_newton` / `g0norm_cg` pass an explicit reference (it must be `> 0`) and win
  over `g0_reference`: `g0norm_newton` sets both tests (CG inherits it, and the zero reference is then not
  computed at all), `g0norm_cg` alone touches only CG (`cg_reference='override'`). Separately,
  `cg_forcing_power` (default `0.5`) trades CG effort for Newton steps: a **larger** power (`0.75`, `1.0`)
  tightens CG per step — worth it on the manifold when the retraction is expensive relative to a
  Hessian-apply. The zero reference makes `η` tighter than a deflated warm start does (downstream
  continuation measured ~2× more CG work per step at high rank, for the same accuracy); that trade is
  accepted, and an `η` floor or an objective-plateau stop remain open questions.
- **The Newton schedule is yours.** Gauss-Newton (the default), the exact Hessian (§4.12) or the automatic
  `hessian='switch'` (§4.14), the forcing power, the reference, the caps — every knob is a per-call `newton_cg`
  keyword, so a continuation loop can run each level with its own schedule (e.g. Gauss-Newton until the step stalls,
  then exact; exact at every warm-started level; or `'switch'` at every level, which changes over inside each call
  once the exact model predicts the objective clearly better). Which default is best is an open, empirical question;
  on the measured restarts the exact Hessian paid off whenever the fit had a nonzero residual.
- **A failed line search now stops the run (or, on request, pushes through).** If `newton_cg`'s
  Armijo search exhausts all 40 halvings, the objective's floor has been reached; the default
  `on_line_search_failure='stop'` rejects the step and terminates (the iteration's history row carries
  `ls_failed=True`, and `alpha` is the step of the last trial actually evaluated). Pass
  `'accept'` to take the last (smallest) trial step and keep iterating even though it may climb — a
  deliberate escape hatch: on some landscapes that small non-descent step bumps the iterate out of a
  stagnant region and convergence resumes. Same option on `gradient_descent`
  (`stats['line_search_failed']`).
- **When the data only constrains a structured subspace** (e.g. symmetric tensors), the fit fills
  the unconstrained null space with a large "halo" — **project/symmetrize the fitted tensor** to
  read off the meaningful part.
- **Mode coordinates of very different scales** can be rescaled before the fit:
  `fitting.probe_rescale_modes(order, sample, y, scales)` (or `apply_rescale_modes`) multiplies coordinate `j` of
  mode `i` of every input by `scales[i][j]` and divides the probe data there by it, and `x.unscale_modes(scales)`
  turns the fitted tensor back to the original coordinates. `scales` is one vector of `Nᵢ` numbers per mode, checked
  against the sample's mode sizes (a scale of length 1 is refused).
- **On the fixed-rank manifold, the rank is already your main regularizer.** Before reaching for a
  `regularizer` (§4.9), check whether an appropriate rank — or rank continuation — gives what you need;
  in the maintainer's toy studies identity `λ` was a modest secondary denoiser (most useful on
  ill-conditioned or noisy fits), not a substitute for choosing the rank. Worked example:
  [`examples/fit_hilbert_regularized.py`](https://github.com/NickAlger/T3Toolbox/blob/main/examples/fit_hilbert_regularized.py).

---

## 6. Pointers

- **Examples:** `examples/fit_hilbert_tensor_newton_cg.py` (apply, manifold, Newton-CG — *inline*, shows
  `gn_hessian`); `fit_hilbert_from_probes_adam.py` / `_optax.py` (probes, corewise, hand-Adam / optax);
  `fit_hilbert_from_entries_lbfgs.py` (entries, corewise, scipy bridge); `fit_hilbert_from_apply_
  derivatives.py` / `_flat.py` (apply-derivatives, *inline* MC-SGD); `fit_hilbert_from_apply_derivatives_
  topt.py` (the **library** apply-derivatives pilot); `fit_hilbert_uniform_newton_cg.py` /
  `_probe_derivatives_newton_cg.py` (the uniform layer end-to-end); `fit_per_mode_weight_probes.py`
  (**per-mode residual weighting** — inverse-noise probe fit, §4.6); `fit_probe_display.py`
  (**`verbose=True` Newton-CG diagnostics** — both relative-error table layouts);
  `fit_hilbert_regularized.py` (**identity/Tikhonov regularization** — denoising a noisy Hilbert-tensor
  fit, with λ chosen by held-out validation; shows the `obj = misfit + reg` split);
  `fit_shared_factors_jetted_probes.py` (**shared Tucker factors** — a groupwise-symmetric target fit
  from noisy probe-derivative jets, shared vs unshared under the same rank continuation).
- **Adjacent:** [`entries_apply_probe.md`](entries_apply_probe.md) (the three sampling ops + their
  transposes), [`transposes.md`](transposes.md) (ambient/corewise/tangent taxonomy),
  [`batching_and_stacking.md`](batching_and_stacking.md) (the `W`/`K`/`C` stack design),
  [`rank_continuation.md`](rank_continuation.md) (growing ranks during a fit),
  [`sharing.md`](sharing.md) (the shared-factor geometries), [`weighting.md`](weighting.md) (edge
  weights and the Grasedyck–Kramer tangent metric).
- **Implementation rationale** (memory tradeoffs, regularization, deferred work):
  [`contributor/fitting_internals.md`](contributor/fitting_internals.md); for the exact Hessian (the lift,
  the two-hole sweeps, the masking rules, the measurements) [`contributor/curvature_internals.md`](contributor/curvature_internals.md).
