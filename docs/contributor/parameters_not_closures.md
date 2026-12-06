# Parameters are fields, not closures

*Decision record for the optimization-layer restructuring (2026-08-21). Why the geometry, the sampling
kind, and the local model went from records-of-lambdas to frozen dataclasses, and the backend rule that
replaced "no classes in the backend".*

## The problem

Every jax cache — `jit`, `scan`, `while_loop` — is keyed on **identity**. Every axis object in the
optimization layer was a bag of Python closures built by a factory that partially applied its
parameters. So a rebuilt-but-identical object was always a *new* cache key, and the parameters that
would prove otherwise were sealed in closure cells where nothing could read them.

That is not a small inefficiency. A fitting loop rebuilds its local model at every outer step by
construction, so "rebuilt-but-identical" is the normal case, not an edge case.

Measured before the change:

| object | rebuilt twice, equal? |
|---|---|
| `MANIFOLD_OPS` (a module singleton) | yes |
| `uniform_geometry_ops('manifold', same data)` | **no** |
| `shared_geometry_ops(MANIFOLD_OPS, same groups)` | **no** |
| `probe_derivatives_kind(2)` | yes — but only via a hand-maintained `identity` tuple |

## The tell: the same workaround, invented three times

- **`SamplingKind.identity`** — a tuple restating the parameters as values, with custom `__eq__`/`__hash__`
  comparing it. Correct only while someone remembered to extend it, and `None` (so, object identity)
  for any kind a user built.
- **`UniformGaussNewtonModel`** — four shadow fields (`kind_name`, `x0_masks`, `order`, `weight`) whose
  only job was to reconstruct the packed kind, plus a `cached_property` that did the reconstructing,
  because the kind itself could not go in the jit aux.
- **A memoized factory** in the chunked `𝒥ᵀ` assembly, to give one scan body a stable identity.

Three independent workarounds for one cause is the signal to fix the cause.

## It was hiding a silent miscompile

`dataclasses.replace` copies the `identity` tuple unchanged, so a derived kind claimed to *be* its
parent. On the ragged apply model:

```
derived = dc.replace(APPLY, forward=lambda ...: 0.5 * APPLY.forward(...))
derived == APPLY                           ->  True         (but different math)
jit(model_with_derived).gn_quadratic(p)    ->  115.302888   <- APPLY's compiled program
eager(model_with_derived).gn_quadratic(p)  ->   28.825722   <- the truth
```

jit returned the parent's answer, silently. The same mechanism made the ragged `APPLY` and the uniform
apply kind compare equal and hash equal — the uniform kinds were built by `dc.replace` off the ragged
singletons — though that pair never miscompiled, because the surrounding pytree structure and avals
differ.

Both are now unrepresentable: `dc.replace` on a kind raises (methods are not fields), and a variant is
a **subclass**, which the type check in `__eq__` rejects.

## The decision

**Parameters are dataclass fields; behaviour is methods.** Value identity then comes from the fields
themselves (`common.ValueHashedFields`), so there is nothing to keep in sync, and a user-defined
geometry or kind gets correct cache behaviour without knowing the rule exists.

This is also the more faithful encoding of the mathematics. A uniform manifold *at a given rank* is a
different manifold from one at another rank, so the rank belongs in the object's defining data. The
closure encoding erased exactly the data that defines the object.

Note that a record-of-functions **is** a class — the dictionary-passing encoding of an interface. The
choice was never class-versus-no-class; it was which encoding, and only one of them keeps the
parameters readable.

## The backend rule this replaces

"No classes in the backend" was a proxy for something truer, and the geometry and optimization layers
had already forced it to be relaxed. The value it was protecting is that **the math stays reachable**:
a mathematically sophisticated user should be able to find a function, call it on plain data, and even
copy-paste it, without learning any architecture. The sharpened form:

> **Backend functions implement the math on plain data. Backend classes bind parameters and name
> roles — every line of math in a method is also reachable as a standalone function.**

Checkable, and strictly better for that user than what preceded it. The closure encoding was actively
eroding the value: the `v_X` direct construction had a name on the ragged path
(`_manifold_point_tangent`) and was an unreachable inner closure on the uniform path — the same math,
its accessibility decided by an accident of how each factory happened to be written. The factory shape
gives you nowhere to put a name, so math accretes inside lambdas.

Applying the rule surfaced four duplications, and each convention now has one home:

| convention | before | after |
|---|---|---|
| the variation-mask gauge shift `(down, up, left[:-1], right[1:])` | 5 copies | `ufv_variation_masks` |
| the `(B,G,G,G)` corewise frame | ~10 copies + one private function this refactor briefly deleted | `t3_corewise_frame` / `ut3_corewise_frame` |
| frame → variation shapes | frontend property only | `fv_variation_shapes` / `ufv_variation_shapes` |
| the sharing-partition normalization | open-coded | `sharing.canonical_groups` |

## Options are not parameters

The rule is about objects that **ride as jit `aux_data`**, whose hash/eq *is* the compilation cache key —
it is not a rule about where every number lives. A value is a **parameter** of an axis object when it
changes *what* is being computed: the set optimized over (a geometry's sharing `groups`, its rank masks),
the measurement operator (a kind's `order`, `weight`, `chunk_size`). Those are fields, and they hash. A
value is a **solver option** when it changes only *how* the solver approaches the same problem — a CG
forcing power, an LM λ, a trust radius, a step-control mode — and those stay plain keyword arguments of
the solver, threaded down to the call that reads them.

The exact Hessian's lift damping is the worked case (2026.3.0). It is not a property of the
manifold: changing it does not change the set being optimized over (unlike `groups`), so it is not
geometry identity. So it is **not** a geometry field: `newton_cg(hessian='exact', curvature_damping=…)` →
`Problem.local_model(x, hessian, curvature_damping)` → `geom.curvature_precompute(frame, misfit_gradient,
aux, curvature_damping)`, which resolves `None` to `backend.optimization.geometry.DEFAULT_CURVATURE_DAMPING` (the only
T3-specific thing, kept out of `backend/optimization/optimizers.py`, which stays T3-free — a float passing through
imports nothing). It reaches the computation only as the traced `LiftFactors.eps` leaf, so it never
enters any aux, cannot go stale, and a different damping does not recompile (`test_dispatch` asserts it).
A non-`None` value where nothing would read it (Gauss-Newton, a corewise geometry) is a structural error,
not a silent no-op. The same reasoning made `hessian` / `step_control` / `tr_radius0` / `g0_reference`
explicit solver keywords rather than fields of anything.

## Where to put a jit boundary

Making a `scan`/`while_loop` body closure-free is the body-level remedy
([`scan_body_principles.md`](scan_body_principles.md)). It is not always the cheapest one. `_cg_solve`
closes over the Hessian-apply, the inner product, the CG tolerance, the iteration cap and the
trust-region radius, and three of those change every Newton iteration — so the body-level rule applies,
but the cache it would hit is still keyed on identity.

The resolution generalizes:

> **When the values a body reads are awkward to defunctionalize, put the jit boundary where a
> value-based cache already exists, rather than hand-defunctionalizing to make an identity-based cache
> behave like a value-based one.**

`_cg_solve` became a plain function of `(local_model, rhs, tol, maxiter, radius)`, jitted whole. The
cache key is jax's own — the model's pytree treedef, whose aux is value-hashed — and `tol` / `maxiter` /
`radius` are traced arguments, so they cannot go stale (`test_cg_tolerance_is_not_stale`,
`test_cg_radius_is_not_stale`). That only works because the objects crossing the boundary hash by
value, which is the whole point of the decision above.

One wrinkle worth knowing: raw backend data tuples mix arrays with static structure (a uniform frame is
`(supercores…, shape, masks)`), and a bare tuple is a pytree whose every element is a leaf — so
flattening one naively traces the rank masks, which `require_concrete_masks` rejects outright.
`common.partition_static` splits them, keeping host-numpy bool masks and Python ints in the aux, exactly
as the frontend `UT3Frame` has always kept its masks. The rule it encodes is the uniform layer's own
documented contract (masks are always host numpy and never traced), so an integer numpy *array* — the
`entries` index sample — correctly stays traced.

## What it bought

| | before | after |
|---|---|---|
| compiles per Newton iteration (uniform `probe_derivatives`) | 1 | **0** |
| a user-defined kind, rebuilt 5× as jit aux | 5 compiles | **1** (the cold one) |
| `mc_sgd` / `adam` per-step kernel | one compile per optimizer *call* | once per shape signature, process-wide |
| CG tolerance staleness | freshness was load-bearing for correctness | unrepresentable |

Plus the deletions: `SamplingKind.identity` and its `__eq__`/`__hash__`, `_kind_key`,
`UniformGaussNewtonModel` entirely (four shadow fields, a lazy rebuild, a pytree registration), one of
two same-frame guards, and a duplicated geometry mapper.

## Honest limits

The design makes one class of bug impossible and, in exchange, sharpens the failure mode of a
different one. Both are worth knowing before you write your own kind or geometry.

**A parameter that is not a *field* is invisible to the identity — now guarded.** Stash a parameter on
the instance instead of declaring it, and every instance keys on the same field tuple, so differently
parameterized objects compare equal and `jit` serves one the other's compiled program. Measured on a
kind whose `scale` lives in a hand-written `__init__`: `scale=2.0` and `scale=3.0` both returned
`293.561489`, where eager gives `1174.245955` and `2642.053398`.

`ValueHashedFields.require_parameters_are_fields` now rejects that. It runs from `_fields_key` — the
moment the identity is first built — rather than from `__post_init__`, because a hand-written
`__init__` sets its attributes *after* the dataclass `__init__` that would have run `__post_init__`, so
there is nothing to see yet. Values cached by `functools.cached_property` live in `__dict__` by design
and are excluded.

Two of the three broken spellings raise: a hand-written `__init__`, and a class annotated but missing
its `@dataclass` decorator. The third — a parameter as a bare **class** attribute — turns out to be
safe rather than uncatchable: a class attribute is per-class, so two different values mean two different
*types*, and the type is part of the identity, which separates them correctly (measured: `ScaleTwo()`
and `ScaleThree()` compare unequal and each gets its own correct program). What is *not* safe is
**mutating** a class attribute after use, which is the monkeypatch case below.

**Behaviour is methods now, so mutating a class defeats the cache.** This covers both a monkeypatched
method and a mutated class attribute used as a parameter (`ScaleTwo.scale = 9.0` after first use:
`jit 461.211554` where eager gives `9339.533968`).
`unittest.mock.patch.object(ApplyKind, 'forward', ...)` changes what the kind computes without changing
its identity, and there is no guard against it — under the closure encoding there was no method to
patch. Ordinary instance mutation is blocked (`FrozenInstanceError`); this is the one route left, and
it is deliberate Python.

**A callable field silently forfeits the benefit.** `functools.partial` objects and lambdas hash by
identity, so a kind parameterized by a *function* recompiles on every rebuild — correct, but back to
the behaviour this refactor removed. Parameterize by data where you can.

## Rejected

- **Adding an `identity` field to `GeometryOps` too.** The minimal fix for the compile-count symptom,
  and it would have propagated the bolt-on to a second class rather than removing the cause. It also
  leaves user-built objects silently wrong, which is the failure mode that produced the miscompile.
- **Structured backend data (design B).** Give backend frames and tangents their own types carrying
  shape and masks, and the geometry could be stateless — one hierarchy for backend and frontend, no
  mapping layer. Rejected because the backend's data stops being plain tuples of arrays, which is the
  backend razor's core promise. Keeping bare data and putting the rank on the geometry is also what
  [`uniform_backend_jit_recipe.md`](../uniform_backend_jit_recipe.md) already prescribed.
- **Sharing as a wrapper class in the backend.** It is a `groups` field on the geometry instead, so
  shared and unshared are one code path and value identity falls out. The public frontend
  `SharedGeometry` stays as the user-facing constructor.
- **Aliasing `UniformGaussNewtonModel = GaussNewtonModel`** (the merged class; `fitting.LocalModel` since
  2026.3.0) for compatibility. That would make
  `isinstance(ragged_model, UniformGaussNewtonModel)` true, which is worse than an `ImportError`.

## A verification note

Two measurement mistakes cost real time here; both are the same shape, and worth remembering.

**Breadth of cases is not coverage when the cases share a degeneracy.** A shape derivation was checked
across 21 structures including stack shapes and passed every one. It was wrong. All 21 happened to have
`nU == nD`; the first shared geometry where a group's rank differed from the up rank broke it
immediately.

**Compare invariants, not representations.** An optimizer comparison reported a 1.75 absolute
difference and looked like a real regression. It was comparing raw cores, which carry a gauge freedom
(`B → BQ`, `G → Qᵀ G` leaves the tensor unchanged). Comparing the dense tensor instead: agreement to
1e-12 relative, with Newton trajectories matching to ten digits.
