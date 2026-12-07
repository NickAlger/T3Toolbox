# Parameters are fields, not closures

The geometry, the oracle and the local model ride through `jit` as pytree `aux_data` or as pytrees, so
their hash and equality are the compilation cache key. This page says how such an object is built, why,
and where the rule stops.

## The problem

`jit` keys its cache on the function's identity, the treedef (whose aux it compares by hash and `==`)
and the abstract values of the leaves. An object built from closures (a record of lambdas a factory
partially applied) hashes by identity, so a rebuilt-but-identical object is a *new* key, and the
parameters that would prove otherwise are sealed in closure cells where nothing can read them. A
fitting loop rebuilds its local model at every outer step, so "rebuilt-but-identical" is the normal case.

A hand-kept `identity` tuple beside the closures is no fix: `dataclasses.replace` copies it unchanged,
so a derived object claimed to *be* its parent, and `jit` silently served it the parent's compiled
program (measured: 115.30 under jit against 28.83 eager).

## The decision

**Parameters are dataclass fields; behaviour is methods.** Value identity then comes from the fields
themselves (`common.ValueHashedFields`), so there is nothing to keep in sync, and a user-defined
geometry or oracle gets correct cache behaviour without knowing the rule exists. Replacing a method with
`dc.replace` raises (methods are not fields), and a variant is a **subclass**, which the type check in
`__eq__` separates.

This is also the more faithful encoding of the mathematics. A uniform manifold *at a given rank* is a
different manifold from one at another rank, so the rank belongs in the object's defining data. The
closure encoding erased exactly the data that defines the object.

Note that a record-of-functions **is** a class — the dictionary-passing encoding of an interface. The
choice is not class-versus-no-class; it is which encoding, and only one of them keeps the parameters
readable.

## The backend rule this replaces

"No classes in the backend" was a proxy for something truer. The value it protected is that **the math
stays reachable**: a mathematically sophisticated user should be able to find a function, call it on
plain data, and even copy-paste it, without learning any architecture. The sharpened form:

> **Backend functions implement the math on plain data. Backend classes bind parameters and name
> roles — every line of math in a method is also reachable as a standalone function.**

The closure encoding eroded that value: a factory gives you nowhere to put a name, so math accretes
inside lambdas, and whether a construction is reachable is decided by how each factory happened to be
written.

## Options are not parameters

What is in the compilation key, as the code has it:

1. **Structure that changes the compiled program** is a hashed field or static aux: the batch's `kind`
   and jet shape `order`, a geometry's sharing `groups`, the uniform masks.
2. **Array values are traced leaves**: the sample, the data, the block and full weights
   (`LeastSquaresBatch`), the lift damping. A new value does not recompile. `ValueHashedFields` refuses a
   device array as a field.
3. **Solver choices are keyword arguments** of the solver, threaded down to the call that reads them: a
   CG forcing power, a trust radius, a step-control mode, `hessian`, `g0_reference`.

The exact Hessian's lift damping is the worked case. It does not change the set optimized over (unlike
`groups`), so it is not a geometry field: `newton_cg(hessian='exact', curvature_damping=…)` →
`local_model(geom, oracle, batch, x_cores, ..., hessian=, curvature_damping=)` →
`geom.curvature_precompute(frame, misfit_gradient, aux, curvature_damping)`, which resolves `None` to
`backend.optimization.geometry.DEFAULT_CURVATURE_DAMPING` (the only T3-specific thing, kept out of the
T3-free `backend/optimization/optimizers.py`). It reaches the computation only as the traced
`LiftFactors.eps` leaf, so a different damping does not recompile (`test_dispatch` asserts it). A
non-`None` value where nothing would read it (Gauss-Newton, a corewise geometry) is a structural error,
not a silent no-op.

## Where to put a jit boundary

A jit boundary is only as good as the value hashing of what crosses it. The `_cg_solve` account, and the
general advice on choosing between a closure-free body and a jitted caller, are in
[`scan_body_principles.md`](scan_body_principles.md#why-not-simply-jit-the-callers-instead).

Raw backend data tuples mix arrays with static structure (a uniform frame is `(supercores…, shape,
masks)`), and a bare tuple is a pytree whose every element is a leaf — so flattening one naively traces
the rank masks, which `require_concrete_masks` rejects. `common.partition_static` splits them, keeping
host-numpy bool masks and Python ints in the aux, as the frontend `UT3Frame` keeps its masks. Masks are
always host numpy and never traced, so an integer numpy *array* — the `entries` index sample — stays
traced.

## Honest limits

The design makes one class of bug impossible and, in exchange, sharpens the failure mode of a
different one. Both are worth knowing before you write your own oracle or geometry.

**A parameter that is not a *field* is invisible to the identity — guarded.** Stash a parameter on
the instance instead of declaring it, and every instance keys on the same field tuple, so differently
parameterized objects compare equal and `jit` serves one the other's compiled program. Measured on an
object whose `scale` lives in a hand-written `__init__`: `scale=2.0` and `scale=3.0` both returned
`293.561489`, where eager gives `1174.245955` and `2642.053398`.

`ValueHashedFields.require_parameters_are_fields` rejects that. It runs from `_fields_key` — the
moment the identity is first built — rather than from `__post_init__`, because a hand-written
`__init__` sets its attributes *after* the dataclass `__init__` that would have run `__post_init__`, so
there is nothing to see yet. Values cached by `functools.cached_property` live in `__dict__` by design
and are excluded.

Two of the three broken spellings raise: a hand-written `__init__`, and a class annotated but missing
its `@dataclass` decorator. The third — a parameter as a bare **class** attribute — is safe: a class
attribute is per-class, so two different values mean two different *types*, and the type is part of
the identity (measured: `ScaleTwo()` and `ScaleThree()` compare unequal and each gets its own correct
program). What is *not* safe is **mutating** a class attribute after use, which is the monkeypatch case
below.

**Behaviour is methods, so mutating a class defeats the cache.** This covers both a monkeypatched
method and a mutated class attribute used as a parameter (`ScaleTwo.scale = 9.0` after first use:
`jit 461.211554` where eager gives `9339.533968`).
`unittest.mock.patch.object(LeastSquaresOracle, 'query', ...)` changes what the oracle computes without
changing its identity, and there is no guard against it. Ordinary instance mutation is blocked
(`FrozenInstanceError`); this is the one route left, and it is deliberate Python.

**A callable field silently forfeits the benefit.** `functools.partial` objects and lambdas hash by
identity, so an object parameterized by a *function* recompiles on every rebuild — correct, but slow.
Parameterize by data where you can.

## Rejected

- **Structured backend data (design B).** Give backend frames and tangents their own types carrying
  shape and masks, and the geometry could be stateless — one hierarchy for backend and frontend, no
  mapping layer. Rejected because the backend's data stops being plain tuples of arrays, which is the
  backend razor's core promise. Keeping bare data and putting the rank on the geometry is also what
  [`uniform_backend_jit_recipe.md`](../uniform_backend_jit_recipe.md) prescribes.
- **Sharing as a wrapper class in the backend.** It is a `groups` field on the geometry instead, so
  shared and unshared are one code path and value identity falls out. The public frontend
  `SharedGeometry` stays as the user-facing constructor.
