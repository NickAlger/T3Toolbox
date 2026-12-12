# Parameters are fields, not closures

For someone adding or changing an object that crosses a `jit` boundary in the optimization layer: a
geometry, an oracle, a batch, a local model, or a new value on one of them.

| If you are asking | Read |
|---|---|
| Does this apply to my class? | [When this applies](#when-this-applies) |
| I am adding a value. Where does it go? | [Where a value goes](#where-a-value-goes) |
| How do I build the object? | [Building the object](#building-the-object) |
| May the backend have a class at all? | [The mathematics stays reachable](#the-mathematics-stays-reachable) |
| What can still go wrong? | [Known limits](#known-limits) |

## The goal

`jit` compiles one program for each cache key: the function, the structure of its arguments
(compared by hash and `==`), and the shapes and dtypes of the arrays. **An object's key should say
what the compiled program depends on, and nothing else.** If the key says less, two different
objects share one program and the numbers are silently wrong. If it says more, an identical object
built again is a new key and the program recompiles. A fitting loop rebuilds its local model at
every outer step, so "built again, identical" is the normal case.

## When this applies

To an object that enters a trace, as `aux_data` or as a registered pytree: the geometries, the
oracle, `LeastSquaresBatch`, `LocalModel`. A host-side helper that stays outside every trace (the
compile timer `_CompileSeconds`, the timing records) is an ordinary class.

## Where a value goes

| The value | Goes in | A new value | Examples |
|---|---|---|---|
| is structure that changes the compiled program | a hashed field, or static aux | recompiles | the batch's `kind` and jet shape `order`, a geometry's sharing `groups`, the uniform masks |
| is an array of numbers | a traced leaf | does not recompile | the sample, the data, the block and full weights, the lift damping |
| changes only how a solver proceeds | a keyword argument of the solver, passed down to the call that reads it | is not in the key | a CG forcing power, a trust radius, a step-control mode, `hessian`, `g0_reference` |

What puts a value in the key is that the structure of the program depends on it, not that the
result does: a weight changes the objective and is still a traced leaf. To tell the first row from
the third, ask whether the value changes the set optimized over. `groups` does, so it is a geometry
field. The exact Hessian's lift damping does not, so it is a keyword:

    newton_cg(hessian='exact', curvature_damping=…)
      → local_model(geom, oracle, batch, x_cores, ..., hessian=, curvature_damping=)
      → geom.curvature_precompute(frame, centers, misfit_riemannian_gradient, aux, curvature_damping)

The last call resolves `None` to `backend.optimization.geometry.DEFAULT_CURVATURE_DAMPING`. The
value reaches the computation as the traced leaf `LiftFactors.eps`, so a different damping does not
recompile (`test_dispatch` checks this). Given where nothing would read it (Gauss-Newton, a
corewise geometry), it raises.

## Building the object

```python
@dc.dataclass(frozen=True, eq=False)
class ManifoldGeometryOps(ValueHashedFields):
    groups:  typ.Tuple[typ.Tuple[int, ...], ...] = ()   # sharing partition; () = unshared
```

- **Parameters are dataclass fields; behaviour is methods.** `common.ValueHashedFields` builds the
  hash and equality from the fields, so there is nothing to keep in sync, and a geometry or oracle
  written by a user gets the right cache behaviour without knowing why.
- **A variant is a subclass.** The type is part of the key.
- **Fields hold host data**: hashable values, or numpy arrays, which are compared by content. A
  device array in a field raises, because it belongs among the traced leaves.
- **An object that holds arrays is a registered pytree**, with the arrays as leaves and the
  structure as aux: `LeastSquaresBatch` keeps `kind` and `order` as aux and everything else as
  leaves.
- **Raw backend tuples mix the two.** A uniform frame is `(supercores…, shape, masks)`, and a bare
  tuple is a pytree whose every element is a leaf, so flattening one would trace the masks.
  `common.partition_static` splits it: host boolean masks and Python ints go in the aux, and
  arrays stay leaves, including an integer array such as the `entries` index.

A `jit` boundary is only as good as the hashing of what crosses it. Where to put one:
[`scan_body_principles.md`](scan_body_principles.md#why-not-simply-jit-the-callers-instead).

## The mathematics stays reachable

The backend aims to be functions on plain data, so that a user who knows the mathematics can find
a function, call it on arrays, and copy it. The classes here serve that aim: they bind parameters
and name roles, and the mathematics in a method is also reachable as a function. When a method
needs new mathematics, write the function and have the method call it.

## Known limits

| What you do | What happens | Guarded |
|---|---|---|
| Set a parameter in a hand-written `__init__`, or leave off `@dataclass` | The value is not in the key, so two objects compare equal and `jit` gives one the other's program. | Yes: a `TypeError` when the key is first built (`require_parameters_are_fields`). |
| Give each subclass its own value as a class attribute | Safe: the type is in the key. | Not needed. |
| Change a class attribute, or patch a method, after first use | The key is unchanged, so the old program is served (measured: 461.2 under `jit`, 9339.5 eager). | No. |
| Make a field a function (a lambda, a `functools.partial`) | It hashes by identity, so every rebuild recompiles. Correct, and slow. | No. Parameterize by data where you can. |

## Why not closures

An object built from closures hashes by identity, so an identical object built again is a new key,
and its parameters are sealed in closure cells where nothing can read them. A hand-kept `identity`
tuple beside the closures does not fix this: `dataclasses.replace` copies it unchanged, so a
derived object claims to be its parent and `jit` serves it the parent's program (measured: 115.30
under `jit`, 28.83 eager). Fields also match the mathematics: a uniform manifold at one rank is a
different manifold from one at another rank, so the rank belongs in the object's defining data.

## Alternatives considered

- **Backend frames and tangents as types that carry shape and masks**, so that a geometry could be
  stateless. Not taken: the backend's data would stop being plain tuples of arrays.
- **Sharing as a wrapper class in the backend.** It is a `groups` field on the geometry, so shared
  and unshared run one code path. The frontend `shared(geometry, sharing)` remains as the constructor users
  see.
