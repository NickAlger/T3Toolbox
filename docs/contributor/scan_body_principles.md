# Scan, map and while bodies

For someone writing or changing a body passed to `xscan`, `xmap` or `xwhile`, or deciding where a
`jit` boundary goes.

| If you are asking | Read |
|---|---|
| Why does it matter where the body is defined? | [The problem](#the-problem) |
| How should I write the body? | [The principles](#the-principles) |
| The body needs a value from its caller. What then? | Principles [2](#2-let-the-body-derive-what-it-needs-from-its-own-arguments), [4](#4-if-a-static-truly-cant-be-derived-memoize-the-specialization), [5](#5-a-value-that-changes-between-calls-belongs-in-the-state-not-in-a-closure), [6](#6-move-values-into-the-scan-operands-only-when-they-are-genuine-runtime-data) |
| Can I just `jit` the caller instead? | [Why not simply jit the callers instead](#why-not-simply-jit-the-callers-instead) |
| Is my body worth changing? | [Applying this within reason](#applying-this-within-reason) |

## The problem

On the uniform jax path `get_backend` gives `xscan` and `xmap` as `jax.lax.scan` and `jax.lax.map`;
`common.xwhile` uses `jax.lax.while_loop` when `use_jit=True` and the state holds jax arrays, and a
Python loop otherwise. Called **eagerly** (jax arrays, but outside an enclosing `jit`), these
primitives cache their compiled program on the **identity of the body function**. A body defined
inside its caller is a new object on every call, so the cache never hits: the body is traced and
compiled again on every call, with identical shapes, and on CPU each compilation leaves memory
mappings behind.

Measured on the fitting path (probe derivatives under Newton-CG, uniform jax, fixed ranks), with
bodies defined inside their callers:

| | per Newton iteration |
|---|---|
| XLA compilations | 19 |
| new process memory mappings | ~877 |
| wall time | 3.56 s, against 0.09 s for the same solve on ragged numpy |

Linux caps mappings per process at `vm.max_map_count` (65530 by default), so a long run aborts
with `LLVM ERROR: Unable to allocate section memory!` after about seventy iterations, and until then
the jax path is about 40 times slower than numpy, nearly all of it recompilation.

This is documented jax behaviour. [Discussion #16216](https://github.com/jax-ml/jax/discussions/16216)
is this scenario, and the [jit-compilation page](https://docs.jax.dev/en/latest/jit-compilation.html)
("Avoid calling `jax.jit()` on temporary functions defined inside loops or other Python scopes")
measures 583 ms against 5.24 ms for the same work. It offers two remedies: define the body outside
its caller, or wrap the caller in `jit`. It names `functools.partial` and `lambda` as causes, not
fixes: each makes a fresh object.

## The principles

| | Principle | Why |
|---|---|---|
| 1 | Prefer a module-level body | its identity is stable, so the cache hits |
| 2 | Let the body derive what it needs from its own arguments | then it has nothing to close over |
| 3 | Dispatch inside the body, on all of its arguments | the choice of numpy or jax cannot flip mid-loop or disagree with the caller |
| 4 | If a static cannot be derived, memoize the specialization | one stable body per value of the static |
| 5 | A value that changes between calls goes in the state | a stable body that closes over it silently uses the old value |
| 6 | Restructure the operands only for genuine runtime data | it is the heaviest change, and it makes a static non-static |

Code comments cite these by number.

### 1. Prefer a module-level body

A body passed to `xscan`, `xmap` or `xwhile` is best a module-level function, defined once, so its
identity is stable across calls. This alone fixes the problem; the other principles make it
possible.

It costs nothing on the numpy and ragged paths, where `xscan` is a Python loop and identity does not
matter, and it helps a jitted caller too: one fewer thing to trace.

### 2. Let the body derive what it needs from its own arguments

Bodies get written inline because they need something from the enclosing scope. Usually they can
get it from their arguments instead:

- **The backend** comes from dispatching on the body's own operands (principle 3), so `xnp` need not
  be captured.
- **Statics can often be read from shapes.** A carry stacked over derivative orders knows its order
  from its leading axis. A tracer's `.shape` is static at trace time, so this is free under jax.
- **Small constants are better rebuilt than captured.** `xnp.arange(order + 1)` inside the body
  becomes a constant in the traced program, created once per trace on the right device.

Together these often leave nothing to close over.

### 3. Dispatch inside the body, on all of its arguments

Use the library's usual dispatch from inside the body:

```python
xnp, _, _ = get_backend(True, tree_contains_jax((carry, data)))   # only xnp; it ignores the flag
```

This is safe inside a loop because **jax is absorbing**: any jax leaf makes the whole operation
jax, and nothing turns it back. A scan body's output carry inherits that type, so the choice settles
after at most one iteration and cannot flip mid-scan. A numpy carry with jax `xs` picks jax on the
first iteration and stays there.

Two consequences:

- **Inspect every argument, not a chosen one.** Dispatching on the carry alone would pick numpy on
  iteration 0 and jax on iteration 1. Dispatching on a subset can choose numpy while a jax leaf is
  present, which silently pulls data off the device: `np.concatenate([jax_array, numpy_array])`
  returns a host `ndarray` without an error.
- **The body cannot disagree with its caller.** Its leaves are a subset of the caller's, plus the
  carry, which the caller built with its own `xnp`. If the caller chose numpy, the body sees only
  numpy. This matters because `numpy_scan` ends with `np.stack`, which would pull a jax output to the
  host.

**`map` bodies are weaker here.** An `xmap` body has no carry and sees only its own element, so it
dispatches per element. For a mixed numpy/jax sequence a module-level body sends numpy elements
through `numpy` and jax elements through `jax.numpy`. Nothing in the library builds such a sequence,
so this is unreachable in practice, but it makes jax absorbing per operation for scans and only per
element for maps: a reason to prefer a `scan` when there is a choice.

The rule holds under every jax transform: `DynamicJaxprTracer`, `BatchTracer`, `LinearizeTracer` and
`JVPTracer` are all instances of `jnp.ndarray`, so `tree_contains_jax` sees them as jax and the body
never falls back to numpy under `jit`, `vmap`, `grad` or `jacfwd`.

### 4. If a static truly can't be derived, memoize the specialization

When a body needs a static that no argument carries, build it in a module-level factory memoized on
that static, so each value gets one stable body (jax does the same internally, with
`weakref_lru_cache`):

```python
@functools.lru_cache(maxsize=None)
def _some_step(order):
    def _func(carry, data):
        ...
    return _func
```

**Close over hashable scalars and modules, not arrays.** An array built at factory time freezes
state that is not in the cache key: its dtype is whatever `jax_enable_x64` was on the first call,
and it lives on whatever device was the default then, so a constant built during a CPU call would
be reused on GPU work. With `maxsize=None` it stays for the life of the process. Building the array
inside the body costs nothing (it is traced once and folded in) and avoids all of this.

**Keep the keys structural.** A factory parameter that varies with the data is not wrong, since
`lru_cache` keys on it, but it grows the cache and the compile count by one for each distinct value.

Binding statics with `functools.partial` *inside* a single `jit` is harmless (see
[below](#why-not-simply-jit-the-callers-instead)); the uniform aligned loop's whole-loop jit does so.

### 5. A value that changes between calls belongs in the state, not in a closure

This one is about correctness. A stable body that reads a value which changed since its last call
gets the cached program with the old value, silently. Measured on a `lax.while_loop` whose
module-level `cond` compares against a Python float:

| threshold at call time | 10 | 20 | 3 |
|---|---|---|---|
| closed over (stable body) | 10 | **10** | **10** |
| carried in the loop state | 10 | 20 | 3 |

So making a body stable is safe only once everything it reads that can change between calls is in
the state. A body that is rebuilt on every call and closes over such a value is correct only because
it is rebuilt; moving it to module level without moving the value turns a slow body into a wrong one.

The test for each captured value: *can it differ between two calls with the same operand shapes?*
Structural statics (a rank, a mode count, an order) cannot, and are safe to specialize on.
Tolerances, step sizes, iteration budgets and anything derived from the current iterate can, so they
go in the state.

### 6. Move values into the scan operands only when they are genuine runtime data

Restructuring a body's carry or `xs` to carry a captured value is the heaviest option, best kept for
values that really are per-call data rather than structure. For statics, jax's advice runs the other
way: passing a static through a scan makes it non-static, and closing over it is
[the recommended way](https://github.com/jax-ml/jax/discussions/16667) to keep it static. So this is
not a substitute for principles 2 and 4.

## Why not simply jit the callers instead

Wrapping the caller in `jit` is jax's other remedy, and it works: inside a `jit` the body is traced
once as part of the enclosing program, whatever its identity. It is often worth doing anyway.

It does not replace the principles. It helps only callers that are jitted; anyone calling `probe`,
`apply`, `entries` or `t3svd` eagerly on jax arrays, which is supported, still pays for
recompilation. And a `jit` boundary needs a stable module-level function, static shapes, and no
Python control flow on traced values. The two remedies combine; the body-level one is cheaper and
helps everywhere.

**Where jitting the caller is the right remedy.** Conjugate gradients in `optimizers` read the
model's Hessian-apply and Riesz map, the geometry's inner product, the CG tolerance, the iteration cap and the
Steihaug radius. Three of those change every Newton iteration, so principle 5 applies; but a
module-level body alone does not help, because the cache it would hit is keyed on identity.

So the boundary is moved as well as the body. `_cg_core` is a plain function of
`(local_model, rhs, tol, maxiter, use_jit, radius)`, and `_cg_solve` jits it whole. The cache key is
then jax's own: the model's pytree structure, whose aux is value-hashed, and the argument shapes.
`tol`, `maxiter` and `radius` are traced arguments, so they cannot go stale. The loop bodies
(`_cg_cond`, `_cg_body`) are module-level, so the same pair drives the eager loop: the state is
`(p, r, d, rr, i, ok, local_model, tol2, maxiter, radius, boundary)`, every branch is a `where` (a
boundary step, a nonpositive-curvature stop), and a radius of `inf` gives plain CG on the tangent space
(to rounding). On the uniform probe-derivative Newton-CG path this took the
compiles per Newton iteration from 1 to 0.

The general advice: **when the values a body reads are awkward to move into its arguments, put the
`jit` boundary where a value-based cache already exists**, rather than making an identity-based
cache behave like a value-based one by hand. This works only if what crosses the boundary hashes by
value, which is why geometries and regularizers are frozen dataclasses with their parameters as fields
([`parameters_not_closures.md`](parameters_not_closures.md)). Raw backend tuples mix arrays with
static structure, so `common.partition_static` splits them on the way through: the masks and shape
integers go in the aux.

## Exemplar

The sampling engine's step bodies, `_site_body` and `_sweep_body` in
`backend/sampling/sampling_variables.py`, are module-level factories memoized on hashable statics
(principle 4), and the `sampling_steps` functions they call dispatch on their own operands, directly
or through `contractions.jet_contract` (principle 3).

```python
@functools.lru_cache(maxsize=None)
def _sweep_body(step_name: str, lens: contractions.GroupLengths, order: Tuple[int, ...], form: str,
                first_pairs: Tuple[Tuple[str, Tuple[int, int]], ...]):
    '''The scan body of a sweep step: the carry first, then the site's arrays.'''
    def body(carry, x):
        new = getattr(sampling_steps, step_name)(carry, *x, lens=lens, order=order, form=form,
                                                 first_pairs=first_pairs)
        return new, (new,)
    return body
```

## Applying this within reason

- Many bodies already close over nothing and only need moving out: a mechanical change that leaves
  signatures alone.
- Reading a static from a carry's shape (principle 2) is a fact about that carry's layout, so each
  body needs its own look.
- A body used only on the ragged or numpy paths is unaffected. Moving it out is reasonable for
  consistency, but not urgent, and not worth contorting a signature for.
- Where a body is clearer inline and is never reached with jax arrays, leaving it inline is a
  defensible call; a comment saying why helps the next reader.
