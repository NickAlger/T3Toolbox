# Composing UniformTuckerTensorTrain: dynamic supercores + a static structure holder

> A design-philosophy note for `UniformTuckerTensorTrain`. It records *why* the class is composed as
> two supercore fields (dynamic, differentiable) plus one small *structure holder* field (static,
> non-differentiable), rather than as a flat record — and why that holder is **value-hashed by its mask
> content** (so a rebuilt-but-identical holder is the same `jit` cache key). As with the other notes,
> this is an honest accounting of the choice and its costs, not a
> rule to follow on faith. It pairs with `docs/uniform_masks_vs_ranks.md` (why the structure is stored
> as boolean masks) and `docs/uniform_ranks_and_varieties.md` (what the object represents).

---

## The forcing constraint: masks are static, and static lives in pytree `aux_data`

The supercores are data we differentiate, `jit`, and `vmap` through. The masks are *structure* — the
variety stratum plus ambient dimensions (`docs/uniform_ranks_and_varieties.md`) — and we explicitly do
**not** want gradients flowing through them. In a JAX pytree that distinction is exactly children vs.
`aux_data`:

- **children** are the dynamic leaves: traced by abstract shape/dtype, never hashed by content.
- **`aux_data`** is the static part, carried in the *treedef* — and the treedef is `jit`'s **cache
  key**, so `aux_data` must be **hashable**, and treedef equality compares it with `==`.

So masks belong in `aux_data`. But a raw array — numpy *or* jax — cannot be `aux_data`: it is
unhashable, and `array == array` returns an *array*, not a single bool. Something has to
make the static masks hashable.

## The decision: a small structure holder, value-hashed by mask content

```python
@dataclass(frozen=True, eq=False)   # eq=False suppresses the dataclass __eq__ (it would do the
class UT3Masks(ValueHashedMasks):   # array-ambiguous `array == array`); the mixin supplies VALUE-based
    tucker_edge_mask                # __hash__/__eq__ over mask content (common.ValueHashedMasks)
    tt_edge_mask
    # exposes the rank metadata (tucker_ranks, tt_ranks, …) derived from the masks

@dataclass(frozen=True, eq=False)   # eq=False: the ExplicitEquality mixin stands (`==` raises)
class UniformTuckerTensorTrain(ExplicitEquality):
    tucker_supercore        # dynamic  -> pytree child
    tt_supercore            # dynamic  -> pytree child
    shape: Tuple[int, ...]  # static   -> pytree aux_data (a value-hashable int tuple — the physical mode
                            #             dims are a contiguous prefix, so an int tuple suffices, no mask)
    masks: UT3Masks         # static   -> pytree aux_data (value-hashed by content)
```

The holder hashes and compares by **mask content** — `common.ValueHashedMasks`: a cached `tobytes` hash +
`np.array_equal` equality, with an `is`-identity fast path. `eq=False` is still required (it suppresses
the dataclass-generated `__eq__`, which would compute the array-ambiguous `array == array`), so the
mixin's value-based methods stand.

**Why value, not identity.** The holder rides in `aux_data`, which *is* `jit`'s cache key. If it hashed by
*object identity* (the bare `eq=False` default), a rebuilt-but-array-identical holder would be a **new**
key → recompile. That is fatal for the layer's whole purpose: in a manifold-optimization loop the
orthogonal frame is rebuilt every iteration (`ut3_orthogonal_representations` produces fresh mask holders,
but at fixed rank the *structure is unchanged*), so identity hashing would recompile **every step**, and
recompilation dwarfs the per-step compute — the exact opposite of why the uniform layer exists. Value
hashing makes the cache key reflect the rank **structure**: identical structure → cache hit (compile
once); a genuinely different structure → recompile (correct). A regression test pins this contract
(`tests/test_dispatch.py::test_mask_rebuild_does_not_recompile`).

The holder is deliberately **not** itself a registered pytree: as opaque `aux_data` its masks are never
flattened into children, so they cannot be traced or differentiated — precisely the guarantee we want. It
is also genuinely meaningful, not just a hashability wrapper: it *is* the rank-structure descriptor
(`tucker_ranks`, `tt_ranks`, … derive from it), so the dataclass stays minimal (the holder stores only the two
masks; `shape` is a field of the train). The same mixin is reused by the frame/variation holders
(`UT3FrameMasks` and `UT3VariationsMasks`, in `uniform_frame_variations_format.py`).

## Consequences worth knowing

- **Masks are numpy (host), not jax — and this is load-bearing, not a free dtype choice.** The masks must
  be concrete host arrays because their *values* are read (`int(mask.sum())`), recomputed into aux, and now
  **value-hashed** (`tobytes`) as the jit cache key — all of which a tracer breaks. See *Masks are numpy
  (host) — the jit story* below.
- **`vmap` cannot batch a UT3, and fails loudly**: the masks are aux with per-element stack axes, which
  `vmap` does not slice ([`../batching_and_stacking.md`](../batching_and_stacking.md) §7).
- **The backend is unaffected (raw arrays).** The holder is a frontend/pytree concern; backend functions
  take **raw arrays** in a layout that mirrors the fields — `.data = (tucker_supercore, tt_supercore,
  shape, (tucker_edge_mask, tt_edge_mask))`, supercores flat, then the static `shape` int tuple, then the
  two rank masks grouped as a sub-tuple (supercore-only ops take `.data[:2]`; `shape` is `.data[2]`;
  mask-using ops unpack `.data[3]`). A user on raw `.data` is never forced through the holder — consistent
  with the backend/frontend razor.

## Masks are numpy (host) — the jit story

The masks are `aux_data`, i.e. *static structure*, so **they are stored *and computed* as numpy (host)
arrays, even when the supercores are jax.** This is required for jit correctness; it is not a
backend-agnosticism slip.

**Why jax masks break under jit.** Inside a jit trace, *every* `jnp` op returns a tracer — even on a
concrete constant. So if the masks are jax arrays, any mask op inside a traced function is a tracer:

- `int(mask.sum())` and friends — the host-int rank reads (e.g. the `tucker_ranks`/`tt_ranks` properties,
  the orthogonalization rank recurrences `ttm.sum(axis=-1)`, `ufv_compact_frame`'s counts) →
  `ConcretizationTypeError`: you cannot pull a Python `int` from a tracer.
- mask *recomputation* — the rank recurrences in orthogonalization/svd and the `+` concat
  → the new masks are tracers, which would then **leak into the output's `aux_data`**. (Value hashing now
  makes this fail fast — `tobytes` on a tracer raises at hash time — instead of silently producing an
  object whose masks are escaped tracers; `require_concrete_masks` guards it explicitly regardless.)

Numpy masks avoid both: numpy ops run on the host and are never staged into the jaxpr, so
`int(mask.sum())` is a real host int and recomputed masks stay concrete. **So all mask logic uses `np`,
not `xnp`:** the structure is resolved on the host; only the data (supercores) flows through `xnp`.

**Under jit this costs nothing — it is optimal.** Because the mask logic is numpy on concrete inputs,
the whole structural computation (rank recurrences, prefix masks, shape extraction, concat/Kronecker)
runs **once at trace/compile time on the host** and folds into the compiled program as constants. Per
call, only the *data* computation runs on the device, with the masks already resident as compile-time
device constants. That is the ideal split — structure at compile (host), data at runtime (device) —
with **zero per-call host↔device mask transfer**.

**Eager (non-jit) GPU is the only place a transfer happens, and it is small.** Run eagerly, the masking
multiply (`supercore * mask`) moves the (boolean, KB-scale) masks host→device per op — a latency-bound
~µs cost. It is not a new bottleneck: eager jax is already dominated by per-op Python *dispatch*
overhead (tens of µs/op — the reason to jit), which dwarfs the mask transfer; and terminal ops
(`to_dense`, scalar `inner`/`norm`, measurement results) pull a larger result back to host anyway. The
only way to avoid even this is device masks — which break jit. That is a bad trade: sacrificing the
entire jit path (uniform's whole purpose) to save µs on the off-purpose eager path (eager work is the
ragged layer's job).

A cached device copy of the masks (`jax.device_put` once) would remove the eager transfer; it is not
built, since `jit` removes it anyway.

The mask builders (`ut3_make_masks` and the rest) always emit numpy, with no `use_jax` flag; `to_jax` /
`to_numpy` convert the supercores only. A frame's arrays, by contrast, are only used as data, so `T3Frame`
is a traced leaf; the masks' values are read on the host, so they are aux. Jitting a uniform op, on raw
`.data` or through the frontend: [`../uniform_backend_jit_recipe.md`](../uniform_backend_jit_recipe.md).

## Honest costs

- **One extra class and a composition step**, versus a flat five-field record. Mild, and offset by the
  holder being a real object, but real.
- **Value hashing costs a small content hash/eq per `jit` call** (the price of *not* recompiling). The
  holder hashes its mask bytes (`tobytes`, cached on the frozen object) and compares with
  `np.array_equal` (with an `is`-identity fast path). That is `O(mask size)` = rank-sized — far smaller
  than the supercores, and negligible next to the op, let alone the recompile it prevents. We key on the
  **mask bytes**, not an integer rank *count*: off canonical form the real slots scatter (add = concat of
  two prefix masks → a gappy, non-prefix pattern), so a rank count cannot key it (see
  `uniform_masks_vs_ranks.md`); the bytes key both canonical and gappy forms.
