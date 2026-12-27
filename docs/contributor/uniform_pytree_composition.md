# Uniform objects as jax pytrees: traced supercores, static masks

For someone who meets `np.` in uniform mask code and wonders whether it should be `xnp`; for someone
adding or changing a uniform class, its mask holder or its pytree registration; and for someone
jitting a uniform function. How to jit one, on raw `.data` or through the frontend, is the user page
[`../uniform_backend_jit_recipe.md`](../uniform_backend_jit_recipe.md).

| Part of `UniformTuckerTensorTrain` | In the pytree | Held as | Hashed by |
|---|---|---|---|
| `tucker_supercore`, `tt_supercore` | children: traced | numpy or jax | not hashed (shape and dtype only) |
| `shape` | `aux_data`: static | an int tuple | value |
| `masks` (a `UT3Masks`) | `aux_data`: static | host numpy, always | value: the mask contents |

`UT3Frame` is built the same way, with its own holder (`UT3FrameMasks`); a `UT3BasePoint`, `UT3Tangent`
and `UT3Cotangent` hold a frame and plain coordinate arrays, and carry the frame's masks. The weights (`UT3Weights`, `UT3FrameWeights`) carry the mask holder of what
they weight and no `shape`, since weights have no physical legs.

## The forcing constraint: masks are static, and static lives in `aux_data`

The supercores are data: we differentiate, `jit` and `vmap` through them. The masks are structure,
the stratum of the variety ([`../uniform_ranks_and_varieties.md`](../uniform_ranks_and_varieties.md)),
and gradients should not flow through them. In a jax pytree that is the line between children and
`aux_data`:

- **children** are traced leaves, seen by `jit` only through their shape and dtype;
- **`aux_data`** is carried in the treedef, which is part of `jit`'s cache key, so it has to be
  hashable, and treedefs are compared with `==`.

So the masks belong in `aux_data`. A raw array, numpy or jax, cannot go there: it is unhashable, and
`array == array` returns an array rather than one bool. Something has to make the masks hashable.

## The decision: a small structure holder, value-hashed by mask content

```python
@dataclass(frozen=True, eq=False)   # eq=False -> the mixin's VALUE-based __hash__/__eq__ stand
class UT3Masks(common.ValueHashedMasks):
    tucker_edge_mask:  Annotated[NDArray, Spec(tags='HOST bool', shape='(d,)+C+(n,)',   value='mn')]
    tt_edge_mask:      Annotated[NDArray, Spec(tags='HOST bool', shape='(d+1,)+C+(r,)', value='mr')]

@dataclass(frozen=True, eq=False)   # eq=False -> the ExplicitEquality mixin stands
class UniformTuckerTensorTrain(common.ExplicitEquality):
    tucker_supercore:  Annotated[NDArray, Spec(shape='(d,)+C+(n, N)',    real='(mn[i], N[i])')]
    tt_supercore:      Annotated[NDArray, Spec(shape='(d,)+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')]
    shape:             Annotated[Tuple[int, ...], Spec(value='(N[0],...,N[d-1])')]  # the real mode sizes, one for the stack
    masks:             UT3Masks                                                     # static rank structure: two edge masks
```

(abridged from `uniform_tucker_tensor_train.py`; the registration is at the end of that module).
`common.ValueHashedMasks` hashes and compares the holder by one key, the shape, dtype and bytes of
each mask, computed once and cached on the frozen holder, with an identity shortcut. `eq=False`
keeps the dataclass from generating an `__eq__` that would compare arrays with `==`. `UT3Masks`
stores read-only copies of the masks it is given, so that a caller who later changes an array in
place cannot leave a stale cached key. The train itself is not hashed by value: with
`ExplicitEquality`, `==` on two trains raises and points to `allclose` or `corewise_equal`, since
the train is not part of a cache key and float representations have no single honest equality.

**Why value and not identity.** The holder is part of the cache key. Hashed by identity, a rebuilt
holder with the same masks would be a new key and would recompile. In an optimization loop the
orthogonal frame is rebuilt at every step (`ut3_orthogonal_representations` makes new holders), but
at a fixed rank its structure does not change; identity hashing would recompile at every step, and
the compile would outweigh the step. Hashed by value, the key follows the rank structure: the same
structure is a cache hit, a different one recompiles, as it should.
`tests/test_dispatch.py::test_mask_rebuild_does_not_recompile` checks this for a train and a frame.

The holder is not itself a registered pytree. As opaque `aux_data` its masks are never flattened
into leaves, so they cannot be traced or differentiated. It is also more than a hashability wrapper:
it is the rank structure, and `tucker_ranks`, `tt_ranks` and the rest are read from it.

The backend keeps the same split without the holder. Backend functions take `.data =
(tucker_supercore, tt_supercore, shape, (tucker_edge_mask, tt_edge_mask))`, or a part of it: an operation on the
supercores alone takes `.data[:2]`, and the `shape`, `.data[2]`, as an argument of its own where it reads the mode sizes; the masks
are `.data[3]`. A user on raw
`.data` never meets the holder. The backend optimization geometry holds the masks as value-hashed
fields instead ([`parameters_not_closures.md`](parameters_not_closures.md)).

## Why the masks are host numpy

The masks are stored and computed as host numpy arrays, even when the supercores are jax. Under
`jit`, every `jnp` operation returns a tracer, even on a constant. If the masks were jax arrays:

- reading a rank on the host, `int(mask.sum())`, would raise a `ConcretizationTypeError`. The
  library does this in the `tucker_ranks` / `tt_ranks` properties, the orthogonalization rank
  recurrences (`ttm.sum(axis=-1)`) and `ufv_compact_frame`'s counts;
- masks recomputed inside a traced function (the rank recurrences, the concatenation under `direct_sum`) would
  be tracers, and would end up in the output's `aux_data`. Hashing one by its bytes raises, and
  `common.require_concrete_masks` rejects a traced mask with a message that says how to fix the call.

With numpy masks, `int(mask.sum())` is a real int and recomputed masks stay concrete. So mask logic
uses `np`, and only the supercores go through `xnp`; the `np.` in mask code is deliberate. The mask
builders (`ut3_make_masks` and the rest) always return numpy and take no `use_jax`, and `to_jax` /
`to_numpy` convert the supercores only.

**Under `jit` this costs nothing.** The structural computation (rank recurrences, prefix masks,
concatenation and Kronecker products of masks) runs once, on the host, while tracing, and the masks
enter the compiled program as constants. Each call then runs only the computation on the data, with
no mask transfer.

**Run eagerly on a GPU**, the masking product `supercore * mask` sends the boolean masks, kilobytes
in size, to the device on each operation: microseconds, under the tens of microseconds of Python
dispatch that each eager jax operation already costs. Device masks would avoid it and break `jit`,
which is the uniform layer's purpose; eager work is the ragged layer's job. A device copy of the masks
cached once (`jax.device_put`) would remove the transfer; it is not built, since `jit` removes it
anyway.

A tangent's frame is the contrast: its arrays are only used as data, so the frame is a traced child
of `T3Tangent`, and a new frame does not recompile. The masks' values are read on the host, so they
are aux.

## Consequences and costs

- **`vmap` cannot batch a uniform object, and fails loudly**: the masks are aux with stack axes of
  their own, which `vmap` does not slice ([`../batching_and_stacking.md`](../batching_and_stacking.md) §7).
- **One more class and a composition step** than a flat record with five fields. A small cost, and
  the holder is a real object.
- **Value hashing costs a hash and a comparison per `jit` call**, of the mask bytes: rank-sized, much
  smaller than the supercores, and small next to the operation, let alone the recompile it saves.
  The key is the bytes, not a rank count, because after `direct_sum` the real slots can be scattered, and two
  gappy masks with equal counts are different computations
  ([`../uniform_masks_vs_ranks.md`](../uniform_masks_vs_ranks.md)).
