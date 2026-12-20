# Writer notes: `docs/howdoi/create.md`

## Proposed landing-page entry

```markdown
**... create a Tucker tensor train, read it back, and save it?** → [Create, read and save](create.md)

- [make a random, zero or all-ones T3](create.md#random-zeros-and-ones)
- [build one from your own cores](create.md#from-your-own-cores)
- [convert from a dense array, a tensor train or a CP decomposition](create.md#from-a-dense-array-or-another-format)
- [read back the dense tensor, the cores, the shape and the ranks](create.md#read-it-back)
- [save to a file and load it again](create.md#save-and-load)
- do the same with [stacked T3s](create.md#stacked-tucker-tensor-trains),
  [uniform T3s](create.md#uniform-tucker-tensor-trains) or
  [tangent vectors](create.md#tangent-vectors)
- do it all with the backend functions, for [T3s](create.md#backend-tucker-tensor-trains) or
  [tangent vectors](create.md#backend-tangent-vectors)
```

Toctree entry: `create`.

## Programs

`create_t3`, `create_stacked`, `create_uniform`, `create_tangent`, `create_uniform_tangent`,
`create_backend_t3`, `create_backend_uniform`, `create_backend_tangent`,
`create_backend_uniform_tangent`. Programs that save write `.npz` files into the working directory.

## Left out, and why

- Making tangent vectors by projection, `random_orthogonal` frames, `T3Tangent.unit`,
  `T3Variations.randn/zeros`, backend frame construction (`t3_orthogonal_representations`): the
  planned tangent-vector page. The page links to `frame_variations.md` for now.
- `to_vector` / `from_vector` of tangent vectors and variations, `fv_variation_shapes`: the planned
  flattening page. The T3 `to_vector` / `from_vector` are on the page because "from a vector" was in
  scope.
- `to_jax` / `to_numpy` / `contains_jax`, and `use_jax` beyond one sentence: the planned NumPy vs JAX
  page. No jax code on the page.
- Weights (`T3Weights.from_t3svd`, ...): not about creating a T3.
- `get_core_shapes` (frontend static) duplicates the backend `t3_core_shapes`, which is shown.
- Building a `UniformTuckerTensorTrain` directly from supercores + `UT3Masks`: `UT3Masks` is not
  exported at top level and the route via a ragged T3 + `from_t3` is simpler.
- Sampling, jets, fitting: areas under change.

## Library behaviour that surprised me

1. `save` appends `.npz` when missing, `load` does not: `x.save('my_t3')` writes `my_t3.npz`, then
   `TuckerTensorTrain.load('my_t3')` raises `FileNotFoundError`. The `load` docstring says the
   extension "will be appended". (On the page, "Save and load".)
2. The `.npz` format records no class or version. Loading with the wrong class fails with
   unhelpful messages: `TuckerTensorTrain.load` on a `T3Tangent` file or a uniform file ->
   `ValueError: too many values to unpack (expected 2)`; `T3Tangent.load` on a T3 file ->
   `IndexError: tuple index out of range`; `UniformTuckerTensorTrain.load` on a ragged T3 file ->
   `ValueError: not enough values to unpack (expected 3, got 2)`. (The page says "load it with the
   class that saved it".)
3. `UT3Tangent` has no `save` / `load`, though `T3Tangent`, `UT3Frame` and `UT3Variations` do.
   (On the page, with the workaround.)
4. `TuckerTensorTrain.randn((10, 11, 12), 2, 3)` raises `TypeError: object of type 'int' has no
   len()`, while `UniformTuckerTensorTrain.randn((10, 11, 12), 2, 3)` accepts scalars, and a scalar
   TT rank sets the boundary ranks too (`tt_ranks` = `[3 3 3 3]`). The ragged `randn` docstring
   calls the ranks optional with default 1; they are required.
5. On a stacked T3, `size` is the size of one element's tensor (1320 for `stack_shape=(4,)`), while
   `data_size` counts the cores of the whole stack (608 = 4 x 152). (On the page, stated.)
6. `from_canonical` returns boundary TT ranks equal to the CP rank (`(4, 4, 4, 4)`), not 1; the
   docstring example shows it, but a user expecting `r0 = rd = 1` is surprised. (On the page, with
   `squash_tails`.)
7. `t3svd_dense(T)` with no arguments keeps every rank the shapes allow (`(1, 10, 12, 1)` for a T3
   of true ranks `(1, 3, 2, 1)`), consistent with finding 10 in `LIBRARY_FINDINGS.md`.
8. The uniform class has no `size`, `data_size`, `core_shapes`, `to_vector`, `from_vector`; the
   source says the missing `from_canonical` / `from_tensor_train` are deliberate.
9. Backend: no function reads shape and ranks off ragged cores (finding 13 again); the page writes
   the expressions inline.
