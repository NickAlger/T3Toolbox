---
orphan: true
---

# How do I ...?

Short answers to common tasks. Each page shows the code and what it prints, covers the task in
every layer of the library that supports it (ragged and uniform, T3s and tangent vectors, frontend
and backend), and every section is a complete program you can download and run.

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

**... do arithmetic with Tucker tensor trains?** → [Arithmetic](arithmetic.md)

- [add, subtract and scale](arithmetic.md#add-subtract-and-scale)
- [multiply elementwise](arithmetic.md#multiply-elementwise)
- [take inner products, norms and distances](arithmetic.md#inner-products-norms-and-distances)
- [keep the ranks down afterwards](arithmetic.md#keep-the-ranks-down)
- do the same with [stacked T3s](arithmetic.md#stacked-tucker-tensor-trains),
  [uniform T3s](arithmetic.md#uniform-tucker-tensor-trains) or
  [tangent vectors](arithmetic.md#tangent-vectors)
- do it all with the backend functions, for [T3s](arithmetic.md#backend-tucker-tensor-trains) or
  [tangent vectors](arithmetic.md#backend-tangent-vectors)

**... round a Tucker tensor train with t3svd?** → [Rounding](rounding.md)

- [remove redundant rank without changing the tensor](rounding.md#round-losslessly)
- [remove rank that is redundant only numerically](rounding.md#rank-that-is-redundant-only-numerically)
- [cap the ranks, and bound the error](rounding.md#cap-the-ranks)
- [choose ranks from the singular values, or round to a tolerance](rounding.md#choose-ranks-from-the-singular-values)
- round [stacked](rounding.md#stacked-tucker-tensor-trains) or
  [uniform](rounding.md#uniform-tucker-tensor-trains) T3s
- [round a T3 plus a tangent vector back to the original ranks](rounding.md#tangent-vectors)
- do it all with the [backend functions](rounding.md#backend)

**... work with stacked objects?** → [Stacking](stacking.md)

- [make a stack, split it, and join separate T3s](stacking.md#stack-and-unstack)
- [take slices of a stack, or reshape it](stacking.md#slices-and-reshapes)
- [sum over a stack](stacking.md#sum-over-the-stack)
- [stack T3s of different ranks](stacking.md#ranks-may-vary-across-a-uniform-stack)
- [tell the frame stack from the tangent stack](stacking.md#stacked-tangent-vectors)
- do it all with the backend functions, for [T3s](stacking.md#backend-tucker-tensor-trains) or
  [tangent vectors](stacking.md#backend-tangent-vectors)

**... convert between ragged and uniform representations?** → [Ragged and uniform](ragged_uniform.md)

- [convert a T3 and convert it back](ragged_uniform.md#tucker-tensor-trains)
- [choose the padded sizes](ragged_uniform.md#choose-the-padded-sizes)
- convert [stacked T3s](ragged_uniform.md#stacked-tucker-tensor-trains),
  [tangent vectors](ragged_uniform.md#tangent-vectors) or [weights](ragged_uniform.md#weights)
- do it all with the backend functions, for [T3s](ragged_uniform.md#backend-tucker-tensor-trains)
  or [tangent vectors and weights](ragged_uniform.md#backend-tangent-vectors-and-weights)

**... work with tangent vectors?** → [Tangent vectors](tangent_vectors.md)

- [make the frame at a point, and count the dimensions of the tangent space](tangent_vectors.md#frames-and-tangent-spaces)
- [make random, zero and unit tangent vectors](tangent_vectors.md#random-zero-and-unit-vectors)
- [project a T3 or a dense tensor onto the tangent space](tangent_vectors.md#project-a-tensor-onto-the-tangent-space)
- [check and fix the gauge](tangent_vectors.md#the-gauge), and choose between
  [`project` and `project_oblique`](tangent_vectors.md#project-or-project-oblique)
- [retract to the manifold](tangent_vectors.md#retract) and
  [transport to another tangent space](tangent_vectors.md#transport)
- [choose between the `MANIFOLD` and `COREWISE` geometries](tangent_vectors.md#the-two-geometries)
- do the same with [uniform tangent vectors](tangent_vectors.md#uniform-tangent-vectors), or with
  the backend functions for [ragged](tangent_vectors.md#backend-ragged-frames-and-variations) or
  [uniform](tangent_vectors.md#backend-uniform-frames-and-variations) data

(toctree entry: `tangent_vectors`)

**... check a result against the dense tensor, and compare two objects?** → [Checking](checking.md)

- [check against a hand-written dense oracle](checking.md#check-against-the-dense-tensor)
- [choose relative or absolute tolerances](checking.md#relative-and-absolute-tolerances), and what
  to expect [in float32 with jax](checking.md#float32-and-jax)
- [compare without forming the dense tensor](checking.md#when-the-dense-tensor-is-too-large)
- [`allclose`, `corewise_equal`, and why `==` raises](checking.md#compare-two-t3s)
- compare [stacked](checking.md#stacked-tucker-tensor-trains) or
  [uniform](checking.md#uniform-tucker-tensor-trains) T3s, or
  [tangent vectors](checking.md#compare-two-tangent-vectors)
- [check orthogonality, the gauge, the same frame and minimal ranks](checking.md#check-the-properties-operations-rely-on)
- do it all with the backend functions, for [T3s](checking.md#backend-tucker-tensor-trains) or
  [tangent vectors](checking.md#backend-tangent-vectors)

toctree entry: `checking`

```{toctree}
:hidden:

create
arithmetic
rounding
stacking
ragged_uniform
tangent_vectors
checking
```
