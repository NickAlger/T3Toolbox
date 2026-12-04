---
orphan: true
---

# How do I ...?

Short answers to common tasks. Each page shows the code and what it prints, covers the task in
every layer of the library that supports it (ragged and uniform, T3s and tangent vectors, frontend
and backend), and every section is a complete program you can download and run.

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

```{toctree}
:hidden:

arithmetic
rounding
stacking
ragged_uniform
```
