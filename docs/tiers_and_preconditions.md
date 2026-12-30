# The tiers of the library

An object in this library has few properties: a Tucker tensor train, a frame or a tangent vector is a set of arrays
whose shapes fit together. A function has preconditions: what else must be true of its inputs for its result to be
right. Each precondition is stated by the functions that need it, so that everything else works on the most general
input.

## The tiers

Each tier adds mathematical structure, and its functions state the preconditions that structure needs:

| Tier | Structure added | What its functions ask for | Examples |
|---|---|---|---|
| 0 | a network of arrays | shapes that fit | `to_dense`, `+`, `*`, `entries`, `apply`, `probe` and their transposes, `segment`, `concatenate` |
| 1 | linear spaces and their duals | the same frame; a vector or a covector | sums of tangents, a tangent's `to_t3`, the bare `coordinate_dot`, the corewise vectors |
| 2 | the metric | an orthonormal frame | `MANIFOLD.inner`, `riesz`, `gauged`, `pair`, `project_ambient`, `transport` |
| 3 | the manifold | minimal ranks, as a caveat | `tangent_space_dimension`, a retraction that keeps the ranks, the curvature of the exact Hessian |
| 4 | optimization | a tied start on a shared geometry, conditioning, tolerances | the optimizers, `fitting` |

The first two tiers are **algebraic**: what they do would make sense over any field, they need no inner product,
and their functions are exact on any cores. The outer tiers are **analytic**: they need an inner product, then
smoothness, then convergence.

A class sits at tier 0, with its type from tier 1: a `T3Tangent` and a `T3Cotangent` hold the same kind of arrays
and are different things. So a frame does not have to be orthonormal to exist, coordinates do not have to be gauged,
and a boundary leg may have any size. `MANIFOLD.inner` asks for an orthonormal frame because the metric needs one;
`to_t3` on the same tangent does not ask.

## Why a precondition is needed, and how it is checked

These are two separate questions. The tier says why. The check is either read from shapes, and then raises in every
mode, or read from the numbers, and then runs in safe mode only ([numerical contracts](numerical_contracts.md)):

| | Checked from shapes: raises in every mode | Checked from numbers: in safe mode only |
|---|---|---|
| **Algebraic reason** | shapes fit; stacks are equal; a vector where a vector is needed, a covector where a covector is | two tangents are at the same frame; a vector on a shared geometry is tied |
| **Analytic reason** | a tensor projected onto a tangent space has boundary legs of the sizes of the frame's ([boundary legs](boundary_legs.md#the-metric-counts-the-legs-in)) | the frame is orthonormal |

A property that only governs what a result means is a **caveat** and is not checked: gauged coordinates under the
bare coordinate dot, and minimal ranks everywhere
([the verdict on minimal ranks](numerical_contracts.md#minimal-ranks-the-settled-verdict)).

## Boundary legs

A chain is a segment in an environment. A T3, a frame or a tangent may have boundary legs of any size; the caller
knows the rest of the network and supplies what a function needs of it, with `left_boundary=` and `right_boundary=`.
With nothing supplied, a value is that of the chain closed with ones; a function that returns a T3 or a frame keeps the legs. Legs of size 1 are the common case, not something the library
assumes. [Boundary legs](boundary_legs.md)

## Limitations

Some restrictions come from the implementation and not from the mathematics, and are said to be so where they occur.
Fitting and the optimizers work at boundary size 1 today, for example, and the uniform `probe` cannot
leave the right leg open. These are not preconditions of any tier. A signature states one as `Spec(limitations='squashed')`, in the words of
[properties](type_patterns.md#7-in-a-signature), and a stack that is not taken as `Spec(limitations='C=()')`; some still leave the stack out
of a shape and say so beside it.
