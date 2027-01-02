# How do I ...?

Short answers to common tasks. Each page shows the code and what it prints, covers the task in
every layer of the library that supports it (ragged and uniform, T3s and tangent vectors, frontend
and backend), and every section is a complete program you can download and run.

[Make and convert](#make-and-convert), [Compute](#compute), [Tangent vectors and geometry](#tangent-vectors-and-geometry), [NumPy, JAX and jit](#numpy-jax-and-jit), [Check and troubleshoot](#check-and-troubleshoot).

## Make and convert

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

**... compress a dense tensor, or a function sampled on a grid, to a given accuracy?** → [Compressing](compress.md)

- [sample a function on a grid and compress it to a tolerance](compress.md#compress-a-function-sampled-on-a-grid)
- [what compresses well, and what does not](compress.md#smooth-and-rough-data)
- [choose the tolerance, and what the error guarantee is](compress.md#choose-the-accuracy)
- [cap the ranks when memory is the limit](compress.md#cap-the-ranks-instead)
- [save the result, or convert it to uniform](compress.md#after-compressing)
- [compress a stack of arrays](compress.md#stacked-arrays)
- [what to do when the array does not fit in memory](compress.md#when-the-array-does-not-fit-in-memory)
- do it with the [backend functions](compress.md#backend), or compress to a
  [tensor train or a Tucker decomposition instead](compress.md#other-formats)

**... move between tensor trains and Tucker tensor trains, or port code from another tensor-train library?** → [Tensor trains](tensor_trains.md)

- [the conventions a port must get right](tensor_trains.md#conventions): core layout, Tucker cores
  `(n, N)`, boundary ranks (and tensor rings), mode order
- [convert a tensor train to a T3 and back](tensor_trains.md#tucker-tensor-trains), and
  [round a tensor train](tensor_trains.md#round-a-tensor-train)
- [convert a Tucker decomposition to a T3 and back](tensor_trains.md#from-and-to-a-tucker-decomposition)
- do the same with [uniform T3s](tensor_trains.md#uniform-tucker-tensor-trains), or with the backend
  functions for [T3s](tensor_trains.md#backend-tucker-tensor-trains) and
  [plain tensor trains](tensor_trains.md#backend-plain-tensor-trains)

**... convert between ragged and uniform representations?** → [Ragged and uniform](ragged_uniform.md)

- [convert a T3 and convert it back](ragged_uniform.md#tucker-tensor-trains)
- [choose the padded sizes](ragged_uniform.md#choose-the-padded-sizes)
- [see which slots are real, and what sums, products and rounding do to them](ragged_uniform.md#the-real-slots)
- [decide which of the two to use for speed](ragged_uniform.md#which-is-faster)
- convert [stacked T3s](ragged_uniform.md#stacked-tucker-tensor-trains),
  [tangent vectors](ragged_uniform.md#tangent-vectors) or [weights](ragged_uniform.md#weights)
- [pack the sample vectors and the entries index of the sampling methods](ragged_uniform.md#sample-vectors-and-indices)
- do it all with the backend functions, for [T3s](ragged_uniform.md#backend-tucker-tensor-trains)
  or [tangent vectors and weights](ragged_uniform.md#backend-tangent-vectors-and-weights)

**... hand a T3 or a tangent vector to an outside tool (scipy, jax, optax)?** → [Outside tools](outside_tools.md)

- [flatten a T3 to one vector and rebuild it](outside_tools.md#flat-vectors), and
  [why the dot product of two such vectors is not the inner product](outside_tools.md#the-dot-product-of-two-vectors-is-not-the-inner-product)
- [flatten a tangent vector](outside_tools.md#tangent-vectors-as-flat-vectors), and
  [when its dot product is the inner product](outside_tools.md#the-dot-product-is-right-for-gauged-vectors)
- [solve a linear system on the tangent space with scipy](outside_tools.md#a-linear-solve-with-scipy)
- [flatten uniform objects](outside_tools.md#uniform-objects)
- [use the objects as jax pytrees](outside_tools.md#pytrees-for-jax), and
  [take an optax step](outside_tools.md#an-optax-step)
- do it with the backend functions, for [ragged](outside_tools.md#backend-ragged-cores-and-coordinates)
  or [uniform](outside_tools.md#backend-uniform-supercores) data

## Compute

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

**... sum, average or marginalize over modes, or integrate against weights?** → [Marginals and integrals](marginals.md)

- [sum over some modes, or all of them](marginals.md#sum-over-modes)
- [take a mean](marginals.md#averages)
- [integrate against quadrature or probability weights](marginals.md#weighted-sums-and-integrals)
- [marginals and expectations of a probability table](marginals.md#marginals-of-a-probability-table)
- do the same with [stacked T3s](marginals.md#stacked-tucker-tensor-trains),
  [uniform T3s](marginals.md#uniform-tucker-tensor-trains) or
  [tangent vectors](marginals.md#tangent-vectors)
- do it all with the [backend functions](marginals.md#backend)

**... round a Tucker tensor train with t3svd?** → [Rounding](rounding.md)

- [remove redundant rank without changing the tensor](rounding.md#round-losslessly)
- [remove rank that is redundant only numerically](rounding.md#rank-that-is-redundant-only-numerically)
- [cap the ranks, and bound the error](rounding.md#cap-the-ranks)
- [choose ranks from the singular values, or round to a tolerance](rounding.md#choose-ranks-from-the-singular-values)
- round [stacked](rounding.md#stacked-tucker-tensor-trains) or
  [uniform](rounding.md#uniform-tucker-tensor-trains) T3s
- [round a T3 plus a tangent vector back to the original ranks](rounding.md#tangent-vectors)
- do it all with the [backend functions](rounding.md#backend)

**... change the ranks of a Tucker tensor train?** → [Ranks](ranks.md)

- [raise the ranks without changing the tensor](ranks.md#raise-the-ranks), or
  [change the mode sizes](ranks.md#change-the-mode-sizes)
- [lower them (and why not with `resize`)](ranks.md#lower-the-ranks)
- [choose ranks: minimal ranks, cost, and which ranks to raise next](ranks.md#choose-the-ranks)
- [raise the ranks of a uniform T3, or only its padding](ranks.md#uniform-tucker-tensor-trains)
- [build a frame at the grown point for tangent vectors](ranks.md#frames-for-a-grown-point), and
  [align its new directions with a tensor](ranks.md#align-the-new-directions-with-a-tensor)
- do it all with the backend functions, for [T3s](ranks.md#ragged-cores) or
  [frames](ranks.md#ragged-frame-data)

**... orthogonalize a Tucker tensor train?** → [Orthogonalizing](orthogonalize.md)

- [put a T3 in left- or right-orthogonal form](orthogonalize.md#left--and-right-orthogonal-forms)
- [orthogonalize around one core, and read the norm off it](orthogonalize.md#orthogonal-relative-to-one-core)
- [get the non-orthogonal core of every relative form from one sweep](orthogonalize.md#every-relative-form-at-once)
- [take one SVD step at one edge, and get that edge's singular values](orthogonalize.md#one-edge-at-a-time)
- [what orthogonalizing does to the ranks](orthogonalize.md#ranks)
- orthogonalize [stacked](orthogonalize.md#stacked-tucker-tensor-trains) or
  [uniform](orthogonalize.md#uniform-tucker-tensor-trains) T3s, or
  [frames](orthogonalize.md#frames)
- do it all with the backend functions, for [ragged](orthogonalize.md#ragged-cores) or
  [uniform](orthogonalize.md#uniform-supercores) data

**... take some of the modes of a T3, reverse their order, or join two T3s?** → [Modes](modes.md)

- [take a run of consecutive modes (a segment), and what it represents](modes.md#take-some-of-the-modes)
- [join T3s end to end: the outer product](modes.md#join-t3s-end-to-end)
- [split a T3 and join it again](modes.md#split-and-join-again)
- [reverse the mode order](modes.md#reverse-the-mode-order)
- [permute, insert, restrict or fix a mode](modes.md#other-changes-to-the-modes)
- do the same with [stacked T3s](modes.md#stacked-tucker-tensor-trains),
  [uniform T3s](modes.md#uniform-tucker-tensor-trains) or
  [tangent vectors](modes.md#tangent-vectors)
- do it all with the backend functions, for [T3s](modes.md#backend-tucker-tensor-trains) or
  [tangent vectors](modes.md#backend-tangent-vectors)

**... work with stacked objects?** → [Stacking](stacking.md)

- [make a stack, split it, and join separate T3s](stacking.md#stack-and-unstack)
- [take slices of a stack, or reshape it](stacking.md#slices-and-reshapes)
- [sum over a stack](stacking.md#sum-over-the-stack)
- [stack T3s of different ranks](stacking.md#ranks-may-vary-across-a-uniform-stack)
- [tell the frame stack from the tangent stack](stacking.md#stacked-tangent-vectors)
- do it all with the backend functions, for [T3s](stacking.md#backend-tucker-tensor-trains) or
  [tangent vectors](stacking.md#backend-tangent-vectors)

## Tangent vectors and geometry

**... work with tangent vectors?** → [Tangent vectors](tangent_vectors.md)

- [make the frame at a point, and count the dimensions of the tangent space](tangent_vectors.md#frames-and-tangent-spaces)
- [make random, zero and unit tangent vectors](tangent_vectors.md#random-zero-and-unit-vectors)
- [project a T3 or a dense tensor onto the tangent space](tangent_vectors.md#project-a-tensor-onto-the-tangent-space)
- [check and fix the gauge](tangent_vectors.md#the-gauge), and choose between
  [`gauged` and the Riesz map](tangent_vectors.md#gauge-a-vector-or-represent-a-covector)
- [retract to the manifold](tangent_vectors.md#retract) and
  [transport to another tangent space](tangent_vectors.md#transport)
- [choose between the `MANIFOLD` and `COREWISE` geometries](tangent_vectors.md#the-two-geometries)
- do the same with [uniform tangent vectors](tangent_vectors.md#uniform-tangent-vectors), or with
  the backend functions for [ragged](tangent_vectors.md#backend-ragged-frames-and-coordinates) or
  [uniform](tangent_vectors.md#backend-uniform-frames-and-coordinates) data

**... close the boundary legs of a tangent vector, when the T3 is a piece of a larger network?** → [Closing tangents](closing_tangents.md)

- [the dense tensor](closing_tangents.md#close-a-tangent-vector), or [samples](closing_tangents.md#sample-it-without-the-dense-tensor), for given closing vectors
- [the derivative when the closing vectors change too](closing_tangents.md#when-the-closing-vectors-change-too)
- [inner products and projections for the closed tensor](closing_tangents.md#inner-products-and-projections-for-the-closed-tensor)
- [split a tangent vector into two pieces](closing_tangents.md#split-a-tangent-vector-into-two-pieces)
- [close the T3 of a uniform tangent vector](closing_tangents.md#uniform-tangent-vectors): `(a, 0)` and `(0, b)`
- [tell which block order other code uses, and convert](closing_tangents.md#use-code-from-elsewhere)
- do it with the backend functions, [ragged](closing_tangents.md#backend-ragged-frames-and-coordinates) or
  [uniform](closing_tangents.md#backend-uniform-frames-and-coordinates)

**... weight a Tucker tensor train or a tangent vector?** → [Weights](weights.md)

- [see what an edge weight does to a T3](weights.md#what-a-weight-does), and take
  [weighted norms and inner products](weights.md#weighted-norms-and-inner-products)
- [take the reciprocal or the square root of weights](weights.md#reciprocal-and-square-root)
- [weight a sum or an elementwise product](weights.md#weights-for-sums-and-products)
- [put a metric on the coordinates of a tangent vector](weights.md#what-the-metric-does)
- weight [stacked objects](weights.md#stacked-weights) or
  [uniform objects](weights.md#uniform-objects), and mind [the padding](weights.md#the-padding)
- do it all with the backend functions, [ragged](weights.md#backend-ragged) or
  [uniform](weights.md#backend-uniform)

**... use shared Tucker factors?** → [Shared factors](shared_factors.md)

- [tie the factors of several modes into one](shared_factors.md#enter-the-shared-format)
- [round a shared T3 and read the group spectrum](shared_factors.md#round-and-read-the-group-spectrum)
- [find minimal ranks and grow the ranks without untying](shared_factors.md#ranks-with-shared-factors)
- [decide whether sharing fits your tensor](shared_factors.md#when-sharing-fits)
- [make, project and retract tied tangent vectors](shared_factors.md#tangent-vectors)
- do the same with [stacked T3s](shared_factors.md#stacked-tucker-tensor-trains) or
  [uniform T3s](shared_factors.md#uniform-tucker-tensor-trains)
- do it all with the backend functions, for [T3s](shared_factors.md#ragged-cores),
  [tangent vectors](shared_factors.md#ragged-frames-and-coordinates) or
  [uniform data](shared_factors.md#uniform-supercores-and-frames)

## NumPy, JAX and jit

**... use NumPy or JAX arrays, and jit-compile my code?** → [NumPy and JAX](numpy_jax.md)

- [choose numpy or jax, convert between them, and mix them](numpy_jax.md#numpy-or-jax-arrays)
- [compute in float64 with jax](numpy_jax.md#float32-and-float64)
- [jit-compile a function of T3s, and know what recompiles](numpy_jax.md#jit-compile-a-function)
- [round under jit: rank caps, not tolerances](numpy_jax.md#rank-caps-and-tolerances)
- jit [uniform T3s](numpy_jax.md#uniform-objects-under-jit) and
  [tangent vectors](numpy_jax.md#tangent-vectors-under-jit), and
  [why safe mode is off under jit](numpy_jax.md#safe-mode-is-off-under-jit)
- [use `jax.vmap`, or the stack](numpy_jax.md#vmap-and-the-stack)
- do it all with the backend functions, for [ragged cores](numpy_jax.md#backend-ragged-cores) or
  [uniform supercores](numpy_jax.md#backend-uniform-supercores)

**... run on a GPU?** → [GPUs](gpu.md)

- [put a fit on the GPU](gpu.md#put-the-work-on-the-gpu)
- [get true float32, or float64](gpu.md#float32-on-a-gpu), and what each costs
- [speed up fits to derivatives (jets)](gpu.md#an-xla-setting-for-jets)

**... control the memory and speed of a fit?** → [Plans](plans.md)

- [fit more samples than fit in memory at once](plans.md#more-samples-than-fit-at-once)
- [have the chunk size chosen for the memory you have](plans.md#a-plan-for-the-memory-you-have)
- [get the last speed out of a long fit](plans.md#the-last-speed-for-a-long-fit)
- [hold more for an exact Hessian](plans.md#hold-more-for-an-exact-hessian)
- [use several GPUs](plans.md#several-gpus)
- [run without compiling each call](plans.md#run-without-compiling)
- do it with the [backend functions](plans.md#backend)

## Check and troubleshoot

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

**... fix a shape or rank error?** → [Shape and rank errors](errors.md)

- [find your error message, its cause and the fix](errors.md#how-do-i-fix-a-shape-or-rank-error)
- [look at the shape, ranks and stack shapes of an object](errors.md#look-at-an-object)
- [read the shapes in a signature](errors.md#read-the-shapes-in-a-signature)
- [build a T3 from your own cores](errors.md#build-a-t3-from-cores), and
  [give ranks to a constructor](errors.md#ranks-for-a-constructor)
- [combine or stack T3s of different shapes or ranks](errors.md#combine-two-t3s)
- [mix ragged and uniform objects](errors.md#ragged-and-uniform-together)
- [tangent vectors at different frames, or with confused stacks](errors.md#tangent-vectors)
- [check raw backend data](errors.md#backend-raw-data)

**... turn the numerical safety checks on and off?** → [Safety checks](safety.md)

- [skip the checks in a block, turn them back on, or set the mode for a whole script](safety.md#turn-the-checks-off-and-on)
- [see what each operation checks](safety.md#what-each-operation-checks), and
  [which problems raise in every mode](safety.md#structural-problems-always-raise)
- [change the tolerances](safety.md#tolerances), and what happens [on jax arrays and under jit](safety.md#jax-arrays-and-jit)
- [know when turning the checks off is reasonable](safety.md#when-to-turn-the-checks-off)
- do the same with [uniform objects](safety.md#uniform-objects), or write your own checks with the
  backend functions, for [ragged](safety.md#backend-check-it-yourself) or
  [uniform](safety.md#uniform-backend) data

**... make my results reproducible?** → [Reproducibility](reproducible.md)

- [seed the random constructors, and why one draw depends on the ones before it](reproducible.md#seed-the-random-state)
- [draw from your own generator instead of the global state](reproducible.md#use-your-own-generator)
- [seed jax arrays, or use jax keys](reproducible.md#jax-arrays)
- [what is the same on another machine, and what is not](reproducible.md#on-another-machine)
- [keep a tangent vector with its own frame](reproducible.md#a-tangent-vector-needs-its-own-frame), and
  [keep a result exactly](reproducible.md#keep-a-result-exactly)
- do it all with the backend functions, for [ragged](reproducible.md#backend-ragged-cores) or
  [uniform](reproducible.md#backend-uniform-supercores) data

```{toctree}
:hidden:

Create, read, save <create>
Compressing <compress>
Tensor trains <tensor_trains>
Ragged and uniform <ragged_uniform>
Outside tools <outside_tools>
Arithmetic <arithmetic>
Sums and marginals <marginals>
Rounding <rounding>
Ranks <ranks>
Orthogonalizing <orthogonalize>
Modes <modes>
Stacking <stacking>
Tangent vectors <tangent_vectors>
Closing tangents <closing_tangents>
Weights <weights>
Shared factors <shared_factors>
NumPy and JAX <numpy_jax>
GPUs <gpu>
Plans <plans>
Checking <checking>
Shape and rank errors <errors>
Safety checks <safety>
Reproducibility <reproducible>
```
