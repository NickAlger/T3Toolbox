# Augmented and aligned frames: internals

For someone changing `backend/algebra/augmented_frames.py`, `backend/algebra/uniform_augmented_frames.py` or the
augmented start that uses them. The user-facing story is [`../aligned_augmented_frame.md`](../aligned_augmented_frame.md);
the mathematics, with proofs and measurements, is the note [`../padded_frame_cone.tex`](../padded_frame_cone.tex)
(+pdf).

| If you are changing | Read |
|---|---|
| the alignment step, ragged | [The step as message passing](#the-step-as-message-passing) |
| the uniform step or its masks | [The uniform layer: slots](#the-uniform-layer-slots) |
| the hint-free start | [The start](#the-start-the-pad-safe-pinned-completion-and-why-a-qr) |
| what is jitted, or compile counts | [Jit](#jit-kernels-getters-and-compile-accounting) |
| the start of a fit at higher ranks | [The augmented start](#the-augmented-start-on-the-fitting-side) |
| anything: which tests guard it | [Where the guarantees live](#where-the-guarantees-live) |

## The step as message passing

A T3 is a tree: Tucker leaves `l_i` and TT cores `c_i` in a chain. Each **directed** edge has one frame core,
orthonormal over the side the edge comes from; its store is named for that side, so a store's edges point away from
its name (the up store's edges point down, from chain to leaf;
[Four rank stores](../frame_variations.md#four-rank-stores--and-why-excess-rank-is-inert)):

| directed edge | store | output slot |
|---|---|---|
| `l_i → c_i` | `down[i]` | the Tucker index |
| `c_i → l_i` | `up[i]` | the middle index (`nU`) |
| `c_i → c_(i+1)` | `left[i]`, `i ≤ d-2` | bond `i+1` |
| `c_i → c_(i-1)` | `right[i]`, `i ≥ 1` | bond `i` |

The end cores `left[d-1]` and `right[0]` face no edge of the tree: their outer legs are boundary legs. An augmented frame has the old frame in some slots of each store, on the ragged layer the leading ones, and the
completion in the others.

An alignment step replaces every completion by the leading new directions of a tangent vector's normal content
at that edge, with the old block pinned. It does this without ever forming the doubled-rank tangent, in two passes over the chain. The docstrings have the tensor network diagrams, in the letters of the
contraction strings. The two layers are written alike, and share no code:

| | Ragged (`augmented_frames._align_step`) | Uniform (`uniform_augmented_frames._align_step`) |
|---|---|---|
| 1. the far sides | `_far_sides`, with `_beyond_step` | `_far_sides`, with `_beyond_step` as a scan body |
| 2. the new vectors | `_align_core`; `_align_factor` for the Tucker factors | `_align_core`, a scan body; `_align_leaves` |
| the old vectors are | the first of each edge, by their number | the slots of a mask |

`_beyond_step` and `_align_core` are written for one edge out of a core, and serve the others with the legs of the cores exchanged. So nothing is said of end cores apart from the others.

**The hint is a covector `h`,** and its coordinates are its values on the vectors of the frame, `H[a, n, b] = h(L_a, D_n, R_b)`. So what `h` has along the far vectors, `x`, is one contraction at each
core, without a sweep. Only the size of the rest, `s`, is carried along the chain. The metric enters where a size or an angle is needed: in `s`, in the projection off the old vectors, and in the
leading directions. The coordinates of a tangent vector are not such values, gauged ones included: they lack what gauging takes away, and nothing notices.

**One `x` for an edge.** `h(k, y)` can be read from the core on either side of it. At a leaf that says `V D^T = H . U`, and at a bond `H[i] . L[i] = (H[i+1] . R[i+1])^T`. Both hold because `V` and `H` are the
values of one linear function on the tangent space, and need no property of the frame, neither orthonormal cores nor minimal ranks. The ragged layer uses them.

**The ragged slices.** The step works on the new vectors alone wherever the old ones would only be multiplied by zero. That matters when a few vectors are added to many: with whole cores a step from rank 40 to
44 took about 6 times as long.

**The environment.** For a frame that is a piece of a chain, what the hint has beyond the vectors of its environment is where the sweeps of `s` start (`beyond_a`, `beyond_b`). The environment stands still,
so the second pass starts from `f = 1`, `z = 0`. Tests on both layers compare a piece with the whole chain.

**The messages** that connect an augmented frame to an old environment do not depend on the alignment, since the old vectors stay. So neither align function returns any. On the ragged layer the cut can
shorten the outer legs of the end cores, and then those of `fv_augment_frame` at the oversampled ranks are too long: `fv_aligned_augmented_frame` takes the ones at the target ranks.

**Where a matrix is zero.** Where `h` says nothing of an edge, its vectors stay. That is so at the two end cores of a whole chain.

**Sharing.** A sharing group has one Tucker factor. Its down store's edge (`l_i → c_i`) stacks the members' contents
side by side in one `Y`, so the group gets one completion.

**Store transport.** A store not in `update` gets `Y = g_old`: its old completion re-expressed
in the new candidate space (not vector transport, `MANIFOLD.transport`). Two-colour passes
(`('D', 'L')`, then `('U', 'R')`) are alternating (Gauss–Seidel) updates of the two colours,
with a projection in between. A pass should not both transport and truncate: a transported store
can lose directions arbitrarily in a truncated neighbour's coordinates. That is the caller's part, and the loop's cut updates every store.

**What a store's update maximizes, and what the loop converges to.** Each updated store takes the leading directions
of its own content matrix `Y` given the others, so it maximizes `‖P⁺ᵀY‖²`, the captured energy of that content. `Y`
depends on the store's previous completion, so this is a self-consistency condition, not the maximizer of one fixed
objective. In particular the loop is not coordinate ascent of the joint captured energy `E = ‖Π_{T(F)} hint‖²`: at the
fixed point `E` is a saddle, and per store a minimum.

At a fixed point, every store's completion spans the leading new directions of its own content, given the other stores'
completions, so one more pass moves nothing. The completions are then a stationary point of the captured hint energy
`‖Π_{T(F)} hint‖²` (proved for matrices, measured on T3s) but generally not a maximum of it: rotating one store's
completion alone never lowers that energy and generically raises it at second order. In measurements on small trees,
they are a strict local maximum of the cone merit, one of many.

The cone merit is the share of the hint's normal part that the new directions represent on one side of every edge; its
best value does not depend on which side. The math note (§5) has the matrix proof and the measurements.

## The uniform layer: slots

The old vectors stay in their slots, and the new ones get slots of their own: three sets of masks at one width, each in the next, `old ⊂ target ⊂ oversampled`. From this follows:

- **`[old | new]` is a sum.** The two are in different columns, so a core is the old one plus what fills the free slots (`_haar_fill`, `_fill_leading`).
- **The masks enter in one place**, `_fill_leading`: which rows are real, and which slots are free. Junk is set to zero at the start of a step, and zeros pass through the contractions. The first pass
  needs no masks: its rows for old vectors are not used.
- **Every pass has the same shapes.** The cut is a smaller mask, and an edge that is not updated gets `s = 1` and no far vectors in place of a branch. So the iteration is one `while` loop with one body.
- **`_fill_leading`** is one `linalg.pad_safe_svd` of `[A | rest]`, with the rest scaled so that its singular values are at most 1/4. Those of the old vectors are 1, so the left singular vectors come as the old
  ones, the leading new ones, and then arbitrary ones on the real rows. The old vectors are projected out twice, before and after the scaling: a rest as small as rounding is not orthogonal to them after one.

`ufv_oversample_masks` adds `oversampling` slots to every width, whatever the ranks are, and puts the extra vectors there, so after the cut they are dropped with a slice. How many extra vectors an edge
can use is the rule of `fv_oversample_ranks`, which counts the chain as ending at its legs.

## The start: the pad-safe pinned completion, and why a QR

**On the ragged layer** the hint-free start completes each store's old block with Gaussian seeds: slot `s` gets row `s` of the keyed legacy
`RandomState([seed, store tag, key])` stream (tags down 0, up 1, left 2, right 3; the key is the mode, or a sharing group's first
mode). The rows are drawn on the host at the length of the store's ragged matricization or unfolding. The ragged
layer completes them with `linalg.pinned_completion`, the sign-fixed Householder QR of `[pins | seeds]` (`_haar_pad`); there each element of a stack has rows of its own. **The uniform
layer** draws one array for each store, at its padded widths, and calls `linalg.pad_safe_pinned_completion` once for it (`_haar_fill`). So its random vectors depend on the widths, and augmenting in two
steps is not augmenting in one.

A QR, not an SVD, because the convention is defined by the seeds' order (Gram–Schmidt: column `j` is seed `j` made
orthonormal against the pins and the earlier seeds), and an SVD orders by singular value. The padded form gets the
ragged order from static host permutations built from the masks: real rows first; columns ordered as real pins, the
selected seeds in order, then the rest. The junk rows are zero and trail, so no reflector of a selected column
touches them, so no reflector mixes junk into the real rows.

The start is a function of the old frame's **representation**, slot signs included. A seed row is read in the
neighbours' slot coordinates, and a Gaussian row does not flip when a slot's sign does. The two layers'
orthogonalizations pick different signs and different bases at ties, and they draw different numbers, so their starts differ.

## Jit: kernels, getters, and compile accounting

Nothing jits unless asked.

- **The steps are jittable and module-level**, `_align_step` of each module.
- **The memoized getters.** `common.jitted(fn, static_argnums)` is an `lru_cache` around `jax.jit`, so one wrapper per
  function persists across calls and its programs are reused.
  - **Ragged** (`fv_align_frame(use_jit=True)`): the host loop calls `jitted(_align_step,
    (3, 4, 5, 6))`, with the old and the new ranks, `update` and `sharing` as statics. A level compiles at most five
    step programs: `('D', 'L')` and `('U', 'R')` at the larger ranks, the cut, and the two again at the target ranks. `hint_values` is called between the steps, and the start is made in numpy.
  - **Uniform** (`ufv_align_frame(use_jit=True)`): the whole loop is `jitted(_align_loop, (4, 5, 6))`. The statics are the parts of the hint that are not arrays (`partition_static`), and `hint_values`,
    `shape`, `sharing` and the two numbers of passes. The frame, the masks, `tol` and the hint's arrays are data, so one program serves every set of ranks at the same widths.
  - The loop's body is a closure, made anew in each trace; inside the one jit this is harmless ([`scan_body_principles.md`](scan_body_principles.md)).
- **The record.** The jitted loop needs a static output shape, so inside it the uniform movements are a
  `(max_passes,)` record, NaN after the last pass. The frontend and `augmented_start` cut it. A NaN movement compares false with `tol`, so it never stops the loop.
- **Stacks.** The loops of the backend go on until all elements have settled.
- **Eager jax.** Each op compiles on first use. The first eager ragged step at d = 4 issued 932 compilations. Each
  eager-jax alignment at a new structure adds 8,000–9,500 process memory mappings, and `vm.max_map_count` is
  65,530. The tests release them with `jax.clear_caches()` (`_release_jax_programs` in `tests/test_dispatch.py`).
  The loops do not warn; the user doc recommends `use_jit=True` for jax.

## The augmented start (on the fitting side)

The function that starts a fit at higher ranks builds a start from a point and a batch, and runs no optimizer, so it lives
in `backend/optimization/fitting.py`:
`augmented_start(batch, x_old, tucker_ranks, tt_ranks, sharing=, ...)`. It makes the old frame (the empty frame
when `x_old` is structurally zero, any Tucker or interior TT rank 0; else `t3_orthogonal_representations` or its
uniform twin), calls the layer's loop with the hint `(batch, old centers[, old masks])`, and pads the old centers to the aligned frame. At each pass's frame the hint is one call of `fit_variables` wanting `g`, with
the old centers padded there:

- **ragged**, `_augmented_misfit_gradient(sharing, plan)`;
- **uniform**, `_augmented_misfit_gradient_uniform(sharing, plan)`.

It is the engine's `g` as it is, since the transposes of the sampling maps give a covector by its values on the frame. With shared factors a fit moves only in the tied directions, and the gradient is
restricted to them: that changes the values of `V` beyond `D`.

Both are memoized on `sharing` and the plan, so the uniform loop's jit, which takes the function as a static, sees one for a fit. On the uniform
layer the start has the widths `ufv_frame_widths(N, n, r)` of `x_old`'s frame, which the target ranks must fit, so
`newton_cg(start_base_point=)` takes it for a point at `x_old`'s widths and the target ranks without a new structure.

`require_frame_structure(x_cores, frame)`, a geometry member, is the structural check for `local_model(base_point=)`
and `start_base_point`. It works from integers (the frame's core shapes against
`compute_orthogonal_representation_ranks` of `x`'s ranks, plus `C` and `N`) and from held masks (the uniform
coordinate masks), and never orthogonalizes `x`. Reading the structure from an orthogonalization would cost a sweep
and could decide ranks from content.

## Where the guarantees live

- `tests/backend/test_augmented_frame.py`: the ragged start, the step against its definition in dense vectors, a piece against its chain, and the loop's stages.
- `tests/test_rank_continuation.py`: fits whose ranks grow, on both layers, each level from an aligned start.
- `tests/test_ragged_ambient_to_cotangent.py`, `tests/uniform/test_ambient_to_cotangent.py`: the covector of a tensor.
- `tests/_alignment_reference.py`: what a step is, in dense tensors (`assert_step`).
- `tests/uniform/test_backend_augmented_point.py`, `test_augmented_point.py`: the uniform masks, the random completion, the messages and the centers.
- `tests/uniform/test_backend_alignment.py`, `test_alignment.py`: the uniform step against its definition, a piece against its chain, the loop's stages, and the loop under jit.
- `tests/uniform/test_backend_augmented_start.py`, `test_augmented_start_of_a_fit.py`: the start of a fit on the uniform layer, pass by pass.
- `tests/backend/test_augmented_start.py`: `augmented_start` and the start it gives Newton.
- `tests/test_aligned_augmented_frame_frontend.py`: the frontend twins and the frontend `augmented_start`.
- `tests/test_dispatch.py`: dispatch rows for every public function, and the jit equivalence and compile counts.
