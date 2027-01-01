# Glossary

One entry per concept, under one canonical name in bold, with the other names the docs and the API use for it
("also: ..."). Each definition is short; the link goes to the page that explains it fully (or, for a term the docs
use without defining, to where it matters most). Entries are alphabetical within each section, so related terms stay
together and a known term is still quick to find; to land on an entry from an alias, use the browser's find or the
docs search. Symbols that mean different things on
different pages are collected at the end, in [Symbols](#symbols).

## Tensor formats and layers

- **absorb** (`t3_absorb_weights`, `ut3_absorb_weights`, `fv_absorb_weights`, `ufv_absorb_weights`;
  `absorb_weights` on a tangent; experimental, `t3toolbox.experimental.weights`). Contract diagonal edge weights into the cores (tensor weights) or into the coordinate
  cores only (a tangent metric), keeping all shapes. [Edge weighting](weighting.md)
- **batch** (`ProbeBatch`, `ApplyBatch`, `EntriesBatch`; also: least-squares batch). The measurements of a fit: the sample,
  the data `y` and the two weights, one class for each sampling operation.
  [The pieces](fitting_and_optimization.md#3-the-pieces-structure)
- **batch block** (also: block; the `C` / `W` / `K` blocks). One of the three independent batches a computation can
  carry: the frame stack `C`, the probe stack `W`, the tangent stack `K`. Each is zero or more leading axes.
  [The three batch blocks](batching_and_stacking.md#2-the-three-batch-blocks-c-w-k)
- **boundary bonds** (also: boundary legs, tails; `r0`, `rd`). The first and last TT ranks. Usually 1. A function
  whose result depends on them takes `left_boundary=` and `right_boundary=`: closed with ones (the default), closed
  with a given vector, or open (`'open'`). A function that returns a T3 or a frame keeps the legs, and the metric counts them in.
  [Boundary legs](boundary_legs.md)
- **boundary data** (also: the environment's data; `left_boundary=`, `right_boundary=`; in the sampling functions
  `incoming_left=`, `incoming_right=`). What the environment contributes at a boundary bond, given as arguments: a vector on
  each leg, `'ones'` (the default) or `'open'`; in sampling a message, of which a vector is the simplest case.
  [Sampling](boundary_legs.md#sampling)
- **central core** (also: central Tucker core; `C` in the `t3m` page). The `n0 × … × n(d-1)` core tensor of the Tucker
  decomposition, which a T3 stores as a tensor train. Never called a "Tucker core" here.
  [What there is to truncate](t3m_methods.md#what-there-is-to-truncate)
- **core** (also: core array). A small tensor contracted with its neighbours to form the represented tensor: Tucker
  cores, TT cores, frame cores, coordinate cores; on the uniform layer, a slice of a supercore. [User guide](user_guide.rst)
- **CP factors** (also: canonical factors; `from_canonical`). A length-`d` tuple of `(R, Ni)` factor matrices for the
  rank-`R` sum `Σ_k ⊗_i f_i[k]`; the ambient transposes return them. [Transposes](transposes.md)
- **`d`-leading layout** (also: mode axis first). A supercore puts the core index `d` before the stack,
  `(d,) + stack_shape + …`, so a sweep over cores is a `lax.scan` over axis 0. Ragged objects are stack-leading.
  [Why `d` leads](uniform_supercore_layout.md#why-d-leads)
- **determinantal variety** (also: bounded-rank variety, `V_{≤n,≤r}`). The tensors whose ranks are at most given
  bounds. A uniform stack is a batch of points in it; each element's masks name its nominal stratum.
  [A batch in a variety](uniform_ranks_and_varieties.md#the-real-question-a-batch-on-a-manifold-or-a-batch-in-a-variety)
- **edge** (also: internal edge; Tucker edge, TT bond). A contracted index of the T3 network: `d` Tucker edges (Tucker
  core to TT core, size `ni`) and `d+1` TT bonds (between TT cores, size `ri`). Cutting a Tucker edge gives a
  matricization, cutting a TT bond an unfolding. Masks and weights live on edges.
  [`T3Weights`](weighting.md#t3weights--a-weighted-tensor)
- **edge mask** (`tucker_edge_mask`, `tt_edge_mask`; `UT3Masks`; also: rank mask, mask). Per edge and stack element, a
  host boolean vector over the padded width: slot `j` is real iff the mask is `True` there. The rank is `mask.sum(-1)`.
  [What a mask means](uniform_masks_vs_ranks.md#what-a-mask-means)
- **edge weights** (experimental, `t3toolbox.experimental.weights`; `T3Weights`, `UT3Weights`; also: weighted layer, `weights`). One diagonal per Tucker edge (`d`) and
  per TT bond (`d+1`), the layout `t3svd`'s singular values come in. Unrelated to the residual weight `weight=`.
  [Edge weighting](weighting.md)
- **environment** (also: the rest of the network). What a chain, read as a segment of a larger network, is joined to
  at its two boundary bonds. The caller knows it and supplies what a function needs of it, its
  boundary data; with nothing supplied the chain is closed with ones. What a sampled chain contributes
  to a neighbour's environment is its outgoing message. [Sampling](boundary_legs.md#sampling)
- **equivalence contract** (also: uniform equivalence contract). `to_uniform → op → to_ragged` equals the ragged op on
  the real slots; padding is don't-care. Gauge-carrying ops agree only up to gauge. A small number of operations are
  exceptions, most notably the alignment, whose two layers agree only if its fixed-point iteration runs to convergence
  and does not get stuck in a local optimum; the library keeps exceptions to those with a good reason.
  [The contract](uniform_equivalence_contract.md#the-contract)
- **frame stack `C`** (`stack_shape`, `frame_stack_shape`; also: core stack, frame/core stack, base-point stack). A
  batch of whole T3s or base points, on every core of an object. It *is* `stack_shape`.
  [The three batch blocks](batching_and_stacking.md#2-the-three-batch-blocks-c-w-k)
- **frame-inner** (order `W + K + C`). The library-wide order of the batch axes before the core axes: the frame stack
  `C` innermost, `W` outermost, so a frame broadcasts over its tangents and probes for free.
  [The frame-inner convention](batching_and_stacking.md#3-the-frame-inner-convention-and-why)
- **gappy mask** (also: working form; non-prefix mask). A mask whose real slots are not a prefix. On the uniform layer
  `direct_sum` concatenates rank masks (and a weights' `kronecker` Kroneckers weight masks), leaving gaps; arithmetic never
  compacts them, while `ut3svd` and frame compaction return prefix masks on every edge but the boundary legs, which keep theirs. Code selects real slots through the mask.
  [Canonical form vs working form](uniform_masks_vs_ranks.md#canonical-form-vs-working-form)
- **group ceiling**. The largest useful rank of a sharing group:
  `n_g ≤ min(N_g, Σ_{i∈g} min(N_g, r_i·r_{i+1}))`, so per-mode Tucker ceilings add across a group.
  [Rank machinery](sharing.md#rank-machinery-minimal-ranks-dimension-continuation)
- **group spectrum** (`s_g`). The singular values of a sharing group's concatenated matricizations
  `[T_(i1) | … | T_(ik)]`; `t3svd(sharing=…)` reports it at every mode of the group.
  [What the group spectrum is](sharing.md#what-the-group-spectrum-is)
- **grouped T3-SVD** (`t3svd(sharing=…)`; also: two-phase truncation). Round the TT bonds first, then truncate each
  sharing group with one SVD of its members' concatenated centers.
  [Grouped truncation](sharing.md#grouped-truncation-t3svdsharing)
- **Hadamard product** (`t3m`, `x * y`; also: elementwise product, `⊙`). The elementwise product of represented
  tensors (ragged layer only); ranks multiply. `x * y` is exact; `t3m` can also truncate, by `'form_then_round'`,
  `'inplace_fused'` (default) or `'swap'`. [`t3m` methods](t3m_methods.md)
- **heterogeneous stack**. Cores of one T3 that carry different stacks, e.g. frame cores `C` and a coordinate core
  `K + C`. Not a T3: within one object every part carries the object's stack, and the T3 functions refuse it; a term
  of a tangent made into a T3 (`fv_to_t3`) has every core at `K + C`.
  [Frames and coordinates](batching_and_stacking.md#5-frames-coordinates-and-where-the-broadcast-is-materialized)
- **Hilbert–Schmidt** (also: HS, Frobenius; `inner`, `norm`). The inner product and norm of the represented dense
  tensors, `Σ X[i]·Y[i]`. On tangents it is `MANIFOLD.inner`/`norm`; the corewise metric equals it only on an
  orthonormal frame with gauged coordinates.
  [The geometries](numerical_contracts.md#the-geometries-the-semantic-innernorm-live-here)
- **left-orthogonal form / right-orthogonal form** (`is_left_orthogonal`, `is_right_orthogonal`; `t3svd(...,
  assume_orthogonal=True)`; also: orthogonality center, center remainder). A T3 with every Tucker core
  down-orthogonal and every TT core but the last left-orthogonal (left form) or but the first right-orthogonal (right
  form); that last or first core is the orthogonality center. `t3svd` returns left form; `assume_orthogonal=True`
  asserts right form.
  [How to minimize](t3svd_minimal_ranks.md#how-to-minimize-rank_adjustment_sweep)
- **mask holder** (`UT3Masks`, `UT3FrameMasks`, `UT3FrameWeightsMasks`). The frozen frontend object that carries a
  uniform object's masks as jax `aux_data`, hashed by mask content.
  [The decision](contributor/uniform_pytree_composition.md#the-decision-a-small-structure-holder-value-hashed-by-mask-content)
- **matricization** (`X_(i)`; also: mode-`i` matricization). The matrix formed by cutting a Tucker–TT edge: mode `i`'s
  index as the rows, all other modes as the columns (Kolda & Bader's usage). For a tensor of shape `N0 × N1 × N2`:
  `N0 × (N1N2)`, `N1 × (N0N2)`, `N2 × (N0N1)`. Its rank is the minimal Tucker rank `ni`. Compare **unfolding**.
  [Notation](contributor/t3svd_verification.md#notation)
- **minimal ranks** (`has_minimal_ranks`, `minimal_ranks`; also: structurally minimal). Ranks with no structural
  redundancy, judged by integer arithmetic: `ni ≤ Ni`, `ni ≤ ri·r(i+1)`, `ri ≤ ni·r(i+1)`, `r(i+1) ≤ ri·ni`. No
  operation needs them for correctness. A boundary leg keeps its size: it counts as a mode. The fitting layer reduces `x0` itself on a manifold geometry, on both layers; a
  corewise geometry keeps the ranks it is given. A frame's (`T3Frame.minimal_ranks`, `frame_minimal_ranks`) are the ranks
  of the largest T3 that can be a base point at it.
  [What minimal ranks means](t3svd_minimal_ranks.md#what-minimal-ranks-means)
- **mode** (also: index, physical index, leg; `d` = number of modes, the tensor's order). One index of the represented
  tensor. "Order" also means derivative order; see **jet**. [Notation](entries_apply_probe.md#notation)
- **mode coordinates** (`probe_rescale_modes`, `apply_rescale_modes`, `unscale_modes`). The entries
  of a mode's input vector: coordinate `j` of mode `i`. Rescaling them changes the unknowns of a fit, and
  `unscale_modes` turns the fitted tensor back. Not the **coordinates** of a tangent.
- **mode size** (`Ni`; `shape`). The length of mode `i` of the represented tensor, `shape = (N0, …, N(d-1))`. On the
  uniform layer `N` is the padded width instead. [User guide](user_guide.rst)
- **numerically minimal** (`has_numerically_minimal_ranks`; marker `numerically_`). No stored rank is numerically
  redundant: an SVD-grade check, unlike the structural `has_minimal_ranks`.
  [Minimal ranks](numerical_contracts.md#minimal-ranks-the-settled-verdict)
- **orthogonal core** (left-, right-, down-, up-orthogonal; also: outer-orthogonal). A core with orthonormal rows or
  columns in one reshape (API "orthogonal" means orthonormal). TT core: *left*, its `(ri·ni) × r(i+1)` unfolding has
  orthonormal columns; *right*, its `ri × (ni·r(i+1))` unfolding has orthonormal rows; *up* (also outer), its
  `ni × (ri·r(i+1))` matricization has orthonormal rows (`up_orthogonalize_tt_cores`). Tucker core: *down*,
  `B Bᵀ = I` (`down_orthogonalize_tucker_cores`). The adjective names the side of the cut edge whose indices the
  orthonormality sums over. The frame stores are named the same way: an up core is up-orthogonal, a down core
  down-orthogonal (2026.5.0; before, the store names were the other way round).
  [Four rank stores](frame_variations.md#four-rank-stores--and-why-excess-rank-is-inert)
- **oversample** (`t3m(method='swap', oversample=k)`). Relax every truncation criterion by `k` during the swap merge,
  then truncate once at the targets. Unrelated to the alignment's `oversampling`.
  [Oversampling](t3m_methods.md#oversampling-methodswap-only)
- **packed vectors** (`backend.sampling.packing`; the frontend's `PackedVectors`). Mode vectors as one `(d,) + … + (N,)`
  zero-padded array instead of a length-`d` list. Each layer takes its own form; nothing converts for its caller:
  the uniform layer, backend and frontend, takes and returns the packed form (the frontend as a `PackedVectors`, the
  array with its mode sizes).
  [The vector I/O boundary](uniform_equivalence_contract.md#the-vector-io-boundary--one-form-per-layer)
- **pad-safe SVD** (`linalg.pad_safe_svd`). An SVD of a zero-padded matrix whose leading triplets are exactly the
  economy SVD of the real block, bitwise zero on padding, with no rank tolerance. Uniform sweeps use it.
  [The full-rank qualifier](uniform_equivalence_contract.md#the-full-rank-qualifier-measured-2026-08-27)
- **padded widths** (`n`, `r`, `N`; frames `nD`, `nU`, `rL`, `rR`; also: nominal rank, a level's widths, padded `N`).
  The common sizes a uniform object's cores are padded to: Tucker `n`, TT `r`, mode `N ≥ max Ni`. A frame's stores
  each have their own: `nD` the down store's (the Tucker factor's rows), `nU` the up store's (the up core's mode leg),
  `rL`, `rR` the left and right stores' bonds. `nD` and `nU` swapped meaning in 2026.5.0.
  Two limitations of the uniform layer: an object has at least one mode, and a stored width of 0 is allowed but not promised (some
  functions work at it, others refuse it). For results that are promised, store rank 0 at a width of 1 or more with no real slot.
  A width is part of an object's type, as a shape is of an array: a function gives back the widths it was given, whatever the numbers and the
  ranks, and objects that are joined or stacked are stored at one set of widths. `x.widened(n=, r=)` and `x.narrowed(n=, r=)` change them, and
  the tensor stays.
  [The layout](uniform_supercore_layout.md#the-layout)
- **prefix mask** (`common.prefix_mask`; also: canonical form). A mask whose real slots are `[0, rank)`. `ut3svd` and
  SVD-based orthogonalization produce it; it is an output property, never an input assumption.
  [Canonical form vs working form](uniform_masks_vs_ranks.md#canonical-form-vs-working-form)
- **probe stack `W`** (also: sample stack, vec/index stack). A batch of probe-vector sets or entry indices. It lives on
  `ww` / `index` / `pp` only, never on the cores. [The three batch blocks](batching_and_stacking.md#2-the-three-batch-blocks-c-w-k)
- **ragged layer** (also: ragged representation). The default representation: tuples of per-core arrays, each with its
  own true shape. [Glossary of batching](batching_and_stacking.md#glossary)
- **rank adjustment sweep** (`rank_adjustment_sweep(direction)`). One lossless directional sweep that drops
  structurally redundant ranks; it reaches minimal ranks if the input is orthogonal in the opposite direction.
  [How to minimize](t3svd_minimal_ranks.md#how-to-minimize-rank_adjustment_sweep)
- **ranks** (`ranks`, `structure`, `uniform_structure`). `ranks = (tucker_ranks, tt_ranks)`;
  `structure = (shape, tucker_ranks, tt_ranks, stack_shape)`; uniform `uniform_structure = (d, N, n, r, stack_shape)`.
  [User guide](user_guide.rst)
- **raw sweep ranks** (`ranks.compute_raw_sweep_ranks`). The ranks `t3svd` returns under hard caps: no truncation
  gives minimal ranks, but a cap can orphan the rank before it (a tolerance can too, less often).
  [Non-minimal ranks](t3svd_minimal_ranks.md#why-the-truncating-sweep-can-leave-non-minimal-ranks)
- **real slot / padding** (also: junk slot, the padded-frame code's word; padded slot, don't-care). On the
  uniform layer a slot of a rank edge is real iff its mask is `True`, and a slot of mode `i` iff it is one of the first `N[i]`; an entry of a core is real iff
  each of its slots is. In a signature: `real=`. Every other entry is padding, which is not part of the
  object: nothing is required of what is stored there. Not the new slots of a zero-padded point, which are real.
  [The contract](uniform_equivalence_contract.md#the-contract)
- **represented tensor** (also: dense tensor, the tensor a T3 represents). The `N0 × … × N(d-1)` array the cores
  contract to. Unless a name says `corewise`, every operation is defined on it, and it is never formed.
  [User guide](user_guide.rst)
- **resize** (`resize`). Change a T3's shape and ranks: zero-pad cores to grow (the represented tensor is unchanged),
  truncate cores to shrink. Growing ranks this way gives rank continuation's warm start. [How to use it](rank_continuation.md#how-to-use-it)
- **segment** (`segment`, `concatenate`; also: piece, cut and join). The sites `start .. stop-1` of a T3, frame, base
  point, tangent or cotangent, every store sliced; `concatenate` joins pieces whose bases agree at each seam.
  [Cutting and joining](segments.md)
- **share** (`x.share(sharing)`). Project a T3 onto the shared-factor format: each group's factor is the dominant
  subspace of its concatenated matricizations, then grouped T3-SVD rounding.
  [The format](sharing.md#the-format-an-ordinary-t3-with-tied-factors)
- **shared Tucker factors** (SF-T3; also: shared-factor format; SF-ETT, SF-Tucker in the literature). T3s whose Tucker
  cores are equal within each sharing group. Not a new class: an ordinary `TuckerTensorTrain` with tied factors.
  [Shared Tucker factors](sharing.md)
- **sharing group** (also: group; partition). The modes with one sharing label; the groups partition the modes, and a
  group's modes need equal sizes. Not a `contract` group. [Shared Tucker factors](sharing.md)
- **sharing spec** (`sharing=`). A length-`d` tuple of hashable labels, one per mode; equal labels share one Tucker
  factor. `None` means unshared. [Shared Tucker factors](sharing.md)
- **squash tails** (`squash_tails`). Contract the closing vectors (ones by default) into the end cores, so the closed
  boundary bonds become 1; the closed tensor is unchanged. On a frame, base point or tangent, into every core that
  carries the tensor's legs; the result is not orthonormal on a wide leg. An object whose two boundary legs have size 1 is
  **squashed**. [Boundary legs](boundary_legs.md)
- **stack** (also: stacking, batching). Three meanings: (1) the leading `stack_shape` axes on one object's cores;
  (2) `backend/algebra/stacking.py`'s conversion between a tree of objects and one stacked object; (3) the uniform supercore.
  [Three meanings](batching_and_stacking.md#1-stacking-means-three-different-things)
- **stack_shape**. The leading batch axes shared by all of an object's cores, `core.shape = stack_shape + (…)`; `()`
  when unstacked. It is the frame stack `C`. [Glossary of batching](batching_and_stacking.md#glossary)
- **stratum**. The fixed-rank manifold a point lies on inside the bounded-rank variety. A uniform element's masks name
  its nominal stratum; zero content (a zero-padded point, a numerical deficiency) can put the tensor on a lower one.
  [The representation](uniform_ranks_and_varieties.md#the-representation-and-what-the-mask-actually-means)
- **supercore** (Tucker supercore, TT supercore). The `d` padded cores of one family stacked on a leading axis:
  Tucker `(d,) + stack_shape + (n, N)`, TT `(d,) + stack_shape + (r, n, r)`. [The layout](uniform_supercore_layout.md#the-layout)
- **sweep** (left-to-right, right-to-left). A pass along the core chain that carries an accumulated contraction or
  factorization from one core to the next, written as a scan: orthogonalization sweeps, the T3-SVD sweep, the frame
  sweep, the rank adjustment sweep. (Test "sweeps" are parameter grids.)
  [Paper ↔ code map](entries_apply_probe.md#8-paper--code-map-probing-t4s-6)
- **T3** (`TuckerTensorTrain`; also: Tucker tensor train, extended tensor train, ETT). A Tucker decomposition whose
  central core is stored as a tensor train: `d` Tucker cores and `d` TT cores. [User guide](user_guide.rst)
- **T3-SVD** (`t3svd`, uniform `ut3svd`, dense `t3svd_dense` / `dense_t3svd`; also: implicit T3-SVD, T4S Algorithm
  10; the dense one is Algorithm 9). Orthogonalize, then one left-to-right truncating sweep of SVDs on the cores;
  returns a left-orthogonal T3 and the Tucker and TT singular values. `ut3svd` takes rank caps only.
  [T3-SVD ranks](t3svd_minimal_ranks.md)
- **tangent stack `K`** (`tangent_stack_shape`). A batch of tangent vectors at one frame; it lives on the coordinate
  cores only, so a tangent's stack is `K + C`. `K` means nothing else.
  [The three batch blocks](batching_and_stacking.md#2-the-three-batch-blocks-c-w-k)
- **tied** (`TIED` in the contract tables; `has_shared_tucker_factors`, `tucker_tie_factors`; also: untied). The
  Tucker factors of each sharing group are numerically equal. Per-mode operations that treat group modes differently untie them.
  [The format](sharing.md#the-format-an-ordinary-t3-with-tied-factors)
- **truncation spec** (`max_tucker_ranks`, `max_tt_ranks`, `rtol`, `atol`). Rank caps (an int or a per-position
  sequence) and per-step tolerances, shared by `t3svd` and `t3m`.
  [The truncation spec](t3m_methods.md#the-truncation-spec-shared-with-t3svd)
- **TT core** (`tt_cores`; `Gi`). The `d` order-3 cores of shape `stack_shape + (ri, ni, r(i+1))` whose train is the
  central core. [User guide](user_guide.rst)
- **TT rank** (`tt_ranks`, `ri`, length `d+1`; also: bond rank, bond). The size of TT bond `i`: between TT cores
  `i-1` and `i`, with `r0` and `rd` the boundary bonds. [User guide](user_guide.rst)
- **Tucker core** (`tucker_cores`; `Bi`, `Di` in a frame; also: Tucker factor, Tucker basis, leaf). The `d` matrices
  of shape `stack_shape + (ni, Ni)` mapping mode `i` to its Tucker index. [User guide](user_guide.rst)
- **Tucker rank** (`tucker_ranks`, `ni`, length `d`). The size of the edge between Tucker core `i` and TT core `i`.
  [User guide](user_guide.rst)
- **unfolding** (`X^⟨k⟩`; also: TT unfolding). The matrix formed by cutting a TT–TT edge: the ordered modes split,
  everything left of the split as the rows, everything right as the columns (TT usage). For `N0 × N1 × N2`:
  `1 × (N0N1N2)`, `N0 × (N1N2)`, `(N0N1) × N2`, `(N0N1N2) × 1`, the two vector-shaped ones included or not by
  convention. Its rank is the minimal TT rank of that bond. Compare **matricization**.
  [Notation](contributor/t3svd_verification.md#notation)
- **uniform layer** (`UniformTuckerTensorTrain`, `UT3Frame`, `UT3BasePoint`, `UT3Tangent`, `UT3Cotangent`; also: UT3, uniform
  representation). The padded mirror of the ragged layer: supercores plus host edge masks, so operations run under
  `lax.scan` and compile once. Raw `.data = (tucker_supercore, tt_supercore, shape, masks)`.
  [Equivalence contract](uniform_equivalence_contract.md)
- **varying-rank stack**. A uniform stack whose elements have different ranks: allowed along `C`, never along `K`.
  [The tangent layer](uniform_ranks_and_varieties.md#the-tangent-layer-keeps-the-varying-rank-stack--uniform-rank-is-a-k-stack-property-not-a-c-stack-one)
- **zipper** (`tt_zipper_left_to_right`, `tt_zipper_right_to_left`; dotted `tt_zipper_tangent_*`). The `d+1` partial
  contractions of two TT chains over their shared mode indices, accumulated in one direction; it recomputes frame
  centers exactly, by matrix products only. [The `S_i` machinery](contributor/sharing_internals.md#the-s_i-machinery-computed-by-zipper-on-demand)

## Frames, tangents and representations

- **aligned augmented frame** (`fv_aligned_augmented_frame`, `ufv_aligned_augmented_frame`; `uniform.aligned_augmented_frame`; also:
  alignment, aligned start). The augmented frame refined by a fixed-point iteration so its new directions capture a hint: each pass
  projects the hint onto the frame's tangent space and gives every store the leading new directions of its content. It is orthonormal,
  and its space contains that of the old frame, orthonormal or not.
  [The alignment](aligned_augmented_frame.md#the-alignment)
- **alignment pass** (also: pass, alignment step; uniform: `UT3Tangent.align_augmented`, `utv_align_augmented_frame`). One update of the
  stores named in `update`, a tuple of the store letters `D`, `U`, `L`, `R` in any order; the others are transported.
  (2026.4.0: the letters `U`, `O`, `L`, `R`, with `U` the Tucker store, or a string of them.) Returns the new frame and
  its movement. [The alignment](aligned_augmented_frame.md#the-alignment)
- **ambient projection** (`project_ambient`). Project an ambient tensor (a T3 or a dense array) onto the tangent
  space at a frame; applied to an ambient gradient it gives the Riemannian gradient.
  [The geometries](numerical_contracts.md#the-geometries-the-semantic-innernorm-live-here)
- **augmented frame** (`fv_augment_frame`, `ufv_augmented_frame`). A frame of `x0` (= `x_old` zero-padded) that has `x_old`'s orthonormal frame in
  the old block of every store and an orthonormal completion in the new block.
  [The augmented frame](aligned_augmented_frame.md#the-augmented-frame)
- **base point** (`T3BasePoint`, `UT3BasePoint`; also: point). The T3 at which a tangent space is attached, held as its
  orthonormal frame and its **centers**; `to_t3` gives the point (uniform: `to_ut3`). In the derivative examples, "base points X" are sample locations instead.
  [A tangent is a sum of terms](frame_variations.md#a-tangent-is-a-sum-of-2d-terms)
- **base-point tangent** (`v_X`; `fv_point_coordinates`). The point written as a gauged tangent at its own frame: all
  coordinates zero except the last TT coordinate, the last TT center `Hc[d-1]`, so `‖X‖² = ‖Hc[d-1]‖²`.
  [`d` cores, `d+1` bonds](frame_variations.md#d-cores-d1-bonds-and-the-two-end-cores)
- **block layout** (split `(Na, Rb)`). The uniform alignment's internal layout: every rank slot is `[old block | new
  block]`, each padded to one width with its own mask; `(Na, Rb)` are the old block's Tucker and bond widths. The new
  block's are `tucker_block` and `tt_block`, by default the same.
  [The uniform layer](aligned_augmented_frame.md#the-uniform-layer)
- **captured hint energy** (`E = ‖Π_{T(F)} hint‖²`). How much of the hint a frame's tangent space holds. The
  alignment's fixed point is stationary for it but not a maximum: a saddle (proved for matrices; on T3s, stationarity
  and the upward single-store rotations are measured). [The alignment](aligned_augmented_frame.md#the-alignment)
- **centers** (`T3BasePoint.centers`, `UT3BasePoint.centers`, `tucker_centers` `Vc`, `tt_centers` `Hc`; also: center cores, the point's
  coordinates). The `2d` arrays of a base point, one in each slot of its frame, each of which alone in its slot gives
  the point. `consistency_residual` measures how far they are from that. [Frame-coordinates](frame_variations.md)
- **compaction** (`ufv_compact_frame`). Rewrite a block-layout frame at a level's widths, real slots first with prefix
  masks (the boundary legs keep their slots), so Newton reuses its compiled programs. [The uniform layer](aligned_augmented_frame.md#the-uniform-layer)
- **completion** (also: orthonormal completion). The orthonormal content of a store's new block, orthogonal to the
  old block. Also: the orthonormal vectors an SVD supplies at zero singular values.
  [The augmented frame](aligned_augmented_frame.md#the-augmented-frame)
- **cone merit** (`m_c(F)`). The share of the hint's normal part that the new directions represent on one side of
  every edge. Measured fixed points of the alignment are strict local maxima of it, one of many.
  [The alignment](aligned_augmented_frame.md#the-alignment)
- **coordinate dot** (`T3Tangent.coordinate_dot`, `coordinate_norm`, `T3Cotangent.coordinate_dot`, and the same on
  `UT3Tangent`, which count the real entries only). The bare dot of two coordinate arrays at one frame. The inner product of the
  tensors only for gauged coordinates at an orthonormal frame; the metric is `MANIFOLD.inner`.
  [Inner products and norms](howdoi/arithmetic.md#inner-products-and-norms)
- **coordinate masks** (`ufv_coordinate_masks`; also: gauge-shifted masks, variation masks). The masks of a uniform
  frame's slots, derived from the frame's as `(down, up, left[:-1], right[1:])`: the masks a uniform tangent's
  coordinates are read through. [Tangent masks](uniform_masks_vs_ranks.md#tangent-masks-the-frames)
- **coordinates** (`T3Tangent.coordinates`, `T3Cotangent.coordinates`, `UT3Tangent.coordinates`, `(V, H)`;
  `tucker_coordinates` `Vi`, `tt_coordinates` `Hi`; also: coordinate cores, variations and variation cores (the word
  of earlier releases, kept in the page name `frame_variations.md`), T4S's letters (see **T4S**)). The `2d` arrays in
  a frame's slots that make a tangent or a cotangent: the cores that fill the frame's holes and encode a direction.
  Gauged, at an orthonormal frame, they are orthonormal coordinates. [Frame-coordinates](frame_variations.md)
- **cotangent** (`T3Cotangent`, `UT3Cotangent`; also: covector, the transpose's output). A linear functional on the tangent vectors
  at a frame, held as coordinates `γ` in the frame's slots: `v ↦ γ · (v's gauged coordinates)` (`pair`). The
  transposes of the sampling maps return one; the Riesz map turns it into a vector.
  [Transposes](transposes.md)
- **`COREWISE`** (`CorewiseGeometry`, `shared(COREWISE, s)`; backend `CorewiseGeometryOps`). The flat geometry of the
  core space, on both layers: a point is a T3's cores, a vector a **corewise vector**; the metric is the coordinate
  dot, the Riesz map the identity (the group mean when shared), the retraction the addition of cores. Its
  Gauss-Newton Hessian is gauge-singular. [Choosing a geometry](fitting_and_optimization.md#24-choosing-a-geometry)
- **corewise frame** (`(B, G, G, G)`; `t3_corewise_frame`; also: (2026.4.0: `(U, G, G, G)`)). The non-orthonormal frame
  whose up, left and right cores are the TT cores `G` and whose down cores are the Tucker cores `B`; its tangents'
  tensors are the **pushforward** of core directions. A backend function; the frontend core space has no frame.
  [Corewise transpose](transposes.md#corewise--xapply_corewise_transposeww-c-sum_over_samples--instance)
- **corewise vector, covector** (`T3CorewiseTangent`, `T3CorewiseCotangent`; uniform `UT3CorewiseTangent`,
  `UT3CorewiseCotangent`; module `corewise_vectors`; also: core direction, `core_directions`). Arrays `(dB, dG)` of
  the shapes of a T3's cores, with a stack in front and no frame: a vector of the core space, or a covector read as
  `v ↦ Σ ⟨g, v⟩` (`pair`). The corewise transposes and Hessian products return covectors.
  [Transposes](transposes.md#corewise--xapply_corewise_transposeww-c-sum_over_samples--instance)
- **doubled-rank representation** (`T3Tangent.to_t3`, `tv_to_t3`; uniform: `UT3Tangent.to_ut3`). The tangent as one
  T3 of about twice the frame's ranks. `x + v` is `(x.as_tangent() + v).to_t3()` for a base point `x` (uniform: `.to_ut3()`; in the
  backend: add `fv_point_coordinates` to the coordinates first). Its boundary legs have two blocks like its bonds, one for a
  message of order 1 and one for a message of order `ε`, so closing vectors `a`, `b` of the tangent are
  [`(a, 0)` and `(0, b)`](boundary_legs.md#the-t3-of-a-tangent) there (`to_t3_boundaries`; uniform: `to_ut3_boundaries`). `to_t3_fixed_environment` keeps
  the point's own legs instead. [Frame-coordinates](frame_variations.md)
- **empty frame** (`fv_empty_frame`). The frame of a rank-0 T3: every rank axis has width 0 except the tensor's
  boundary legs `rL0` and `rRd`, so every slot of an augmented frame built from it is a completion.
  [The zero point](aligned_augmented_frame.md#the-zero-point)
- **end cores** (`left[d-1]`, `right[0]`; also: `L(d-1)` / `R0`; formerly carriers). The last left and the first
  right frame cores, which enter no tangent whose environment does not move. In [the T3 of a tangent](boundary_legs.md#the-t3-of-a-tangent)
  they carry the message of order `ε` of a neighbouring piece. Orthonormal like the others: the orthogonalization runs each
  sweep one step further (at boundary size 1, `Hc[d-1] / ‖Hc[d-1]‖` and `Hc[0] / ‖Hc[0]‖`). Their outer legs `rLd`,
  `rR0` are the frame's second size at each end. [`d` cores, `d+1` bonds](frame_variations.md#d-cores-d1-bonds-and-the-two-end-cores)
- **fixed point** (of the alignment). Every store's completion spans the leading new directions of its own content,
  given the others, so a pass moves nothing. Stationary for the captured hint energy but a saddle of it, per store a
  minimum (proved for matrices); measured to be a strict local maximum of the cone merit.
  [The alignment](aligned_augmented_frame.md#the-alignment)
- **frame** (`T3Frame`, `UT3Frame`; also: orthogonal frame, orthonormal frame). The four stores of orthonormal frame
  cores that span the tangent space at a base point. Not a basis: at a non-minimal point it is overcomplete.
  [Frame-coordinates](frame_variations.md)
- **frame cores** (down `Di`, up `Ui`, left `Li`, right `Ri`; `down_tucker_cores`, `up_tt_cores`, `left_tt_cores`,
  `right_tt_cores`; also: "outer" for up, T4S's letters (see **T4S**),
  (2026.4.0, names reversed: up `Ui` (Tucker), down `Oi` or `Di`, `up_tucker_cores`, `down_tt_cores`)).
  Down: the orthonormal Tucker factors `(nD, N)`. Up: TT-shaped `(rL, nU, rR)`, the TT core of the Tucker-coordinate
  terms (`Vi` varies in the complement of `Di`'s rows). Left/right: the orthogonal TT environments. Each store is
  named for the side of its edge its cores occupy. [Frame-coordinates](frame_variations.md#a-tangent-is-a-sum-of-2d-terms)
- **frame-coordinates format** (`tangent_vectors`, `fv_` / `tv_`; also: frame-coordinates representation,
  (frame, coordinates) pair). A tangent stored as a frame plus coordinates; `fv_` treats the pair as indexed pieces,
  `tv_` as the sum of its terms. [Frame-coordinates](frame_variations.md)
- **gauge conditions** (`is_gauged`, `gauge_residual`; also: gauged). `Di Viᵀ = 0` for every `i` (code layout), and
  each `Li` left-orthogonal against `Hi` for `i < d-1` (T4S eqs. 47–48). They make the coordinates orthonormal.
  [Gauge conditions](frame_variations.md#gauge-conditions-make-the-coordinates-orthonormal)
- **gauge freedom** (also: gauge, up to gauge). The non-uniqueness of a representation: any invertible change on an
  internal edge, e.g. column signs or rotations at a singular-value tie. Compare gauge-invariant quantities.
  [Gauge-carrying operations](uniform_equivalence_contract.md#gauge-carrying-operations)
- **gauge projection** (`Π`; also: gauge projector). Map raw coordinates to gauged ones; two kinds. *Orthogonal*
  (`MANIFOLD.riesz`, `tv_orthogonal_gauge_projection`): the coordinate-orthogonal projection onto the gauged
  subspace; it keeps the gauged part and changes the represented tangent, and applied after a bare transpose it gives
  the Riemannian gradient. *Oblique* (`T3Tangent.gauged`, `tv_oblique_gauge_projection`; also: oblique
  projection): not orthogonal; it enforces the gauge while preserving the represented tangent, compensating through
  the up and right cores. (An ambient tensor goes through **ambient projection** instead.)
  [Notes](entries_apply_probe.md#4-the-riemannian--tangent-versions-and-their-transposes)
- **gauged** (`T3Tangent.gauged`, `UT3Tangent.gauged`). The same tangent vector in coordinates
  that satisfy the **gauge conditions**: the oblique **gauge projection**. Needs an orthonormal frame.
- **geometry** (`MANIFOLD`, `COREWISE`, `shared(...)` of each; backend `GeometryOps` and its four classes). Where optimization happens: the frame, the Riesz map `Π`, the retraction and the metric,
  bundled. [Choosing a geometry](fitting_and_optimization.md#24-choosing-a-geometry)
- **geometry aux** (`precompute`, `geom_aux`; the frontend's `shared_data=`; also: companion). Per-frame data a geometry computes
  once per local model and hands to `riesz`/`retract`; `None` for the plain geometries.
  [The pieces](fitting_and_optimization.md#3-the-pieces-structure)
- **Grasedyck–Kramer metric** (also: Grasedyck–Kramer preconditioner, inverse-σ weighting). Tangent-coordinate weights
  `1/σ` from the base point's singular values, penalizing poorly determined directions. [Edge weighting](weighting.md)
- **hint**. A tensor whose projection onto the frame's tangent space the alignment makes large: a T3, a dense array, or
  anything the `project` callable accepts. `augmented_start` uses the misfit gradient. [The alignment](aligned_augmented_frame.md#the-alignment)
- **hint-free start** (`T3BasePoint.augmented`, `UT3BasePoint.augmented`; `max_passes=0`; also: seeded start, hint-free augmented
  frame). The augmented frame by a data-independent convention: seed rows completed against the old block by a
  sign-fixed QR. [The augmented frame](aligned_augmented_frame.md#the-augmented-frame)
- **manifold** (also: fixed-rank T3 manifold, `M`, `T_xM` its tangent space). The set of T3s with fixed minimal ranks,
  an embedded submanifold of the dense tensor space. [User guide](user_guide.rst)
- **`MANIFOLD`** (`ManifoldGeometry`, `ManifoldGeometryOps`). The Riemannian geometry: orthonormal gauged frame, HS
  metric, gauge projection, T3-SVD retraction. [Choosing a geometry](fitting_and_optimization.md#24-choosing-a-geometry)
- **manifold dimension** (`manifold_dim`). The dimension of the fixed-rank (or shared) manifold at given ranks, reduced
  to minimal ones first. At the frame of a T3 it is the dimension of the **tangent space of a frame**. [Rank machinery](sharing.md#rank-machinery-minimal-ranks-dimension-continuation)
- **movement** (the loops' and `augmented_start`'s `movements`). How far a pass turned the new directions: the largest
  over stores of `‖g_old − P⁺P⁺ᵀ g_old‖_F`; 0 at a fixed point. One per pass run.
  [The schedule](aligned_augmented_frame.md#the-schedule)
- **old block / new block** (also: A-block / P-block, old slots / new slots). In each store of an augmented frame, the
  leading slots holding `x_old`'s orthonormal frame, and the trailing slots the rank increase adds.
  [The augmented frame](aligned_augmented_frame.md#the-augmented-frame)
- **orthogonal representation** (`t3_orthogonal_representations`, `ut3_…`; `t3svd_orthogonal_representations`). A point
  factored into an orthonormal frame plus its **centers**: a `T3BasePoint`. The `t3svd_` form
  uses the T3-SVD gauge and also returns the singular values. [Frame-coordinates](frame_variations.md)
- **orthonormal ranks** (`T3Frame.orthonormal_ranks`, `has_orthonormal_ranks`; uniform `frame_orthonormal_ranks`). The
  largest ranks, within a frame's, that an orthonormal frame can have: no core has more orthonormal vectors than the
  space they lie in. Weaker than **minimal ranks**. [The bound of each core](frame_variations.md)
- **orthonormalized** (`T3Frame.orthonormalized`, and of a `T3BasePoint` and a `T3Tangent`; uniform `frame_orthonormalized`,
  `base_point_orthonormalized`, `tangent_orthonormalized`). An orthonormal frame whose space contains that of the frame given, and
  equals it where the cores have full rank within their **orthonormal ranks**: QR sweeps over the four stores. A base point and a
  tangent are carried along and keep their tensors. Unlike an **orthogonal representation**, it starts from a frame, not from a T3.
  [The space of a frame](tangent_space_dimension.md)
- **pair** (`T3Cotangent.pair`, `T3CorewiseCotangent.pair`). A covector applied to a vector: at a frame, the vector
  gauged, then the coordinate dot (independent of the vector's coordinates); in the core space, the dot of all
  entries. [Gauge a vector, or represent a covector](howdoi/tangent_vectors.md#gauge-a-vector-or-represent-a-covector)
- **pinned completion** (`linalg.pinned_completion`; masked `pad_safe_pinned_completion`). The `k` columns that
  continue a fixed orthonormal block to an orthonormal set, from seeds in order: the sign-fixed Householder QR of
  `[pinned | seeds]`, with no tolerance. The hint-free start's completion.
  [Why a QR](contributor/augmented_frame_internals.md#the-start-the-pad-safe-pinned-completion-and-why-a-qr)
- **pushforward** (`TuckerTensorTrain.pushforward`, `UniformTuckerTensorTrain.pushforward`; backend `t3_pushforward`,
  `ut3_pushforward`; also: `J v`, the tensor of a corewise vector). The derivative of `(B, G) ↦` the tensor along a
  corewise vector `v`: the sum of the `2d` T3s with one core replaced by its direction, as a T3 of doubled ranks, the
  [boundary legs](boundary_legs.md#the-t3-of-a-tangent) too, closed by `(a, 0)` and `(0, b)` (`pushforward_boundaries`). [Transposes](transposes.md#corewise--xapply_corewise_transposeww-c-sum_over_samples--instance)
- **representation dependence**. The hint-free start depends on how `x_old`'s frame is represented, slot signs and
  bases at singular-value ties included, so layers and BLAS builds differ; the aligned frame does not, up to `tol`.
  [Representation dependence](aligned_augmented_frame.md#representation-dependence)
- **Riesz map** (`MANIFOLD.riesz`, the backend geometries' `riesz`; also: `Π`, orthogonal gauge projection). The
  vector that represents a covector in the Hilbert–Schmidt metric: `inner(riesz(g), v) = g.pair(v)`. On a transpose
  it gives the Riemannian gradient; Newton-CG's CG applies it twice per iteration, to the direction and to its Hessian
  product. On the corewise geometries the identity (the per-group mean when shared). [Gauge a vector, or represent a covector](howdoi/tangent_vectors.md#gauge-a-vector-or-represent-a-covector)
- **retraction** (`retract`). Map a base point plus a tangent step back onto the set. `MANIFOLD`: truncate the shifted
  doubled-rank T3 to the frame's ranks by the implicit T3-SVD. `COREWISE`: add the step to the cores.
  [Choosing a geometry](fitting_and_optimization.md#24-choosing-a-geometry)
- **same-frame** (`safety.frames_equal`; also: same tangent space, `FRAMES` in the contract tables, formerly `SF`).
  Two tangents share a tangent space iff their frames are numerically equal, each core relative to its own norm
  (identity is a fast path). Checked in
  safe mode. [`T3Tangent`](numerical_contracts.md#t3tangent)
- **same-mask precondition**. Uniform tangents combine at the same frame, whose structural part compares the frames'
  masks; weight absorption requires the weights' masks to equal the frame's. A host-side check, since padding would
  hide a mismatch. [Tangent masks](uniform_masks_vs_ranks.md#tangent-masks-the-frames)
- **schedule** (`oversampling`, `oversampled_passes`, `max_passes`, `tol`; uniform also `alternate`). Oversampled passes, one
  truncating pass (the cut), then two-colour passes until two movements in a row are below `tol` (0.05) or `max_passes` is
  reached. [The schedule](aligned_augmented_frame.md#the-schedule)
- **seed rows** (`seed`, `ZERO_FRAME_SEED`; also: keyed Gaussian stream, slot-indexed seeds). New
  slot `s` of a store is seeded by row `s` of a Gaussian stream keyed by seed, store and mode (or a group's first mode).
  [The augmented frame](aligned_augmented_frame.md#the-augmented-frame)
- **shared geometry** (`shared(geometry, sharing)`; `SharedManifoldGeometry`, `CorewiseGeometry` with `sharing`). A
  geometry restricted to tied Tucker factors: its vectors are tied, and its Riesz map lands on the tied subspace.
  [Optimizing over shared factors](sharing.md#optimizing-over-shared-factors)
- **slack** (Tucker slack, TT slack; also: excess rank). Rank requested beyond what the network supports, carried as
  differences between the stores' ranks. Geometrically inert; the first retraction collapses it.
  [Four rank stores](frame_variations.md#four-rank-stores--and-why-excess-rank-is-inert)
- **store** (`down_ranks`, `up_ranks`, `left_ranks`, `right_ranks`; also: rank store, orthogonal-representation
  ranks, (2026.4.0, names reversed: `up_ranks` (Tucker), `down_ranks` (TT-shaped))). One of the frame's four core
  families, named for the side of its edge its cores occupy, with the TT chain drawn on top: left and right of every
  TT bond, up (the TT-shaped cores) above and down (the Tucker factors) below every Tucker edge. Each is orthonormal
  in its own matricization or unfolding, over the indices on its side. Its ranks are set by the orthogonalization
  sweep (down, left, right over the left chain, then up); the differences are the slack.
  [Four rank stores](frame_variations.md#four-rank-stores--and-why-excess-rank-is-inert)
- **store transport**. In an alignment pass, a store not named in `update` keeps its completion, re-expressed in the
  new coordinates. Unrelated to vector transport. [Internals](contributor/augmented_frame_internals.md#the-step-as-message-passing)
- **structurally zero** (also: zero point). A T3 with some Tucker rank or interior TT rank 0, hence the zero tensor.
  Its frame is the empty frame. [The zero point](aligned_augmented_frame.md#the-zero-point)
- **T3-SVD gauge**. The frame whose Tucker bases are the T3-SVD's singular bases, as `t3svd_orthogonal_representations`
  returns it with its singular values. [`T3FrameWeights`](weighting.md#t3frameweights--a-metric-on-a-tangent)
- **tangent** (`T3Tangent`, `UT3Tangent`, `tv_`; also: tangent vector). A frame and coordinates representing a sum
  of `2d` terms, each with one coordinate core in place of a frame core (T4S eq. 46).
  [A tangent is a sum of terms](frame_variations.md#a-tangent-is-a-sum-of-2d-terms)
- **tangent cone**. At a point of lower rank than the target ranks (the zero tensor, a zero-padded point), the
  first-order directions into the tensors of at most those ranks: a union of linear spaces, not one tangent space.
  The cone merit and the cone reference are named for it. [The math note](padded_frame_cone.pdf)
- **tangent metric** (`T3FrameWeights`, `UT3FrameWeights`). Diagonal weights on a tangent's coordinates (`down`, `up`,
  `left`, `right`, each length `d`), absorbed into the coordinates but batched with the frame stack `C`.
  [`T3FrameWeights`](weighting.md#t3frameweights--a-metric-on-a-tangent)
- **tangent space of a frame** (`tangent_space_dimension`, `has_tangent_space_ranks`; also: the span of the frame). The
  linear space of the tensors of all coordinates at the frame. At the frame of a T3 of minimal ranks it is the tangent
  space of the **manifold** there; at another frame it need not be the tangent space of any manifold.
  [Its dimension](tangent_space_dimension.md)
- **tied projection** (`Π_sh`; `shared(MANIFOLD, s).project_tied`, the Riesz map of `shared(COREWISE, s)`; also:
  `project_tied`). The projection onto the tied tangent subspace in the geometry's own metric: a tilted post-pass on
  the manifold, the per-group mean on corewise.
  [Optimizing over shared factors](sharing.md#optimizing-over-shared-factors)
- **two-colour pass** (`('D', 'L')`, `('U', 'R')`). A pass updating the down and left stores, then
  one updating the up and right stores, the other colour transported; avoids the period-2 cycle of simultaneous updates.
  [The schedule](aligned_augmented_frame.md#the-schedule)
- **vector transport** (`MANIFOLD.transport`). Move a tangent to the tangent space at another frame by projection.
  [The geometries](numerical_contracts.md#the-geometries-the-semantic-innernorm-live-here)
- **zero-point frame** (`fv_zero_point_frame`; also: canonical zero-point frame). The fixed frame at the zero tensor:
  seeded Haar (uniformly random orthonormal) Tucker cores, one per sharing group, and identity-prefix TT cores. The
  `'zero'` reference uses it, as the base point with zero centers (the backend geometries' `zero_base_point`).
  [The zero-point frame](contributor/curvature_internals.md#the-canonical-zero-point-frame-the-default-newton-reference)

## Fitting and sampling

- **ambient transpose** (`*_ambient_transpose`). The adjoint of a sampling operation on the full tensor space,
  returned as CP factors; static and frame-free. [Transposes](transposes.md)
- **apply** (`apply`, `t3_apply`, `tv_apply`). The multilinear form `X(w0, …, w(d-1))`: every mode contracted with a
  vector, one scalar per sample. [The three operations](entries_apply_probe.md#1-the-three-operations-precisely)
- **assembly** (also: coordinate-gradient assembly). The transpose stage that forms the coordinate gradients from the
  edge-variable jets; its memory is linear in `|W|`.
- **`mesh`** (of `sampling_variables` and `Plan`; also: sharding). The devices, a `jax.sharding.Mesh`, over which the first axis of the
  sample stack `W` is split in equal parts. Sums come back on every device, and what keeps `W` comes back split as the sample is.
  [Samples on several devices](sampling_variables.md#samples-on-several-devices)
- **`first_pairs`** (of `sampling_variables`; `first` of `contract`; also: contraction order). Which two of a step's three operands are
  contracted first; by default the pair with the smallest intermediate result. [Which two operands are contracted first](sampling_variables.md#which-two-operands-are-contracted-first)
- **back-projection**. A sampling adjoint applied to a residual, e.g. `c · (w0 ⊗ … ⊗ w(d-1))` for `apply`.
  [Transposes](transposes.md)
- **bare Jacobian** (`𝒥`, `𝒥ᵀ`; the tangent `entries`/`apply`/`probe` and their transposes; also: `𝒥⁽ˢ⁾`,
  "Riemannian Jacobian" in older pages). The tangent sampling map applied to coordinates, with no gauge projection.
  [Notes](entries_apply_probe.md#4-the-riemannian--tangent-versions-and-their-transposes)
- **`chunk_ndim`** (of `sampling_variables`; also: chunking). A chunk is the last `chunk_ndim` axes of the sample stack
  `W`: they are contracted at once, and the axes before them are run in sequence, in less memory.
  [Many samples](sampling_variables.md#many-samples-some-at-once-the-rest-in-sequence)
- **chunked batch** (`batch.chunked(B)`). A batch whose samples are folded into `W = (A, B)`, the last chunk filled up with
  zero samples, which add nothing to a fit. Under `Plan(chunk_ndim=1)` a fit contracts `B` of them at a time.
  [Many samples in little memory](fitting_and_optimization.md#25-many-samples-in-little-memory)
- **`compiled`** (of `sampling_variables`, the sampling methods and `Plan`). Whether a call on jax arrays, and in a `Plan` each part of a
  `newton_cg(use_jit=True)` step around CG too, is one compiled program, or runs operation by
  operation. [On jax a call is one compiled program](sampling_variables.md#on-jax-a-call-is-one-compiled-program)
- **containment** (`probe ⊃ apply ⊃ entries`). `apply` is `probe` with the free mode contracted too; `entries` is
  `apply` with one-hot vectors. [How they relate](entries_apply_probe.md#2-how-they-relate-the-containment-hierarchy)
- **corewise transpose** (`*_corewise_transpose`). The derivative of a sampling operation with respect to a T3's own
  cores, a corewise covector; for Adam or L-BFGS. [Transposes](transposes.md)
- **data** (`data=`; `y`, also `b`). The observed measurements, laid out like the forward `S(x)`. Not the `.data` raw
  tuple. [Drive a library optimizer](fitting_and_optimization.md#21-drive-a-library-optimizer-the-common-case)
- **draw** (`draw(rng)`, `flat_draw`; also: minibatch). A user function `rng → (batch, gamma)`, the drawn batch and
  its scale `n/b`, called each step by `mc_sgd`/`adam`; the default draws `batch` measurements uniformly from the flattened `W`.
  [Custom minibatching](fitting_and_optimization.md#23-custom-minibatching--the-draw)
- **edge variables** (`xi`, `mu`, `nu`, `eta`; with a direction put in `*_dot`; in the transpose `*_tilde`). The partial
  contractions of a sample through the network, one per edge: `ξ` up the Tucker cores, `μ`/`ν` along the left/right
  TT sweeps, `η` combined at each free mode. [Paper ↔ code map](entries_apply_probe.md#8-paper--code-map-probing-t4s-6)
- **entries** (`entries`, `index`). Read off `X[i0, …, i(d-1)]` at multi-indices `index`, numpy's: `d` integer arrays of
  one shape `W`, a tuple, which for an unstacked tensor indexes its dense array the same way (packed `(d,) + W` on the
  uniform layer); a scalar per index. Fitting from entries is tensor completion. [The three
  operations](entries_apply_probe.md#1-the-three-operations-precisely)
- **frame sweep** (`sweep`, `held`, `HeldVariables`; lean `(xi, mu)`, full `(xi, mu, nu, eta)`). The
  frame's edge variables for a sample, computed once per local model and reused by every `J`/`Jᵀ`.
  [Frame-sweep reuse](fitting_and_optimization.md#43-frame-sweep-reuse-inner-iterations-are-cheap)
- **`hold`** (of `Plan`). The engine's variables that a model computes when it is built and keeps, in `model.held`, for its later
  queries. `recomputed_names(model)` lists what else a Hessian product computes again in each CG iteration.
  [The settings of a plan](fitting_and_optimization.md#26-the-settings-of-a-plan)
- **Jacobian** (`J: T → Y*`, `Jᵀ: Y → T*`). The derivative of the sampling map at the point, on tangent vectors, and
  its transpose; `J p` is the same for every representative of `p`. `Jᵀ M r` is the gradient, a covector.
  [The one idea](fitting_and_optimization.md#1-the-one-idea-a-fit-factors-into-four-orthogonal-axes)
- **jet** (order axis `t`; `order`). The Taylor coefficients `y⁽ᵗ⁾/t!` of a quantity along the
  input jet, one leading axis of length `n + 1` per jet variable; slot 0 is the plain operation. `order = (n,)` is the
  jet shape, a tuple, `()` for no jets. `probe_taylor_to_derivatives` and `apply_taylor_to_derivatives` give the
  derivatives `y⁽ᵗ⁾`.
  [Index letters](naming_conventions.md#index-letters-stacks-vs-derivative-order)
- **measurement space**. Where residuals live: one scalar per sample for `entries`/`apply`, `d` vectors per sample for
  `probe`, with the plain sum-of-products inner product. [Measurement spaces](entries_apply_probe.md#5-measurement-spaces-for-fitting)
- **misfit**. The data term of the objective, `½‖ω ⊙ (S(x) − y)‖²`. [Regularization](fitting_and_optimization.md#49-regularization-an-optional-objective-term)
- **message** (`BoundaryMessage`; `incoming_left=`, `incoming_right=`; `'outgoing_left'`, `'outgoing_right'`). What one piece of a chain sends
  to its neighbour in a sampling function: one polynomial in `e1` (the cores move along the direction) and `e2` (the inputs
  move along the seed), whose coefficients are its parts `plain`, `dot`, `tilde` and `tilde_dot`, `None` for a zero one. [Pieces that exchange messages](boundary_legs.md#pieces-that-exchange-messages)
- **multilinear extension** (also: Taylor data, grid corner). The represented tensor as a function of `d` vectors,
  `apply`. Its derivatives at the grid corner `index` are the jet of `apply(e_index + sP)`, with
  `index_to_one_hot(index, shape)` for `e_index`.
  [Symmetric directional derivatives](entries_apply_probe.md#symmetric-directional-derivatives-a-fourth-dimension)
- **objective** (`f`). The misfit plus the optional regularizer, `½‖ω ⊙ r‖² + ρ(x)`; the history splits it as
  `obj = misfit + reg`. [Regularization](fitting_and_optimization.md#49-regularization-an-optional-objective-term)
- **one-hole / two-hole sweep** (`corewise_hessian`, `t3_<kind>_corewise_hessian`). One-hole: leave one core out (the
  corewise transpose). Two-hole: its derivative along a core direction, a second core replaced by its direction; the
  exact Hessian's sampling term. [Math note](exact_hessian_two_hole.pdf)
- **`over_orders`** (of `sampling_variables` and `jet_contract`). How two full jets are multiplied: a `'loop'` over the orders or a
  `'scan'`. [Loops over the jet orders, and over the sites](sampling_variables.md#loops-over-the-jet-orders-and-over-the-sites)
- **perturbation vectors** (`pp`; also: directions `P`, perturbation directions). The `d` vectors along which the
  derivatives are taken, one direction per sample, on the same stack `W` as `ww` or `index`.
  [Symmetric directional derivatives](entries_apply_probe.md#symmetric-directional-derivatives-a-fourth-dimension)
- **`measured_plan`**. Chooses a plan and a chunk size `B` as `plan_within` does, then improves them by timing the fit's Hessian product on the
  machine, and returns them with a table of what it timed. [By timing](fitting_and_optimization.md#27-the-chunk-size-and-the-hold-list-for-the-memory-you-have)
- **plan** (`Plan`, `plan=`). How the engine runs the queries of a fit: settings that change its memory and time, and its
  numbers only by rounding, as one record that the optimizers and `local_model` take.
  [The settings of a plan](fitting_and_optimization.md#26-the-settings-of-a-plan)
- **`plan_within`**. Chooses a plan and a chunk size `B` for a fit within a number of bytes, and returns them with an account of the
  memory it predicts. [The memory you have](fitting_and_optimization.md#27-the-chunk-size-and-the-hold-list-for-the-memory-you-have)
- **probe** (`probe`, `t3_probe`, `tv_probe`). Contract all modes but one, for each mode in turn: `d` vectors per
  sample. "A probe" also means one sample row. [The three operations](entries_apply_probe.md#1-the-three-operations-precisely)
- **probe vectors** (`ww`, `w_i`; also: test vectors, measurement vectors, probe rows). A length-`d` list of arrays
  `W + (Ni,)` that `apply` and `probe` contract with. [Notation](entries_apply_probe.md#notation)
- **pushthrough / combine** (jet kernels). Pushthrough carries a jet across one core in a sweep (the `μ`, `ν` jets);
  combine forms a free mode's output from left and right jets (`η`). Both are binomial jet products.
  [Math note](https://github.com/NickAlger/T3Toolbox/blob/main/docs/symmetric_probe_derivatives.tex)
- **regularizer** (`regularizer=`, `ρ(x)`; `IdentityRegularizer(λ)`, `Regularizer`). An optional objective term.
  `IdentityRegularizer` is `½λ‖x‖²`: an HS ridge on `MANIFOLD`, weight decay on `COREWISE`; scaled by `batch/n` in
  minibatch steps. [Regularization](fitting_and_optimization.md#49-regularization-an-optional-objective-term)
- **residual** (`r`). `r = S(x) − y`, unweighted; a list of `d` arrays for probe kinds, jets for derivative kinds. Not a
  checker's `_residual`. [Measurement spaces](entries_apply_probe.md#5-measurement-spaces-for-fitting)
- **residual weight** (`block_weight=`, `full_weight=`; `ω = b f`). The two weights of a fit, which multiply in the
  misfit `½ Σ b² f² r²`: one number per block (a mode at a jet slot, for probe), and one per measured number of one
  sample. They are the same for every sample; a weight on a sample is that sample rescaled. Unrelated to edge weights
  (`weights`, `*Weights`).
  [The weights](fitting_and_optimization.md#46-the-weights-a-block-weight-and-a-full-weight)
- **sample** (`sample=`; also: measurement). The measurement inputs: the input jets `ww`, one per mode (probe, apply;
  `affine_jet(ww, pp)` for the derivatives along `w + s p`), or the index (entries). Their stack is `W`.
  [Drive a library optimizer](fitting_and_optimization.md#21-drive-a-library-optimizer-the-common-case)
- **sampling kind** (`kind`: `'probe'`, `'apply'`, `'entries'`; also: kind). What a fit measures: the sampling operation
  that made the data. The jet shape `order` says which derivatives are measured with it.
  [Entries, applies, probes](entries_apply_probe.md)
- **sampling operations** (`entries`, `apply`, `probe`). The three ways to evaluate the represented tensor without
  forming it, by contraction with vectors in all or all-but-one modes. [Entries, applies, probes](entries_apply_probe.md)
- **`sites_at_once`** (of `sampling_variables`). On the uniform layout with jax, what each site makes on its own computed for all
  sites at once. [Loops over the jet orders, and over the sites](sampling_variables.md#loops-over-the-jet-orders-and-over-the-sites)
- **`sum_over_samples`**. Transpose flag. `True` sums the sample stack `W`, giving the Gauss-Newton gradient `Jᵀr`
  (the default of the tangent and corewise transposes); `False` keeps `W` as an output stack (the default of the
  ambient transposes, where `True` folds `W` into the CP rank). [Transposes and `sum_over_samples`](batching_and_stacking.md#11-transposes-adjoints-and-sum_over_samples)
- **symmetric directional derivatives** (a `ProbeBatch` or `ApplyBatch` of jet shape `(k,)`). `y⁽ᵗ⁾ = dᵗ/dsᵗ op(X + sP)` at
  `s = 0`, for `t = 0..order`, in one repeated direction `P`; the sampling operations return the Taylor coefficients `y⁽ᵗ⁾/t!`, a jet.
  [Symmetric directional derivatives](entries_apply_probe.md#symmetric-directional-derivatives-a-fourth-dimension)
- **tangent transpose** (`T3Frame.*_transpose`, uniform `UT3Frame.*_transpose`; also: `𝒥ᵀ`). Back-project a
  residual into a covector at a frame (`T3Cotangent`), without the Riesz map. [Transposes](transposes.md)
- **`trs`** (also: binomial convolution tensor; `_trs` twins; banded recurrence, order scan). `trs[t,r,s] =
  C(t,r)·[r+s=t]`, the jet product rule. Shipped kernels never contract it (a banded recurrence or an order scan);
  dense `_trs` twins live in the tests. [Semantic markers](naming_conventions.md#semantic-markers-load-bearing--you-can-trust-them)

## Optimization

- **`adam`**. Adam over the cores, for the corewise geometry; on a manifold geometry it runs with a warning, ill-advised
  and unsupported, since its moments are taken over gauge-dependent core entries.
  [Drive a library optimizer](fitting_and_optimization.md#21-drive-a-library-optimizer-the-common-case)
- **Armijo line search** (`step_control='line_search'`, `c_armijo`, `on_line_search_failure`). Halve the step until
  `f(retract(αp)) ≤ f + c_armijo·α·⟨g, p⟩`, for up to 40 trials in `newton_cg` and 50 in `gradient_descent`. `'stop'`
  ends the run when all fail; `'accept'` takes the last trial.
  [Practical guidance](fitting_and_optimization.md#5-practical-guidance-from-the-field)
- **augmented start** (`augmented_start`; `newton_cg(start_base_point=)`). The start of a fit continued at higher ranks:
  `x_old` at the target ranks, at its aligned augmented frame with the misfit gradient as hint; Newton takes it as
  `start_base_point`.
  [In the optimizers](aligned_augmented_frame.md#continuing-a-fit-at-higher-ranks)
- **Cauchy step**. The step length `α = ‖g‖² / ‖𝒥g‖²` that minimizes the Gauss-Newton quadratic along `−g`;
  `gradient_descent` starts from it and `mc_sgd` takes it. [Drive a library optimizer](fitting_and_optimization.md#21-drive-a-library-optimizer-the-common-case)
- **cone reference**. `‖Π_{T(F)} g(0)‖`: the misfit-gradient norm at the zero tensor of `x0`'s ranks, on the frame
  aligned with that gradient (`augmented_start` from the zero tensor), passed to Newton as `g0norm_newton`. With
  `max_passes=0` it is taken at the hint-free start there, a different frame from `'zero'`'s, so the two values
  differ. [In the optimizers](aligned_augmented_frame.md#continuing-a-fit-at-higher-ranks)
- **`continuation_ranks`** (`compute_continuation_ranks`; `tau`, `n_chunk`, `max_grow`, `kappa_guard`; also:
  condition-number continuation). Propose the next ranks from the iterate's spectra, growing edges with `κi` at least a
  factor `tau` below the worst; the current ranks mean stop. [The idea](rank_continuation.md#the-idea-section-541)
- **countable step** (switch mode). A Gauss-Newton-phase step that took the full model step: accepted, not the `−g`
  fallback, and either an accepted trust-region trial or an Armijo step with `α = 1`. Only these can add to the
  count; a rejected trial, a backtrack, the fallback or a forced step resets it.
  [The switch](fitting_and_optimization.md#414-starting-with-gauss-newton-and-switching-to-the-exact-hessian)
- **curvature damping** (`curvature_damping`, `ε`; `lift_eps`). The lift's damping relative to `‖X‖_HS` (default
  `1e-6`): directions with lift singular value well above it get the exact curvature, smaller ones are damped toward
  Gauss-Newton. A solver option, not a geometry field. [The exact Hessian](fitting_and_optimization.md#412-the-exact-hessian-and-the-trust-region)
- **curvature term** (`curvature_hessian`; also: Weingarten term). The exact Hessian's addition to Gauss-Newton,
  `Π Lᵀ(K_{Aᵀω²r} − K_{grad f}) L Π`: the residual's normal part paired with the manifold's second fundamental form.
  It can be negative. [The exact Hessian](fitting_and_optimization.md#412-the-exact-hessian-and-the-trust-region)
- **edge condition number** (`κi`, `ranks.edge_condition_numbers`; group `κ_g`). For an edge of structural rank r,
  the ratio σ₁/σ_r of the matrix cut at that edge (a matricization for a Tucker–TT edge, an unfolding for a TT–TT
  edge), over its first r singular values only: the cut matrix has at most r nonzero ones, so the ordinary condition
  number would be infinite. It is a property of the representation, not of the tensor: the same tensor carried at a
  larger r has σ_r = 0 and an infinite edge condition number.
  [`ranks.edge_condition_numbers`](rank_continuation.md#the-idea-section-541)
- **exact Hessian** (`hessian='exact'`; also: exact Riemannian Hessian, exact model). Gauss-Newton plus the curvature
  term; indefinite away from a minimizer, so it defaults to the trust region, and gives a superlinear tail when the
  residual does not vanish. `hessian='switch'` starts in Gauss-Newton and changes to it within one call (**switch**).
  [The exact Hessian](fitting_and_optimization.md#412-the-exact-hessian-and-the-trust-region)
- **flat slot** (also: maximal-rank slot). A slot at its rank ceiling (Tucker rank = mode size, or TT rank = product of
  its neighbours); the curvature term has no component there. At `d = 1` every slot is flat.
  [The exact Hessian](fitting_and_optimization.md#412-the-exact-hessian-and-the-trust-region)
- **forcing term** (`η`; `cg_forcing_power`, `switch_cg_forcing_power`). CG stops at relative residual
  `η = min(0.5, (‖g‖/‖g0‖)^power)`; the default power is 0.5, and 1.0 makes the exact Hessian's tail q-quadratic (the
  error squares each step). In switch mode `cg_forcing_power` is the Gauss-Newton phase's and
  `switch_cg_forcing_power` (default 1.0) the exact phase's.
  [Practical guidance](fitting_and_optimization.md#5-practical-guidance-from-the-field)
- **g0 reference** (`g0_reference`: `None`, `'zero'`, `'warm_start'`; `g0norm_newton`, `g0norm_cg`; also:
  Newton reference, `‖g0‖`). The gradient norm the relative stop and forcing term divide by. `None` is the geometry's
  own: `'zero'` on manifold geometries, `'warm_start'` on corewise ones. Explicit `g0norm_*` values win.
  [Practical guidance](fitting_and_optimization.md#5-practical-guidance-from-the-field)
- **Gauss-Newton model** (`hessian='gauss_newton'`; `gn_hessian`, `gn_quadratic`). `m(p) = c + ⟨g, p⟩ + ½⟨H p, p⟩`
  with `H = 𝒥ᵀω²𝒥: T → T*` (plus the regularizer's); exact on the tangent space, positive semidefinite.
  [The Gauss-Newton model](fitting_and_optimization.md#42-the-gauss-newton-model-is-exact-not-an-approximation)
- **Gauss-Newton view** (switch mode; `_gauss_newton_view`, the callback's `info.lm`). Each Gauss-Newton-phase point
  is built once, in exact mode; CG, the step control and the row use that build with its curvature dropped, so they are
  the pure Gauss-Newton run's.
  [The switch](fitting_and_optimization.md#414-starting-with-gauss-newton-and-switching-to-the-exact-hessian),
  [Model-level rules](contributor/curvature_internals.md#model-level-rules)
- **`gradient_descent`**. Steepest descent with a Cauchy initial step and an Armijo line search; eager only, the
  reference optimizer. [Drive a library optimizer](fitting_and_optimization.md#21-drive-a-library-optimizer-the-common-case)
- **`gtol_rel`** (also: relative stop). `newton_cg` and `gradient_descent` stop when `‖g‖ ≤ gtol_rel · ‖g0‖` (default
  `1e-8`); there is no `gtol`. [Practical guidance](fitting_and_optimization.md#5-practical-guidance-from-the-field)
- **history** (`stats['history']`, `NewtonInfo`). One record per Newton iteration: objective split, gradient norm,
  CG and step-control outcome, reference kinds, trust-region and curvature fields, and `hessian`, the model that solved
  the row's step. Switch mode adds five `switch_*` fields. `NewtonInfo.timing` is not a history field.
  [Drive a library optimizer](fitting_and_optimization.md#21-drive-a-library-optimizer-the-common-case)
- **ladder** (also: continuation ladder). The sequence of levels of one rank-continuation run.
  [Rank continuation](rank_continuation.md)
- **level** (also: rank level, continuation level). One fixed-rank fit within rank continuation, at one rank set.
  [Rank continuation](rank_continuation.md)
- **lift** (`L`; `tv_corewise_lift`, `LiftFactors`, `fv_lift_factors`; `lift_sigma_min`). Map gauged frame coordinates
  to raw core directions of the base point, `θ̂ = L v`, through damped pseudo-inverses; `lift_sigma_min` is the
  smallest singular value it inverts. [The exact Hessian](fitting_and_optimization.md#412-the-exact-hessian-and-the-trust-region)
- **local model** (`fitting.LocalModel`, `backend.optimization.fitting.LocalModel`; formerly `GaussNewtonModel`). The objective's
  model at a base point, over one geometry: value, gradient, Hessian actions and retraction, with the frame sweep
  computed once; it states the **Newton system**. Built by `local_model`. It has one Hessian, so `'switch'` is
  a `newton_cg` option only.
  [Build the local model](fitting_and_optimization.md#22-build-the-local-model-roll-your-own-optimizer)
- **`mc_sgd`** (also: Manifold Cauchy SGD, MC-SGD). Each step draws a minibatch, takes the Cauchy step along the
  gradient, and retracts; tuning-free (T4S §5.3.2). [Drive a library optimizer](fitting_and_optimization.md#21-drive-a-library-optimizer-the-common-case)
- **model errors** (`e_GN`, `e_N`; row fields `switch_e_gn`, `switch_e_n`; also: hit, miss). How far each quadratic
  model missed the actual change of the objective along the step `s`: `e_GN = |Δf − m_GN(s)|`, `e_N = |Δf − m_N(s)|`.
  A hit is `e_N < τ·e_GN` on a countable step.
  [The switch](fitting_and_optimization.md#414-starting-with-gauss-newton-and-switching-to-the-exact-hessian)
- **`newton_cg`** (also: inexact Riemannian Newton-CG). Each step builds the local model, solves the Newton system
  `Hp = −g` by CG on the sandwiched system `Π H Π p = −Π g` to the forcing tolerance, then a line
  search or trust region.
  `hessian=` picks Gauss-Newton (default), exact or the switch.
  [Drive a library optimizer](fitting_and_optimization.md#21-drive-a-library-optimizer-the-common-case)
- **Newton system** (`H p = −g`; `LocalModel.gradient`, `LocalModel.hvp`). With `J: T → Y*`, `M: Y* → Y` and the
  residual `r`: `H = Jᵀ M J: T → T*`, symmetric, and `g = Jᵀ M r ∈ T*`. The gradient and the Hessian products are
  covectors; the local model applies no Riesz map, the solver does.
  [The Newton system](contributor/fitting_internals.md#the-newton-system-and-its-solver)
- **oversampled ranks** (`oversampled_ranks`; also: working ranks). The ranks plus `p` on every Tucker rank and
  interior bond, made structurally minimal and never below the input: the alignment's ranks before truncation.
  [The schedule](aligned_augmented_frame.md#the-schedule)
- **phase timing** (`newton_cg(timing=True)`; `PhaseSeconds`, `NewtonTiming`, `stats['timing']`; also: phase, window,
  one-offs, compile wait, compile column). Splits each row's `wall_time` window into phases (the model build's parts,
  the gradient, the reference, CG, the step's forms, the trials, the tracking product, the remainder), with jax's
  compile wait beside each, plus the run's one-offs. Changes no number; on jax its waits serialize the run.
  [Timing a Newton run](fitting_and_optimization.md#413-timing-a-newton-run)
- **preconditioner**. A map `T* → T` that conjugate gradients applies to its residual covector each iteration.
  Newton-CG takes none: it runs plain CG on the sandwiched system `Π H Π p = −Π g`, which in exact arithmetic is CG
  preconditioned by the **Riesz map** `Π`. Not a **precondition** (a property an input must have).
  [The Newton system](contributor/fitting_internals.md#the-newton-system-and-its-solver)
- **rank continuation**. Fit at small ranks, grow the ranks, re-fit warm-started, and stop when more rank stops
  helping. The library proposes the ranks; the user drives the loop. [Rank continuation](rank_continuation.md)
- **rounding gate** (switch mode). A tracked step counts only if the larger model error, `max(e_GN, e_N)`, is above a
  hundred times the trust region's `objective_floor` threshold; both at the floor resets the count, and `e_N` at the
  floor with `e_GN` above it is a hit. In float32 few steps pass, so enable jax x64.
  [The switch](fitting_and_optimization.md#414-starting-with-gauss-newton-and-switching-to-the-exact-hessian)
- **stacked point** (also: stacked optimization). A point with a frame stack `C`: the local model accepts it; the four
  optimizers raise `NotImplementedError`. [Stacked points](fitting_and_optimization.md#410-stacked-points-build-the-model-not-the-fit)
- **stats** (`newton_steps`, `newton_accepted`, `stop_reason`, `history`, `losses`; `hessian`, `switch_track`,
  `switched_at` in switch mode; `timing` with `timing=True`). The dict an
  optimizer returns. `newton_steps` counts CG solves, `newton_accepted` steps taken.
  [Drive a library optimizer](fitting_and_optimization.md#21-drive-a-library-optimizer-the-common-case)
- **step control** (`step_control`: `'line_search'`, `'trust_region'`). How a Newton step is accepted: Armijo
  backtracking (Gauss-Newton default) or a trust region (exact and switch default); either works with any Hessian.
  [The exact Hessian](fitting_and_optimization.md#412-the-exact-hessian-and-the-trust-region)
- **stop reason** (`'gradient'`, `'max_newton'`, `'line_search'`, `'objective_floor'`, `'trust_region_floor'`). Why
  `newton_cg` stopped. `'objective_floor'` is not a failure: the predicted change fell below the objective's
  floating-point resolution. [Drive a library optimizer](fitting_and_optimization.md#21-drive-a-library-optimizer-the-common-case)
- **switch** (`hessian='switch'`; `switch_tau` = `τ`, `switch_k` = `k`, `switch_cg_forcing_power`, `switch_track`; also:
  Gauss-Newton-to-exact switch). `newton_cg` starts in Gauss-Newton and moves to the exact Hessian for good after `k`
  consecutive hits, `e_N < τ·e_GN` (defaults 0.25 and 2). Each call starts afresh; trust region by default.
  [The switch](fitting_and_optimization.md#414-starting-with-gauss-newton-and-switching-to-the-exact-hessian)
- **`switched_at`** (`stats['switched_at']`; row field `switch_fired`). The index of the first history row whose
  model is exact: `len(history)` when the switch fired on the last row, `0` with `switch_k=0`, `None` if it never
  fired.
  [The switch](fitting_and_optimization.md#414-starting-with-gauss-newton-and-switching-to-the-exact-hessian)
- **tied lift** (`fv_tied_lift_factors`). The lift on a shared point: each group's coordinates lift to one raw factor
  direction; a per-mode lift is not a tied direction. [Optimizing over shared factors](sharing.md#optimizing-over-shared-factors)
- **tracking product** (`switch_pKp`; `switch_track`: `'countable'` (default), `'all'`). The one curvature product per
  tracked Gauss-Newton-phase step, `⟨p, Lᵀ K_N L p⟩`, that gives the exact model's prediction `m_N`; reported apart from
  the row's `pHp`. Its seconds are the `tracking` phase.
  [The switch](fitting_and_optimization.md#414-starting-with-gauss-newton-and-switching-to-the-exact-hessian)
- **trust region** (Steihaug–Toint CG; `tr_radius0` = `Δ0`; ratio `ρ`). CG inside `‖p‖ ≤ Δ`, then one trial
  retraction accepted iff `ρ = Δf / (⟨g, p⟩ + ½⟨Hp, p⟩) > 0.1`; `Δ0` defaults to 1.1 times the Gauss-Newton
  Cauchy length.
  [The exact Hessian](fitting_and_optimization.md#412-the-exact-hessian-and-the-trust-region)
- **uniform continuation**. Growing every Tucker rank and TT bond together; the baseline the condition-number scheme
  improves on. Unrelated to the uniform layer. [Why not grow every rank together?](rank_continuation.md#why-not-just-grow-every-rank-together)
- **useless-rank removal**. Make proposed ranks non-degenerate from shapes and ranks alone. (The *uniform bump*, a
  separate step, is the fallback growth when every edge is comparably conditioned.)
  [The idea](rank_continuation.md#the-idea-section-541)
- **verbose display** (`verbose=True`, `callback`, `make_newton_display`, `val_batch`). A per-iteration
  block with a per-`(mode, order)` relative-error table, train and validation; `callback(NewtonInfo)` replaces it.
  Switch mode adds the `sw` segment (`e_N / e_GN`, the count, `⇒ exact`); `timing=True` a `time` line per row and a
  closing table.
  [Drive a library optimizer](fitting_and_optimization.md#21-drive-a-library-optimizer-the-common-case)
- **warm start** (also: zero-padded start, padded restart, continuation restart, zero-padded rank increase). Starting
  a level from the previous level's point zero-padded to the new ranks by `resize`: the same tensor, numerically rank
  deficient. (The `'warm_start'` g0 reference, `‖g(x0)‖`, is named after it.) [How to use it](rank_continuation.md#how-to-use-it)
- **`x0`** (also: initial guess, start point). The starting point; its class picks the layer, and the geometry must
  match. A zero start is fine on the manifold, not on `COREWISE`.
  [A zero start](fitting_and_optimization.md#411-a-zero-start-makes-the-ragged-and-uniform-layers-diverge)

## Conventions and testing

- **algebraic / analytic**. The reason a function needs a precondition. Algebraic: the function would make sense over
  any field (contraction, sums, duality) and asks only that shapes and spaces fit. Analytic: it needs an inner
  product, smoothness or convergence (the metric, the gauge, the manifold, optimization). The first two **tiers** of
  the library are algebraic, the outer three analytic. Not how the precondition is checked: see
  **precondition / caveat**. [The tiers of the library](tiers_and_preconditions.md)
- **`aux_data`** (also: static structure; vs pytree leaf). The static part of a jax pytree, part of the jit cache key:
  masks, geometries, kinds. Leaves are traced data: cores, sweeps, samples, a tangent's frame.
  [jax pytrees and `vmap`](batching_and_stacking.md#7-jax-pytrees-and-vmap--how-batching-meets-autodiff)
- **backend** (`t3toolbox.backend.*`). Stateless functions on raw `.data` tuples (plus classes that only bind
  parameters), imported by submodule and never re-exported; a first-class surface that can do everything the
  frontend does. [Naming conventions](naming_conventions.md#the-two-layers)
- **backend razor** (also: the razor). Put logic in the backend when it is nontrivial and easy to get wrong, judged
  from a user who works only on raw `.data`; trivial logic may stay in the frontend.
  [Backend-first](contributor/fitting_internals.md#backend-first-the-razor)
- **backend rule** (also: plain data, basic types; parameters are fields, behaviour is methods). Backend functions
  implement the math on plain data; backend classes only bind parameters and name roles, and every line of math in a
  method is also a standalone function. [The mathematics stays reachable](contributor/parameters_not_closures.md#the-mathematics-stays-reachable)
- **body-local suffix** (`mu_WCa`, `C_aib`). A local variable's name ends in its axis layout: capitals for groups,
  lowercase for single axes, a leading `d` for the supercore or derivative axis.
  [Shape-notation legend](batching_and_stacking.md#shape-notation-legend-how-to-read-the-shapes-in-the-code)
- **capability-honest tails** (`ut3_full_sum`, `ut3_norm_orthogonalized`). A uniform twin keeps a different name when
  it supports less than the ragged one. [Semantic markers](naming_conventions.md#semantic-markers-load-bearing--you-can-trust-them)
- **checker** (`is_*` / `has_*`; backend `<family>_<subject>_<predicate>`; paired `_residual`). A non-enforcing
  predicate returning a verdict per stack element; safe mode raises at the call site that uses it.
  [Semantic markers](naming_conventions.md#semantic-markers-load-bearing--you-can-trust-them)
- **`contract`** (`backend.base.contractions.contract`; also: grouped einsum, grouped contraction, `len_<G>=`). An einsum
  whose uppercase letters each stand for a group of zero or more axes, solved from the operand shapes; `len_<G>=`
  pins a split the string cannot. No reshape ever happens. [Grouped contractions](grouped_contractions.md)
- **converters** (`from_t3`, `to_t3`, `to_ut3`, `from_t3frame`, `to_t3tangent`, …). On uniform classes `t3`
  names the ragged layer and `ut3` the same layer; on ragged classes `from_t3`/`to_t3` are same-layer.
  [Converters](naming_conventions.md#converters-encode-the-operand-type)
- **corewise** (marker; `COREWISE`, `corewise_dot`, `sum_stack_corewise`). Coordinate-space math on the core arrays,
  never Hilbert–Schmidt. `corewise_dot`/`corewise_norm` collapse every axis, stacks included.
  [Semantic markers](naming_conventions.md#semantic-markers-load-bearing--you-can-trust-them)
- **`.data`** (also: raw tuple). The raw tuple a frontend object wraps: a T3's `(tucker_cores, tt_cores)`; a frame's
  `(down, up, left, right)`; a base point's `(frame.data, centers)`; a tangent's or cotangent's
  `(frame.data, coordinates)`, with coordinates `(tucker_coordinates, tt_coordinates)`. Uniform: a T3's and a frame's
  `(supercores…, shape, masks)`; coordinates and centers are a bare pair of supercores, read through the frame's masks.
  [Naming conventions](naming_conventions.md#parameter-names)
- **dispatch** (`get_backend` → `xnp`, `xmap`, `xscan`; `tree_contains_jax`; also: inferred dispatch). numpy vs jax
  is inferred from the input arrays at the lowest level, and ragged vs uniform from the operand types; no `use_jax`
  on operations. [NumPy and JAX](user_guide.rst)
- **dispatch test** (`tests/test_dispatch.py`; dispatch rows). Numerical tests run on numpy only; this file jit-compiles
  each public op (a stray `np.*` on a tracer raises) and checks compile counts. [numpy and jax](contributor/test_guidelines.md#numpy-and-jax)
- **doctest** (also: reproducible example). Docstring and doc-page examples are run in CI, so they must reproduce
  exactly; they teach, coverage belongs in `tests/`. [Doctest style](contributor/doctest_style.md)
- **eager jax**. Running jax operations outside `jit`: each new structure compiles op by op, slowly and with many
  memory mappings. With jax inputs, pass `use_jit=True`. [Jit or eager](aligned_augmented_frame.md#jit-or-eager)
- **equality is explicit** (`allclose`, `corewise_equal`; `ExplicitEquality`). `==` raises on the runtime classes;
  `allclose` compares what objects represent, per stack element; `corewise_equal` compares stored bits (a uniform
  object's on its real slots).
  [Equality is explicit](numerical_contracts.md#equality-is-explicit)
- **exact output-mask assertion / junk-padded inputs** (also: tautology trap). The two uniform test tools: assert
  output masks against an independent derivation, and fill padding with large finite junk and require the same
  result. [Padding](contributor/test_guidelines.md#padding)
- **family prefix** (`t3_`, `ut3_`, `tv_`, `utv_`, `fv_`, `ufv_`, `tt_`, `dense_`; brand names `t3svd`, `t3m`). The
  prefix naming a backend function's primary operand; `u` marks uniform-specific logic.
  [The family prefix grammar](naming_conventions.md#the-family-prefix-grammar)
- **frame-as-leaf**. A tangent's frame is a pytree leaf, not `aux_data`, so a new frame each Newton step does not
  recompile; the same-frame guard is numerical. [Batching and stacking §7](batching_and_stacking.md#7-jax-pytrees-and-vmap--how-batching-meets-autodiff)
- **frontend** (`import t3toolbox`). Frozen dataclasses holding only the cores, whose methods delegate to the backend
  and re-wrap; they validate structure on construction. [Naming conventions](naming_conventions.md#the-two-layers)
- **`HISTORICAL`** (`tests/test_contractions_interpreter.py`). The frozen table giving, for every library `contract`
  string, which `len_*` supplement it requires; a new string must be added by hand.
  [The evidence structure](contributor/contractions_internals.md#9-the-evidence-structure-and-the-one-maintenance-duty)
- **HOST tag** (`tags='HOST int'`). A tag of a type pattern: the array must be host numpy, never jax or traced, because
  it is static structure. [The decode table](reading_signatures.md#the-decode-table)
- **import-graph test** (`tests/test_import_graph.py`). Checks that the backend import graph is acyclic and that
  `backend/optimization/optimizers.py` imports only `common`, `regularization` and `corewise`.
  [The augmented start](contributor/augmented_frame_internals.md#the-augmented-start-on-the-fitting-side)
- **intended asymmetries**. Places where the uniform layer deliberately offers less (no `to_vector`, no `rtol`/`atol`
  truncation, …); not TODOs. [Intended asymmetries](naming_conventions.md#intended-asymmetries-uniform-vs-ragged)
- **jax-absent policy** (`common.jax_or_warn`). A request for jax (`use_jax=True`, `to_jax`, `use_jit=True`) without
  jax installed runs on numpy and warns; it never raises. [jit composes](fitting_and_optimization.md#45-jit-composes-for-free-the-draw-stays-outside-the-compiled-kernel)
- **limitation**. A restriction that comes from the implementation and not from the mathematics (fitting at boundary
  size 1; no open right leg in the uniform `probe`). Not a **precondition**. [Limitations](tiers_and_preconditions.md#limitations)
- **mask-once** (also: mask on entry; re-mask on exit). Zero the padding once on entry, then run mask-free, since
  `0 × finite junk = 0`; re-mask after a step that writes into padding.
  [The mask-once mechanism](contributor/uniform_polymorphism.md#the-mask-once-mechanism-and-why-it-works)
- **mask-representation contract** (`prefix_mask`, `ValueHashedMasks`, `require_concrete_masks`). Every uniform mask is
  a concrete host array, value-hashed, with prefix as its canonical form. [Cataloged exceptions](naming_conventions.md#cataloged-exceptions-deliberate)
- **named contraction functions** (`WCa_Caib_WCi_to_WCb`, retired). The ~104 functions whose names spelled their
  subscripts, replaced in 2026.1.0 by `contract`. [Where it came from](grouped_contractions.md#5-where-it-came-from-motivation-in-brief)
- **numerical contracts**. The op-by-op statement of what each operation requires and guarantees, and what safe mode
  checks. [Numerical contracts](numerical_contracts.md)
- **options are not parameters**. A value that changes what is computed is structure in the compilation key (a hashed
  field of a geometry, the batch's kind and jet shape); one that changes only how a solver proceeds stays a keyword
  argument. [Where a value goes](contributor/parameters_not_closures.md#where-a-value-goes)
- **oracle sweeps** (`tests/test_oracle_sweep.py`, `tests/oracle_sweeps/`; `T3TOOLBOX_SLOW_TESTS=1`). Dense
  ground-truth checks of fitting and Hessian quantities across kinds, geometries and layers, in an always-on and a
  slow tier. [Tests](contributor/test_guidelines.md)
- **parameters are fields, not closures** (`ValueHashedFields`). Geometries and regularizers are frozen
  dataclasses whose parameters are fields, so they hash and compare by value as jit cache keys.
  [Parameters are fields](contributor/parameters_not_closures.md)
- **phantom rank**. A too-permissive mask that claims rank where the supercore is zero; dense comparisons pass, so only
  exact output-mask assertions catch it. [Padding](contributor/test_guidelines.md#padding)
- **polymorphic op** (also: the ragged name is the polymorphic name). A backend function that takes ragged or uniform
  operands under its unprefixed ragged name; ops returning a T3-like object get a `ut3_`/`utv_` twin instead.
  [Polymorphism](naming_conventions.md#polymorphism-two-patterns)
- **precondition / caveat**. A precondition is needed for a correct result; a caveat only governs what a result
  means and is never checked. A precondition read from the numbers (an orthonormal frame) is checked in safe mode;
  one read from shapes (a tensor's boundary legs of the sizes of the frame's) raises in every mode. An object has few properties; a
  function has preconditions. [The tiers of the library](tiers_and_preconditions.md)
- **safe mode / unsafe mode** (`t3toolbox.safe()`, `t3toolbox.unsafe()`, `SafetyTolerances`). An ambient setting;
  safe (the default) checks numerical preconditions and raises, unsafe and any jax trace skip them. The numbers are
  identical. [Numerical contracts](numerical_contracts.md)
- **scan-body principles**. Prefer module-level bodies for `xscan`/`xmap`/`xwhile`, deriving what they need from their
  arguments (or a memoized specialization); a value that changes between calls rides in the loop state, or a cached
  program silently reuses the old one. [The principles](contributor/scan_body_principles.md#the-principles)
- **seam**. A boundary where two parts of the library hand data across in a fixed form: the ragged/uniform seam
  (`t3_to_ut3`, `ut3_to_t3`), the split `precompute` → `*_from_sweep` seam, the optimizer seam (geometry members).
  [The augmented start](contributor/augmented_frame_internals.md#the-augmented-start-on-the-fitting-side)
- **semantic markers** (`corewise`, `numerically_`, `_trs`, `_hessian`, `_tangent`, `_from_sweep`, `lift`). Name parts
  that separate same-looking near-twins with different math; `corewise` and `numerically_` are rename-invariant.
  [Semantic markers](naming_conventions.md#semantic-markers-load-bearing--you-can-trust-them)
- **`Spec`** (`Annotated[NDArray, Spec(shape='C+(a,)')]`). What an argument is beyond its Python type (shape,
  lengths, space, tags), beside it in a signature; `match_types` reads it. [Reading signatures](reading_signatures.md)
- **stack matrix**. The standard parametrization of uniform tests: no stack, `C`, `K`, `K + C`, forced padding,
  multi-axis stacks, varying rank across `C`. [Stacks](contributor/test_guidelines.md#stacks)
- **structural vs numerical**. Structural problems (shapes, ranks, masks, options) always raise, in both modes and
  under jit; numerical preconditions are checked only in safe mode. [User guide](user_guide.rst)
- **T4S**. The paper Alger, Christierson, Chen & Ghattas (2026), "Tucker Tensor Train Taylor Series"
  (arXiv:2603.21141); citations use the arXiv numbering. T4S writes U, O, P, Q for our D, U, L, R; its δU is our V
  (`tucker_coordinates`), its δG our H (`tt_coordinates`). [arXiv](https://arxiv.org/abs/2603.21141)
- **tier**. One of the five steps in which the library adds mathematical structure: a network of arrays, linear
  spaces and their duals, the metric, the manifold, optimization. A function states the preconditions of its tier
  and no more. Not a **layer**, which is the ragged or the uniform representation.
  [The tiers of the library](tiers_and_preconditions.md)
- **twin** (uniform twin, backend twin, frontend twin, `_trs` / test twin, dotted twin). The same operation at another
  layer or level, or a reference implementation of it. [Naming conventions](naming_conventions.md)
- **`use_jax`**. The flag on pure constructors with no array input (`randn`, `zeros`, `ones`, `load` and backend
  twins), choosing the output type; operations infer instead. [NumPy and JAX](user_guide.rst)
- **`use_jit`**. Opt in to jit on `mc_sgd`, `adam`, `newton_cg` (CG and the other parts of a step) and the alignment
  loops: numpy inputs move to jax (float32 unless x64) and the result is jax-backed. Without jax it warns and runs eager.
  [jit composes](fitting_and_optimization.md#45-jit-composes-for-free-the-draw-stays-outside-the-compiled-kernel)
- **value-hashed** (`ValueHashedFields`, `ValueHashedMasks`; jit cache key). Hashing and equality by content, so a
  rebuilt but identical object is the same jit cache key and does not recompile.
  [Uniform jit recipe](uniform_backend_jit_recipe.md)

## Symbols

Uppercase `C`, `W`, `K` are reserved for the batch blocks in signatures and contraction strings, `P` for the
jet axes and `Q` for the dual-jet axes; lowercase letters are single axes. `J` is the Jacobian only. A frame's stores
are written `D`, `U`, `L`, `R` (down, up, left, right), with widths `nD` (the down store's: the Tucker factor's
rows), `nU` (the up store's: the up core's mode leg), `rL` and `rR`; a T3's own cores are `B` (Tucker) and `G` (TT).
Before 2026.5.0 the words up and down, and with them `nU` and `nD`, named the other store ([Four rank stores](frame_variations.md#four-rank-stores--and-why-excess-rank-is-inert)).
The letters below also carry other meanings on some pages.

| symbol | meanings, and the pages that use each |
|---|---|
| `C` | the frame stack (batching, every backend signature); the central core (`t3m_methods.md`); the binomial coefficient `C(t,r)` in `trs` (`naming_conventions.md`) |
| `N` | mode size `Ni` (user guide, ragged `shape`); the padded mode width (uniform pages and classes); the normal part `N` of a gradient (the exact-Hessian and padded-frame math notes); sample counts `N_X`, `N_P` (derivative examples) |
| `n` | Tucker rank `ni`; the padded Tucker width (uniform); the measurement count in `batch/n` (the `mc_sgd`/`adam` regularizer scaling) |
| `r` | TT rank `ri`; the padded TT width (uniform); the residual `r` (fitting pages) |
| `K` | the tangent stack (batching, naming conventions, signatures); the curvature operators `K_{Aᵀω²r}`, `K_{grad f}` (§4.12, `LocalModel` docstrings) and `K_N = K_{Aᵀω²r} − K_{grad f}` (§4.14). Before 2026.5.0 some pages also wrote `K` for the derivative order, now `order` |
| `W` | the probe stack (batching, signatures); a `T3Weights` variable (`weighting.md`); the Khatri–Rao factor `Wi` (`t3m_methods.md`); the up-matricization `Wi` (shared-factor math note) |
| `P` | the jets on the box `F` (Taylor coefficients, the product truncated to `F`): the ring, and its group of jet axes in contraction strings (`'PWCa,Caib,PWCi->PWCb'`) and shape families (`P + W + [K] + C`); `P*` its dual, in slot coordinates; `P_in,i` the input jets of mode `i`, on their own box `F_in,i` (written `P_in_i` in comments: `ww[i]` is in `P_in_i⊗V_i`); `index^d` the entries sample, `d` indices per sample, which stand for the basis vectors `e_index` and do not move with a change of coordinates. Also: the derivative direction (`pp`); a completion `P⁺` (`aligned_augmented_frame.md` movement, the padded-frame note); the tangent projector `P_X` / `P_F`; the core parameter space (`CorewiseGeometry`); T4S's left frame core, our `L` (see **T4S**; the paper ↔ code maps, `batching_and_stacking.md` §8 and `entries_apply_probe.md` §8, keep the paper's letters) |
| `Q` | the dual-jet group (dual jets held in the sampling engine's flipped form); reserved, in no string yet |
| `F` | the box `F = (n_1 + 1, ..., n_m + 1)` of a jet shape `order = (n_1, ..., n_m)`, the sizes of a full jet's axes; `F_in,i`, the jet sizes of the input jets `w[i]`, written `F_in[i]` in signatures (packed for the uniform layout, `F_in`: the largest `F_in[i]` on each axis); a frame in `P_F`, `T(F)`, `Π_{T(F)}` and the padded-frame note's edge frame `F_{x→t}` |
| `M` | the data metric `M: Y* → Y`, `diag(ω²)` in the misfit `½ <r, M r>`, the user's inner product on the data space; possibly a loss Hessian later; the manifold (**manifold**, `T_xM`), a collision accepted |
| `Y*`, `Y` | `Y*`: the measurements, the type of `z`, `y` and the residual `r` (the Jacobian maps `T → Y*`); `Y`: its predual, where `M` lands and the transposes start (`Jᵀ: Y → T*`). `*` is the algebraic dual throughout (`P*`, `V_i*`, `X*`, `T*`) |
| `L` | the left frame cores `Li` and the left store's letter (user guide, `frame_variations.md`, `update`); the lift `L` (§4.12, curvature pages) |
| `H` | the TT coordinates `Hi` (frame pages); the Hessian `H` (fitting pages); the centers `Hi = Li Ti` (`curvature_internals.md`, CHANGELOG 2026.3.0); `H_R`, the regularizer's Hessian |
| `S` | the sampling operator `S(x)` (fitting pages); the hint `S` (padded-frame note); the frame factors `Si` (`sharing.md`, `curvature_internals.md`); `S` in the T/S transforms (`curvature_internals.md`) |
| `D` | the down frame core `Di`, a Tucker factor, and the down store's letter (frame pages, diagrams, equations, `update`). Before 2026.5.0 `D` also stood for the derivative (now the upright `d`), the forward jet shift (now `sh`), the padded-frame messages (now `Ψ`) and, in the `T3Frame` docstring, the TT-shaped core (now `U`) |
| `U` | the up frame core `Ui`, TT-shaped, and the up store's letter (frame pages, diagrams, equations, `update`); the SVD factor in `UΣVᵀ`. Before 2026.5.0 `U` was the Tucker frame core and its `update` letter (now `D`), the reverse jet shift (now `shᵀ`) and the padded-frame note's edge frame (now `F_{x→t}`) |
| `κ` | the edge condition number `κi` and group `κ_g` (rank continuation, sharing); the display ratio `κ = pKp/(pHp − pKp)` (§4.12) |
| `ρ` | the regularizer `ρ(x)`; the trust-region ratio of actual to predicted change |
| `τ` | the continuation's threshold `tau` (grow an edge whose `κi` is a factor `tau` below the worst; rank continuation); the switch's hit threshold `τ = switch_tau` (§4.14); the tangent edge variables `τ`, `τ̃` (probing, the T4S paper ↔ code map) |
| `η`, `σ` | `η`: the central edge variable and the CG forcing term; `σ`: singular values, a tangent edge variable, and `lift_sigma_min` in the display |
| `Π` | the gauge projection on coordinates (`MANIFOLD.riesz`); `Π_{T(F)}`, the ambient projection onto a frame's tangent space (aligned-frame pages) |
| `Ψ` | the padded-frame messages and products (`Ψ_{a→b}` in the padded-frame note, `Ψ` in `contributor/augmented_frame_internals.md`, `Psi` in code), beside the note's edge frame `F_{x→t}`; before 2026.5.0 written `D` |
| `X`, `x` | the T3 iterate; the sample location of a derivative measurement (derivative examples, "probe vectors X" in derivative-model docstrings) |
| `T` | the frame factors `Ti` (exact-Hessian note); the tangent space `T(F)` (padded-frame pages); the represented tensor (shared-factor note) |
| `d` | the number of modes; the leading supercore axis (uniform layer); a leading `d` in a local name's suffix is the supercore or derivative axis; upright, the differential (`dΦ`, `d²Φ`: `curvature_internals.md`, the exact-Hessian and symmetric-probe notes), told apart from the mode count by context. Before 2026.5.0 the differential was `D` |
| `sh` | the jet shift: forward `(sh x)^(t) = t x^(t-1)` and its adjoint, reverse `(shᵀ x)^(s) = (s+1) x^(s+1)` (the exact-Hessian note's `\mathsf{sh}`); before 2026.5.0 written `D` and `U` |
| `m` | the number of jet variables, `len(order)` (the sampling engine, `jet_contract`); the maximum derivative order in `symmetric_probe_derivatives.tex` (the code's `order`); the cone merit `m_c`; the Gauss-Newton model `m(p)`; the switch's two models' predicted changes `m_GN(s)`, `m_N(s)` (§4.14) |
| `γ` | the minibatch scale: a draw of `b` of `n` samples returns it, `n / b`, and the optimizer fits `γ · misfit + ρ` on the drawn batch (`local_model`'s `misfit_scale`); not part of `M` |
| `ℓ` | `ℓ_j`, the scale of the jet variable `s_j` (`probe_rescale_direction`'s and `apply_rescale_direction`'s `length`: slot `k` multiplied by `ℓ_1^{k_1} ... ℓ_m^{k_m}`); not `λ`, the regularizer's strength |
| `ε` | the lift damping (`curvature_damping`); machine epsilon in the `objective_floor` test and the switch's rounding gate; `adam`'s `eps` |
| `[G]` | in a family of shapes, the group `G` is present only for some variables or settings (`P + W + [K] + C`: `K` only on what carries the stack of directions); every group may also be empty (zero axes) |
