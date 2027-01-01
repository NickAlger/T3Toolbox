# Padded and aligned frames: internals

For someone changing `backend/algebra/augmented_frames.py`, `backend/algebra/uniform_augmented_frames.py` or the
augmented start that uses them. The user-facing story is [`../aligned_augmented_frame.md`](../aligned_augmented_frame.md);
the mathematics, with proofs and measurements, is the note [`../padded_frame_cone.tex`](../padded_frame_cone.tex)
(+pdf).

| If you are changing | Read |
|---|---|
| the alignment step, ragged | [The step as message passing](#the-step-as-message-passing) |
| the uniform step or the compaction | [The uniform layer: block layout](#the-uniform-layer-block-layout) |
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

The end cores `left[d-1]` and `right[0]` face no edge of the tree: their outer legs are boundary legs. An augmented frame has the old frame in the leading slots of each store (the **old block**) and the
completion in the trailing ones (the **new block**).

An alignment step replaces every completion by the leading new directions of a tangent vector's normal content
at that edge, with the old block pinned. It does this without ever forming the doubled-rank tangent, in two
message-passing stages. The two layers compute the same and are written differently. **On the ragged layer** (`augmented_frames._align_step`) the docstrings of the bodies have the tensor
network diagram of every term, in the letters of their contraction strings:

1. **The far sides** (`_far_side_of_up`, `_far_side_of_left`, `_far_side_of_right`, `_far_side_of_down`): what the tangent has on the other side of each edge, as two small matrices.
2. **The new vectors** (`_align_down_core`, `_align_left_core`, `_align_right_core`, `_align_up_core`).

`_far_side_of_left` and `_align_left_core` are the bodies; those of the other edges out of a core call them with the legs of the cores exchanged. An edge whose far side is the environment alone,
with a leg that did not grow, has no content, and its vectors are transported. So nothing is said of end cores apart from the others.

**On the uniform layer** (`uniform_augmented_frames.utv_align_augmented_frame`; the bodies named here are in that module):

1. **Far-side messages, at the old frames** (`_u_up_messages`, `_left_message_step`, `_right_message_step`,
   `_u_down_messages`). On each directed edge `a → b`, `Φ = Pᵀ Z_far F′` (what the far side sends through the old far
   frame) and `Ξ`, a square root of the rest (`_root`, from a thin SVD; only `ΞΞᵀ` is used). The order is the up
   store's edges (`c_i → l_i`), the left messages from the far end, the right messages from the near end, then the
   down store's edges (`l_i → c_i`).
2. **New completions, in message order.** At
   `a → b`, `a`'s incoming slots are first re-expressed in their new coordinates (`_new_coordinates`: the old block
   kept, the completion block multiplied by `o = P⁺ᵀP`). Then
   `Y = [g_old Φ_P + g_new | g_old Ξ]` (`_edge_content`), and the new completion `P⁺` is the leading directions of
   `(I − ĀĀᵀ)Y`, completed against `Ā`. The edge emits `o` and
   `Ψ = [Ā | P⁺]ᵀ g_new` for the edges after it, and its movement `‖g_old − P⁺o‖_F`.

   An end core is the old one there, zero-padded, or from the zero tensor the unit core with a one in the first entry (`_end_core`).

`Y` is the edge's normal content exactly (the note's `Y = Q(LJ)Θᵀ` identity), so nothing wider than `old + 2k` is
factorized. The messages past the chain's ends are zero-size arrays, so every core runs the same body, and the
sweeps are scans with module-level bodies ([`scan_body_principles.md`](scan_body_principles.md)).

**Sharing.** A sharing group has one Tucker factor. Its down store's edge (`l_i → c_i`) stacks the members' contents
side by side in one `Y`, so the group gets one completion.

**Store transport.** A store not in `update` gets `Y = g_old`: its old completion re-expressed
in the new candidate space (not vector transport, `MANIFOLD.transport`). Two-colour passes
(`('D', 'L')`, then `('U', 'R')`) are alternating (Gauss–Seidel) updates of the two colours,
with a projection in between. A pass should not both transport and truncate: a transported store
can lose directions arbitrarily in a truncated neighbour's coordinates. The uniform step raises then; of the ragged one it is the caller's part, and the loop's cut updates every store.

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

## The uniform layer: block layout

Every rank slot of a uniform augmented frame is `[old block | new block]`, each padded to one width with its own mask. The
only positional fact is the static split `(Na, Rb)`, the old block's Tucker and bond widths. The old block is the old
frame's supercores as given, with whatever gappy mask pattern they have; junk is zeroed once, at entry, and nothing
assumes the junk comes last on input.

The widths `(Ka, Kb)` of the new blocks are static integers the caller gives, never the largest count of a mask, so every shape
of the start, the passes and the loop is a function of the input's widths and of integers. The loop's new blocks are
`max(WD, WU) + oversampling` (at most `N`) and `max(WL, WR) + oversampling`: an oversampled rank is at most the target's
plus `oversampling`, and the target fits the level. The passes after the truncation stay at that width.

- **The empty frame** (`fv_empty_frame` / `ufv_empty_frame`, `Na = 0`, `Rb = 1`) is the orthogonal representation
  of the rank-0 T3: zero-width rank axes except the boundary bonds. A uniform one of a given zero tensor has its end masks (`legs=`), and
  `Rb` is the width of those masks (a width is never read from a mask's values). The zero point then needs no special case: every
  slot is a completion, and the zero tensor and a structurally zero old point run the same code.
- **The edge** (`_u_edge`, `_pad_safe_basis`) is the ragged edge's `pinned_leading_columns` in padded form: one
  `linalg.pad_safe_svd` of `[Ā | Y⊥/(4‖Y⊥‖_F)]`. The pins have singular value 1, and the scaled content's are at
  most 1/4, so the pins lead. A host one-hot (`_selection`) then picks the `k⁺` triplets after the pin count. Every
  count comes from the masks. No rank is decided from content: degenerate content is completed by `pad_safe_svd`.
- **The compaction** (`ufv_compact_frame`) gathers the real slots first at a level's widths, with prefix masks. The tensor's legs
  `left[0]` and `right[d]` keep their slots; the end cores' outer legs `left[d]` and `right[0]` are gathered like the other edges (from the
  zero tensor their real slot is in the new block). The
  loop's output then has the structure that `ut3_orthogonal_representations` gives a point padded to that level, so
  Newton reuses its compiled programs. If the level is wider than the input frame, the frame is zero-padded first.

## The start: the pad-safe pinned completion, and why a QR

The hint-free start completes each store's old block with Gaussian seeds: slot `s` gets row `s` of the keyed legacy
`RandomState([seed, store tag, key])` stream (tags down 0, up 1, left 2, right 3; the key is the mode, or a sharing group's first
mode). The rows are drawn on the host at the length of the store's ragged matricization or unfolding. The ragged
layer completes them with `linalg.pinned_completion`, the sign-fixed Householder QR of `[pins | seeds]` (`_haar_pad`); there each element of a stack has rows of its own. The uniform
layer (`_seed_rows`) gives the elements of a stack the same rows, places them at the real rows (the flat slot order is the ragged row-major order) and calls
`linalg.pad_safe_pinned_completion`.

A QR, not an SVD, because the convention is defined by the seeds' order (Gram–Schmidt: column `j` is seed `j` made
orthonormal against the pins and the earlier seeds), and an SVD orders by singular value. The padded form gets the
ragged order from static host permutations built from the masks: real rows first; columns ordered as real pins, the
selected seeds in order, then the rest. The junk rows are zero and trail, so no reflector of a selected column
touches them, so no reflector mixes junk into the real rows.

The start is a function of the old frame's **representation**, slot signs included. A seed row is read in the
neighbours' slot coordinates, and a Gaussian row does not flip when a slot's sign does. The two layers'
orthogonalizations pick different signs and different bases at ties, so their starts differ (generically by about
1.0 in span). The aligned output is representation-independent to `tol`, so this does not matter downstream. The
tests compare the layers' starts per layer, each against its own old frame
(`tests/backend/test_uniform_augmented_frame.py`, `TestStartChains`).

## Jit: kernels, getters, and compile accounting

Nothing jits unless asked.

- **The kernels are jittable and module-level.** The ragged step is `_align_step` itself. The uniform step
  is `_utv_align_kernel(dynamic, skeleton, split, update)`; its host-side preparation (masks, row masks, pin counts,
  selections, group tables) goes into the `StaticSkeleton` through `partition_static`.
- **The memoized getters.** `common.jitted(fn, static_argnums)` is an `lru_cache` around `jax.jit`, so one wrapper per
  function persists across calls and its programs are reused.
  - **Ragged** (`fv_aligned_augmented_frame(use_jit=True)`): the host loop calls `jitted(_align_step,
    (3, …, 8))`, with the new ranks, `update` and `sharing` as statics. A level compiles at most five
    step programs: `('D', 'L')` and `('U', 'R')` at the larger ranks, the cut, and the two again at the target ranks. The projection runs eagerly between steps, and the start is made in numpy.
  - **Uniform** (`ufv_aligned_augmented_frame(use_jit=True)`): the whole loop is
    `jitted(_ufv_aligned_loop_kernel, (2, 3, 4, 5))`. The statics are the skeleton (structure and masks), `project`,
    the hashable `schedule` (working and target ranks, sharing, seed, `n_over`, `max_passes`, `alternate`, the new
    blocks' and the level's widths) and `use_jit`. The traced part is the old frame's and the hint's arrays, and `tol`. Inside: a `fori_loop`
    of oversampled passes, the truncating pass, a `while_loop` of `(('D', 'L'), ('U', 'R'))` pairs, a `cond` for the
    final `('D', 'L')`, and the compaction. One compile per structure; new values of `tol` or of the arrays do not
    recompile.
  - The loop bodies are bound with `functools.partial`; inside the one jit this is harmless (a body inside a jit is
    traced once per compile; [`scan_body_principles.md`](scan_body_principles.md)).
- **The record.** The jitted loop needs a static output shape, so inside it the uniform movements are a
  `(max_passes,)` record, NaN after the last pass; the loop also returns its pass count, and the function returns the
  record cut to it. A NaN movement compares false with `tol`, so it never stops the loop.
- **Stacks.** The uniform loop stops on a tolerance and takes no stack: each element of one would need its own pass
  count. The ragged one goes on until all elements have settled. The single pass and the hint-free start have no tolerance.
- **Eager jax.** Each op compiles on first use. The first eager ragged step at d = 4 issued 932 compilations. Each
  eager-jax alignment at a new structure adds 8,000–9,500 process memory mappings, and `vm.max_map_count` is
  65,530. The tests release them with `jax.clear_caches()` (`_release_jax_programs` in `tests/test_dispatch.py`).
  The loops do not warn; the user doc recommends `use_jit=True` for jax.

## The augmented start (on the fitting side)

The function that starts a fit at higher ranks builds a start from a point and a batch, and runs no optimizer, so it lives
in `backend/optimization/fitting.py`:
`augmented_start(batch, x_old, tucker_ranks, tt_ranks, sharing=, ...)`. It makes the old frame (the empty frame
when `x_old` is structurally zero, any Tucker or interior TT rank 0; else `t3_orthogonal_representations` or its
uniform twin), calls the layer's loop with the hint `(batch, old centers[, old masks])` and the projection
`_augmented_misfit_gradient(sharing, plan)`, and pads the old centers to the aligned frame. The projection pads the old
centers to each pass's frame (`fv_augmented_centers`, `ufv_augmented_centers`), makes one call of `fit_variables` wanting `g` at that
point, and takes its Riesz image by the manifold geometry at that frame (the ragged geometry with `sharing`; on the
uniform layer `from_frame` with the frame's own masks, since the loop's frames change ranks). It is memoized on
`sharing` and the plan, so the uniform whole-loop jit, which takes it as a static, sees one key per fit. On the uniform
layer the start is compacted to `ufv_frame_widths(N, n, r)`, the widths of `x_old`'s frame, which the target ranks must fit, so
`newton_cg(start_base_point=)` takes it for a point at `x_old`'s widths and the target ranks without a new structure.

`require_frame_structure(x_cores, frame)`, a geometry member, is the structural check for `local_model(base_point=)`
and `start_base_point`. It works from integers (the frame's core shapes against
`compute_orthogonal_representation_ranks` of `x`'s ranks, plus `C` and `N`) and from held masks (the uniform
coordinate masks), and never orthogonalizes `x`. Reading the structure from an orthogonalization would cost a sweep
and could decide ranks from content.

## Where the guarantees live

- `tests/backend/test_augmented_frame.py`: the ragged start, the step against its definition in dense vectors, and the loop's stages.
- `tests/backend/test_uniform_augmented_frame.py`: the uniform functions per element against ragged ones of the same schedule and random stream, which are kept for that in
  `tests/backend/_ragged_augmented_frames_before.py`, and the chains.
- `tests/backend/test_augmented_start.py`: `augmented_start` and the start it gives Newton.
- `tests/test_aligned_augmented_frame_frontend.py`: the frontend twins and the frontend `augmented_start`.
- `tests/test_dispatch.py`: dispatch rows for every public function, and the jit equivalence and compile counts.
