# The aligned augmented frame

When rank continuation raises the ranks of a fitted point `x_old`, the next level starts Newton from `x0`: `x_old`
zero-padded to the new ranks. `x0` is the same tensor, but its orthonormal frame has to say something about the new
slots, and the Newton step from a frame depends on those new directions. This page is about choosing them well.

Two tools come out of it:

- **`fitting.augmented_start(geometry, batch, x_old, tucker_ranks, tt_ranks)`** builds `x0` as a base point
  whose new directions are *aligned* with the misfit gradient, instead of taking whatever `x0`'s own orthogonalization
  produces; `newton_cg(..., start_base_point=start)` starts there;
- the same from the zero tensor gives a frame on which the gradient norm at the zero tensor is a reference `‖g₀‖` for
  the relative stopping test, passed as `newton_cg(..., g0norm_newton=...)` (the cone reference, below).

The frame functions behind them are public: `T3BasePoint.augmented` / `UT3BasePoint.augmented` (the hint-free start),
`fv_aligned_augmented_frame` / `ufv_aligned_augmented_frame` (the alignment with any hint, a frame in and a frame out),
`UT3Tangent.align_augmented` (one pass, on the uniform layer), and `T3BasePoint.at_augmented_frame` /
`UT3BasePoint.at_augmented_frame` (a point at an augmented frame of its own, its centers zero-padded).

## The augmented frame

A frame has four **stores**: the families of frame cores (down, up, left, right), each named for the side of its
edges that its cores occupy and each one rank axis per mode or bond (see
[Four rank stores](frame_variations.md#four-rank-stores--and-why-excess-rank-is-inert)). At a rank
increase every store gains slots. An **augmented frame** keeps `x_old`'s own orthonormal frame in the leading slots of every
store and fills the new slots with an orthonormal completion. Whatever the completion, the frame represents `x0`.
The end cores `left[d-1]` and `right[0]` gain no slot on their outer legs if the boundary legs have size 1, except from the zero tensor, whose frame
has none there. These functions of the frontend have that as a limitation. The ragged functions of the backend do not: a frame can be a piece of a longer chain, and they
return the matrices that connect the new frame to the rest of it
([`fv_aligned_augmented_frame`](#t3toolbox.backend.algebra.augmented_frames.fv_aligned_augmented_frame), "The environment").

**The hint-free start** (`T3BasePoint.augmented`, `augmented_start(..., max_passes=0)`) fills the new slots by a
data-independent convention. In every store, new slot `s` is seeded by row `s` of a keyed Gaussian stream, and the
seeds are completed against the old block by a sign-fixed QR. It is cheap and isotropic (a random subspace of the old
block's complement) and well conditioned. Because it is slot-indexed, successive starts never reuse a seed.

## The alignment

`fv_aligned_augmented_frame(old_frame, tucker_ranks, tt_ranks, hint, project)` refines the start toward a **hint**: a
tensor whose projection onto the frame's tangent space should be large, given through `project(frame, hint)`, a
tangent at each frame the loop visits (`MANIFOLD.project_ambient` for a T3 or a dense hint). `old_frame` is the frame
of the old point (`MANIFOLD.base_point(x_old).frame`), whose ranks need not be minimal; the target's must be at least those.
`old_frame` may also be the frame of no T3, with left and right ranks that differ, or up and down ranks. The target is then at
least its ranks store by store: each rank of the frame of a T3 of the target ranks is at least the old one there. It is a
limitation that its boundary legs have size 1. Target ranks that no manifold has are lowered to
the nearest, with a warning, but not below the old point's. For `augmented_start` the hint is the misfit gradient.

**The old frame need not be orthonormal.** The loop first makes it so
(`T3Frame.orthonormalized`; in `t3toolbox.uniform`, `frame_orthonormalized`, and `tangent_orthonormalized` for the single pass). The frame they return is orthonormal, and **the space of the old frame is contained in its
space**: every tangent at the old frame is a tangent at the new one ([the space of a frame](tangent_space_dimension.md)).
If the old frame is orthonormal it stands in the leading slots as it is, up to rounding. Under `sharing`, its down cores
must be equal within each group (checked in safe mode). `ufv_aligned_augmented_frame` and `UT3Tangent.align_augmented`,
and the uniform functions of the backend, do none of this: they need an orthonormal and tied old frame, and do not check it.

The loop takes no stack: align the elements one at a time. The ragged loop of the backend takes one, and goes on until every element has settled.

**The method is a fixed-point iteration on projections.** Each pass projects the hint onto the current frame's tangent
space and, at every store, replaces the new slots by the leading new directions of that projection's content there,
given the other stores' current completions. The old slots stay fixed.

**What the fixed point satisfies.** At a fixed point, every store's completion spans the leading new directions of its
own content, given the other stores' completions, so one more pass moves nothing. The completions are then a stationary
point of the captured hint energy `‖Π_{T(F)} hint‖²` (proved for matrices, measured on T3s) but generally not a maximum
of it: rotating one store's completion alone never lowers that energy and generically raises it at second order. In
measurements on small trees, they are a strict local maximum of the cone merit, one of many. Updating any single store
alone moves nothing either. The cone merit is the share of the
hint's normal part that the new directions represent on one side of every edge; its best value does not depend on which
side.

**What it does not guarantee.** In the measurements the merit has many strict local maxima. An excursion of the hint
across several edges is captured only if every edge it crosses is aligned with it, so a configuration that ignores it
cannot see it at second order. The maximum reached depends on the start and the schedule; oversampling usually helps,
because wider completions see those excursions through each edge. Where the hint has no information at an edge, the
remaining directions there are an arbitrary valid completion.

### The schedule

A pass updates the down and left stores, `('D', 'L')`, or the up and right ones, `('U', 'R')`, and the other colour is transported: it stays as near to what it was as the new
vectors let it. The two take turns, because a simultaneous update of all stores can cycle with period 2. One pass, the cut, updates all. `tol` (default 0.05) bounds the
movement below which a pass counts as settled. A NaN movement never does.

**On the ragged layer** (`tangent_vectors.fv_aligned_augmented_frame`):

1. **Oversampled passes**, by turns, at the target ranks plus `oversampling` (default 5), or as many as the mode sizes allow. They end after `oversampled_passes` (default 8), or when two in
   a row have settled.
2. **The cut**: one pass of all stores to the target ranks.
3. **Passes at the target ranks**, by turns, until two in a row have settled, or there are `max_passes` in all (default 9, so none).

On small random problems, aligning at the larger ranks throughout and cutting last captured more of the hint than cutting early, and passes after the cut captured less again. A `max_passes`
that leaves no pass for the cut raises `ValueError`.

**On the uniform layer** (`ufv_aligned_augmented_frame`, and `aligned_augmented_frame` of `t3toolbox.uniform`):

1. **Oversampled passes** of all stores (`oversampling`, default 5; `oversampled_passes`, default 2). They are skipped when those wider ranks give the target's stores.
2. **One truncating pass** to the target ranks.
3. **Two-colour pairs** (`alternate=True`, the default): a `('D', 'L')` pass, then a `('U', 'R')` pass. `alternate=False` runs simultaneous passes.
4. **The stop:** after a pair whose two movements are both below `tol`; the truncating pass does not
   stop the loop then. With `alternate=False` the loop stops after any pass below `tol`, from the truncating one on.
   `max_passes` (default 10) caps all passes, the truncating one
   included. An odd remainder runs one final `('D', 'L')` pass. With the defaults: 2 oversampled, 1 truncating, 3
   pairs and a final `('D', 'L')`.

`fitting.augmented_start` has the options and defaults of the uniform layer (2 oversampled passes, 10 in all) on both. On the ragged layer they run the ragged schedule, where `alternate=False`
raises `ValueError`.

The **movement** of a pass is how far the new directions turned: the largest, over the stores, of
`‖g_old − P⁺P⁺ᵀ g_old‖_F`. It is 0 at a fixed point.

**Zero passes** (`max_passes=0`) return the hint-free start: no projection is computed, and of the options only the seed is used.

When the target ranks add nothing to `x_old`'s structure, the frame is `x_old`'s and no pass runs.

### Continuing a fit at higher ranks

A continuation is two calls: the augmented start, then Newton from it.

```python
start, movements, seconds = fitting.augmented_start(MANIFOLD, batch, x_old, tucker_ranks, tt_ranks)
x, stats = optimizers.newton_cg(MANIFOLD, batch, start.to_t3(), start_base_point=start)
```

- `augmented_start` aligns with the misfit gradient on `batch`, evaluated at each pass's own frame (the old point's
  centers padded there). It takes the alignment's options (`oversampling`, `max_passes`, `tol`, ...) and `use_jit`.
  It returns `x_old` at the target ranks as a `T3BasePoint` (a `UT3BasePoint` on the uniform layer, whose point is
  `start.to_ut3()`), the movement of each pass, and the seconds of the whole call. The movements and the seconds are
  there to tune the alignment against the fit (`tol`, `max_passes`) or to decide to go without it.
- `x_old` is reduced to minimal ranks first; on a shared geometry its factors must be tied (safe mode). It takes no
  stack.
- `newton_cg(start_base_point=start)` checks the start structurally and, in safe mode, for orthonormality and for
  representing `x0`.
- The hint is the misfit gradient alone; the regularizer's gradient is left out. For the library's
  `IdentityRegularizer` this changes nothing: its gradient is a multiple of `x0`, which lies in every augmented frame's
  tangent space, and the step uses only the normal content.
- It needs a manifold geometry.

The same continuation with a hint of your own goes through the frame-level function: the old base point, its frame
aligned, and the old point at the new frame.

```python
old = MANIFOLD.base_point(x_old)
frame, movements = fv_aligned_augmented_frame(old.frame, tucker_ranks, tt_ranks, hint, MANIFOLD.project_ambient)
start = old.at_augmented_frame(frame)
x, stats = optimizers.newton_cg(MANIFOLD, batch, start.to_t3(), start_base_point=start)
```

`at_augmented_frame` needs a frame that holds the old point's frame in the leading slots of every store, as the
alignment's result does from the frame of the old point, if that is orthonormal. For a point at another frame, take
`old = old.orthonormalized()` first: the same point, at an orthonormal frame. `at_augmented_frame` checks what shapes say (a store
narrower than the old frame's raises `ValueError`), not the slots' numbers. On the uniform layer the frame function is
`ufv_aligned_augmented_frame`, which also takes the level's widths, and the legs of the old point, of the hint and of the frame must have
the same real slots ([Boundary legs](boundary_legs.md#where-two-legs-meet)).

**The cone reference.** The relative stop `‖g‖ ≤ gtol_rel·‖g₀‖` needs a scale. The default `'zero'` is the gradient
norm at the zero tensor on a fixed, data-independent frame, which can miss most of the gradient. The cone reference is
the gradient norm at the zero tensor on the frame aligned with that gradient: the augmented start from the zero tensor,
then the norm of the Riesz image of the gradient there. A relative tolerance near `gtol_rel=1e-4` is the natural scale
with it.

```python
zero = TuckerTensorTrain.zeros(x0.shape, (0,) * d, (1,) + (0,) * (d - 1) + (1,))
start0, _, _ = fitting.augmented_start(MANIFOLD, batch, zero, tucker_ranks, tt_ranks)
model = fitting.local_model(MANIFOLD, batch, start0.to_t3(), base_point=start0)
g0 = float(MANIFOLD.norm(MANIFOLD.riesz(model.gradient)))
x, stats = optimizers.newton_cg(MANIFOLD, batch, start.to_t3(), start_base_point=start, g0norm_newton=g0)
```

`gradient_descent(..., g0norm=g0)` takes the same number.

On the uniform layer the zero tensor is `UniformTuckerTensorTrain.from_t3(zero, N=..., n=..., r=...)`, at the batch's `N`
and padded widths `n`, `r` with room for the target ranks, and its point `start0.to_ut3()`. `max_passes=0` there gives
the zero tensor's hint-free start, which on the uniform layer is the frame of the `'zero'` reference: fitting takes one
frame at the zero tensor, the canonical zero-point frame. On the ragged layer the two are still different frames, so the
two references differ there.

### The zero point

A **structurally zero** `x_old` -- any Tucker rank or interior TT rank 0, e.g.
`TuckerTensorTrain.zeros(shape, (0,)*d, (1,)+(0,)*(d-1)+(1,))` -- is the zero tensor. Its frame is empty (no old
slots), and every completion is the convention's. On the uniform layer the alignment starts from the canonical zero-point
frame of the ranks it works at (Haar-random Tucker factors from the fixed seed, identity-prefix TT cores), the one that the
`'zero'` reference is measured on; on the ragged layer it starts from the seeded completions of the empty frame.

## Representation dependence

The hint-free start is a function of `x_old`'s frame **as represented**. Its seeds are read in the old frame's bases,
and Gaussian seeds do not flip with a slot's sign. Two representations of the same frame -- different bases at a
singular-value tie (a `t3svd` output, a `share()`d point), or a flipped slot sign, which an unfixed LAPACK SVD chooses
freely -- give different, equally valid starts. In practice:

- the ragged and the uniform starts of the same point differ: the two layers' orthogonalizations pick different
  slot signs. Measured span distances were 0.95 to 1.00 on generic points, `t3svd` outputs and shared points alike;
- a hint-free start can differ across BLAS builds;
- **the aligned frame does not depend on the representation**, up to `tol`. From those starts, the two layers' loops
  ended within 7e-4 to 3e-2 of each other at the default `tol`, with the same pass counts, and within 8e-13 to 6e-11
  at `tol=1e-10`, with pass counts within 2 (d = 4, nine cases).

Compare aligned frames across layers or machines, not hint-free starts. Tucker completions are seeded in physical
rows, which have no sign gauge.

## The uniform layer

The uniform loop works internally in **block layout**: every rank slot is `[old block | new block]`, each padded to
one width with its own mask. The old block is `x_old`'s frame as its masks give it (gappy masks are fine); the split
`(Na, Rb)` is the old block's Tucker and bond widths. `UT3BasePoint.augmented` returns this layout and the split, which
`UT3Tangent.align_augmented` takes.

The widths never depend on the ranks; the ranks are in the masks. A new block is as wide as the old one, unless
`tucker_block=` (down and up slots) or `tt_block=` (left and right slots) gives another width, and a rank increase that
does not fit raises `ValueError`. A pass keeps the widths, truncating or not. The loop's new blocks are as wide as the level plus
`oversampling`, so every target that fits the level fits them.

`ufv_aligned_augmented_frame` returns the frame **compacted** to the level's widths (`level_widths`): real slots first
(those of the boundary legs stay where they are), with the prefix masks of the frame `ut3_orthogonal_representations` gives a point padded to that level. Newton can
start from it without compiling anything new. A uniform T3 `x` is at the level `ufv_frame_widths(x.N, x.n, x.r)`.

`augmented_start` uses the level of `x_old`, so the start has `x_old`'s padded widths. A target rank above them raises
`ValueError`; widen the old point first:

```python
ux_old = ux_old.widened(n=max(ux_old.n, *tucker_ranks), r=max(ux_old.r, *tt_ranks))
start, movements, seconds = fitting.augmented_start(MANIFOLD, packed_batch, ux_old, tucker_ranks, tt_ranks)
```

Its movements are one per pass run, as on the ragged layer.

## Jit or eager

Nothing jits unless asked. `use_jit=True` on the loops, or on `augmented_start`, selects it:

- **ragged**: the host loop calls a memoized jitted step. A level compiles at most five step programs (the two
  colours at the larger ranks, the cut, and the two colours at the target ranks), a few seconds each at
  d = 4, and nothing recompiles across passes. The projection runs eagerly;
- **uniform**: the WHOLE loop -- every pass with its projection -- is one program, compiled once
  per structure: about 9 s at d = 6 and at d = 24 (first call), then 0.02–0.08 s. `tol` and the hint's arrays are
  traced, so new values do not recompile. Neither do new ranks at the same widths where the masks stand apart from the
  arrays (`t3toolbox.uniform`), and so are data. The random start is made on the host. A custom `project` must then be traceable and the same function object
  from call to call (module-level, or a bound method such as `MANIFOLD.project_ambient`). The library's projections
  and `augmented_start`'s misfit gradient are.

**Eager jax is expensive.** On jax arrays without `use_jit`, every new structure compiles its operations one by one.
The first eager step at d = 4 issued 932 compilations, about 22 s, and 0.16 s after that. Each eager alignment at a new
structure also adds 8,000–9,500 process memory mappings, one per compiled executable section. An eager-jax rank
continuation that aligns at every level can therefore pass Linux's `vm.max_map_count` (65,530) after about seven
levels and abort with `LLVM ERROR: Unable to allocate section memory!`. **With jax inputs, pass `use_jit=True`.** The
loops do not warn. numpy inputs need nothing; they are fast and eager.

**Timing.** `augmented_start` returns the seconds of the whole call, from its start to a synchronized end (so on jax it
is the work, not its dispatch). The passes are not clocked one by one.

## What the measurements showed

**The shipped code on full rank-continuation ladders** (A100, exact Hessian, `gtol_rel=1e-3`, the Darcy ladder of
the downstream T3Polynomial project, 2026-11-10). On 10 points × 100 directions (six levels), the Newton totals were
254 for the library's own start frame with the `'zero'` reference, 119 with the cone reference, 110 for the
hint-free augmented start with the cone reference and 115 for the aligned start with it; CG totals 10,175 / 2,610 / 2,576
/ 1,839. The reference, not the start, halves Newton: the cone reference was 20–100× larger than `'zero'` there, so
the same `gtol_rel` stops at a larger `‖g‖`, with best test errors within 4 % (p50 0.0607–0.0631). With the cone
reference, the aligned start took about
30 % fewer CG iterations than either other start, mostly at levels 3–5. At 20 points × 1000 directions (eleven
levels, the same reference), the aligned start took 166 Newton / 4,130 CG against the hint-free start's 191 / 4,719,
with identical test error; a library-start run from 2026-11-01 (zero-type reference, another card) took 167 / 4,688.
**Every alignment stopped on the 10-pass cap, never on `tol=0.05`** (last movements 0.27–0.43): in practice
`max_passes` is the knob that sets the alignment's cost.

**Earlier, from a laptop Darcy ladder** (exact Hessian, the same absolute stop for every start, two start seeds; the
prototype, with an earlier hint-free convention):

- **A generic hint-free start roughly halves the Newton count at level 2.** The hint-free start and every aligned start
  with oversampling cut the library augmented frame's 49 Newton iterations to 21–33.
- **Its Newton value appears with rank.** At levels 1–2 it did not reduce Newton counts beyond the seed spread. At the
  higher-rank level 11 → 16, the aligned start with 10 or more passes cut Newton iterations by about 40 % and CG
  iterations by about 2.4×; 4 passes did not.
- **It is cheap**: under 10 % of a gradient per pass (45 ms against a 1.1 s gradient at 11 → 16).

**The alignment captures far more of the gradient.** Re-recorded with the shipped code, the fraction
`‖P_F ∇f‖ / ‖∇f‖` at levels 1 → 6 / 6 → 11 / 11 → 16 was 0.06–0.07 / 0.09 / 0.09 for the hint-free start and
0.45–0.46 / 0.35 / 0.26 for the default alignment: 3–8× more.

The mathematics, with the algorithms as implemented, is written up in the math note `docs/padded_frame_cone.pdf`
(source `docs/padded_frame_cone.tex`).
