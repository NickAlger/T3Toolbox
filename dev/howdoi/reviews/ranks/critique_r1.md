# Critique, round 1: docs/howdoi/ranks.md

Guard: `check_howdoi.py docs/howdoi/ranks.md` prints "ok" on both exports (branch and main).

The writer asked first about the frame sections. They are mostly right, and their depth is right for this
task: they show what you call, what you get and how to check it, and they leave fitting to one pointer.
I tested the claims on inputs other than the page's: d = 3, 4, 5, a stack of 2, and seeds 0 to 3.

- The old frame sits bitwise in the leading slots of all four stores, at every core, when `x_old` has
  minimal ranks.
- The frame is orthogonal and its base point is `x_old` zero-padded.
- The tangent dimension equals `manifold_dim(x0.structure)`.
- The aligned frame captured 1.27 to 2.75 times the hint-free start's projection, over 12 cases.
- A frame converged at `tol=1e-10` moved less than 1e-10 on one more pass, in every case.

Two of the frame claims fail off the page's example (findings 1 and 2), and one of those fails silently.
Rank continuation during a fit stays out of scope, as it should. Shrinking ranks is linked to `rounding.md`
and not repeated there.

## Findings

1. **MUST FIX: `align_padded` with `x_old`'s own ranks gives a non-orthogonal frame and no error when
   `x_old` does not have minimal ranks.** The page teaches `v.align_padded(x.tucker_ranks, x.tt_ranks)`
   (line 343, and table 2 "One alignment pass"). `T3Frame.padded` first reduces `x_old` to minimal ranks,
   so the old block has the minimal ranks, not `x_old`'s. Run on both exports, seeds 0, 1 and 2:

   ```python
   x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 5, 1))   # not minimal: r[2] <= 2
   h = t3t.TuckerTensorTrain.randn((10, 11, 12), (4, 4, 4), (1, 4, 4, 1))
   F = t3t.T3Frame.padded(x, (4, 6, 3), (1, 4, 5, 1))
   v = t3m.MANIFOLD.project_ambient(F, h)
   v.align_padded(x.tucker_ranks, x.tt_ranks)[0].is_orthogonal()   # False, no error
   v.align_padded(*x.minimal_ranks)[0].is_orthogonal()             # True
   ```

   A reader is likely to hit this case. The page's own `resize` examples produce non-minimal points
   (`x_big`), and so do sums. Suggestion: teach `v.align_padded(*x.minimal_ranks)` in the code and in the
   table cell, and add a clause saying the old ranks are the minimal ranks of `x_old`. Do the same for the
   backend `tv_align_padded_frame` (line 524), whose old ranks must match the old frame's ranks. Report
   the silent result in `writer_notes.md`.

2. **SHOULD FIX: "keeps the frame of `x_old`" (lines 275 to 277) holds only when `x_old` has minimal
   ranks.** On the same non-minimal `x`, the leading blocks of `T3Frame.padded(x, (4, 6, 3), (1, 4, 5, 1))`
   differ from `MANIFOLD.frame(x)` in all 12 cores. The page's own check (line 296) would print `False`.
   They agree on every minimal input I tried. Suggestion: "keeps the frame of `x_old`, reduced to minimal
   ranks first (the same tensor), in the leading slots". This also explains finding 1.

3. **MUST FIX: the uniform aligned frame does not always have the grown point's widths.** Lines 384 to
   386 say `ufv_aligned_padded_frame` "returns the frame compacted to the widths of the frame of the grown
   point, so it can stand in for that frame without new shapes". By default it compacts to
   `ufv_frame_widths(x_old.N, max target n, max target r)`. That matches only a grown point padded to its
   own ranks. Lines 235 to 237 tell the reader to keep the old, wider padding. Following that advice
   (both exports):

   ```python
   ux  = UniformTuckerTensorTrain.from_t3(x, n=8, r=6)
   ux0 = UniformTuckerTensorTrain.from_t3(x.resize(x.shape, n, r), n=8, r=6)
   ufv_aligned_padded_frame(ux, n, r, uhint)                 # UT3Frame(..., nD=6, nU=6, rL=4, rR=4)
   UNIFORM_MANIFOLD.frame(ux0)                               # UT3Frame(..., nD=8, nU=8, rL=6, rR=6)
   ufv_aligned_padded_frame(ux, n, r, uhint,
       level_widths=ufv_frame_widths(12, 8, 6))              # nD=8, nU=8, rL=6, rR=6: matches
   ```

   Suggestion: state the default. When the grown point keeps wider padding, show
   `level_widths=ufv_frame_widths(N, n_pad, r_pad)` in the frontend too. The backend section already
   passes `widths`; say there what they must equal.

4. **SHOULD FIX: the `continuation_ranks` rule is stated without its fallback, and the fallback is the
   usual case on generic points.** Lines 160 to 162 and 180 say it "raises only edges that are well
   conditioned compared with the worst one" and "returns the current ranks when nothing should grow". When
   no edge is a factor `tau` below the worst, every edge grows. On `TuckerTensorTrain.randn((10, 11, 12),
   (3, 5, 2), (1, 3, 2, 1))` followed by a lossless `t3svd`, seeds 0 and 2 give `((4, 6, 3), (1, 4, 3, 1))`:
   every rank goes up by one. A d = 4 random point also bumps every rank. It returns the current ranks only
   when every edge is past `kappa_guard` or the structure is maximal (the docstring, and
   `rank_continuation.md` § "The idea"). Suggestion: one sentence. "If no edge stands out, every edge
   grows by one; it returns the current ranks only when nothing can or should grow (all edges past
   `kappa_guard`, or the structure is full)."

5. **SHOULD FIX: table 1, row "Lower the ranks", has no API links.** `x.t3svd(...)`, `t3svd(x, ...)` and
   `ut3svd(x, ...)` are unlinked, and `ut3svd` is linked nowhere on the page. Suggestion: link them to
   `t3toolbox.tucker_tensor_train.TuckerTensorTrain.t3svd`, `t3toolbox.backend.t3_svd.t3svd` and
   `t3toolbox.backend.ut3_svd.ut3svd`, and add `ut3svd` to the API reference.

6. **CONSIDER: "a random orthonormal completion" (line 277).** The completion is the same on every call
   and does not depend on `np.random`. Two calls with `np.random.seed(5)` in between give bitwise-equal
   cores, and only `seed=` changes it. A reader who calls `np.random.seed` to vary the start will be
   surprised. Suggestion: "a seeded orthonormal completion (`seed=`; the same on every call)". Optionally
   add the fact from `aligned_padded_frame.md` that the ragged and uniform hint-free starts of one point
   differ while the aligned frames agree. A reader comparing the two layers needs it.

7. **CONSIDER: the backend frame section says the old frame must come "from a point at minimal ranks"
   (line 497) but not how to get one in the backend.** A lossless `t3_svd.t3svd(x)[0]` did it on every
   non-minimal input I tried, including `((4, 6, 3, 5), (1, 9, 9, 9, 1))`. Suggestion: name it, with a link to
   [Round losslessly](rounding.md#round-losslessly).

8. **CONSIDER: table 1, "What a structure costs", uniform backend: "`compute_manifold_dim`, per stack
   element".** With stacked rank arrays read from the masks, `compute_manifold_dim(shape, ux.tucker_ranks,
   ux.tt_ranks)` raises `TypeError: only 0-dimensional arrays can be converted to Python scalars`.
   Suggestion: make the cell explicit, e.g. "`compute_manifold_dim(shape, n[:, k], r[:, k])`, one call
   per stack element".

9. **CONSIDER: the scope lists `rank_adjustment_sweep` and `squash_tails` under shrinking.** The page
   names neither. `rounding.md` covers both, so a link from the "Lower the ranks" row or section is enough,
   e.g. "after a cap, see [minimal ranks after a cap](rounding.md#minimal-ranks-after-a-cap)". Do not
   repeat the content.

10. **CONSIDER: the convergence demonstration (lines 346 to 348)** runs up to 300 passes to show a fixed
    point, and the docstring of `fv_aligned_padded_frame` already shows it. It is the only check a reader
    has that the loop converged, so keeping it is defensible. If you want the section shorter, this is the
    block to cut; keep the `float(movement) > 0.1` pass above it.

## Checked and fine

- The rank limits on lines 67 to 69, the `oversampled_ranks` description, the stacked `resize` and the
  error from `continuation_ranks` on a stack all hold.
- There is no uniform `resize`. The warning about uniform singular values is right: on a d = 4 point they
  give `((3, 3, 3, 3), ...)` where the ragged call gives `((3, 4, 4, 3), ...)`.
- The movement record is `(max_passes,)` with NaN after the last pass. `max_passes=0` gives the hint-free
  start in both layers.
- Stacked inputs and per-element target ranks work on `UT3Frame.padded`. The backend raises when the
  target ranks do not contain the old frame, as stated.
- The programs stand alone, and their output does not depend on the machine.

VERDICT: REVISE
