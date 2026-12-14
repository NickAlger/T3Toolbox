# Critique r1: docs/howdoi/modes.md

Guard: "ok" in all four check runs (t3toolbox env and tttt env, each against the main and branch
exports).

## What I checked and found true

These are the writer's first questions. All hold on both exports, and on inputs other than the
page's own.

- **`from_t3` / `t3_to_ut3` squash by default.** Both signatures have `squash_tails: bool = True`.
  The page's wording and its fix (`squash_tails=False`) are right.
- **Reversed tangent vectors.** Tested on shapes `(4,5,6,7)`, `(5,6,7,8,4)`, `(6,7,8,9)` stacked
  `(2,3)`, `(10,11,12)` stacked `(2,)`, a 4-mode T3 with non-minimal ranks, and uniform stacked
  vectors. In every case:
  - `ur.frame.is_orthogonal()` is True.
  - `ur.frame.allclose(MANIFOLD.frame(x.reverse()))` is True, even at non-minimal ranks.
  - `ur.frame.to_t3()` equals `x.reverse()` densely.
  - `ur.to_dense()` is `U` with its mode axes reversed, so `ur` is the same vector at the reversed
    point.
  - `is_gauged()` is False, with residuals from 0.16 to 0.30.
  - `MANIFOLD.norm` raises `ValueError`.
  - `project_oblique` gauges the vector and keeps the dense tensor.

  `MANIFOLD.project` would also gauge it, but it returns a different vector (see its docstring);
  see finding 6.
- **The uniform segment slice.** It is right on:
  - stacked input (stack `(2,)`, 5 modes);
  - every range I tried with `0 <= a < b <= d`: (1,3), (0,5), (2,5), (0,1), (4,5);
  - gappy masks (the result of `ut3_add`).

  In each case `ut3_to_t3` of the slice equals `t3_segment` of `ut3_to_t3` element by element,
  for both core families, exactly. The TT mask does have `d + 1` rows (shape `(6, 2, 4)` for
  `d = 5`), so `a:b + 1` is right. The padded sizes are kept. Under `jax.jit` with host masks
  (closed over), the slice followed by `ut3_to_dense` matches numpy. Negative indices are the
  exception: finding 2.
- **`concatenate` of T3s with boundary TT ranks 1 is the outer product.** This holds against
  dense for:
  - 4 + 2 modes, stacked `(3,)`;
  - three pieces (`[xs, ys, xs]`, 10 modes).

  With boundary ranks 2 at the joint it is not the outer product: the bond is contracted. The
  page's condition "with boundary TT ranks 1" is needed and stated.
- **Remove, add and permute modes.** Neither export has a permute, insert or fix-an-index
  function. I grepped for permute, swap and transpose and found only the sampling transposes.
  `reverse` is the only reordering. The page's statements about this are right, and so are its
  recipes for adding a mode at either end or in the middle, restricting a mode and fixing an
  index.

## Findings

1. **SHOULD FIX: the join route for uniform T3s fails on a stacked uniform T3, and the page does
   not say so.** These three places give the ragged round trip as the way to segment or join a
   uniform T3:
   - the paragraph under the first table: "convert with `to_t3` first";
   - the Join row, uniform backend cell: `t3_to_ut3(t3_concatenate([ut3_to_t3(x), ut3_to_t3(y)]))`;
   - the section "Uniform supercores", second block.

   On a stacked uniform T3, `ut3_to_t3` returns a nested tuple of per-element T3s (documented in
   its docstring), and the route breaks. I ran these on both exports:
   - With `x = ut3_corewise_randn((6,7,8,9,5), ..., stack_shape=(2,))` and `y` likewise stacked,
     `t3_to_ut3(t3_concatenate([ut3_to_t3(x), ut3_to_t3(y)]))` raises
     `AttributeError: 'tuple' object has no attribute 'shape'`.
   - `ux.to_t3().segment(1, 3)` on a stacked `ux` raises `AttributeError`, because `to_t3()`
     returns a tuple.

   The page says the segment slice "also works on a stack", which is true. A reader with a
   stacked uniform T3 who wants to join has nothing. A supercore join works and is the mirror of
   the slice. I checked it on stacked input against `np.einsum('sabcde,sfg->sabcdefg', X, Y)`.
   It concatenates the Tucker supercores, the TT supercores and the shapes, keeps every TT mask
   row of `x` but the last, then appends the TT mask rows of `y`:

   ```python
   z = (np.concatenate([x[0], y[0]]), np.concatenate([x[1], y[1]]), x[2] + y[2],
        (np.concatenate([x[3][0], y[3][0]]), np.concatenate([x[3][1][:-1], y[3][1]])))
   ```

   It needs equal padded sizes `N`, `n`, `r`. `ut3_pad_ranks` pads `n` and `r`, and
   `t3_to_ut3(..., N=)` or a plain `np.pad` pads `N`. Suggestion: mark the ragged round trip
   "unstacked only", in the paragraph under the table and in both sections. Then either put the
   supercore join in the table cell and in "Uniform supercores", or say in one line that a
   stacked uniform T3 is joined element by element. I recommend the supercore join: it keeps the
   padding and works under `jit`, which is the point of the uniform layer, and it costs about 6
   lines.

2. **SHOULD FIX: the uniform slice in the table is right only for `0 <= a < b <= d`.** The table
   cell `(x[0][a:b], x[1][a:b], x[2][a:b], (x[3][0][a:b], x[3][1][a:b + 1]))` sits next to
   `t3_segment(x, a, b)`, which accepts negative indices and `None`. The frontend section says
   "negative indices count from the end", so a reader will try them here too:
   - With `a, b = -2, -1`, `b + 1 == 0`, so the TT mask slice is empty (shape `(0, 2, 4)`), and
     `ut3_to_t3` of the result raises `AttributeError`.
   - With `b = None`, `b + 1` is a `TypeError`.

   Suggestion: say "for `0 <= a < b <= d`" in the cell or in the lead-in to "Uniform supercores".

3. **SHOULD FIX: a false sentence about where a segment fits.** Lines 132-133 say: "A segment cut
   out of the middle of `x` only fits between the pieces it was cut from". Two things are wrong:
   - The example is `x.segment(0, 1)`, the first piece, not a middle one.
   - The claim is false. `concatenate` checks only that the TT ranks agree at each joint. A piece
     fits next to any piece whose rank matches; it just represents a different tensor.

   Suggestion: "A piece whose boundary TT rank is not 1 fits only next to a piece with the same TT
   rank at the joint:"

4. **SHOULD FIX: length.** At 687 lines and eight programs, the page is longer than the task
   needs. Concrete cuts, about 110 lines in all:
   - **Cut the "An empty segment raises" block (lines 101-113).** No reader looks this up, and
     the message explains itself. About 14 lines.
   - **Cut the weights code block in "Reverse the mode order" (lines 202-211).** The sentence
     under the tangent table already says the weight classes have `reverse`; that is enough by
     the guide's rule for weights. About 10 lines; also drop `T3Weights.from_t3svd` from the API
     list.
   - **Merge the two blocks of "Uniform Tucker tensor trains" into one.**
     - Drop `print(s.tt_ranks)`, which repeats the frontend section.
     - Shorten the lead-in to two sentences. The second clause ("or slice the supercores ... under
       `jit`") belongs in the table area, once.
     - Link [ragged_uniform.md#boundary-tt-ranks](ragged_uniform.md#boundary-tt-ranks), which
       already covers the `from_t3` default, instead of explaining it again.

     About 12 lines.
   - **Merge "Ragged frame and variations" and "Uniform frame and variations" under "Backend:
     tangent vectors".** Keep one lead-in shared by both. In each program, drop the "not gauged"
     line (`gauge_residual > 0.01`); the frontend section already shows that, and the backend
     reader needs only the spelling: reverse, gauge again, check against dense. The two programs
     can stay, since the guide's grain is one per column, but each can shrink to about 12 lines
     of code. About 25 lines.
   - **Trim the prose under the tangent table (lines 40-48) to two sentences.** It now says four
     things: `UNIFORM_MANIFOLD`, gauge, weights, and what the library lacks. The last belongs as
     one line under the first table, which already has a section link. About 4 lines.
   - **Fold "Stacked Tucker tensor trains" into `modes_t3.py` as a `###` subsection of the
     frontend section.** This removes a repeated setup and a program. It is optional; about 8
     lines.

   This leaves "Other changes to the modes" whole: it is the most useful section beyond the core
   task, and the scope asked for it.

5. **CONSIDER: the opening says a segment has "its two TT bonds left open".** A segment at either
   end has only one open bond, and its other boundary rank is 1 (`x.segment(0, 1).tt_ranks ==
   (1, 3)`). Suggestion: "with its TT bonds left open where it was cut".

6. **CONSIDER: the "gauge it again" row and the tangent section could warn off `project`.**
   `MANIFOLD.project` also gives a gauged vector, but a different one (its docstring says
   "Represents a DIFFERENT tangent vector than `v`"). A reader who knows `project` from the
   tangent page may reach for it here. One clause in the tangent section would do: "(not
   `project`, which changes the vector)".

7. **CONSIDER: the frontend user with a stacked uniform T3.** After finding 1, that user still
   has no frontend spelling for a segment. The backend slice can be wrapped:
   `UniformTuckerTensorTrain(s[0], s[1], s[2], UT3Masks(*s[3]))`. `UT3Masks` is reachable as
   `t3toolbox.uniform_tucker_tensor_train.UT3Masks`, not as `t3t.UT3Masks`. One sentence in the
   uniform frontend section would help, if the writer judges it common enough.

VERDICT: REVISE
