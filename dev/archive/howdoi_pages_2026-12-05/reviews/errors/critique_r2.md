# Critique r2: `docs/howdoi/errors.md`

Guard: "ok" in all four runs (t3toolbox env and tttt env, each against `t3_branch` and `t3_main`).

I re-ran every row of the lookup table with a script that calls the stated cause and checks that
the quoted fragment appears in the message: 50 calls in each of the four configurations, with the
older-numpy form expected under tttt and the newer form under t3toolbox. All quoted fragments
matched in all four, with one exception (finding 1). The fixes in rows 34 (pad up and stack) and
39 (convert one vector, transport the other) were run and give the expected result (`True`)
everywhere.

## Round-1 findings, verified by running code

- 1 (MUST, `randn`/`zeros`): fixed. `zeros` gives `Wrong number of TT ranks` / `Wrong number of
  Tucker ranks`; `randn` gives `IndexError` for `d` TT ranks, a short shape, and swapped ranks (all
  three checked); `randn((10,11,12),(3,5),(1,3,2,1)).shape` is `(10, 11)`; uniform `randn` gives
  `rank spec has shape`.
- 2 (MUST, `stack` on older numpy): fixed. tttt: `stack((x, x+x))` gives `has less than 3 indices.
  shape=(2,)`, and `stack((x, y2))` gives `could not broadcast input array`. t3toolbox: both give
  `inhomogeneous shape`. Rows 23 and 30 list both.
- 3: fixed (`u + uy` at frames of other ranks gives `their frames have different core shapes`).
- 4: fixed (`TuckerTensorTrain(tt_cores, tucker_cores)` gives `shape=(3, 10)`).
- 5: fixed. `(x + ux).to_dense()`, `(x - ux).to_dense()`, `(x * ux).to_dense()` give `... and
  'UniformTuckerTensorTrain'` (numpy 2) and `invalid data type for einsum` (numpy 1.22);
  `(x + ux).norm()` and `x.allclose(ux)` give `... from dtype('O')` in both.
- 6: fixed; the new two-line recipe gives `True`.
- 7: fixed (`allclose(u2_moved, u2)` is `False`, shown).
- 8: fixed (`from_t3(x, n=3)` gives ranks `[3 3 2]` and `False`).
- 9: fixed. `t3_add` and `t3_inner_product` of different stack shapes both give `stack_shape
  mismatch`; `fv_variation_shapes` is used.

## New findings

1. **SHOULD FIX: `x * dense` of the wrong shape has a message the table sends to the wrong row.**
   Line 385 says `+` and `*` with a dense array need the same shape, under row 29
   ("`inconsistent shapes`"). But `x * x.to_dense().T` gives `ValueError: Cannot multiply: the
   array has shape (12, 11, 10), expected stack_shape + shape = (10, 11, 12)` (all four), which
   does not contain `inconsistent shapes`. Its nearest match is row 32 (`Cannot multiply: the array
   has shape (1, ...`, "a uniform T3 with a ragged one"), which gives the wrong cause. Suggestion:
   add `Cannot multiply: the array has shape` to row 29's messages, and in row 32 add "(from `ux * x`)"
   so the two can be told apart.

2. **CONSIDER: one duplicated demonstration.** "A tangent vector from a frame and variations"
   (lines 711-728) and the backend block (lines 835-856) both show `Inconsistent (T3Frame,
   T3Variations) pair` / `does not fit frame hole` for variations from a point of other ranks.
   Dropping `t3t.MANIFOLD.frame(y)` from the frontend loop (keeping the stack-suffix case and the
   `variation_shapes` print) removes the overlap. A few lines only; leave it if you prefer the
   frontend section complete on its own.

Cosmetic, no action needed for rendering: line 429 is one very long source line (two lines joined).

## Length

960 lines. I went through it section by section, as a lookup page:

- Table (lines 19-40): the page's core; every row is a message a reader can hold.
- Look at an object (about 80 lines): the reader's first step when their message is not in the
  table; each of the four blocks covers one kind of object. Justified.
- Read the shape comment (about 60 lines): in scope, one worked example. Justified.
- Build a T3 from cores, ranks for a constructor (about 190 lines): each block is a table row and
  its fix, and most are 10-15 lines. Justified.
- Combine two T3s; ragged and uniform; tangent vectors (about 400 lines): same, one row per block.
  The two silent cases (`x + ux`, `MANIFOLD.frame(ux)`) and the transport caveat are what a reader
  most needs and least expects.
- Backend (about 110 lines): the backend-only user's section; justified.
- See also and API reference (about 80 lines): standard.

The length comes from the number of distinct errors (about 20 rows), each with short code. I find
no passage whose removal would leave a reader of this page better off, apart from the small overlap
in finding 2. No length cut is required.

VERDICT: REVISE
