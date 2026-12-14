# Response r1: `docs/howdoi/errors.md`

All rows re-run in the four configurations (both exports, t3toolbox and tttt envs); every message
the table quotes was checked in all four, and numpy-dependent ones give both forms.

1. MUST FIX, done. "Ranks for a constructor" now separates `zeros` (shows its `Wrong number of TT
   ranks` / `Wrong number of Tucker ranks` messages) from `randn` (takes `d` from the Tucker ranks;
   `IndexError` for `d` TT ranks, a short shape, or swapped Tucker/TT ranks, both shown; extra mode
   sizes or TT ranks ignored). "The shortest one wins" is gone. Table: a row for the `zeros` and
   uniform `rank spec has shape` messages; the `IndexError` row is `randn` only, with the three
   causes; the silent row says `randn` takes `d` from the Tucker ranks.
2. MUST FIX, done. The `stack` row and prose give all three forms (`inhomogeneous shape`; older
   numpy `could not broadcast input array` or `has less than 3 indices. shape=(2,)`). The
   `has less than 3 indices` row also points to the stack section for `shape=(2,)`; the backend row
   now says "raised inside a backend function" and lists `stack_shape mismatch`.
3. SHOULD FIX, done. The different-frames section shows `u + uy` at frames of other ranks ("different
   core shapes"); the table row lists that cause first, linking that section.
4. SHOULD FIX, done. "Other constructor errors" shows swapped Tucker/TT cores (`shape=(3, 10)`),
   in the table row too; one line on `TuckerTensorTrain(*x.data)` (no message quoted, since it
   differs between Python versions).
5. SHOULD FIX, done. New table row for the late failures of `x + ux` (`... and
   'UniformTuckerTensorTrain'`, `invalid data type for einsum`, `Cannot cast ufunc ... from
   dtype('O')`); prose names `-` and `*` and the messages. Note `x * ux` fails in `to_dense` with
   `'int' and ...`, so the row quotes `unsupported operand type(s) for +: ... and
   'UniformTuckerTensorTrain'`. CONSIDER taken: "the frame of `x` padded with zeros to `N` in every
   mode".
6. SHOULD FIX, done: `ut = UT3Tangent.from_t3tangent(u)`, then transport `uu` to `ut.frame`; prose
   says why transport keeps the tensor here (same point); `from_t3frame` removed from the API list.
7. SHOULD FIX, done. Prose says transport projects and changes the tensor; the code prints
   `np.allclose(u2_moved.to_dense(), u2.to_dense())` -> `False`; adding as T3s is the exact sum.
8. SHOULD FIX, done. "Pad up, to the larger of the two sizes"; code shows `from_t3(x, n=3)` giving
   ranks `[3 3 2]` and a different tensor (`False`).
9. SHOULD FIX, done. Backend: "check almost nothing", with `stack_shape mismatch` from `t3_add` /
   `t3_inner_product` (verified both); the reversed-left-cores example replaced by
   `fv_variation_shapes` against the actual variation shapes plus the `T3Tangent` check; one line
   on `ufv_variation_shapes`. Table row gains `stack_shape mismatch`.
10. CONSIDER, taken. "Equality" section cut; the table row links `checking.md#compare-two-t3s`.
11. CONSIDER, taken: `ux * x` added to the ragged/uniform loop (table row too); geometry/frame
    mismatches (`UNIFORM_MANIFOLD.randn(frame)`, `MANIFOLD.randn(uframe)`,
    `UNIFORM_MANIFOLD.frame(x)`) added to the tangent loop and table; `stack_shape=4` messages in
    the table, the `randn` one shown in code, the `MANIFOLD.randn` one in prose; a dense array of
    the wrong shape shown (`x + x.to_dense().T`) and named in the row.
12. CONSIDER, taken: "almost always raises at once; the exceptions are shown below".
