# Critique r1: `docs/howdoi/errors.md`

Guard: "ok" in all four runs (t3toolbox env and tttt env, each against `t3_branch` and `t3_main`).
All experiments below were run in the same four configurations; results are identical across the
four unless a finding says otherwise.

Overall: a useful lookup page, well organized by symptom. The messages the page prints are the
library's own and stable. The problems are in the table and in a few prose claims: two rows send
a reader to the wrong cause or state something false, and the symptom table is missing
several messages readers will actually hold.

## Findings

1. **MUST FIX: `randn` and `zeros` are treated as one, and "the shortest one wins" is false.**
   Row 22 (`IndexError ... from randn, zeros`), row 24, and the section "Ranks for a constructor"
   (lines 295-298, 333-334) say both constructors give an unhelpful `IndexError` with `d` TT
   ranks and that sequences of different lengths never raise. Only `randn` behaves this way.
   `zeros` checks the lengths and gives clear messages:
   - `TuckerTensorTrain.zeros((10,11,12),(3,5,2),(3,2,1))` gives
     `ValueError: Wrong number of TT ranks.` / `3 = len(tt_ranks) != len(shape)+1 = 4`
   - `zeros((10,11,12),(3,5),(1,3,2,1))` gives `ValueError: Wrong number of Tucker ranks.` /
     `2 = len(tucker_ranks) != len(shape) = 3` (also for a shape that is too long)
   - `zeros((10,11,12),(3,5,2),(1,3,2,1,1))` gives `Wrong number of TT ranks. 5 = ...`

   For `randn`, the number of **Tucker ranks** sets `d`, not the shortest sequence
   (`t3_corewise_randn`: `d = len(tucker_ranks)`). A longer shape or longer TT ranks are dropped
   without a word (`randn((10,11,12,13),(3,5,2),(1,3,2,1)).shape` is `(10, 11, 12)`), but a
   **shorter** shape raises: `randn((10,11),(3,5,2),(1,3,2,1))` gives
   `IndexError: tuple index out of range`. The same `IndexError` comes from passing the TT ranks
   before the Tucker ranks: `randn((10,11,12),(1,3,2,1),(3,5,2))`.
   The uniform constructor also checks: `UniformTuckerTensorTrain.randn((10,11,12),(3,5,2),(3,2,1))`
   gives `ValueError: rank spec has shape (3,), expected a scalar, (4,), or (4,)`.
   Suggestion: row 22 becomes "`IndexError: tuple index out of range` from `randn`" with causes
   "`d` TT ranks, a shape shorter than the Tucker ranks, or Tucker and TT ranks swapped"; add a row
   for `Wrong number of TT ranks` / `Wrong number of Tucker ranks` (from `zeros`), and perhaps the
   `rank spec has shape` message. Row 24 and the prose: "`randn` takes the number of modes from
   the Tucker ranks; extra mode sizes or TT ranks are ignored." Consider showing `zeros`' message
   once, since it says exactly what is wrong.

2. **MUST FIX: the older-numpy message in the `stack` row depends on the input, and on the page's
   own example it misdirects.** Row 26 gives the older-numpy form as `has less than 3 indices.
   shape=(2,)`. That is what `stack((x, x + x))` gives on numpy 1.22. But on numpy 1.22:
   - `TuckerTensorTrain.stack((x, y2))` (the page's own `y2`, ranks `(2,3,2)`, `(1,2,2,1)`, before
     padding) gives `ValueError: could not broadcast input array from shape (3,3) into shape (1,)`
   - a 4-mode stacked pair (`x4` of shape `(5,6,7,8)`, `stack_shape=(2,)`, with `x4 + x4`) gives
     `ValueError: could not broadcast input array from shape (2,2,5) into shape (2,)`

   A reader on old numpy holding "could not broadcast" finds row 34 ("raw data with a wrong shape,
   from a backend function") instead. Numpy 2 always says `inhomogeneous shape` (verified on the
   4-mode case too). Suggestion: "a `ValueError` from `stack`: `inhomogeneous shape` (older numpy:
   `could not broadcast input array`, or `has less than 3 indices`)", and in row 34 say "from a
   backend function" clearly enough that the two can be told apart. The page's code already prints
   only the type: good.

3. **SHOULD FIX: "different core shapes" mostly means tangent vectors at frames of different
   ranks, not a confused stack.** Row 31 gives only the K/C confusion as the cause. The commonest
   way to get this message: `u + uy` with `u` at `x` (ranks `(3,5,2)`, `(1,3,2,1)`) and `uy` at `y`
   (ranks `(2,3,2)`, `(1,2,2,1)`) gives `ValueError: Tangent vectors are in different tangent
   spaces: their frames have different core shapes (...)`; `MANIFOLD.inner(u, uy)` gives the
   same. Vectors at different points of the *same* ranks give the other message (row 30). The fix
   is `transport` in both cases (`MANIFOLD.transport(uy, u.frame) + u` works). Suggestion: add
   "tangent vectors at frames of different ranks" to row 31 (linking the different-frames section)
   and one sentence in "Tangent vectors at different frames" that the message reads "different
   core shapes" when the ranks differ.

4. **SHOULD FIX: `has less than 3 indices` also comes from swapped constructor arguments.**
   `TuckerTensorTrain(x.tt_cores, x.tucker_cores)` gives `ValueError: Inconsistent
   TuckerTensorTrain.` / `tt_cores[0] has less than 3 indices. shape=(3, 10)`. Row 20 gives only
   the two-axis end core. This is the argument-order mistake a new user makes; add it to the row's
   cause ("or Tucker and TT cores passed in the wrong order"). Related (CONSIDER): `TuckerTensorTrain(x.data)`
   gives `missing 1 required positional argument: 'tt_cores'`; the fix is `TuckerTensorTrain(*x.data)`.
   The message text differs between Python 3.9 and 3.11 (`__init__()` vs
   `TuckerTensorTrain.__init__()`), so quote only the stable part if you add it.

5. **SHOULD FIX: the silent `x + ux` has no table row.** The prose (lines 480-499) is accurate. I
   reproduced it: `x + ux` returns a `TuckerTensorTrain` with ranks `((4, 6, 3), (2, 4, 3, 2))`,
   the same as `x + 1.5`, with the last Tucker core of dtype `object`. `x - ux` and `x * ux` also
   return without raising (`x * ux` at `x`'s ranks). The failure comes later, and its text depends on
   numpy: `z.to_dense()` gives `TypeError: unsupported operand type(s) for +: 'float' and
   'UniformTuckerTensorTrain'` on numpy 2 and `TypeError: invalid data type for einsum` on numpy
   1.22; `z.norm()` and `x.allclose(ux)` give `UFuncTypeError: Cannot cast ufunc 'svd_s' input
   from dtype('O')` (numpy 1.22: `'svd_n_s'`). A reader holding any of these cannot find them in
   the table. Suggestion: add a row such as "`... and 'UniformTuckerTensorTrain'`, `invalid data
   type for einsum`, or `Cannot cast ufunc ... from dtype('O')`, from a T3 built by `x + ux`" →
   the ragged-and-uniform section, and mention `-` and `*` in the prose. The wording "treats `ux`
   as a number" is right and calls nothing a bug.

   `MANIFOLD.frame(ux)`: also accurate. It returns the frame of the T3 whose cores are the padded
   supercores, and that T3 is `x` padded with zeros to `(12, 12, 12)` (checked:
   `TuckerTensorTrain(*ux.data[:2])` to dense equals `X` zero-padded). CONSIDER saying exactly
   that ("the frame of `x` padded with zeros to `N` in every mode") instead of "a tensor with the
   padded shape"; the `# shape (12, 12, 12): wrong` comment is fine.

6. **SHOULD FIX: the fix in "Ragged and uniform tangent vectors" is right but not the simplest,
   and the sentence before it does not match the code.** Verified: the page's `w` equals
   `u + uu` densely, and the same recipe works on a 4-mode stacked case (`(5,6,7,8)`,
   `stack_shape=(2,)`). But the code converts the frame twice, once in `UT3Frame.from_t3frame` and
   once inside `UT3Tangent.from_t3tangent` (`from_t3tangent(u).frame is uframe` is `False`; the sum
   passes only because the two are numerically equal), so "Convert the frame once" is not what it
   does. Simpler, with one conversion and no `from_t3frame`:
   ```python
   ut = t3t.UT3Tangent.from_t3tangent(u)
   w = ut + t3t.UNIFORM_MANIFOLD.transport(uu, ut.frame)
   ```
   (Also verified: `True` against the dense sum.) Then the prose becomes "convert one vector, and
   transport the other to its frame", and `from_t3frame` leaves the API list. Add that `transport`
   keeps the tensor here only because both frames are frames of the same point.

7. **SHOULD FIX: say that `transport` between different points changes the vector.** In "Tangent
   vectors at different frames", `MANIFOLD.transport(u2, frame)` "moves `u2` to the tangent space
   at `frame`", then the page offers adding as T3s as an equal alternative. They are not
   equivalent: `np.allclose(MANIFOLD.transport(u2, frame).to_dense(), u2.to_dense())` is `False`.
   A reader who wants `u + u2` as tensors and picks transport gets a different answer. Add one
   clause: transport projects `u2` onto the other tangent space, so its tensor changes; to add the
   tensors exactly, add them as T3s.

8. **SHOULD FIX: re-padding to smaller sizes truncates without an error.** "Different padded
   sizes" tells the reader to re-pad with `from_t3(..., N=, n=, r=)`, and the `stack` message itself
   suggests `from_t3(x, n=, r=)`. With `n` or `r` below the ranks, `from_t3` raises nothing and
   gives a different tensor: `UniformTuckerTensorTrain.from_t3(x, n=2)` has `tucker_ranks`
   `[2 2 2]` and `np.allclose(... .to_dense(), X)` is `False`; `from_t3(x, r=2)` likewise. (`N`
   too small does raise: `every entry of shape=(10, 11, 12) must be in [0, padded N=8]`.) The page's
   example pads up, so it is safe, but a reader who pads the larger T3 down gets a wrong tensor
   with no error. Add a sentence: pad up to the larger of the two sizes, never below an object's
   ranks. Show it in code if you like (one line printing `False`).

9. **SHOULD FIX: the backend section misses the backend twin of `variation_shapes`, and overstates
   "do not check".** `backend.fv_operations.fv_variation_shapes(frame)` (both exports) is the
   backend twin of `T3Frame.variation_shapes`, as `t3_core_shapes` is of `core_shapes`. The
   backend-only user needs it to check raw variations, and the section instead builds the classes
   and shows a contrived reversed-left-cores frame. Suggestion: replace the reversed-left-cores
   example with a comparison of `fv_variation_shapes(frame)` against the variation shapes, mirroring
   the `t3_core_shapes` block (and `ufv_variation_shapes` exists for the uniform layer).
   Also "The backend functions do not check their input" (line 724) is too strong:
   `t3_linalg.t3_add(x.data, xs.data)` raises the library's own `ValueError: stack_shape mismatch:
   () vs (4,)` (`t3_inner` too). Say "check almost nothing", and add `stack_shape mismatch` to row
   34.
   (Row 34's numpy fragments check out in both numpy versions: `t3_add` of shapes `(10,11,12)` and
   `(10,11,13)` gives `... must match exactly ...` in both, with different surrounding wording.)

10. **CONSIDER: cut "Equality" to its table row.** `checking.md` (lines 182-199) already shows
    `x == y` raising the same `TypeError` and both alternatives; this section repeats it (about 18
    lines). Pointing row 27 at `checking.md#compare-two-t3s` is enough.

11. **CONSIDER: more messages for rows 23, 28 and 33.** These are messages a reader will hold:
    - row 23: `stack_shape=4` gives `TypeError: unsupported operand type(s) for +: 'int' and
      'tuple'` (`randn`, `ones`) and `'int' object is not iterable` (`MANIFOLD.randn(frame,
      stack_shape=4)`); the prose mentions `stack_shape=(4,)` but the table has neither message.
    - row 28: `ux * x` gives a misleading `ValueError: Cannot multiply: the array has shape (1, 5,
      12), expected stack_shape + shape = (10, 11, 12)`; it would fit in the page's `for expr in
      [...]` loop if that loop caught `ValueError` too.
    - row 33: a geometry given the other kind of frame: `UNIFORM_MANIFOLD.randn(frame)` gives
      `'T3Frame' object has no attribute 'masks'`; `MANIFOLD.randn(uframe)` gives `'UT3Frame'
      object has no attribute 'variation_shapes'`; `UNIFORM_MANIFOLD.frame(x)` gives `not enough
      values to unpack (expected 4, got 2)`.
    - row 25: a dense array of the wrong shape gives the same "inconsistent shapes" family
      (`x + X.T`: `Attempted to add TuckerTensorTrain self to array other with inconsistent
      shapes.`). Adding "or a dense array" to the cause costs nothing.

12. **CONSIDER: soften the intro's "raises at once".** Lines 8-9 say a structural mistake in the
    frontend "raises at once"; the page itself shows exceptions (`randn` with extra ranks, `x + ux`,
    `MANIFOLD.frame(ux)`). "almost always raises at once; the exceptions are below" is accurate.

## Length

895 lines, of which about 80 are See also and API reference. The sections mostly earn their
place: each is an error a reader will meet, with the fix. Concretely: cut "Equality" (finding 10,
about 18 lines), and swap the reversed-left-cores frame for `fv_variation_shapes` (finding 9, about
the same length). The table will gain rows (findings 1, 3, 5), which is where this page's value is.
I would not cut further: the signature section and "Look at an object" are in scope and short.

VERDICT: REVISE
