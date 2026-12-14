# Critique, round 1: `docs/howdoi/create.md`

Guard: `docs/howdoi/create.md: ok` on both the branch and the main export.

Experiments below were run against both exports, with the same results on each, on inputs
other than the page's own (shape `(4, 5, 6)`, ranks `(2, 3, 2)`, `(1, 2, 2, 1)`,
`stack_shape=(2, 3)`, other seeds).

## MUST FIX

**1. `t3svd_dense` does not read the stack from leading axes; it treats them as extra modes.**
"Stacked Tucker tensor trains" says: "`from_canonical`, `from_tensor_train` and `t3svd_dense` read
the stack from leading axes of their inputs". That holds for the first two (checked), but not for
`t3svd_dense`, which takes an explicit `stack_shape=` keyword (so does the backend `dense_t3svd`).
Without it, a stacked array silently becomes a T3 with more modes:

```python
xs = T3.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1), stack_shape=(2, 3)); Xs = xs.to_dense()
T3.t3svd_dense(Xs)[0].stack_shape, T3.t3svd_dense(Xs)[0].ranks
# -> () ((2, 3, 4, 5, 6), (1, 2, 6, 24, 6, 1))        a 5-mode T3, no error
T3.t3svd_dense(Xs, stack_shape=(2, 3))[0].stack_shape   # -> (2, 3), and lossless
T3.t3svd_dense(Xs, rtol=1e-8)                           # -> no error, again 5 modes
T3.t3svd_dense(Xs, stack_shape=(2, 3), rtol=1e-8)       # -> ValueError "Cannot use t3svd_dense with rtol or atol for stacked tensor T ..."
```

So the page's sentence "`t3svd_dense` with a tolerance does not accept a stack" is true only once
`stack_shape` is given; without it the user gets a silently wrong object. This is a wart a stacked
user will meet. Suggestion: fix the sentence, and show it in the stacked program:
`t3svd_dense(Xs, stack_shape=(4,))` (with its `stack_shape` printed) plus one line showing that
leaving `stack_shape` out gives a T3 with `d + 1` modes. Add `stack_shape=` to the backend
`dense_t3svd` mention too (the table cell or the backend prose).

**2. "The backend has no constructor for a frame or for gauged random variations" is false.**
"Backend: tangent vectors" says so, and the tangent table's backend cells follow from it ("take the
frontend's `.data`", "zero arrays of the variation shapes"). The backend has
`fv_conversions.t3_orthogonal_representations(x)` (frame from a T3; uniform
`ufv_conversions.ut3_orthogonal_representations`), `fv_operations.fv_variations_zeros(fv_variation_shapes(frame))`
(ran: returns the two variation tuples), and `fv_variations_randn` followed by
`tv_operations.tv_orthogonal_gauge_projection` for gauged random variations. The sibling page
`tangent_vectors.md` (being written now) puts exactly these in its table. Suggestion: delete the
sentence; in the tangent table either give these functions (copying the sibling page's cells) or,
better given finding 6, replace the creation rows' backend cells with a link to
[`tangent_vectors.md#make-tangent-vectors`](tangent_vectors.md). The backend program may still take
`.data` from the frontend for brevity, but must not say there is no alternative.

## SHOULD FIX

**3. `n` and `r` mean two different things on the page.** Under the first table: "Here `n` and `r`
are the Tucker ranks and the TT ranks" (sequences). In "Uniform Tucker tensor trains": "the padded
sizes are `N` (mode size), `n` (Tucker rank) and `r` (TT rank)" (scalars, printed as `12 5 3`), which
is the library's own meaning (`ux.n`, `ux.r`; the guide's vocabulary rule names `N`, `n`, `r` as
the padded sizes). A uniform user reading the table will take `ut3_zeros(shape, n, r)` to want the
padded sizes. Suggestion: write `tucker_ranks, tt_ranks` in the table cells (the guide's own
example does: `randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))  # shape, Tucker ranks, TT ranks`), and
drop the "Here `n` and `r` ..." sentence.

**4. Some backend table cells are never run.** The guide: "every backend spelling gets a table cell
and code that runs it." Not run on the page: "Deep copy" in both backend columns;
"Zero" (tangent) in both backend columns; "From a dense array" and "From a tensor train" in the
uniform backend column (only the `from_canonical` route is run, which is the same pattern, so those
two are acceptable). I ran the copy cells; they work. The uniform "Zero" cell, "zero arrays of the
variation shapes", is not enough as written: uniform variations data is
`(tucker_variations, tt_variations, shape, masks)` and the masks are the *variation* masks, not
anything a user can read off the frame (`ufv_variation_shapes(frame)` gives only the padded shapes,
`((3, 3, 6), (3, 2, 3, 2))`). Suggestion: run the copy cells in the backend programs (one line each,
with a check that the copy is independent), and write the uniform zero cell as
`(np.zeros_like(u[0]), np.zeros_like(u[1])) + u[2:]` (from any variations at that frame) or link it
to the tangent page, per finding 2.

**5. Equality: introduce `corewise_equal`, and use one spelling in the backend.** The page checks
every save/load round trip with `corewise_equal` but never says what it compares. A reader checking
their own load will write `x_loaded == x`, which raises (`TypeError: TuckerTensorTrain does not
define ==: say which equality you mean. a.allclose(b ...) ... a.corewise_equal(b) ...`; the same
`x == x` on the *same* object returns `True`, which makes the trap worse). Suggestion: one sentence
at the first use: "`corewise_equal` compares the stored arrays exactly; `allclose` compares the
tensors; `==` raises", linking [How do I check a result ...?](checking.md#compare-two-t3s) (sibling
page in progress). In the backend programs, replace
`all(np.array_equal(a, b) for f, g in zip(x, x_loaded) for a, b in zip(f, g))` and
`np.array_equal(x_loaded[0], x[0]), np.array_equal(x_loaded[1], x[1])` with
[`corewise_equal(x, x_loaded)`](#t3toolbox.corewise.corewise_equal), which works on raw ragged
*and* uniform data (ran: `True` for both, after `save_core_families`/`load_core_families` and
`ut3_save`/`ut3_load`). That is one spelling for both layers, and the uniform check then covers the
masks, which the current one does not.

**6. Tangent-vector creation duplicates the sibling page, which the page never links.**
`tangent_vectors.md` ("How do I work with tangent vectors?") has a "Make tangent vectors" section
covering `MANIFOLD.frame`, `MANIFOLD.randn`, `T3Tangent.zeros`, in every layer. This page's
"Tangent vectors" section and table re-teach them, and point to `../frame_variations.md` for "other
ways". The page's scope for tangent vectors is saving and loading (the sibling page has no save or
load at all, so that part is unique and valuable). Suggestion: make the tangent sections about
save/load (and reading back frame/variations), make the vector in two lines with a pointer
"([more ways to make one](tangent_vectors.md#make-tangent-vectors))", drop or shrink the "Random"
and "Zero" rows of the tangent table to that link, and add `tangent_vectors.md` to See also. This
also shortens a page that is currently longer (≈40 KB) than the arithmetic exemplar (≈36 KB), for
a narrower task.

**7. The tangent table omits saving a frame or variations on their own.** The sections show
`T3Frame.save/load`, `T3Variations.save/load` and their uniform twins (the only way to save a
`UT3Tangent`), and the prose recommends "Save the frame once and the variations of each vector", but
the table, which "many read only", has only `u.save` / `T3Tangent.load`. Suggestion: add a row
"Save, load a frame or variations alone": frontend
[`frame.save`](#t3toolbox.frame_variations_format.T3Frame.save) /
[`T3Frame.load`](#t3toolbox.frame_variations_format.T3Frame.load) (same for `T3Variations`, and
`UT3Frame`/`UT3Variations` on uniform); ragged backend `save_core_families('f.npz', frame)`; uniform
backend `ufv_save` / `ufv_load`. The uniform-backend "Save" cell already says this; the frontend
column should too.

## CONSIDER

**8. The copy demo reads backwards.** `print(np.allclose(y.to_dense(), y2.to_dense()))  # y is
unchanged` prints `False`; the comment states a conclusion the reader must derive. Clearer: keep
`Y = y.to_dense()` before the edit and print `np.allclose(y.to_dense(), Y)` (`True`, "y is
unchanged").

**9. A diagnostic for the conversions.** `from_tensor_train` and `from_canonical` give non-minimal
ranks (Tucker ranks equal to the shape; boundary TT ranks equal to the CP rank). The page fixes both
(`t3svd`, `squash_tails`), which is good; a half-sentence with
[`has_minimal_ranks`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.has_minimal_ranks) /
[`minimal_ranks`](#t3toolbox.tucker_tensor_train.TuckerTensorTrain.minimal_ranks) and a link to the
rounding page would tell the reader how to check their own conversions.

**10. Scalar ranks on the uniform class.** "take the same arguments as the ragged ones" is true,
but the uniform constructors also accept scalars, and a scalar TT rank sets the boundary ranks too:
`UniformTuckerTensorTrain.randn((4, 5, 6), 2, 3).tt_ranks` -> `[3 3 3 3]`, while the ragged class
raises `TypeError: object of type 'int' has no len()`. A user porting from the uniform class or
copying a uniform example will meet one or the other. One sentence, or a line of code, would do.

**11. Read-back extras.** `x.d` (number of modes) and `x.stack_shape` are natural read-back
properties; `stack_shape` is used in the stacked section but not listed in the "Shape and ranks"
row. Cheap to add to that row.

**12. "none" in the uniform "Sizes" cells.** A short expression exists: the size is
`math.prod(shape)` and the stored count is `x[0].size + x[1].size` (padding included, which is the
point of uniform). Per the guide's "No function for it" rule, an expression beats "none" if you
judge the row worth it for uniform users; otherwise fine as is.

**13. Unit-norm demo.** `print(x.norm() > np.sqrt(x.size))  # far from ...` shows "larger", not
"far". If the point matters, `print(f'{x.norm() / np.sqrt(x.size):.0f}')` shows the factor; or cut
the comparison line and keep only the rescaling, which is the useful part.

VERDICT: REVISE
