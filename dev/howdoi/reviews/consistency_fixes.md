# Consistency fixes (Part A of `consistency_pass.md`, as ruled)

Date: 2026-12-05. Applied: A-C1 to A-C6, A-S1, A-B3, A-B4, A-B5 (compress.md only), A-T2, A-T3,
A-T5. Not applied, by ruling: A-T1, A-T4, A-D1 to A-D4. `index.md` untouched.

Evidence scripts ran against the read-only exports of the released library and of the refactor
head, on the current Python (3.11, numpy 2.x, jax 0.10) and the oldest supported one (3.9,
numpy 1.22, jax 0.4.30); all four gave the same answers. Every changed page passes
`check_howdoi.py` in all four combinations (see the end).

## A-C1: "correct only when gauged"

- arithmetic.md, "Inner products and norms: gauge first".
  Old: "which is correct only when both vectors are **gauged**."
  New: "which is correct for **gauged** vectors; for vectors in general it is not."
- checking.md, "Compare two tangent vectors".
  Old: "which equals comparing the tensors only when both vectors are **gauged**."
  New: "which equals comparing the tensors for **gauged** vectors; for vectors in general it does not."
- outside_tools.md, introduction.
  Old: "is the inner product of the tensors only for tangent vectors with gauged variations at an
  orthogonal frame, never for the cores of two T3s."
  New: "is the inner product of the tensors for tangent vectors with gauged variations at an
  orthogonal frame, not for variations in general, and never for the cores of two T3s."

Verified: wording now matches tangent_vectors.md ("for gauged variations ... for variations in
general it does not"); the pages' existing code still shows the wrong number for an ungauged vector
(guard output unchanged).

## A-C2: marginals.md, the backend builds the rank-1 weight T3

Old: "In the backend, `W` is the `.data` of a rank-1 T3, which only the frontend
([`from_canonical`](#weighted-sums-and-integrals)) builds; ..."
New: "In the backend, `W` is the raw data of a rank-1 T3, from `t3_from_canonical` (uniform: then
`t3_to_ut3`); ..." (both linked; both added to the API reference). No table cell said otherwise.
The programs still build `W` in the frontend (unchanged).

Verified: `t3_conversions.t3_from_canonical([w[None, :] for w in ws])` has the dense tensor
`einsum('i,j,k->ijk', *ws)`, and `t3_inner_product(x, W)` equals the dense weighted integral;
`ut3_conversions.t3_to_ut3` of it has the same dense tensor. All `True` on both exports and Pythons.

## A-C3: marginals.md, the integral of a uniform tangent vector

Table row "Any of these for a tangent vector `u`":
- frontend cell, old "(uniform: `u.to_ut3()`)", new "(uniform: `u.to_ut3().squash_tails()`)";
- uniform backend cell, old "`utv_to_ut3(frame, u)` first", new "`utv_to_ut3(frame, u)`, then
  `ut3_squash_tails`, first".

New tested code (the drift guard now covers the recipe):
- "Tangent vectors" (marginals_tangent.py), after the full sum, with a lead-in sentence:
  ```python
  ws = [np.random.rand(N) for N in x.shape]
  uW = t3t.UniformTuckerTensorTrain.from_t3(
      t3t.TuckerTensorTrain.from_canonical([w[None, :] for w in ws]))
  integral = np.einsum('ijk,i,j,k->', uu.to_dense(), *ws)
  print(np.isclose(uu.to_ut3().inner(uW), integral))  # wrong: not squashed
  print(np.isclose(uu.to_ut3().squash_tails().inner(uW), integral))
  ```
  Output `False`, `True`.
- "Uniform supercores" (marginals_backend_uniform.py), the tangent block, with the lead-in extended
  ("The full sum is right on them as they are; `ut3_inner` needs `ut3_squash_tails` first"), and
  `ut3_operations` added to the program's imports:
  ```python
  integral = np.einsum('ijk,i,j,k->', U, *ws)
  t = utv_operations.utv_to_ut3(frame, u)
  print(np.isclose(ut3_linalg.ut3_inner(t, W), integral))  # wrong: not squashed
  print(np.isclose(ut3_linalg.ut3_inner(ut3_operations.ut3_squash_tails(t), W), integral))
  ```
  Output `False`, `True`.

`squash_tails` and `ut3_squash_tails` were added to the API reference.

Verified: reproduced first on both exports and both Pythons (unsquashed `False`, squashed `True`,
frontend and backend). Over seeds 0 to 4 the unsquashed inner product is exactly 0 against a nonzero
integral, so the `False` is robust, not a near miss.

## A-C4: tangent_vectors.md, uniform corewise variations in the backend

"Backend: uniform frames and variations".
Old: "There is no backend constructor for its variations, so build them in the frontend and take
`.data`:"
New: "Its variations have the supercores' shapes, and `ufv_variation_masks` gives their masks from
the frame's; for brevity this program builds them in the frontend and takes `.data`:"
(`ufv_masking.ufv_variation_masks` added to the API reference.) The program is unchanged: a backend
build is two lines, but checking the retraction without the frontend would need more than it saves.

Verified: for `UNIFORM_COREWISE.randn(frame)`, the variation supercores have the shapes of the
point's supercores, and `ufv_variation_masks(frame.data[5])` equals the variations' masks entry for
entry (both exports, both Pythons).

## A-C5: ragged_uniform.md, weights built by hand

In both weight programs (ragged_uniform_weights.py and ragged_uniform_backend_tangent.py):
Old: `weights = t3t.T3Weights.from_t3svd(x)  # the singular values on every edge` (and the same
without the comment).
New, as weights.md does:
```python
weights = t3t.T3Weights(  # positive vectors as long as the ranks of x
    tucker_weights=tuple(np.random.rand(n) + 0.5 for n in x.tucker_ranks),
    tt_weights=tuple(np.random.rand(r) + 0.5 for r in x.tt_ranks),
)
```
`from_t3svd` removed from the API reference; the prose never mentioned it. The conversions and the
checks are unchanged.

Verified: `--update` wrote the same outputs as before (`UT3Weights(d=3, n=8, r=6)`, `True` x3,
`False`; `UT3FrameWeights(d=3, nD=5, nU=5, rL=3, rR=3)`, `True` x2; the backend shapes and
`True True`).

## A-C6: checking.md and safety.md, why to mask a uniform frame before `frames_equal`

One reason on both pages:
- checking.md, "Uniform tangent vectors" (backend). Old: "`frames_equal` compares raw arrays,
  padding included, so zero the padding first with `ufv_apply_frame_masks`:"
- safety.md, "Uniform backend". Old: "Mask the frames before `frames_equal`, so that the padding is
  ignored (on the unmasked data it raises); ..."
- New (both): "`frames_equal` takes the four supercores and compares them padding included (the full
  frame data raises), so pass it each frame through `ufv_apply_frame_masks`, which returns the four
  supercores with the padding zeroed".

Verified (both exports, both Pythons): `frames_equal(frame, frame)` on the full uniform frame data
raises `AttributeError` (from the `shape` entry); on the four supercores alone it works, and returns
`False` when two frames differ only in their padding; `ufv_apply_frame_masks` returns a tuple of the
four supercores, and two frames differing only in padding compare `True` after it.

## A-S1: rounding.md, the direction in the table

Old: `x.rank_adjustment_sweep()`, `t3_rank_adjustment_sweep(x)`, `ut3_rank_adjustment_sweep(x)`.
New: `x.rank_adjustment_sweep('right_to_left')`, `t3_rank_adjustment_sweep(x, 'right_to_left')`,
`ut3_rank_adjustment_sweep(x, 'right_to_left')`.

Verified: the ragged and uniform methods and both backend functions take `direction` as the
argument after the object, default `'right_to_left'`, on both exports.

## A-B3: checking.md, the link for `has_numerically_minimal_ranks`

Old: "are shown on the [rounding page](rounding.md#round-losslessly)."
New: "are shown on the rounding page, in [Round losslessly](rounding.md#round-losslessly) and
[Rank that is redundant only numerically](rounding.md#rank-that-is-redundant-only-numerically)."

Verified: the anchor is the heading `### Rank that is redundant only numerically`; the guard checks
the link.

## A-B4: safety.md, claim only what tangent_vectors.md shows

Old: "... shows the orthogonal-frame check, and [the arithmetic page] the gauge check, each with the
wrong number it prevents."
New: "... shows the orthogonal-frame check, and [the arithmetic page] the gauge check with the wrong
number it prevents."

Verified by reading: tangent_vectors.md "What safe mode checks" shows the `ValueError` only;
arithmetic.md "Inner products and norms: gauge first" shows the wrong number under `unsafe()`.

## A-B5: compress.md, fitting from samples

Old: "... which a later page will cover."
New: "... which a later page will cover; meanwhile see
[Fitting and optimization](../fitting_and_optimization.md)."
The two `jax.grad` sentences (outside_tools.md, tangent_vectors.md) left as they are.

Verified: the target exists; the guard checks relative links.

## A-T2: "padded widths" to "padded sizes"

arithmetic.md "Uniform Tucker tensor trains" ("so do the padded sizes `n` and `r`") and its closing
pointer ("and the padded sizes."); ranks.md "Uniform Tucker tensor trains" ("The padded sizes `n` and
`r` ...") and its See also note ("padded sizes."). No "padded widths" remains.

## A-T3: "outer TT ranks" to "boundary TT ranks"

ragged_uniform.md, "Boundary TT ranks": the sentence ("sums the boundary TT ranks down to 1") and
the code comment (`# boundary TT ranks 2 and 3`, which rewrote ragged_uniform_t3.py through
`--update`); errors.md, "End cores with two axes" ("a T3 with boundary TT ranks above 1"). No "outer TT" remains.

## A-T5: the mask field names

Old: `(tucker_supercore, tt_supercore, shape, (tucker_mask, tt_mask))`.
New: `(tucker_supercore, tt_supercore, shape, (tucker_edge_mask, tt_edge_mask))`, on modes.md,
ranks.md, orthogonalize.md and rounding.md (prose; lines rewrapped). Local variable names in code
(`tucker_mask, tt_mask = ...` on create.md, rounding.md, weights.md) left as they are.

Verified: `UT3Masks` has the fields `tucker_edge_mask` and `tt_edge_mask` in both exports.

## Guard runs

Pages with code changes, `--update` on the refactor head: marginals.md (marginals_tangent.py,
marginals_backend_uniform.py rewritten), ragged_uniform.md (ragged_uniform_t3.py,
ragged_uniform_weights.py, ragged_uniform_backend_tangent.py rewritten). No orphan program files.

Check runs, every changed page (arithmetic, checking, compress, errors, marginals, modes,
orthogonalize, outside_tools, ragged_uniform, ranks, rounding, safety, tangent_vectors): released
and refactor-head exports, each with the current and the oldest Python: all print "ok".
