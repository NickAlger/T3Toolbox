# Writer notes: checking.md

## Proposed landing-page entry

**... check a result against the dense tensor, and compare two objects?** → [Checking](checking.md)

- [check against a hand-written dense oracle](checking.md#check-against-the-dense-tensor)
- [choose relative or absolute tolerances](checking.md#relative-and-absolute-tolerances), and what
  to expect [in float32 with jax](checking.md#float32-and-jax)
- [compare without forming the dense tensor](checking.md#when-the-dense-tensor-is-too-large)
- [`allclose`, `corewise_equal`, and why `==` raises](checking.md#compare-two-t3s)
- compare [stacked](checking.md#stacked-tucker-tensor-trains) or
  [uniform](checking.md#uniform-tucker-tensor-trains) T3s, or
  [tangent vectors](checking.md#compare-two-tangent-vectors)
- [check orthogonality, the gauge, the same frame and minimal ranks](checking.md#check-the-properties-operations-rely-on)
- do it all with the backend functions, for [T3s](checking.md#backend-tucker-tensor-trains) or
  [tangent vectors](checking.md#backend-tangent-vectors)

toctree entry: `checking`

## Left out, and why

- Sampling operations and their dense oracles (`dense_entries` / `dense_apply` / `dense_probe`):
  under change in the refactor (SESSION.md). A spot check of a few entries is the natural tool when
  the dense tensor is too large; add it once sampling settles.
- `consistency_residual` (`T3Frame`, `UT3Frame`) and `fv_centers_consistency_residual` exist only on
  the refactor branch. `T3Frame.is_consistent` exists on both but its definition changes (main:
  `rtol * ||right||`, dense; branch: `rtol * max(1, ...)`, no dense), so it is left out too, as is
  `fv_frame_consistency_residual`.
- Weights (`T3Weights` and friends): they have `allclose` / `corewise_equal` too; the page says
  only that the `==` rule covers them.
- Sharing checkers (`has_shared_tucker_factors`, `t3_sharing_residual`): niche; belong on a sharing page.
- The gauge residual's operand `scale` argument (`numerical_contracts.md` covers it).
- `safety.comparison_rtol` is linked in the API list only; the values (1e-9 / 1e-5) are in prose.

## Surprising library behaviour (same on both exports)

1. **`UT3Tangent.to_ut3()` returns a T3 on which `norm` and `inner` are wrong.** Its leading
   boundary TT mask has its one real slot in the middle (`[F F F T F F]`), not slot 0. The default
   `ut3_norm` / `ut3_inner` left-orthogonalize first, which rebuilds prefix masks from mask counts,
   so the real slot is dropped: `norm` is 0 (up to roundoff) for every tangent tried (d = 2, 3, 4;
   several seeds; stacked), also with `include_shift=True`. `t.allclose(t)` is `False` (the
   difference norm is roundoff, the reference is 0). `to_dense`, `-`, `t3svd`, `to_t3` and
   `squash_tails().norm()` are right. **On the page.**
2. **Default backend `ut3_norm` is wrong when a boundary TT mask is not `[T, F, ..., F]`; default
   `ut3_inner` is wrong when it is not a prefix** (the critic's narrowing, which I reproduced on
   d = 2, 3, 4 and 4 seeds each). Interior-edge gaps are harmless; `use_orthogonalization=False` is
   right. Producers: backend `ut3_add` (masks `[T F F T F]`: 561.1 vs 770.18) and
   `utv_to_ut3` / `to_ut3`. `ut3svd`, `from_t3` and the frontend `+`/`-` squash. (My first note
   said `ut3svd` output was also affected; that was wrong.) **On the page.** Related to
   LIBRARY_FINDINGS 8.
3. `ux.allclose(x)` (uniform vs ragged) raises `AttributeError: 'TuckerTensorTrain' object has no
   attribute 'supercores'`; `x.allclose(ux)` raises numpy `UFuncTypeError` ("Cannot cast ufunc
   'svd_s' input from dtype('O')"). Related to LIBRARY_FINDINGS 3. **On the page** (the fact, and
   the conversion).
4. `T3Tangent.allclose` / `UT3Tangent.allclose` compare coordinates (`corewise_norm`), so the same
   tangent vector in two gauges is not `allclose` (`g.allclose(MANIFOLD.project_oblique(g))` is
   `False`). Documented in the docstring as "same tangent vector", but a user will read it as
   tensor equality. **On the page.**
5. The default comparison tolerance follows jax-ness, not dtype: float32 numpy cores give
   `x32.allclose(x) == False` (rtol 1e-9 vs a 1e-7 difference). Also `to_dense()` of float32
   numpy cores returns float64 (`t3_to_dense_chain` squashes with `xnp.ones`, float64). Prose only.
6. `T3Frame.allclose` and `T3Variations.allclose` are each defined twice in
   `frame_variations_format.py`; the definition in effect has a fixed `rtol=1e-9` and the reference
   `||other||`, not the max of the two norms (critic's finding; `inspect.signature` confirms the
   fixed default on both exports). `UT3Frame.allclose` uses the jax-aware default.
6a. **Float32 defaults.** On jax float32 with four modes, shape (8,9,10,11), Tucker ranks
   (4,5,5,4), TT ranks (1,4,6,4,1): `(xj + yj).t3svd()[0].allclose(xj + yj)` is `False` at the jax
   default `rtol=1e-5` (compressed-form distance roundoff 3.5e-5 to 8.9e-5 relative; the dense
   error is about 2e-6). The checkers' `atol` defaults to 1e-9 regardless of dtype, so
   `MANIFOLD.frame(x.to_jax()).is_orthogonal()`, `is_gauged()`, `is_left_orthogonal()` and even
   `frame.allclose(frame)` are `False` on float32. **On the page** (the workaround).
6b. `safety.frames_equal(f.data, f.data)` on a `UT3Frame` raises `AttributeError: 'int' object
   has no attribute 'shape'` (the data holds the shape ints and masks); mask first with
   `ufv_apply_frame_masks`. Related to LIBRARY_FINDINGS 22.
7. `UniformTuckerTensorTrain` has no `has_numerically_minimal_ranks`. In the table as "ragged only".

## For the critic

- The page is 885 lines; the API reference and three tables take a good share. The properties
  table may be more than "one short section" asks for.
- Findings 1 and 2 are silent wrong answers; check that the page's framing (show the trap, then
  `squash_tails`) is right, rather than leaving them out.
