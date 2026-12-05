# Padding gaps: the look (decision 200), 2026-12-05

No library edits. Prototype applied by monkeypatching from a scratch script; measured as below.

## The smallest change

One helper, beside `_supercore_real_slots` in `backend/common.py` (~6 lines): `_select_real_slots(apply_masks,
supercores, statics)` = `xnp.where(real, sc, xnp.zeros((), sc.dtype))` with `real = _supercore_real_slots(...)`
(host bool). This is the pattern already inlined in `utv_corewise_inner` (which every corewise `geometry.inner` runs in
the optimizer loop). `ufv_operations._zero_the_padding` is not reused: it builds its indicator from `xnp.ones_like`
(traced under jit); left as it is.

1. **retract** (~6 lines)
   - `backend/geometry.py` `UniformCorewiseGeometryOps.retract`, via `_uniform_additive_retraction`: select the sum
     with the point's real slots (`_supercore_real_slots(ut3_apply_masks, frame_data[:2], frame_data[2:])`, reshaped
     with the `K` size-1 axes exactly as the point is). The docstring's "padding is the sum" line changes.
   - `backend/utv_operations.py` `utv_corewise_retract` (the frontend's path): one `_select_real_slots(ut3_apply_masks,
     (new_tk, new_tt), (shape, out_masks))` before the return (its `K + C` masks are already built there).
2. **project** (~5 lines)
   - Frontend `UniformCorewiseGeometry.project`: `UT3Tangent(v.frame, _ut3variations_from_data(select(vd[:2]) +
     vd[2:]))`: the frame is `v.frame` (the same object), only the variations are new, which is the
     `UNIFORM_MANIFOLD.project` pattern. The docstring and return comment ("v unchanged") change.
   - Backend `UniformCorewiseGeometryOps.project` (bare pair in, bare pair out; no frame returned): **select too**
     (recommended, the razor: a raw-data user gets the same guarantee), with `self._variations(out)[2:]` (masks over
     `K` via `_var_masks_for`), covering the tied branch as well. `retract` calls `project`, so the backend retract
     selects twice; the second selection is idempotent and cheap.
3. **to_ut3** (~2 lines): in the backend **`utv_to_ut3`**, before its return, select with the doubled output masks.
   The frontend `to_ut3` is unchanged. This also cleans `utv_retract`'s input (ut3svd masks on entry anyway) and the
   curvature's `z` (geometry.py:737). Note: `utv_to_ut3` does not multiply; it concatenates, so the frame's and the
   variations' padding pass straight through (measured, hostile junk: 110 / 568 non-finite padding slots out).

In total about 20 to 25 library lines, docstrings included.

## Numbers

- Clean padding in, bitwise the same (measured, prototype vs today): `newton_cg`, `gradient_descent`, `adam`, `mc_sgd`
  on `UNIFORM_COREWISE` (numpy float64), and `newton_cg`, `adam`, `mc_sgd` with `use_jit=True` (jax float32; gd is
  eager only), plus `to_ut3` and `project`. The `K`-stacked retract (front and back) and the backend project differ
  only in padding that `UNIFORM_COREWISE.randn` filled (see below): real slots equal, padding now zero.
- Junk in: the real slots are unchanged, the padding is zero, finite even for inf/nan junk.

## jit

One `where` per supercore per retraction (and per project), against host-bool constants of supercore size: the same
cost class as `utv_corewise_inner` already pays per step. No new aux data and no shape change, so nothing recompiles.
The compile-once tests (`test_packed_frontend`, `test_uniform_weighted`, `test_dispatch`) pass under the prototype.

## Against / caveats

- `tests/test_uniform_manifold.py::TestUniformCorewiseGeometry::test_project_is_identity` asserts
  `project(v) is v`. It becomes `assertIs(out.frame, v.frame)` plus equal variations (a 2-line test change; this is
  the intended behaviour change).
- Out of scope, observed: `UNIFORM_COREWISE.randn` (`UT3Variations._filled('randn')`) leaves N(0,1) in the
  variations' padding (110 / 344 slots here). Under the rule this is "new", so it should have zero padding. Flagged
  for the maintainer only.

## Tests

In `tests/test_junk_coverage.py`, the four `known=KNOWN_G2` rows become ordinary and `KNOWN_G2` is removed (nothing
else uses it). The `project` row wraps the call in a 3-line `_same_frame(out, given)` that asserts
`out.frame is given.frame`. New rows:

- `UNIFORM_COREWISE.retract`, on a corewise tangent at `UNIFORM_COREWISE.frame(e.ux)` with variations `e.cd`
  (a 4-line builder), with `'point'` padding.
- `UT3Tangent.to_ut3`: `e.ut.to_ut3().data[:2]`, with `pad=None`. The whole-array bitwise check against the clean run
  already requires zero padding there, and the doubled layout's real region has no input-side derivation.

With these 6 rows (the 4 former known rows and the 2 new ones), all 6 pass under the prototype and all 6 fail today. A run of
test_uniform_manifold, backend/test_geometry, test_sharing, test_optimizers_frontend, backend/test_uniform_fitting,
test_packed_frontend and test_uniform_weighted is green apart from `test_project_is_identity` and the known rows.
