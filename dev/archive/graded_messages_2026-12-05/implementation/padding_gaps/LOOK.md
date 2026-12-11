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

## Done (2026-12-05, branch `padding-gaps`, uncommitted)

Built as planned. `UNIFORM_COREWISE.randn` was not touched.

**The diff** (lines added or changed; code includes signature lines and comments, docstrings are counted apart):

| file | code | docstrings |
|---|---|---|
| `backend/common.py`: new `_select_real_slots` | 8 | 2 |
| `backend/geometry.py`: `_uniform_additive_retraction` (new `statics` arg, select), `UniformCorewiseGeometryOps.project` (select, tied branch included) / `retract`, import | 11 (replacing 7) | 4 |
| `backend/utv_operations.py`: `utv_to_ut3` (select before return), `utv_corewise_retract` (select), import | 8 (replacing 4) | 4 |
| `uniform_manifold.py`: `UniformCorewiseGeometry.project` (given frame object, selected variations) | 4 (replacing 2) | 3 |
| `tests/test_junk_coverage.py`: `KNOWN_G2` removed; 4 rows ordinary; `_same_frame`, `_corewise_tangent`; 2 new rows | 34 lines in the diff | |
| `tests/test_uniform_manifold.py`: `test_project_is_identity` checks the frame's identity, real slots equal, padding zero | 11 | |

The new rows `UNIFORM_COREWISE.project` and `UNIFORM_COREWISE.retract` take hostile junk (inf/nan), not finite: both
pass. With the library files stashed, all 6 rows and `test_project_is_identity` fail.

**Measurements** (clean padding in, HEAD vs edited, `np.array_equal`). All iterates are bitwise identical:
- `UNIFORM_COREWISE`: `newton_cg`, `gradient_descent`, `adam`, `mc_sgd` (numpy float64); `newton_cg`, `adam`, `mc_sgd`
  with `use_jit=True` (jax float32).
- `UNIFORM_MANIFOLD` (through `utv_to_ut3` in `utv_retract`): `newton_cg`, `gradient_descent`, `mc_sgd`; `newton_cg`
  and `mc_sgd` jit.
- `to_ut3` and `project`.

**Gate**
- Doctests of the four changed modules: 10 passed.
- `test_junk_coverage` alone: 7 passed, 115 subtests. `test_uniform_manifold` alone: 103 passed, 320 subtests.
- Full suite, `-v -n 2`: 2,092 passed, 7 skipped, 1 xfailed, 96,239 subtests. The previous run had 96,237; the only
  node that differs (tally) is `test_junk_coverage::TestJunkCases::test_the_frontend`, 41 → 43 subtests (the two new
  rows). The four former known rows were already counted as passing subtests. `test_project_is_identity` is the
  same node, still passing.
- Slow tier, serial (`test_oracle_sweep`, `backend/test_uniform_curvature`, `test_sampling_uniform`): 85 passed,
  28,831 subtests.
- Floor (`tttt`: numpy 1.22.4, jax 0.4.30), the two changed test files: 110 passed.

Seen in passing, not touched: `utv_to_ut3`'s docstring still says the appended boundary mask slots are "FULL ones";
its code (and comment) appends zeros.

**Release notes:** The uniform corewise geometry's retraction and projection (`UNIFORM_COREWISE.retract` /
`project`, and so the corewise optimizers' results) and `UT3Tangent.to_ut3` now return zero padding: a new object's
padding no longer carries its inputs' junk (`inf`/`nan` included). `UNIFORM_COREWISE.project` now returns a new tangent
at the same frame object, rather than its argument; real-slot values are bitwise unchanged.
