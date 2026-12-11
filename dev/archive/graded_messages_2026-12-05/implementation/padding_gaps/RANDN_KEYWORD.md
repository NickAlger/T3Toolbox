# The `zero_padding` keyword on the uniform randns (2026-12-05)

Follows `RANDN_SURVEY.md` (parts A, B) and the maintainer's decision: the uniform random constructors take
`zero_padding: bool = True`. Default: the padding of what is created is exactly zero. `False`: the padding holds
the raw `N(0, 1)` draw. The real slots hold the same values for the same seed either way, and a returned
tangent's frame is the frame that was given (the same object). Not committed.

## Functions that got the keyword

| Function | `zero_padding=False` gives |
|---|---|
| `UNIFORM_COREWISE.randn`, `randn_like` | the raw tangent `UT3Tangent(frame, _randn_variations_at(...))`, which is what `randn` returned before `402ee628` |
| `UNIFORM_MANIFOLD.randn`, `randn_like` | the gauged values on the real slots and the raw draw in the padding (selected by `where`) |
| `SharedGeometry.randn`, `randn_like` (uniform bases only) | the tied projection of the base's `False` draw, with the base draw's padding put back by selection. With a ragged base, `False` is passed on to the ragged geometry's `randn`, which has no such keyword, so it raises `TypeError` |
| `UT3Variations.randn`, `randn_like` | today's behaviour (the supercores filled completely). **The default changed**: the padding is now zeroed |

`_randn_variations_at` passes `zero_padding=False`, so it still returns the raw draw. There is one new private
helper, `uniform_manifold._keep_raw_padding(projected, raw)`, which keeps `projected`'s real slots and takes
`raw`'s padding (the host masks come from `common._supercore_real_slots`, the selection runs on `xnp`).
`UT3Variations._filled` zeroes the padding through `common._select_real_slots`. No ragged class changed.
`UNIFORM_MANIFOLD.random_orthogonal` did not get the keyword because the brief did not list it.

## Lines changed (added / removed)

| File | Code | Docstrings |
|---|---|---|
| `t3toolbox/uniform_manifold.py` | +28 / -11 | +9 / -4 |
| `t3toolbox/uniform_frame_variations_format.py` | +17 / -8 | +4 / -2 |
| `t3toolbox/shared_geometry.py` | +9 / -5 | +4 / -2 |
| **Library total** | **+54 / -24** | **+17 / -8** |
| Tests | 7 lines changed in 4 files, plus 2 new tests (74 lines) | |

The "code" lines include the signature lines that were re-aligned to make room for the new argument. The
one-line signatures of `SharedGeometry.randn` and `randn_like` keep the file's existing one-line style.

## Tests

- **Junk restored, the three weakened groups** (`zero_padding=False` only for uniform geometries):
  `sweep_models.py` branches on `rep`, and `_check_actions` branches on `isinstance(m.frame, ubv.UT3Frame)`.
  In `test_matches_backend_local_model` every geometry is uniform, so the keyword is passed unconditionally.
- **Junk kept, the class (2) tests:** `tests/backend/test_uniform_fitting.py` (`v1`, `v2`) and
  `test_uniform_manifold._K_variations` pass `False`. `_K_variations` serves `test_scale_none_is_the_pre_s7b_residual`
  and the 31 incidental nodes, which now get exactly the junk they had before today. The two
  `TestUniformCorewiseGeometry` tests go through `_randn_variations_at`, which still returns the raw draw, so they
  needed no change.
- **New tests:** `test_uniform_manifold::TestUniformCorewiseGeometry::test_randn_zero_padding_keyword` covers the
  manifold, corewise, shared-manifold and shared-corewise geometries, each with `randn` and `randn_like`.
  `test_uniform_frame_variations_format::TestVariationLinearAlgebra::test_randn_zero_padding_keyword` covers
  `randn`, `randn_like(frame)` and `randn_like(variations)`. Every case uses ranks that vary over `C = (2,)` and a
  tangent stack `K = (3,)`. The tests check that:
  - the default padding is exactly zero;
  - with `False`, the padding equals the raw draw's and is non-zero;
  - the real slots are identical in both;
  - the frame is the same object;
  - for the manifold with `False`, the real slots equal `project(raw)` and `is_gauged` holds.

## Padding counts (non-zero padded slots, summed over each test's draws)

Measured with a pytest plugin over the target tests, in the tree before this change (HEAD `70902931`) and after it.
The plugin and the raw records are in
`/tmp/claude-1000/-home-nick-repos-T3Toolbox/7a03b046-9177-4c43-923a-b31595edb27e/scratchpad/randn_kw/`
(`padprobe.py`, `before.jsonl`, `after.jsonl`, `summ.py`).

| Test (call site) | Constructor | Padded slots | Before | After |
|---|---|---|---|---|
| O2 `test_full_sweep` (`sweep_models` `p`, and `q` the same) | UNIFORM_MANIFOLD / UNIFORM_COREWISE / shared | 2790 / 2790 / 2976 | 0 / 0 / 0 | 2790 / 2790 / 2976 |
| `test_matches_backend_local_model` | UNIFORM_MANIFOLD / UNIFORM_COREWISE | 296 / 296 | 0 / 0 | 296 / 296 |
| `_check_actions`, `test_uniform_matches_…` | manifold / corewise | 348 / 348 | 0 / 0 | 348 / 348 |
| `_check_actions`, `test_plain_kinds_match_…` | manifold / corewise / shared | 333 / 333 / 144 | 0 | 333 / 333 / 144 |
| `_check_actions`, `test_derivative_kinds_match_…` | manifold / corewise / shared | 222 / 222 / 96 | 0 | 222 / 222 / 96 |
| `_check_actions`, `test_shared_uniform_matches_…` | shared | 354 | 0 | 354 |
| `TestUniformGeometryOps` (2 tests, `v1`, `v2`) | `UT3Variations.randn_like` | 160 each | 160 | 160 (0 without `False`) |
| `test_scale_none_is_the_pre_s7b_residual` (`_K_variations`) | `UT3Variations.randn` | 1575 | 1575 | 1575 |
| `test_project_is_identity`, `test_randn_zero_padding` (`_randn_variations_at`) | raw draw | 35 / 3488 | 35 / 3488 | 35 / 3488 |

The uniform-manifold and shared rows now carry junk that they never had before: the brief asked for
`zero_padding=False` for every uniform geometry, and before this change those randns always zeroed. All of these
tests pass with junk in the padding. **No finding: nothing leaks.**

## Gate

- **Doctests** of the 3 changed modules: 16 passed.
- **Changed test files, each run alone:**
  - `test_uniform_manifold`: 105 passed
  - `test_uniform_frame_variations_format`: 81 passed
  - `backend/test_uniform_fitting`: 22 passed
  - `test_fitting`: 54 passed
  - `test_oracle_sweep`, always-on tier: 5 passed, 2 skipped, 12,790 subtests
- **Slow tier**, `T3TOOLBOX_SLOW_TESTS=1 tests/test_oracle_sweep.py`, run serially: 7 passed, 12,790 subtests
  (27 min).
- **Full suite** (`-v -n 2`): 2,095 passed, 7 skipped, 1 xfailed, 96,254 subtests. Compared with the baseline
  `suite_randn.log` by `k1/tally.py`, it differs only in the 2 new nodes (+2 tests, +11 subtests). The log is
  `/tmp/claude-1000/-home-nick-repos-T3Toolbox/7a03b046-9177-4c43-923a-b31595edb27e/scratchpad/randn_kw/suite_kw.log`.
- **Floor environment (`tttt`)**, the 4 changed test files: 105, 81, 22 and 54 passed.
  `test_oracle_sweep` was not run on the floor.

## Release note

`UT3Variations.randn` and `randn_like` now zero the padding by default. The uniform geometries' `randn` /
`randn_like` (and the shared wrappers over a uniform base) take `zero_padding=False` to keep the raw `N(0, 1)`
draw in the padding.
