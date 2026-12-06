# Survey: the uniform randns and the tests that took their junk from them (2026-12-05)

Read-only survey asked for by the maintainer (decision 207). Question: which tests used a uniform random
constructor as their source of junk in the padding, and so lost it when `d8bc281f` (corewise `project` /
`retract` / `utv_to_ut3` zero what is new) and `402ee628` (`UNIFORM_COREWISE.randn` zeroes the padding)
landed? Plus a proposal for a keyword that keeps the junk on request.

"Before" means `d8bc281f^` (= `3430ffb0`), the tree before both of today's changes. (The brief said
`8703225c^`, but that commit *is* `d8bc281f`.) Scripts and raw records:
`/tmp/claude-1000/-home-nick-repos-T3Toolbox/7a03b046-9177-4c43-923a-b31595edb27e/scratchpad/randn_survey/`
(`measure.py`, `helpers.py`, `randn_probe.py` (a pytest plugin), `summary_head2.txt`).

## Part A: the uniform random constructors

Measured on shape `(5, 6, 7)` with Tucker ranks `[[2,3],[3,4],[2,3]]` and TT ranks `[[1,1],[2,3],[2,3],[1,1]]`.
The ranks vary over a stack `C = (2,)`, and the tangent stack is `K = (3,)` where it applies. The table counts
the padded entries that are non-zero. Every padded slot holds a draw, so "junk" means all of them.

| Constructor | Returns | Padding now | Padding before | Changed today |
|---|---|---|---|---|
| `backend.ut3_constructors.ut3_corewise_randn` | UT3 data | 0 | 0 | no (always masked) |
| `UniformTuckerTensorTrain.randn` | UT3 | 0 | 0 | no |
| `UT3Frame.random_orthogonal` / `random_orthogonal_like` | frame | 0 | 0 | no (built by orthogonalization) |
| `UT3Variations.randn` / `randn_like` (`_filled`) | variations | **junk** (208 of 208) | junk | no |
| `uniform_manifold._randn_variations_at` (private) | variations | **junk** (624 of 624) | junk | no |
| `UNIFORM_MANIFOLD.randn` / `randn_like` / `random_orthogonal` | tangent | 0 (frame 0) | 0 | no (Π masks) |
| `UNIFORM_COREWISE.randn` / `randn_like` | tangent | **0** | **junk** (624 of 624) | **yes, `402ee628`** |
| `shared(UNIFORM_MANIFOLD, ·).randn` / `randn_like` | tangent | 0 | 0 | no |
| `shared(UNIFORM_COREWISE, ·).randn` / `randn_like` | tangent | 0 | 0 | no (the tied projection already zeroed) |
| `backend.common.randn` | a raw array | n/a | n/a | n/a (has no masks) |

That is 8 constructor families (13 entry points). Only `UNIFORM_COREWISE.randn` and `randn_like` changed. The
weight classes (`UT3Weights`, `UT3FrameWeights`) and `UT3Tangent` have no random constructors. The backend
geometry ops (`backend/geometry.py`) have no randn.

## Part B: the tests

**Method.** I instrumented `UniformCorewiseGeometry.randn` and `UT3Variations.randn` in a pytest plugin and
recorded, for each test node: the call site in `tests/`, the number of padded slots, and how many of them are
non-zero. The plugin ran over the 15 test files that reference these constructors: 607 tests passed and 118
nodes made a uniform random object. `test_dispatch.py` and `test_oracle_sweep.py` timed out under the
instrumentation, so I read them instead. Under the old code, the "before" count of every
`UNIFORM_COREWISE.randn` record equals its padded-slot count, because the old code returned the raw draw
(Part A). I re-ran the main helpers in both trees to check:

| Helper (all its configurations) | Padded slots | Non-zero now | Non-zero before |
|---|---|---|---|
| `test_uniform_manifold._make_corewise_tangent` over `_CONFIGS` | 1755 | 0 | 1755 |
| `test_uniform_manifold._hetero_corewise` | 262 | 0 | 262 |
| `test_uniform_probing._uniform_tangent` over `_CONFIGS` | 840 | 0 | 840 |

### Class (1): relied on junk and lost it today

**No test is vacuous now.** The only vacuous one was `test_project_is_identity`, already repaired. What remains
are tests that got **weaker**: an assertion inspects the padding, or compares whole supercores (padding
included) between two implementations, and the input padding used to hold junk.

| Test | Where the junk came from | What it verifies | What it lost |
|---|---|---|---|
| `tests/oracle_sweeps/sweep_models.py:156-164`, run by `test_oracle_sweep.py::TestO2ModelOracleSweep::test_full_sweep` (always on), uniform-corewise rows | `geom.randn(model.frame)` (`UNIFORM_COREWISE.randn`) | `LocalModel` vs dense ground truth, plus `packed_pad_zero`: the packed `J p` has zero padding | `packed_pad_zero` can no longer catch junk from `p` leaking into the padding of `J p`. It only catches the engine writing there by itself. Measured: with a raw-draw `p` (19 non-zero padded slots) the engine still gives zero padding, so the library is fine today and only the check got weaker. |
| `tests/test_fitting.py:1078` `_check_actions`, used by `TestExactLocalModel::test_uniform_matches_…`, `test_plain_kinds_match_…`, `test_derivative_kinds_match_…` (and `test_shared_uniform_matches_…`, which never had junk because the shared randn was always zero), uniform-corewise rows | `geom.randn(m.frame, stack_shape=K)` | Every action of the frontend exact model equals its backend twin, **bit for bit, on whole supercores** | The padding half of the bitwise comparison: before, front and back had to treat junk identically. Measured padding: 348, 333 and 222 slots, 0 non-zero now. |
| `tests/test_fitting.py:584` `TestUniformLayerLocalModel::test_matches_backend_local_model`, corewise rows | `geom.randn(fmodel.frame)` | Frontend `gn_hessian` equals the backend `hvp`, bitwise on whole supercores | The same: 296 padded slots, 0 non-zero now. |

### Class (1), incidental: lost junk, but the assertions read only real slots or dense output

These tests compare against the ragged twin or a dense oracle, where `to_t3tangent` / `to_dense` drop the
padding. Junk in the input used to make them catch an op that *reads* padding into real slots. They are not
about padding, and each property is covered by a test that makes its junk explicitly (named in the last column).

| Tests (nodes) | Source | Explicit-junk cover |
|---|---|---|
| `test_uniform_probing`: `TestUT3TangentForward{,Derivatives}` ×4 each, `TestUT3TangentTranspose{,Derivatives}` adjoints ×4 each, `test_transpose_masks_are_gauge`; the six `*Hardening` tests (their garbage comes from `_corrupt`, so they are unaffected) | `_uniform_tangent` (l. 56) | `test_forward_garbage_robust`, `test_transpose_garbage_robust` (`_corrupt`, +1e3) |
| `test_uniform_manifold::TestUniformCorewiseGeometry::test_inner_and_norm`, `test_retract` | `_make_corewise_tangent`, `_hetero_corewise` | `test_equality_semantics::test_tangent_reductions_ignore_the_padding`; `test_junk_coverage` rows `UNIFORM_COREWISE.retract` / `.project` |
| `test_uniform_manifold::TestUniformGaugeOperandScale` (5 tests, through `_u_near_pair.noisy`, l. 1409, and l. 1485/1511) | `CW.randn` at 1e-15 / 1e-6 scale | `test_stack_tangents_and_garbage_padding` (`_corrupt`) |
| `oracle_sweeps/sweep_exact.py:209-210` (exact Hessian vs dense oracle, uniform corewise) | `geom.project(geom.randn(...))` | `test_junk_coverage` |
| `test_sharing::TestUniformSharedTangentStacked` (6 tests, `v_raw` l. 1809; l. 1883) | `UNIFORM_COREWISE.randn` | `test_garbage_robust_stacked` (+1e3) |
| `test_packed_frontend` (15 nodes, `uniform_point` l. 667, l. 341/394/409/965), `test_frontend_sampling` (11 nodes, `setUp` l. 85), `test_least_squares_oracle` l. 143, `test_oracle_data_space` l. 650, `test_uniform_weighted` l. 451/716, `test_fitting` l. 240/603, `test_uniform_manifold` l. 1332/1338, `test_dispatch::test_jit_uniform_probing` / `test_jit_uniform_derivatives` | `UNIFORM_COREWISE.randn` | not needed: these test packing, dispatch, the engine's names, weighting, finiteness or jit, not padding |

### Class (2): relies on junk and still gets it

| Test | File:line | Source of the junk | Meant to verify | Would it lose the junk if `UT3Variations.randn` zeroed by default? |
|---|---|---|---|---|
| `TestUniformCorewiseGeometry::test_project_is_identity` | `test_uniform_manifold.py:1277` | `_randn_variations_at` | Corewise `project` zeroes the padding. It asserts that the input padding is non-zero ("has teeth"). | Yes, unless `_randn_variations_at` keeps the raw draw (it is private; see Part C) |
| `TestUniformCorewiseGeometry::test_randn_zero_padding` | `test_uniform_manifold.py:1295` | `_randn_variations_at` | `randn` keeps the real slots and zeroes the padding. It asserts that the raw draw's padding is non-zero. | Same |
| `TestUniformGeometryOps::test_ops_match_frontend`, `test_masks_loop_invariant_across_points` | `tests/backend/test_uniform_fitting.py:70-71` | `UT3Variations.randn_like(frame)` | The backend geometry ops equal the frontend geometry. `project` and `retract` are compared with `np.allclose` on whole supercores, so the padding agreement is checked only because the input has junk. | Yes (implicit reliance: 320 junk slots today) |
| `TestUniformGaugeOperandScale::test_scale_none_is_the_pre_s7b_residual` | `test_uniform_manifold.py:1434` (through `_make_tangent` → `_K_variations`, l. 48) | `UT3Variations.randn` | The default gauge residual equals a frozen reference implementation, **bitwise** | Yes (implicit: on junky input, the bitwise comparison also covers padding handling) |

Other users of `UT3Variations.randn`: 31 more nodes through `_K_variations` in `test_uniform_manifold`, and 4
nodes in `test_uniform_frame_variations_format` (`randn_like`, l. 652-723). They compare against ragged or
dense, check masks, or test structure, so for them the junk is incidental. `TestGarbageInputRobustness` gets its
junk from `_corrupt`, so it does not depend on the randn.

**Count of class (3) (do not care about the padding), from the 118 instrumented nodes plus what I read in the
two files that timed out:** 76 nodes use `UNIFORM_COREWISE.randn`. Of those, 6 are class (1)-weakened (the
`test_fitting` rows above, plus the O2 sweep node) and about 50 are class (1)-incidental. The rest care about
nothing in the padding. Of the 43 nodes that use `UT3Variations.randn`, 6 are class (2) and 37 are incidental or
class (3). Read with the remaining reading in mind: none of the class (3) nodes asserts on the padding.

**The shared helpers are unaffected.** `tests/test_junk_coverage.py` (`Env` takes the ragged `MANIFOLD.randn`,
then calls `dirty(...)`), `tests/_hostile.py` (`dirty` / `point_pair` with a private generator),
`tests/_fits.py` and `tests/_derivative_data.py` (neither calls any randn), and `UniformCase`
(`test_sampling_uniform.py`, `junk_like`) all make their junk explicitly. None of them calls a uniform randn.

## Part C: the option (proposal)

**Keyword:** `zero_padding: bool = True`. The glossary's word is *padding*, and "junk" is test and padded-frame
vocabulary (`_hostile`'s `junk=` keyword takes a *kind* of junk, which a library randn does not need). With
`zero_padding=False`, the padding holds **the raw `N(0, 1)` draw**, which is what `UNIFORM_COREWISE.randn`
returned before today.

**Which functions get it:**

- `UNIFORM_COREWISE.randn` / `randn_like`. Meaningful: `False` returns `UT3Tangent(frame, raw)` without the
  `project`. This is the exact old behaviour, with the same real slots for the same seed.
- `UNIFORM_MANIFOLD.randn` / `randn_like` / `random_orthogonal`. Meaningful but new: Π on the real slots, with the
  raw draw's padding put back by selection. The result is a gauged tangent with junk padding, which is a good
  input for the gauge checks, `inner` and `retract`, whose padding is don't-care. This was never the behaviour,
  so it is opt-in only.
- `SharedGeometry.randn` / `randn_like`. Passes the keyword through. The tied projection zeroes the padding, so
  `False` must put the base draw's padding back after the projection, the same way as the manifold case.
- `UT3Variations.randn` / `randn_like`. These return junk today, so a default of `True` changes their behaviour:
  this is the **decision for you**. Making it the default makes "every uniform randn returns zero padding unless
  asked" true without exceptions. The cost: the four class (2) tests and `_randn_variations_at` (which must
  keep the raw draw) pass `zero_padding=False`.
- `UniformTuckerTensorTrain.randn` (and the backend `ut3_corewise_randn`). Optional. They always zeroed, and
  `False` would mean finite junk in a point's padding. Tests already get that from `_hostile.point_pair`, so I
  would leave these out.
- Not `UT3Frame.random_orthogonal`. The frame comes out of an orthogonalization, and "not zeroed" has no
  natural meaning there.

One subtlety: the geometries are used **generically**. `_check_actions` and `sweep_models` loop over ragged and
uniform geometries alike, so a keyword that only the uniform randns accept forces those tests to branch. I
recommend that the ragged `MANIFOLD` / `COREWISE` / shared randns accept `zero_padding` too and ignore it (the
ragged layer has no padding), so that the `Geometry` protocol's `randn` keeps one signature.

**Signature** (`uniform_manifold.py`):

```python
    def randn(
            self,
            frame:         ubv.UT3Frame,
            stack_shape:   typ.Tuple[int, ...] = (),   # extra tangent stack K
            zero_padding:  bool = True,                # False: the padding keeps the raw N(0, 1) draw
    ) -> UT3Tangent:  # raw random tangent at frame (ungauged)
        ...
        raw = UT3Tangent(frame, _randn_variations_at(frame, stack_shape))
        return self.project(raw) if zero_padding else raw
```

**How the class (1) tests get their junk back:** `sweep_models.py:156-157` and `_check_actions` (`test_fitting.py:1078`)
call `geom.randn(model.frame, zero_padding=False)`, which needs the protocol-wide keyword or a branch on `rep`.
`test_fitting.py:584` does the same. If you want the incidental class (1) tests back as they were,
`_make_corewise_tangent`, `_uniform_tangent`, `_hetero_corewise` and `_u_near_pair.noisy` each take the keyword
in one place.

**Size:** about 25 to 40 library lines (signatures, docstrings, one select helper for the manifold and shared
cases, and the `_filled` change if `UT3Variations` is included), plus 5 to 10 lines across the tests. Add a test
that `zero_padding=False` gives non-zero padding with the same real slots.

**Alternatives:**

1. *No library change:* the tests that want junk build it themselves, from `_randn_variations_at` (as the two
   repaired tests do) or with `_hostile.dirty(…, 'finite')` on the randn output. This is zero API surface, and
   the junk is stronger: N(0, 1) junk is the size of the real entries, so a leak can hide under a tolerance,
   while `_corrupt` and `_hostile` use 1e3, inf and nan.
2. *A test helper* `junked(tangent, kind)` in `tests/_hostile.py` that dirties any uniform object's padding by
   its own masks. The K7 "design B" pattern, applicable everywhere.

**Recommendation:** add the keyword as asked, on the geometry randns (all three, ragged accepting and ignoring
it) and on `UT3Variations.randn` / `randn_like`, default `True`. In the weakened class (1) tests, prefer
alternative 2's hostile junk over `zero_padding=False`, because a check meant to catch leaks is stronger with
1e3, inf or nan than with N(0, 1). The keyword serves users and quick tests; the helper serves tests whose
subject is the padding.
