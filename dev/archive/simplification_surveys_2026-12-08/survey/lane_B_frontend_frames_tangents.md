# Lane B: the ragged frame / variations / tangent frontend

Files read in full: `t3toolbox/frame_variations_format.py` (1,912 lines, "FV"), `t3toolbox/manifold.py`
(1,584 lines, "MF"), the ragged half of `t3toolbox/backend/optimization/geometry.py` (lines 1-665),
`docs/frame_variations.md`, `docs/contributor/numerical_contract_catalog.md`. Read in part:
`fitting.py` 680-760 and 960-990, `shared_geometry.py` 200-260, `safety.py` 149-260, `tv_operations.py`
89-146 and 756-816, `fv_conversions.py` 30-41, `probing.py` 92-120.

Usage counts come from a regex count script over `t3toolbox/` (excluding the two lane files, reported
as "self"), `tests/`, `examples/` (`.py`) and `docs/` (`.md`); the script is at
`/tmp/claude-1000/s/525195514197/scratchpad/survey/laneB/count.py`. Several method names
(`corewise_inner`, `is_gauged`, `allclose`, `corewise_equal`, `orthogonalize`, `to_vector`,
`has_minimal_ranks`, `reverse`, `stack`, ...) are shared with the uniform twins or with
`TuckerTensorTrain`; for those a count of `.name(` is **ambiguous** and is marked so. Where I could
anchor on the class (`T3Frame.from_t3(`, `T3Tangent.zeros_like(`) the count is exact for that
spelling but misses calls on an instance.

Two facts were confirmed by running a few-second snippet (numpy, `d = 3`):

- `T3Tangent.allclose(u, MANIFOLD.project_oblique(u))` is `False` although the two represent the same
  dense tensor (verified `np.allclose` on `to_dense()`).
- `T3Tangent(*t3_orthogonal_representations(x))` represents `2d · x` (relative error 3e-15 against `6x`), not
  `x` and not a meaningful tangent.

---

## 1. Map

The mathematics: a point `x` on the fixed-rank manifold; at `x` an orthonormal **frame** of four core
families `D, U, L, R`; **variations** `(V, H)`, the coordinates of a tangent in that frame; a
**tangent** = frame + variations; under the gauge conditions the coordinate dot is the
Hilbert-Schmidt metric; optionally a **diagonal metric on the coordinates** (weights); a **geometry**
= how to build the frame, project, retract, and measure.

| Module | Holds | In terms of the mathematics |
|---|---|---|
| `frame_variations_format.py` | `T3Frame` (39 members), `T3Variations` (37), `T3FrameWeights` (20), `check_fv_pair`, `check_fw_pair`, `fv_to_t3`, `t3_orthogonal_representations`, `t3svd_orthogonal_representations`, `fv_absorb_weights`, `fv_aligned_padded_frame` (+ 2 private helpers) | the frame at a point and how to build it; the coordinate pair; the coordinate metric; the padded-frame start of a rank increase |
| `manifold.py` | `manifold_dim`; `T3Tangent` (61 members); `ManifoldGeometry` (11), `CorewiseGeometry` (7), singletons `MANIFOLD`, `COREWISE`; operand-scale helpers (6 private) | the tangent vector, its arithmetic, its sampling maps and their adjoints; two geometries (the manifold with HS metric; the over-parametrized core space with Euclidean metric) |
| `backend/optimization/geometry.py` (ragged part) | `ManifoldGeometryOps`, `CorewiseGeometryOps` (frozen, `groups` = sharing partition), `fv_base_point_tangent`, `t3_left_orthogonal_norm_sq`, curvature data | the same two geometries on raw tuples, with the members an optimizer needs (precompute, point norm, base-point tangent, curvature lift); **not** called by `manifold.py` |

How they call each other. `manifold.py` imports `frame_variations_format` as `bvf` and calls backend
`tv_operations`, `fv_operations`, `probing`, `apply`, `entries`, `packing`, `padded_frames`,
`corewise` directly. **The frontend geometries do not call the backend geometries.** The link between
the two geometry hierarchies is a lookup by object identity in `fitting.py:738-753`
(`if geometry is t3m.MANIFOLD: return bgeo.ManifoldGeometryOps()`), and sharing is a third frontend
class, `shared_geometry.SharedGeometry`, which dispatches on `self.base is t3m.COREWISE / ...` over four
bases (`shared_geometry.py:228-248`).

Size: FV has 100 public members, 84 with ≤ 3 code lines; MF 77 public, 61 with ≤ 3. Shape validation
in this lane: `T3Frame.validate` (81 of its lines are validation), `T3Variations.validate` (30),
`check_fv_pair` (30), `check_fw_pair` (22), `T3FrameWeights.validate` (10), `stack_tangents` /
`stack_frame` (30): about 200 lines, for the matcher arc.

---

## 2. Call stacks

**(a) `MANIFOLD.project(v)`** — the gauge projection Π.

| Step | Where | What it adds |
|---|---|---|
| 1 | `MF:1217` `ManifoldGeometry.project` | safe-mode check, unwrap, re-wrap |
| 2 | `MF:1114` `_require_orthogonal_frame` | `checks_active`, tolerance pick, `require(...)` |
| 3 | `FV:351` `T3Frame.is_orthogonal` → `FV:293` `orthogonality_residual` (cached) → `fv_operations.fv_frame_orthogonality_residual` | the check itself, contracted once per frame object |
| 4 | `tv_operations.py:89` `tv_orthogonal_gauge_projection` | **the mathematics**: `H - L(LᵀH)`, `V - (VDᵀ)D` per core (hand einsums, not `contract`) |
| 5 | `FV:807` `T3Variations(...)` → `validate` (30 lines); `MF:108` `T3Tangent(...)` → `validate` re-runs `frame.validate()` + `variations.validate()` + `check_fv_pair` | structural re-validation, three times for one result |

Forwarding layers: 1 (only forwards + check). Two levels of check (2, 3) wrap one backend call.

**(b) `u + w`** — tangent addition.

| Step | Where | What it adds |
|---|---|---|
| 1 | `MF:428` `__add__` | |
| 2 | `MF:401` `_check_same_tangent_space` → `_frame_core_shapes` (MF:1108) → `safety.frames_equal_or_skip` (safety.py:242) | structural shape compare always; numerical compare of all frame cores when `u.frame is not w.frame` |
| 3 | `corewise.corewise_add` | **the mathematics** (coordinate sum) |
| 4 | `T3Variations(...)`, `T3Tangent(...)` | triple validation, as in (a) step 5 |
| 5 | `MF:1521` `_record_sum_gauge_scale` → `_operand_gauge_scale` ×2 → `corewise_norm` ×2 → `_record_gauge_scale` (writes into `vars(t)`) | two extra norms per `+` in safe mode, only to scale a later gauge check |

One line of mathematics; the rest is checking and bookkeeping.

**(c) `MANIFOLD.inner(a, b)`**

| Step | Where | What it adds |
|---|---|---|
| 1 | `MF:1253` | |
| 2 | `a._check_same_tangent_space(b)` | as (b) step 2 |
| 3 | `T3Frame.is_orthogonal` (cached) | ORTH check |
| 4 | `T3Tangent.is_gauged` ×2 → `gauge_residual` (cached per object) → `tv_gauge_residual(..., scale=_gauge_scale)` | GAUGE check: `DVᵀ`, `LᵀH` grams per core, divided by `max(‖v‖, operand scale)` |
| 5 | `corewise.corewise_stack_dot` | **the mathematics** |

On a new tangent object every call (each CG iterate is a new object), step 4 costs a few times step 5.

**(d) `v.probe(ww)`**

| Step | Where | What it adds |
|---|---|---|
| 1 | `MF:700` `T3Tangent.probe` | input check, unwrap (2 code lines; 52 docstring lines) |
| 2 | `packing.check_vectors` | structural |
| 3 | `probing.py:92` `tv_probe` → `sampling_variables(...)` | engine entry (layout check + one call) |
| 4 | the engine | the mathematics (lane covering sampling) |

Thin and right-shaped; the frontend method is a named entry, as the architecture intends.

**(e) `MANIFOLD.frame(x)`** → `MF:1170` → `FV:1357` frontend `t3_orthogonal_representations` → 
`fv_conversions.t3_orthogonal_representations` (the sweep) → wraps **both** outputs (`T3Frame`,
`T3Variations`), and `MANIFOLD.frame` discards the second. Three public spellings sit on this path:
`MANIFOLD.frame(x)`, `T3Frame.from_t3(x)` (FV:646), `t3_orthogonal_representations(x)[0]`.

---

## 3. Findings

| id | cat | one line | size | conf. |
|---|---|---|---|---|
| B1 | 1, 3 | `T3Variations` is a second class for one concept: in the library it is only ever built to be wrapped in a `T3Tangent` | ~350 lines of class, ~17 wraps in MF | high |
| B2 | 1 | Frontend and backend geometries are two parallel hierarchies, not a wrapper over a backend; joined by an identity lookup; sharing is a third wrapper class | MF 1108-1483 + `shared_geometry.py` 439 | high |
| B3 | 1, 2iv | The corewise frame is `(B,G,G,G)` in the frontend and `(B,G)` in the backend; `fitting.py` translates, `COREWISE.retract` guesses the kind from shapes | ~30 lines + a guard that cannot always tell | high |
| B4 | 2iv | `T3Tangent.allclose` compares coordinates, so two representations of one tangent compare unequal (contradicts the stated equality rule) | 10 lines | high (verified) |
| B5 | 2iv, other | `MANIFOLD.inner/norm` demand gauged operands instead of returning the gauge-invariant HS value; this check is what the operand-scale machinery exists to serve | ~45 lib + ~15 backend + ~150 ragged and ~150 uniform test lines | high (what), medium (cost) |
| B6 | 3 | Six inner/norm spellings for one coordinate dot | 6 members | high |
| B7 | 3 | Constructor family: ~16 ways to make a frame, variations or tangent, many one-liners of each other | ~16 members | high |
| B8 | 3 | Frame/tangent delegating accessors and one-liner predicates (`T3Tangent.is_orthogonal` = `frame.is_orthogonal`, ...) | ~14 members | high |
| B9 | 2i, 3 | `corewise_equal` on each of 4 classes: bitwise equality, no library logic uses the methods | 4 methods | high |
| B10 | 3 | `allclose` on `T3Variations`, `T3FrameWeights` are the same 13 lines twice (and twice more on the uniform side) | ~26 lines here | high |
| B11 | 4, 2iv | The second output of `t3_orthogonal_representations` is called "variations" but is the backend's "centers": as a tangent it is `2d · x` | naming + one docstring example | high (verified) |
| B12 | 1 | `T3Tangent.validate` re-validates frame and variations already validated; every arithmetic result is validated three times | 2 lines | high |
| B13 | 1 | Minimal-rank reduction and "structurally zero" written three times (FV `_old_frame_data`, `optimizers._ragged_minimal`, backend `uniform_minimal`); `_structurally_zero` twice | ~15 lines | medium |
| B14 | 3 | `T3FrameWeights.concatenate/kronecker/sqrt/reverse/stack/unstack`: mirrors of `T3Weights` with no library caller; `concatenate`/`kronecker` have no clear meaning for a metric on one frame's coordinates | 6 members | medium |
| B15 | 3 | Padded-frame feature has three public entries in this lane (`T3Frame.padded`, `T3Tangent.align_padded`, `fv_aligned_padded_frame`) beside the geometry-ops member | 3 members | medium |
| B16 | 3 | `fv_to_t3` (one single-core term of a tangent) and `check_fv_pair` / `check_fw_pair` public | 3 functions | medium |
| B17 | 4 | Names: `MANIFOLD.random_orthogonal` returns a tangent, `T3Frame.random_orthogonal` a frame; frontend `fv_absorb_weights` / `fv_aligned_padded_frame` share names with backend functions of other types | naming | high |
| B18 | other | `T3Tangent.data` is `(frame, variations)` objects, not arrays, unlike every other `.data` | 1 member | high |

### B1. `T3Variations` as a class of its own (cat 1, 3; high)

*Where.* `FV:807-1180` (class, 37 members); every library use outside the class:
`fitting.py:730`, `shared_geometry.py:231, 248, 361, 365`, and 17 `bvf.T3Variations(` in `manifold.py`
— all of the form `T3Tangent(frame, T3Variations(*raw))`. Other library mentions are the
uniform↔ragged converters (`uniform_frame_variations_format.py:745-770`) and `T3FrameWeights.is_consistent_with`
(`FV:1552`, which accepts either a tangent or variations).

*What is there.* A frozen pair of core tuples with its own validation, arithmetic (`__add__`,
`__sub__`, `__mul__`, `__neg__`, `sum_stack`), constructors (`zeros`, `randn`, `unit`, `zeros_like`,
`randn_like`, `from_vector`), `allclose`, `corewise_equal`, `reverse`, `save`/`load`, `to_jax`/`to_numpy`/`copy`,
`size`, `data_size`, and a "split-agnostic" `stack_shape = K + C` (FV:853) that exists because the
variations do not know their frame.

*Why it may be more than is needed.* Mathematically the variations are coordinates *in a frame*;
apart from one they denote nothing. `T3Variations.size` (FV:913) returns `prod(shape)` "of the
represented dense tensor", but the variations alone represent none. Its arithmetic duplicates
`T3Tangent`'s without the same-frame check (no library caller: `.sum_stack(` lib=0 on this class;
T3Tangent arithmetic calls `cw.*` directly, MF:433-447). The K/C split is "recovered" at the tangent
(MF:231) only because it was lost by separating the two.

*Options.*
1. `T3Tangent` holds `frame`, `tucker_variations`, `tt_variations` directly (three fields); its
   `.variations` becomes the plain tuple `(V, H)`. The constructors move to `T3Tangent` (most already
   exist there: `zeros`, `unit`, `from_vector`). `MF` code becomes `T3Tangent(frame, *raw)`.
2. Keep `T3Variations` as a bare frozen pair (fields, `data`, `validate`, pytree), delete its arithmetic,
   `allclose`, `corewise_equal`, `size`, `*_like`, `sum_stack`, `reverse`.

*What would be lost.* A user handle for coordinates without a frame (e.g. for
`T3FrameWeights.is_consistent_with(variations)`, `fv_absorb_weights(variations, W)`). Tests: the class
appears in `test_frame_variations_format.py`, `test_manifold.py`, `test_dispatch.py`,
`test_equality_semantics.py`, `test_sharing.py`, `test_sampling_typed.py`, `backend/test_geometry.py`;
3 examples. The uniform twin `UT3Variations` would follow, or the layers would differ.

*Size.* Option 1 removes ~350 lines of class (~60 of code) and simplifies ~20 wrap sites; tests touching
`T3Variations` directly: order of 100 lines.

*Question for Nick.* Does a frontend class exist for every mathematical object, or only for objects
that mean something on their own? Here the variations are coordinates that need a frame to mean
anything; the same principle would settle `UT3Variations` and `T3FrameWeights` (B14).

### B2. Two geometry hierarchies (cat 1; high)

*Where.* Frontend `ManifoldGeometry` (`MF:1133-1367`, 11 members), `CorewiseGeometry` (`MF:1370-1478`,
7 members), `SharedGeometry` (`shared_geometry.py:75-389`). Backend `ManifoldGeometryOps`
(`geometry.py:290-543`, 18 members), `CorewiseGeometryOps` (`geometry.py:546-659`, 15 members). Joined
by `fitting.ragged_backend_geometry` (`fitting.py:738-753`) and `fitting.py:995-1010` (identity tests).

*What is there.* The frontend geometry methods call `tv_operations` directly (`MF:1233`, `1250`,
`1317`, `1339-1342`) — not the backend geometry. What each layer does:

| Member | Frontend `MANIFOLD` | Backend `ManifoldGeometryOps` |
|---|---|---|
| frame | `t3_orthogonal_representations(x)[0]` | same sweep, returns `(frame, centers)` |
| project | safe-mode ORTH + `tv_orthogonal_gauge_projection` | same call, + `groups` / `aux` for sharing |
| retract | ORTH + `tv_retract` | same, + sharing |
| inner | same-frame + ORTH + GAUGE + `corewise_stack_dot` | `corewise_stack_dot` |
| norm, project_oblique, project_ambient, transport, randn, randn_like, random_orthogonal | here only | — |
| base_point, point_norm_sq, point_tangent, zero_point_frame, precompute, curvature_*, lift*, aligned_padded_frame, require_frame_structure, with_sharing, with_frame, point_data, stack_shape | — | here only |
| sharing | a separate wrapper class with four-way `is` dispatch | a field `groups` |

So the frontend is not a second layer over the backend geometry: it is a parallel implementation of
the overlapping part (frame, project, retract, inner), plus safe-mode checks and a few user-facing
extras, and the sharing variant is a third class.

*Why it may be more than is needed.* The project guide's model is "a method unpacks `.data`, calls a
backend function and re-wraps". Here the backend function to call already exists, with sharing as a
field. The identity lookups (`is t3m.MANIFOLD`) and the four-way dispatch in `SharedGeometry` exist
only because the two hierarchies are separate.

*Options.*
1. Frontend `ManifoldGeometry` holds a backend ops object (`ops: ManifoldGeometryOps`); its methods are
   check + `self.ops.project(frame.data, v.variations.data)` + wrap. `MANIFOLD = ManifoldGeometry(ManifoldGeometryOps())`;
   `shared(MANIFOLD, s) = ManifoldGeometry(ops.with_sharing(s, shape))` (the shape-dependence of
   `canonical_groups` needs a look). `SharedGeometry` and `ragged_backend_geometry` go; fitting reads `geometry.ops`.
2. Leave as is, documenting that the frontend geometry is the checked user surface and the backend
   geometry the optimizer's interface.

*What would be lost.* Nothing mathematical; option 1 is a refactor touching `fitting.py`,
`optimizers.py`, `shared_geometry.py` and their uniform twins. Risk: the frontend corewise frame
disagrees with the backend's (B3), which option 1 must settle first.

*Size.* `SharedGeometry` is 439 lines (other lane may report it); ~40 lines of dispatch in fitting.

*Question for Nick.* Should each mathematical geometry be one object across layers (frontend = checked
wrapper of the backend object), with sharing as one of its parameters? This principle also settles the
uniform geometries (`UNIFORM_MANIFOLD` and `UniformManifoldGeometryOps`).

### B3. The corewise frame is two different things (cat 1, 2iv; high)

*Where.* Frontend `COREWISE.frame` → `fv_conversions.t3_corewise_frame` = `(B, G, G, G)` (`MF:1408`,
`fv_conversions.py:30-41`). Backend `CorewiseGeometryOps.frame` = `(B, G)` (`geometry.py:567-576`,
"the frame is the point itself (P16)"), and `_require_frame_form` refuses `(B,G,G,G)` there as a silent
wrong answer (`geometry.py:269-286`). Translation: `fitting.py:972-980`. Guess: `COREWISE.retract`
(`MF:1468-1475`) tells a corewise from a manifold frame by comparing up and left core shapes, and its
docstring admits it cannot when the shapes coincide.

*What is there.* The §6.3 substitution `(U, L, R) → G` makes a corewise tangent look like a manifold
tangent at a non-orthonormal frame, so the same `tv_*` formulas compute `dΦ(B,G)[dB, dG]`. That is
correct mathematics. But the sampling engine reads `(B,G,G,G)` as a *manifold* call (verified:
`frame_form(COREWISE.frame(x).data) == ('ragged', 'manifold')`, `frame_form(x.data) == ('ragged', 'corewise')`),
so a frontend corewise tangent's `probe/apply/entries` takes the manifold path, where (per the backend
docstring, `geometry.py:550-552`) the corewise path runs each sweep once. I did not measure the cost.

*Options.* (a) The frontend corewise tangent's frame becomes the point: `T3Tangent.frame` may be a
`TuckerTensorTrain` (or `T3Frame` grows a corewise form). (b) Keep `(B,G,G,G)` in the frontend and let
the frontend sampling methods pass `(B, G)` to the engine when the frame is corewise — but that needs
the kind to be known, which (c) a `kind` field on the frame or tangent would supply. (d) Leave it.

*What would be lost.* (a) changes the type of `tangent.frame` for one geometry; every `t.frame.data`
reader would have to accept two forms (the engine already does, `frame_form`).

*Question for Nick.* Is a corewise tangent "a tangent at a degenerate frame" (one class, the frame is
`(B,G,G,G)`) or "a tangent at a point" (the frame is the point)? The backend has chosen the second; the
frontend the first.

### B4. `T3Tangent.allclose` is gauge-dependent (cat 2iv; high, verified)

*Where.* `MF:565-585`. *What.* `dn = (self - other).corewise_norm()` against the coordinate norms.
`u` and `MANIFOLD.project_oblique(u)` represent the same tensor but `allclose` returns `False`. The
equality rule in `common.ExplicitEquality` (`common.py:553`) says `allclose` is "numerical equality of
what the objects REPRESENT"; `T3Frame.allclose` follows it (base point via `to_t3`, FV:699-712),
`T3Tangent.allclose` does not.

*Options.* (1) Compare represented tensors: oblique-project both, then the coordinate compare (one gauge
projection each; exact on an orthonormal frame). (2) Compare `(self - other).to_t3()` by HS norm (no
orthonormality needed; doubled ranks). (3) Keep, and say "coordinate equality". (4) Remove; users compare
`to_dense()` or call `MANIFOLD.norm(MANIFOLD.project_oblique(a - b))`.

*Users.* `.allclose(` is shared with every class; count ambiguous. *Size.* ~10 lines either way.

*Question for Nick.* For a representation with a gauge, does "close" mean the same represented object
(gauge-invariant) by default? `T3Frame` already says yes.

### B5. `MANIFOLD.inner/norm` require gauged operands; the operand-scale machinery serves only that check (cat 2iv, other; high on what, medium on cost)

*Where.* `MF:1253-1295` (checks), `MF:625-679` (`_gauge_scale`, `gauge_residual`), `MF:1501-1548`
(`_operand_gauge_scale`, `_record_gauge_scale`, `_record_sum_gauge_scale`, `_record_scaled_gauge_scale`,
`_record_stacked_gauge_scale`), the `_record_*` calls in `__add__`, `__sub__`, `__mul__`,
`stack_tangents` (`MF:434, 443, 448, 1078`), backend `tv_gauge_residual(scale=)`
(`tv_operations.py:768-815`), tests `TestGaugeOperandScale` (`tests/test_manifold.py:1130-1282`, ~150
lines) and `TestUniformGaugeOperandScale` (`tests/test_uniform_manifold.py:1440-`); the uniform
`UT3Tangent` shares the helpers; a follow-up list in `docs/contributor/deferred_and_rejected.md:132`.

*What is there.* `MANIFOLD.inner` computes the coordinate dot and, in safe mode, refuses ungauged
operands, because the dot equals HS only under the gauge. A difference `a - b` of two gauged tangents
that nearly cancel has a self-relative gauge residual of roundoff/‖a−b‖, which falsely fails; so each
`+`, `-`, scalar `*` and `stack_tangents` records the operands' norms into a cached-property slot by
writing `vars(t)['_gauge_scale']` on a frozen dataclass, and the residual is divided by that instead.

*Why it may be more than is needed.* This is 45 library lines, a backend parameter and ~300 test lines
whose only purpose is to keep one safe-mode check from false-failing. It writes hidden state onto a
frozen object; it is dropped by a jax round trip; its documented follow-ups (carry it through
`normalized`, `sum_tangents`, `unstack_tangents`) would grow it.

*Options.*
1. **Make the HS metric gauge-invariant instead of checking the gauge**: `MANIFOLD.inner(a, b)` =
   coordinate dot of `project_oblique(a)` and `project_oblique(b)` (`tv_oblique_gauge_projection`, a
   few small contractions per core, cheaper than the gauge residual it replaces since the residual
   computes the same grams). The GAUGE precondition disappears (only ORTH and same-frame remain), and
   with it `_gauge_scale`, the `_record_*` helpers, `tv_gauge_residual(scale=)` and those tests. In a
   CG loop the iterates are already gauged, so the projection is a no-op numerically; the cost is the
   projection's flops per call.
2. Keep the gauge as a precondition but measure the residual against an absolute floor tied to the
   frame (`rtol · max(‖v‖, 1)` style), dropping the per-operand bookkeeping. Simpler, but a tiny
   correctly-gauged tangent scaled by `1e-8` then passes trivially (acceptable?).
3. Make gauged-ness a caveat of `MANIFOLD.inner` (document "equals HS when gauged") and delete the check.
   The catalog currently classes it as a precondition (`numerical_contract_catalog.md:20-23`).

*What would be lost.* Option 1: a few flops per `inner`/`norm` in unsafe/jit runs too (unless the
projection is skipped when the caller declares gauged-ness, which reintroduces a flag). Option 3: a
safe-mode guard against a real user mistake (passing raw coordinates to the HS metric).

*Size.* ~60 library lines and ~300 test lines (ragged + uniform), plus docs (`numerical_contracts.md`
"The gauge-check scale", `precompute_and_caching.md` "The one seeded cache").

*Question for Nick.* When an operation's meaning depends on a gauge that the code can impose cheaply,
should it impose it (gauge-invariant result) or require it (check in safe mode)? This settles
`MANIFOLD.inner/norm`, `T3Tangent.allclose` (B4), and the uniform twins.

### B6. Six spellings of one coordinate dot (cat 3; high)

| Member | Computes | Checks |
|---|---|---|
| `T3Tangent.corewise_inner` (MF:471) | coordinate dot | same-frame |
| `T3Tangent.corewise_norm` (MF:488) | coordinate norm | none |
| `COREWISE.inner` (MF:1434) | `t1.corewise_inner(t2)` | same-frame |
| `COREWISE.norm` (MF:1446) | `t.corewise_norm()` | none |
| `MANIFOLD.inner/norm` (MF:1253, 1279) | the same dot | + ORTH + GAUGE (B5) |
| `T3Tangent.weighted_inner/norm` (MF:544, 531) | dot after absorbing `W` | same-frame + `check_fw_pair` |

Counts: `COREWISE.inner(` tests 1, docs 2; `COREWISE.norm(` tests 1, ex 1; `MANIFOLD.inner(` tests 10,
ex 15; `.corewise_inner(` ambiguous (shared with `UT3Tangent`), 58 test hits. `weighted_norm(W)` is
`absorb_weights(W).corewise_norm()` (both exist).

*Options.* The metric belongs to the geometry (as the module docstring says, MF:7): keep
`geometry.inner/norm` and the tangent's coordinate `corewise_inner/norm` (the optimizer-level raw dot);
drop `weighted_inner/norm` in favour of `t.absorb_weights(W).corewise_norm()` — or model the weights as
a geometry parameter (`MANIFOLD` with a metric `W`), which is the mathematically faithful place for a
metric. *Question for Nick.* Is a weighted metric a property of a geometry (then `inner` with `W` lives
there) or a coordinate transform the user applies (`absorb_weights`)?

### B7. Constructor family (cat 3; high)

Ways to obtain a frame: `MANIFOLD.frame(x)` (tests 80, ex 95), `T3Frame.from_t3(x)` (tests 20, ex 2),
`t3_orthogonal_representations(x)[0]` (tests 232 incl. both outputs), `T3Frame.random_orthogonal`
(= `from_t3(randn(...))`, FV:670-671), `T3Frame.random_orthogonal_like` (tests 2), `T3Frame.orthogonalize`
(= `from_t3(self.to_t3())`, FV:747; lib 0), `T3Frame.padded`, `COREWISE.frame`.

Ways to obtain variations/tangents: `T3Variations.zeros/randn/unit/zeros_like/randn_like/from_vector`;
`T3Tangent.zeros/unit/zeros_like/from_vector`; `MANIFOLD.randn/randn_like/random_orthogonal`;
`COREWISE.randn/randn_like`. Of these, `T3Variations.zeros_like` (tests 2), `T3Tangent.zeros_like`
(tests 2), `MANIFOLD/COREWISE.randn_like` (tests 1, ex 1), `T3Variations.randn_like` (tests 11),
`T3Frame.random_orthogonal_like` (tests 2) are one-liners with almost no users.

*Option.* Keep `geometry.frame(x)`, `geometry.randn(frame, K)`, `T3Tangent.zeros(frame, K)`,
`T3Tangent.from_vector`, `T3Frame.padded`, `t3_orthogonal_representations` (the backend-facing
two-output form); remove `from_t3`, `random_orthogonal_like`, `orthogonalize`, all `*_like`,
`MANIFOLD.random_orthogonal`, and (with B1) the `T3Variations` constructors. ~13 members, ~60 lines of
code+docstring each at most; tests rewrite as one-liners.

*Question for Nick.* Is the `*_like` convenience family (also on `TuckerTensorTrain`, uniform classes)
wanted anywhere? One answer settles it library-wide.

### B8. Delegating accessors and one-liner predicates (cat 3; high)

`T3Tangent.minimal_ranks`, `has_minimal_ranks`, `has_numerically_minimal_ranks`, `is_orthogonal`,
`structure`, `d`, `shape` (MF:592-623, 217-247) each return `self.frame.<same>`.
`T3Tangent.tangent_space_dimension` = `manifold_dim((shape, down_ranks, left_ranks))` (tests 9, ex 5).
`T3Frame.has_numerically_minimal_ranks` = `is_orthogonal(atol) & has_minimal_ranks` (25 docstring
lines, 1 code line). `T3Frame.minimal_ranks` = `TuckerTensorTrain.get_minimal_ranks(shape, down_ranks, left_ranks)`.
`T3Frame.to_dense` = `to_t3().to_dense()`. `T3Tangent.normalized` = `self / self.corewise_norm()` (with
stack broadcasting). `T3Tangent.to_vector` = `variations.to_vector()`.
`T3Frame.variation_shapes` (30 docstring lines) re-derives what backend `fv_operations.fv_variation_shapes`
(`fv_operations.py:109-113`) computes.

*Option.* Keep the frame's own accessors (`d`, `shape`, ranks, `stack_shape`, `variation_shapes` calling
the backend); on the tangent keep `frame`, `shape`, `d`, the stacks; drop the predicates that only
forward (users write `t.frame.is_orthogonal()`). ~10 members. The minimal-rank checkers are diagnostics
of nothing a frame operation needs (catalog line 38); they could live only on `TuckerTensorTrain`.

### B9. `corewise_equal` (cat 2i, 3; high)

`T3Frame` FV:714, `T3Variations` FV:1110, `T3FrameWeights` FV:1505, `T3Tangent` MF:459. Each is
`type(other) is type(self) and cw.corewise_equal(self.data, other.data)`. No library logic calls these
methods (all 21 library hits of `.corewise_equal(` are the methods' own bodies or the uniform twins');
tests 39, examples 45 (ambiguous with other classes). Bitwise equality of a floating representation is
what Nick has said he does not care about; for tests, `cw.corewise_equal(a.data, b.data)` is the same
one line. *Option:* remove the methods (and the third equality notion from the docs).

### B10. Duplicate `allclose` bodies (cat 1; high)

`T3Variations.allclose` (FV:1085-1108) and `T3FrameWeights.allclose` (FV:1483-1503) are the same 11
code lines (norm-relative corewise compare with a stack count). The same pattern is in the uniform
classes and `T3Weights`. *Option:* one backend `cw.corewise_allclose(a, b, n_stack, rtol, atol)`, each
method one line — or remove the methods with B1/B14.

### B11. "variations" vs "centers" (cat 4, 2iv; high, verified)

`t3_orthogonal_representations` (FV:1357-1451) returns `(T3Frame, T3Variations)`. The backend names
the second output **centers** and explains: at every site the center in the frame's hole *is* the
point, so read as a tangent `(frame, centers)` is `2d` times the point (`geometry.py:318-323`).
Verified numerically. The `T3Tangent` class docstring builds `T3Tangent(frame, variations)` from it
(MF:136-147), and `probe`/`apply`/`entries` examples do too (MF:740, 884, 931). The frontend type says
"tangent coordinates" for data that are not, as a sum, anything a user wants.

*Options.* Return the centers as a plain tuple named `centers`, or return only the frame from the
frontend (users wanting centers use the backend); fix the examples to use `MANIFOLD.randn(frame)`.
*Question:* none needed beyond B1; this follows from naming one thing one word.

### B12. Triple validation per tangent (cat 1; high)

`T3Tangent.validate` (MF:155-165) calls `frame.validate()` and `variations.validate()`, both of which
already ran in their own `__post_init__`, then `check_fv_pair`. Every `+`, `-`, `*`, projection and
sampling transpose builds a `T3Variations` (validated) and a `T3Tangent` (frame + variations again).
Only Python shape loops; no cost under `jit`. *Option:* `T3Tangent.validate` = `check_fv_pair` only. 2
lines.

### B13. Minimal-rank reduction written three times (cat 1; medium)

`FV:1744-1746` (`_old_frame_data`: `get_minimal_ranks` compare, then `t3svd(...).rank_adjustment_sweep`),
`optimizers.py:71-81` (`_ragged_minimal`, same), `backend/optimization/uniform_fitting.py:160-173`
(`uniform_minimal`). "Structurally zero": `FV:1720-1725` and `geometry.py:256-266` (different
signatures). The frontend also does real logic here (hint-type dispatch FV:1894-1907), against the
"logic that takes thought goes in the backend" aim. *Option:* one backend `t3_minimal(x, sharing)` used
by both frontends. ~15 lines. Not checked: whether the uniform version differs on purpose.

### B14. `T3FrameWeights` combinators (cat 3; medium)

`concatenate`, `kronecker`, `sqrt`, `reverse`, `stack`, `unstack` (FV:1566-1588). No library caller
(`.kronecker(` lib 0; `fv_concatenate_weights`/`fv_kronecker_weights` called only from these methods);
tests (`test_weighted.py:148-165, 381-382`, `test_dispatch.py`) and one howdoi example
(`examples/howdoi/weights_t3.py:58,67`, which may be about `T3Weights`, not frame weights — ambiguous).
`docs/weighting.md:56-58` explains them for `A + B` and `A ⊙ B`, which are operations on **points**
(`T3Weights`); for a metric on one frame's tangent coordinates I see no mathematical meaning of
"ranks add". `reciprocal` (lib 9 hits, ambiguous) and `from_t3weights` are used.
*Question:* are these mirrors of `T3Weights` kept for symmetry, or is there a use of combining frame
metrics?

### B15. Padded frame: three public entries here (cat 3; medium)

`T3Frame.padded` (hint-free start, tests 15, ex 5), `T3Tangent.align_padded` (one pass, tests 4,
ex 5), `fv_aligned_padded_frame` (the loop, tests 61, ex 8), plus `ManifoldGeometryOps.aligned_padded_frame`
for the optimizers. The single pass is public mainly to demonstrate the fixed point in a docstring
(FV:1864-1872). Also 2i: the docstrings promise the old slots are "bitwise" `x_old`'s frame
(FV:1813, `geometry.py:444-449` "bitwise" twice) — a bitwise promise that constrains the implementation;
"to roundoff" may be all that is needed (the centers being zero on new slots only needs
orthogonality to hold). *Question:* is the one-pass step a user operation or an internal of the loop?

### B16. Public helpers that are internals (cat 3; medium)

`fv_to_t3` (FV:1273; one of the `2d` single-core terms; lib callers 0 outside, tests 6, ex 0),
`check_fv_pair` (tests 7), `check_fw_pair` (tests 0, ex 1). The checks are construction-time validation
(run by `T3Tangent.validate`, `absorb_weights`, `weighted_*`). *Option:* make them private (the matcher
arc will replace them anyway). `fv_to_t3` could stay in the backend only.

### B17. Names (cat 4; high)

- `T3Frame.random_orthogonal` returns a frame; `MANIFOLD.random_orthogonal` (MF:1196) returns a
  *tangent* at a random frame (tests ~1, ambiguous).
- Frontend `fv_absorb_weights(T3Variations, T3FrameWeights)` (FV:1686) and backend
  `fv_operations.fv_absorb_weights(tuple, tuple)` share a name; same for `fv_aligned_padded_frame`
  (FV:1750 vs `padded_frames.py:758`) and `t3_orthogonal_representations` (the module docstring FV:10-11
  flags the clash). The `fv_` prefix marks backend raw-data functions elsewhere.
- `fv_absorb_weights` and `T3Tangent.absorb_weights` are the same operation on two types.
- Three equality words for frames (`allclose` = base point; `safety.frames_equal` = same frame;
  `corewise_equal` = bitwise), FV:706-711.

### B18. `T3Tangent.data` (other; high)

`MF:249-251` returns `(frame, variations)` — objects, not arrays — while every other `.data` in the
library is a tuple of arrays, the input to the backend. The backend functions take
`(frame.data, variations.data)`. Used: lib 1, tests 1. *Option:* remove, or return
`(frame.data, variations.data)`.

---

## 4. What is right and should stay

- **The frame as four stores `(D, U, L, R)`** with uniform length `d` (`docs/frame_variations.md`):
  the redundancy is what makes non-minimal ranks inert and `reverse` exact (FV:693-697 is one backend
  call). It follows the mathematics of the paper's representation.
- **`T3Tangent` = frame + coordinates, with a same-frame check on arithmetic** (MF:401-426). The
  structural-shape test that always runs plus the numerical test in safe mode is the right split, and
  numerical same-frame lets the frame be a pytree leaf, avoiding a recompile per frame (catalog
  line 27-30). It is a true precondition: coordinates at two frames of one point do not add (verified:
  sign-flipped frame of the same point raises).
- **The sampling methods** `probe/apply/entries` and their transposes (MF:700-1011): each is a check plus
  one engine entry; they are what the architecture asks for. The transposes returning a `T3Tangent`
  at `frame` (an element of `X*` before projection) is mathematically honest. The bulk is docstrings
  (52-72 lines each), not code.
- **`T3Tangent.to_t3(include_shift)` / `to_dense`**, **`MANIFOLD.retract`, `project`, `project_oblique`,
  `project_ambient`**: each one backend call with a genuine precondition check (ORTH), matching named
  mathematical maps. `transport` = `project_ambient(new_frame, v.to_t3())` is a one-liner, but it names
  a standard Riemannian operation and is worth keeping as a name.
- **The K/C stack split** recovered from the frame (MF:225-243) and the two unstack/stack pairs
  (`unstack_tangents` vs `unstack_frame`): they correspond to two different mathematical batchings
  (many directions at one point vs many points), and `stack_tangents` enforces the same-tangent-space
  precondition.
- **Cached residuals** (`orthogonality_residual`, `consistency_residual`) and `is_*(atol)` against them:
  cheap, and used by `fitting.py:1126` as a real precondition on a user-given frame.
- **`t3svd_orthogonal_representations`**: a composition, but it carries a real gotcha (the
  `already_left_orthogonal=True` flag decides whether the frame is in the singular basis, which is the
  only basis where σ-weights mean anything; FV:1612-1619).

---

## 5. Themes

1. **Two classes where the mathematics has one object.** `T3Variations` vs `T3Tangent` (B1); the
   frontend vs backend geometry (B2); `(B,G,G,G)` vs `(B,G)` for the corewise frame (B3);
   "variations" vs "centers" (B11). Principle: one mathematical object, one class across layers; the
   frontend wraps the backend object rather than reimplementing beside it.
2. **Checking a gauge instead of imposing it.** B4, B5: where the code can cheaply reach the
   gauge-invariant answer (oblique projection), requiring a gauge forces a safe-mode check, and that
   check forced bookkeeping (`_gauge_scale`) and its tests. Principle (proposed): a function whose
   result should not depend on the gauge computes the gauge-invariant value; it checks only properties
   it cannot impose (orthonormal frame, same frame).
3. **Convenience mirrors.** `*_like`, delegating predicates on the tangent, `corewise_equal` on every
   class, `T3FrameWeights` mirroring `T3Weights` (B7, B8, B9, B14). Each is one line; together ~35
   members and their docstrings and tests. Principle: a member exists when it names a mathematical
   operation or hides a gotcha; a composition of two public members is the user's one-liner.
4. **Data-matters cases are legitimate where coordinates are the point**: the same-frame check for
   coordinate arithmetic, the corewise geometry's raw-core coordinates, the σ-metric only meaningful in
   the singular basis (G-list below). These should stay data-dependent.

### Gauge cases for Nick's call (2iv)

| # | Where | Insists on stored data? | Legitimately? |
|---|---|---|---|
| G1 | same-frame check (MF:401, 1064; `fitting.py:686`) | frames equal core-by-core; same point in another frame = "different tangent space" | yes for coordinate arithmetic; for the HS inner of two tangents at one point it is a restriction of the cheap formula, not of the mathematics |
| G2 | `T3Tangent.allclose` (MF:565) | compares coordinates | probably not (B4) |
| G3 | `MANIFOLD.inner/norm` (MF:1253-1295) | requires gauged coordinates | could be imposed instead (B5) |
| G4 | `_gauge_scale` (MF:625-679, 1501-1548) | serves G3 | follows G3 |
| G5 | `T3Frame.to_t3` / `allclose` (FV:721-730) | reconstructs from `(D, R)`; backend `base_point` uses `(D, L)` (`geometry.py:343`) | same tensor on a consistent frame; on a hand-built inconsistent one they differ silently. One convention would be simpler |
| G6 | `T3Frame.padded`, `fv_aligned_padded_frame` (FV:303, 1750) | hint-free start depends on stored signs/bases (documented); old slots "bitwise" kept | start dependence is inherent; "bitwise" may be stronger than needed (2i) |
| G7 | `COREWISE.retract` (MF:1468) | reads point from stored `(B, G)` slots and guesses frame kind from shapes | yes for the cores; the guess is B3 |
| G8 | `t3svd_orthogonal_representations`, `T3FrameWeights` | a diagonal metric on coordinates depends on the basis | yes, by design |
| G9 | `T3Variations.allclose`, `corewise_equal` everywhere | coordinate / bitwise | coordinates have no other meaning; bitwise is 2i (B9) |

### Safe-mode checks in this layer

| Check | Where it runs | Code | Precondition per catalog? | Cost |
|---|---|---|---|---|
| same-frame (numerical) | `__add__`, `__sub__`, `corewise_inner`, `weighted_inner`, `allclose` (via `-`), `MANIFOLD.inner`, `COREWISE.inner`, `stack_tangents` | MF:401-426 (26 lines), MF:1063-1069 | yes (catalog 27-30, 76-77); result wrong at another frame | O(1) when `is`; else a compare of all frame cores |
| same-frame (structural, always) | same sites | MF:409-414 | structural | shapes only |
| ORTH frame | `MANIFOLD.project`, `project_oblique`, `retract`, `project_ambient` (`transport`, `randn` inherit), `inner`, `norm` | `_require_orthogonal_frame` MF:1114-1130 + inline MF:1269, 1288 | yes for project, retract, ambient projection (catalog 31-34). `project_oblique`: not listed in the catalog; not checked whether its formula is wrong on a non-orthonormal frame | cached per frame object: once per frame |
| GAUGE both operands | `MANIFOLD.inner`, `norm` | MF:1273-1276, 1291-1294 + operand-scale machinery (~45 lines) | yes as written (catalog 20-23); avoidable (B5) | per new tangent object: the gauge grams, a few times the dot it guards |
| tied factors of shared `x_old` | `_old_frame_data` FV:1740-1743 | 4 lines | precondition (wrong frame otherwise) | one `has_shared_tucker_factors` |
| frame consistency | `fitting.py:1126` on a given frame (outside lane) | uses `T3Frame.consistency_residual` | yes | cached |
| weights stack = frame stack | `check_fw_pair` (structural, always) | FV:1641-1683 | structural | shapes |

None of the safe-mode checks in this lane guard a caveat; all would be preconditions under the
catalog's definition. The question is B5's: whether the GAUGE one should be a precondition at all.

---

## 6. Public member table

Classes: (a) real logic here or in the one backend function called; (b) thin forwarder to exactly one
backend function; (c) one-liner from other public members; (d) alias / near-duplicate; (e) compat or
history; (f) structure / accessor. Code = `code` column of `functions.csv`. Recommendation is tentative.
"→B1" means the row follows that finding.

### `T3Frame` (FV:51)

| Member | Line | Code | Class | Note | Rec. |
|---|---|---|---|---|---|
| d, shape, down_ranks, up_ranks, left_ranks, right_ranks, stack_shape | 163-189 | 1 each | f | | keep |
| structure | 192 | 6 | f | tuple of the above | keep |
| variation_shapes | 208 | 5 | d | re-derives `fv_operations.fv_variation_shapes` | keep, call backend |
| data | 252 | 1 | f | | keep |
| to_jax / to_numpy / copy | 260-268 | 1 | f | | keep |
| contains_jax / size / data_size | 273-283 | 1 | f | | keep / discuss size |
| __repr__ | 287 | 3 | f | | keep |
| orthogonality_residual | 293 | 1 | b | `fv_frame_orthogonality_residual`, cached | keep |
| padded | 303 | 2 | b | `padded_frames.fv_padded_frame` + `_old_frame_data` | discuss (B15) |
| is_orthogonal | 351 | 1 | c | `orthogonality_residual <= atol` | keep |
| minimal_ranks | 393 | 1 | c | `TuckerTensorTrain.get_minimal_ranks(...)` | remove |
| has_minimal_ranks | 402 | 1 | b | `ranks.frame_has_minimal_ranks` | discuss (diagnostic) |
| has_numerically_minimal_ranks | 441 | 1 | c | `is_orthogonal & has_minimal_ranks` | remove |
| validate / __post_init__ | 471 / 578 | 81 / 1 | f | shape validation | keep (matcher arc) |
| unstack / stack | 581 / 615 | 5 / 7 | f | | keep |
| from_t3 | 646 | 1 | d | = `MANIFOLD.frame` = `t3_orthogonal_representations(x)[0]` | merge into `MANIFOLD.frame` |
| random_orthogonal | 652 | 2 | c | `from_t3(randn(...))` | discuss (B7) |
| random_orthogonal_like | 674 | 2 | c | | remove |
| save / load | 679 / 684 | 1 / 3 | f | | keep |
| reverse | 693 | 1 | b | `fv_frame_reverse` | keep |
| allclose | 699 | 1 | c | `to_t3().allclose` (gauge-invariant) | keep |
| corewise_equal | 714 | 1 | c | bitwise | remove (B9) |
| to_t3 | 721 | 1 | c | `TuckerTensorTrain(D, R)` | keep (G5) |
| to_dense | 732 | 1 | c | `to_t3().to_dense()` | remove |
| orthogonalize | 736 | 1 | c | `from_t3(to_t3())` | remove |
| consistency_residual | 750 | 1 | b | `fv_frame_consistency_residual` | keep |
| is_consistent | 773 | 1 | c | residual <= rtol | keep |

### `T3Variations` (FV:807) — all rows follow B1

| Member | Line | Code | Class | Note | Rec. |
|---|---|---|---|---|---|
| d, shape, stack_shape, variation_shapes, data | 845-893 | 1-3 | f | | →B1 |
| to_jax / to_numpy / copy / contains_jax / data_size / __repr__ | 895-924 | 1-2 | f | | →B1 |
| size | 913 | 1 | f | `prod(shape)` of a tensor the variations do not represent | remove |
| validate / __post_init__ | 926 / 979 | 30 / 1 | f | | →B1 (matcher) |
| unstack / stack | 982 / 1013 | 5 / 7 | f | | →B1 |
| zeros / randn / unit | 1043-1065 | 1 each | b | `fv_variations_zeros/randn/unit` | move to `T3Tangent` (→B1) |
| zeros_like / randn_like | 1081 / 1118 | 1 | c | | remove |
| allclose | 1085 | 14 | d | same body as `T3FrameWeights.allclose` | →B1/B10 |
| corewise_equal | 1110 | 1 | c | | remove (B9) |
| to_vector / from_vector | 1122 / 1127 | 1 | b | `t3_to_vector` / `fv_variations_from_vector` | →B1 |
| save / load | 1139 / 1144 | 1 / 3 | f | | →B1 |
| reverse | 1153 | 2 | a | reverse V, `tt_reverse` H | →B1 |
| sum_stack | 1159 | 1 | d | = `T3Tangent.sum_tangents`; lib 0 | remove |
| __add__ / __sub__ / __mul__ / __neg__ | 1164-1178 | 1 each | d | = `T3Tangent` arithmetic without same-frame | remove (→B1) |

### Module-level functions in FV

| Member | Line | Code | Class | Note | Rec. |
|---|---|---|---|---|---|
| check_fv_pair | 1183 | 30 | f | structural; tests 7 | make private |
| fv_to_t3 | 1273 | 5 | b | `fv_conversions.fv_to_t3` + broadcast; lib 0, tests 6 | remove from frontend (B16) |
| t3_orthogonal_representations | 1357 | 4 | b | backend sweep; 2nd output is "centers" (B11) | keep, rename output |
| t3svd_orthogonal_representations | 1602 | 3 | a | composition with a gotcha (G8) | keep |
| check_fw_pair | 1641 | 22 | f | structural; tests 0 | make private |
| fv_absorb_weights | 1686 | 1 | d | = `T3Tangent.absorb_weights` on variations | remove or merge (B17) |
| fv_aligned_padded_frame | 1750 | 20 | a | hint dispatch + backend loop | keep (B13 for helper) |

### `T3FrameWeights` (FV:1455)

| Member | Line | Code | Class | Note | Rec. |
|---|---|---|---|---|---|
| data, d, down/up/left/right_ranks, stack_shape | 1480-1534 | 1 | f | | keep |
| allclose | 1483 | 11 | d | = `T3Variations.allclose` | merge (B10) |
| corewise_equal | 1505 | 1 | c | | remove (B9) |
| validate / __post_init__ | 1536 / 1549 | 10 / 1 | f | | keep |
| is_consistent_with | 1552 | 2 | b | `fv_weights_consistent`; accepts tangent or variations | keep |
| reciprocal | 1557 | 1 | c | `1/w` per family | keep (the G-K metric) |
| sqrt | 1561 | 2 | c | | discuss (B14) |
| reverse | 1566 | 2 | a | swap left/right | discuss |
| concatenate / kronecker | 1571 / 1575 | 1 | b | `fv_concatenate_weights` / `fv_kronecker_weights`; lib 0 | discuss (B14) |
| unstack / stack | 1579 / 1585 | 2 | f | | discuss |
| from_t3weights | 1591 | 1 | b | `t3weights_to_t3frameweights` | keep |

### `manifold.py`

| Member | Line | Code | Class | Note | Rec. |
|---|---|---|---|---|---|
| manifold_dim | 49 | 1 | b | `ranks.compute_manifold_dim` | keep |
| T3Tangent.__post_init__ / validate | 152 / 155 | 1 / 3 | f | re-validates (B12) | keep, trim |
| align_padded | 167 | 4 | b | `tv_align_padded_frame` | discuss (B15) |
| __repr__ | 212 | 3 | f | | keep |
| d, shape, frame_stack_shape, structure | 218-247 | 1 | d | `frame.*` | keep `shape`, `d`; drop rest? |
| tangent_stack_shape | 231 | 2 | a | K from K+C | keep |
| stack_shape | 241 | 1 | d | `variations.stack_shape` | keep |
| data | 250 | 1 | f | objects, not arrays (B18) | change or remove |
| to_jax / to_numpy / copy / contains_jax / size / data_size | 253-278 | 1 | f | | keep |
| to_dense | 284 | 3 | b | `tv_to_dense` | keep |
| to_t3 | 297 | 4 | b | `tv_to_t3` | keep |
| to_vector | 314 | 1 | d | `variations.to_vector()` | keep (with B1 becomes the only one) |
| from_vector | 320 | 3 | c | `T3Variations.from_vector` + wrap | keep |
| save / load | 334 / 340 | 2 / 3 | f | | keep |
| reverse | 346 | 1 | c | frame.reverse + variations.reverse | keep |
| sum_tangents | 353 | 2 | b | `cw.corewise_stack_sum` | keep |
| zeros | 363 | 4 | c | | keep |
| unit | 378 | 3 | c | `T3Variations.unit` + wrap; tests 3 | discuss |
| zeros_like | 393 | 1 | c | tests 2 | remove |
| __add__ / __sub__ | 428 / 436 | 3 | a | check + `cw` + scale record | keep (trim B5) |
| __mul__ / __truediv__ / __neg__ | 445-468 | 1-3 | b/c | | keep |
| corewise_equal | 459 | 2 | c | | remove (B9) |
| corewise_inner | 471 | 4 | b | check + `corewise_stack_dot` | keep |
| corewise_norm | 488 | 1 | b | `corewise_stack_norm` | keep |
| absorb_weights | 497 | 2 | b | `fv_absorb_weights` | keep |
| weighted_norm / weighted_inner | 531 / 544 | 2 / 4 | c | `absorb_weights(W).corewise_*` (backend twins exist) | discuss (B6) |
| normalized | 556 | 2 | c | | remove |
| allclose | 565 | 7 | c | gauge-dependent (B4) | change or remove |
| minimal_ranks / has_minimal_ranks / has_numerically_minimal_ranks / is_orthogonal | 592-620 | 1 | d | `frame.*` | remove (B8) |
| tangent_space_dimension | 597 | 1 | c | `manifold_dim(...)` | remove |
| gauge_residual | 637 | 1 | b | `tv_gauge_residual(scale=...)` | keep (B5 for scale) |
| is_gauged | 681 | 1 | c | residual <= atol | keep |
| probe / apply / entries | 700 / 847 / 895 | 2 | b | check + engine entry | keep |
| probe_transpose / apply_transpose / entries_transpose | 762 / 941 / 987 | 3 | b | check + engine entry + wrap | keep |
| unstack_tangents / unstack_frame | 1017 / 1034 | 7-8 | b | `tv_unstack_*` + wrap | keep |
| stack_tangents / stack_frame | 1052 / 1081 | 18 / 12 | a | same-frame check + `tv_stack_*` | keep |
| ManifoldGeometry.frame | 1165 | 2 | d | = `T3Frame.from_t3` | keep (one of them) |
| ManifoldGeometry.randn | 1173 | 4 | a | randn + Π: Gaussian on `T_xM` | keep |
| ManifoldGeometry.random_orthogonal | 1196 | 3 | c | returns a tangent (B17); tests ~1 | remove |
| ManifoldGeometry.randn_like / CorewiseGeometry.randn_like | 1210 / 1420 | 1 | c | tests 1, ex 1 | remove |
| ManifoldGeometry.project / project_oblique | 1217 / 1236 | 3 | b | ORTH + `tv_*_gauge_projection` | keep |
| ManifoldGeometry.inner / norm | 1253 / 1279 | 12 / 10 | a | checks + dot (B5) | keep, reconsider check |
| ManifoldGeometry.retract | 1297 | 3 | b | ORTH + `tv_retract` | keep |
| ManifoldGeometry.project_ambient | 1320 | 15 | a | dispatch T3 / dense / `t3svd` (`method='t3svd'`: tests 2, ex 1) | keep; discuss `method` |
| ManifoldGeometry.transport | 1353 | 1 | c | `project_ambient(new_frame, v.to_t3())` | keep (named math op) |
| CorewiseGeometry.frame | 1403 | 1 | b | `t3_corewise_frame` (B3) | discuss |
| CorewiseGeometry.randn | 1410 | 3 | c | randn variations + wrap | keep |
| CorewiseGeometry.project | 1427 | 1 | f | identity | keep (interface) |
| CorewiseGeometry.inner / norm | 1434 / 1446 | 1 | d | = `corewise_inner/norm` | keep as interface or drop (B6) |
| CorewiseGeometry.retract | 1454 | 11 | a | shape guess + `cw.corewise_add` (B3) | keep, revisit with B3 |
| MANIFOLD, COREWISE | 1481-1482 | — | f | singletons | keep (B2) |

No member is purely (e) compatibility/history, though two carry history in comments: the
`eq=False` comment on `T3Frame` (FV:51-54, the pre-2026-08-24 identity equality) and the pytree comment
on the geometries (MF:1572-1579, registered "purely for ergonomics").

---

## 7. Not determined

- **Cost of B5 option 1** (oblique projection inside `MANIFOLD.inner`): I reasoned from the formulas
  (the gauge residual already forms the `DVᵀ` and `LᵀH` grams the projection needs) but did not
  measure, and did not check whether `tv_oblique_gauge_projection` itself needs an orthonormal frame.
- **Cost of B3** (corewise tangent sampled through the manifold path): taken from the backend
  docstring, not measured; the sampling lane can confirm whether `(B,G,G,G)` triples sweeps.
- **The uniform twins** (`uniform_frame_variations_format.py`, `uniform_manifold.py`) were read only
  where they share helpers; every finding here likely has a uniform mirror.
- **`SharedGeometry`** was read only in part (lines 200-260); its full design belongs to whichever lane
  covers sharing. B2's option 1 would replace it, which needs that lane's view.
- **Usage counts for shared method names** (`allclose`, `corewise_equal`, `corewise_inner`, `is_gauged`,
  `orthogonalize`, `reciprocal`, `sum_stack`, `to_vector`) are ambiguous between classes; a per-class
  count needs type information (e.g. a run with instrumentation), which I did not do.
- Whether `examples/howdoi/weights_t3.py`'s `.kronecker` / `.sqrt` act on `T3Weights` or `T3FrameWeights`
  (B14).
