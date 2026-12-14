# Lane C: the uniform frontend

Files: `t3toolbox/uniform_tucker_tensor_train.py` (ut3, 1,897 lines), `t3toolbox/uniform_frame_variations_format.py`
(ufv, 1,713), `t3toolbox/uniform_manifold.py` (um, 1,249). Together 4,859 lines, of which about 1,200 are code (the
rest docstrings, signatures, comments). Line numbers below are of the current `graded-messages` tree. All counts of
callers come from searches over `t3toolbox/`, `tests/`, `examples/`, `docs/` (excluding `docs/_build`); where a member
name is shared with the ragged twin (`probe`, `norm`, ...) the raw count is noisy and I say so.

Nothing in the repo was modified. Scratch scripts: `/tmp/claude-1000/s/525195514197/scratchpad/survey/laneC/`.

---------------------------------------------------------------------------------------------------------------------

## 1. Map

**What the uniform layer is, mathematically.** The same objects as the ragged layer (a Tucker tensor train, its
frame and variations, a tangent vector, edge weights, the two geometries), each stored as a few padded arrays with a
leading mode axis (*supercores*), the real mode sizes `shape`, and boolean masks marking which rank slots are real.
Masks are host numpy and ride as jax static data (`aux_data`), so a fixed-rank fit compiles once.

| Module | Holds | Mathematical object |
|---|---|---|
| ut3 | `UniformTuckerTensorTrain` (69 methods) + `UT3Masks` | a point `x` (or a stack of points with per-element ranks: a point of the determinantal variety) |
| ut3 | `UT3Weights` + `ut3_absorb_weights`, `ut3_weighted_norm`, `ut3_weighted_inner` | diagonal weights on the internal edges |
| ut3 | `PackedVectors` + private `_require_packed`, `_require_index_array`, `_require_no_edge`, `_real_slots`, `_given_where_packed` | an element of `V_0 ⊕ … ⊕ V_{d-1}` (one vector per mode), packed into one `(d,)+lead+(N,)` array, carrying the mode sizes |
| ufv | `UT3Frame` + `UT3FrameMasks` | the orthogonal frame `(D, U, L, R)` at a base point |
| ufv | `UT3Variations` + `UT3VariationsMasks` | the variation cores `(V, H)`: tangent coordinates in a frame |
| ufv | `UT3FrameWeights`, `check_ufw_pair`, `ufv_absorb_weights` | a diagonal metric on tangent coordinates |
| ufv | `ut3_orthogonal_representations`, `ut3svd_orthogonal_representations`, `check_ufv_pair`, `ufv_aligned_padded_frame` | frame + variations of a point; the aligned padded frame for rank continuation |
| um | `UT3Tangent` | a tangent vector `(frame, variations)` |
| um | `UniformManifoldGeometry`/`UNIFORM_MANIFOLD`, `UniformCorewiseGeometry`/`UNIFORM_COREWISE` | the Riemannian geometry of the fixed-rank manifold; the Euclidean geometry of the cores |

**How they call each other.** ut3 depends on the ragged `tucker_tensor_train` (conversions, `_check_core_directions`)
and on backend `ut3_*`, `ut3_sampling`, `packing`, `data_preparation`. ufv imports ut3 and the ragged
`frame_variations_format`, backend `ufv_*`, `utv_operations`, `uniform_padded_frames`, and (once)
`backend.optimization.uniform_fitting`. um imports ufv, ut3, the ragged `manifold` (for the gauge-scale recording
helpers `_record_*_gauge_scale`), and backend `utv_*`. Every class is a frozen dataclass; nearly every method unpacks
`.data`, calls one backend function, and re-wraps the result (ut3:1468 `_from_data` states this as the rule).

**Classification of the 299 public members** (full table in Appendix A):

| class | meaning | count |
|---|---|---|
| f | structure / accessor (shape read-outs, `data`, `copy`, `to_jax`, `__repr__`, ...) | 97 |
| b | thin forwarder to one backend function | 102 |
| a | real logic here or in the backend function | 41 |
| c | a one-liner from other public members | 38 |
| d | alias / near-duplicate | 6 |
| m | exists only for mask/padding bookkeeping (as main class) | 8 (and `m` as a second tag on about 45 more) |
| 2i | bitwise equality | 7 |

---------------------------------------------------------------------------------------------------------------------

## 2. Call stacks

Marked **[fwd]** where a layer only forwards.

**(i) `UniformTuckerTensorTrain.probe(ww)`** — contract all modes but one.

1. `UniformTuckerTensorTrain.probe` ut3:848 — 2 code lines after a 36-line docstring.
2. `_require_packed` ut3:330 — refuses anything but a `PackedVectors`; compares `mode_sizes` with `self.shape`, width with `self.N`; returns `.array`.
3. `ut3_sampling.ut3_probe` backend/sampling/ut3_sampling.py:79 — layout check, then one engine call **[fwd]**.
4. `sampling_variables.sampling_variables('probe', …)` — the engine (another lane).
5. back in 1: `PackedVectors(z, self.shape)` → `__post_init__` → `validate` (ut3:123, 134): re-checks the structure of the array the engine just made.

Layers 1, 3 forward. The only content the frontend adds is the `PackedVectors` mode-size check and re-wrap.

**(ii) `UNIFORM_MANIFOLD.inner(t1, t2)`** — the Hilbert-Schmidt metric.

1. `UniformManifoldGeometry.inner` um:1044.
2. `t1._check_same_tangent_space(t2)` um:246 — stack shapes; `variations.masks !=` (value hash compare); then, unless `t1.frame is t2.frame`, masks both frames with `ufv_apply_frame_masks` and compares them (`safety.frames_equal_or_skip`).
3. safe mode: `frame.is_orthogonal` ufv:274 → cached `orthogonality_residual` ufv:225 → `ufv_frame_orthogonality_residual` **[fwd]**; `t.is_gauged` um:474 → cached `gauge_residual` um:460 → `utv_gauge_residual` **[fwd]**.
4. `t1.corewise_inner(t2)` um:303 → **`_check_same_tangent_space` again** (um:311) → `utv_operations.utv_corewise_inner` (utv_operations.py:420), which masks both variation supercores with `xnp.where` and sums.

The same-space check runs twice per call (the ragged `ManifoldGeometry.inner`, manifold.py:1277, calls
`cw.corewise_stack_dot` directly after one check). Cheap when the two frames are the same object; two masking passes
of the frame plus two comparisons when they are not (e.g. after a jit round trip). Small, but a clean example.

**(iii) `UNIFORM_MANIFOLD.randn(frame)`** — a standard Gaussian on `T_xM`.

1. `UniformManifoldGeometry.randn` um:974.
2. `_randn_variations_at` um:907 → `UT3Variations._variation_masks_of` ufv:990 (frame masks, shifted `[:-1]`/`[1:]`) → `_broadcast_variation_masks_over_K` um:53 → `UT3Variations.randn` ufv:949 **[fwd]** → `_filled` ufv:914 (builds shapes from `uniform_variation_shapes`, draws, wraps) → `UT3VariationsMasks(...)` (4 read-only copies) → `UT3Variations.__post_init__` → `validate`.
3. `UT3Tangent(frame, ·)` → `validate` → `frame.validate()`, `variations.validate()`, `check_ufv_pair` (27 lines).
4. `self.project(raw)` um:1014 → `_require_orthogonal_frame` um:888 → `frame.is_orthogonal` → `utv_orthogonal_gauge_projection` → `_ut3variations_from_data` um:77 → `UT3VariationsMasks` again → `UT3Tangent` → `validate` again (frame validated a second time, `check_ufv_pair` a second time).
5. with `zero_padding=False`: `_keep_raw_padding` um:923 puts the raw draw back into the padding.

About ten frontend frames to draw a Gaussian; the layers in 2 are forwarders that exist because the masks have to be
derived from the frame and wrapped in a holder class.

**(iv) `UNIFORM_MANIFOLD.frame(x)`** — the orthonormal frame at `x`.

1. `UniformManifoldGeometry.frame` um:967 **[fwd]** → 2. `UT3Frame.from_ut3` ufv:393 **[fwd]** → 3. `ut3_orthogonal_representations` ufv:1100 (frontend; builds frame and variations, wraps both in holders) → 4. `ufv_conversions.ut3_orthogonal_representations` (backend). The variations are built and wrapped, then dropped at step 2. Three public names for one function (F10).

**(v) `ux + uy`.** `UniformTuckerTensorTrain.__add__` ut3:714 (shape/stack/N checks) → `ut3_linalg.ut3_add` → `ut3_operations.ut3_squash_tails` → `_from_data` ut3:1468 → `UT3Masks(...)` (copy, read-only) → `UniformTuckerTensorTrain.__post_init__` → `validate` (31 lines). The masks of the result are gappy (concatenated) — the main producer of gappy masks (§F13).

---------------------------------------------------------------------------------------------------------------------

## 3. Findings

### Summary

| id | category | one line | size (lib code lines; tests) | confidence |
|---|---|---|---|---|
| F1 | 3, 1 | Two geometry singletons per geometry (`MANIFOLD`/`UNIFORM_MANIFOLD`) for one mathematical object; dispatch on the tangent's type instead | ~60 lines + a rule (`_require_layer`) and its error path in fitting | medium-high |
| F2 | 1, 4 | Three public mask-holder classes and 7 re-wrap helpers exist to make masks hashable; the hashing can be private to the pytree registration | ~45 lines + 25 re-wrap sites; 47 test refs | high (facts), medium (option) |
| F3 | 3, 1 | `PackedVectors`: a class whose `mode_sizes` duplicate the tensor's `shape`, to catch one user error (other mode sizes at the same `N`) | ~110 code + ~300 doc lines; 281 test lines mention it; woven into fitting | high (facts); the call is Nick's |
| F4 | other (m) | Six near-identical "same masks?" checks (pairs, tangent space, weights) | ~110 lines → ~40 | high |
| F5 | 2ii | Public `apply_masks()` on three classes; its only library uses are two redundant calls before a gather | ~15 lines + ~36 test lines | high |
| F6 | 2ii | `reciprocal`/`sqrt` keep the padding a finite zero — justified (library-made `inf`) | 0 (keep) | high |
| F7 | 2ii | `zero_padding=` on six random constructors, `_keep_raw_padding`, and a corewise `project` that is the identity plus zeroing the padding | ~30 lines + shared_geometry plumbing + ~50 test lines | high |
| F8 | 3 | Nine uniform corewise sampling methods (`*_corewise_transpose/tangent/hessian`) used only by tests | ~45 code + ~70 doc lines; ~60 test call lines | high |
| F9 | 2i, 1 | `corewise_equal` on 7 classes (bitwise); `allclose` with masks written out four times | ~60 lines | high |
| F10 | 3 | Aliases: `UNIFORM_MANIFOLD.frame` = `UT3Frame.from_ut3` = `ut3_orthogonal_representations(x)[0]`; five `UT3Tangent` members that are `frame.<same>` | ~10 lines; naming load | high |
| F11 | 2ii, 3 | `UT3Weights.from_ut3svd(n=, r=)`: 20 lines of padding bookkeeping in the frontend, used by 2 test lines | ~20 lines | high |
| F12 | 4, 3 | 13–15 size descriptions per class (`uniform_structure`, `structure`, `uniform_variation_shapes`, padded widths, ranks); inconsistent names | ~25 accessors | high |
| F13 | 3, other | The uniform weights' `concatenate`/`kronecker` have no uniform operation to pair with, and they (with `+`) are what make masks gappy | 4 methods + backend twins | high (facts), medium (consequence) |
| F14 | 1 | Backend `uniform_fitting.uniform_minimal` takes the frontend object (duck-typed `.t3svd`, `.rank_adjustment_sweep`) | ~5 lines | high |
| F15 | 3 | Twin duplication overall, and the option of a much smaller uniform frontend | up to ~2,500 file lines, 51 how-do-I example files | medium (it is a judgement) |
| F16 | 3 | Small asymmetries with the ragged twin with no mathematical reason | small | high |

### F1. One geometry, two singletons

- *Category*: 3 (API), 1 (indirection). II (follow the math) is the main argument.
- *Where*: um:935–1138 (`UniformManifoldGeometry`, 11 methods), um:1141–1245 (`UniformCorewiseGeometry`, 7), um:1248–1249 (singletons); the ragged twins manifold.py:1133–1468. The rule they force: fitting.py:986–1003 `_require_layer`, fitting.py:1006–1010 `_is_manifold`, optimizers.py docstring lines 16–26 ("The geometry must match `x0`'s representation"), and `SharedGeometry.is_uniform` in shared_geometry.py.
- *What is there*: each uniform geometry method is the ragged method with the backend call swapped. My body comparison (Appendix B): of 11 manifold methods, 2 identical after renaming, 6 similar (same safe-mode checks, different backend call), 3 different only in which backend function and wrapper. E.g. `inner` um:1044 and manifold.py:1253 are line-for-line the same except the final `return`.
- *Why it may be more than is needed*: the Riemannian geometry of the fixed-rank manifold does not depend on how a point is stored. Having `UNIFORM_MANIFOLD` makes the user choose a geometry by representation, and creates a rule ("a uniform point requires a uniform geometry") with its own error messages. The library already infers numpy vs jax from the inputs; representation could be inferred the same way, from the tangent's or point's type.
- *Options*:
  1. One `ManifoldGeometry` whose methods branch on `isinstance(v.frame, UT3Frame)` (or on the tangent class), calling `utv_*` or `tv_*`. `UNIFORM_MANIFOLD` and `UNIFORM_COREWISE` become aliases (deprecated) or go; `_require_layer` reduces to "x is a T3 or a UT3". `backend_geometry` (fitting.py:1017) already branches on `isinstance(x, t3.TuckerTensorTrain)`.
  2. Keep two classes but let `optimizers.*`/`local_model` accept `MANIFOLD` for a uniform point (choose the uniform twin internally). Smaller change, keeps the duplicate classes.
- *What would be lost, risk*: nothing mathematical. Each method gains one branch (11 + 7 methods); a reader sees both representations in one place, which some will find busier. The examples change one line each (`ut3m.UNIFORM_MANIFOLD` → `MANIFOLD`). Counts: `UNIFORM_MANIFOLD` appears throughout tests and how-do-I examples (hundreds of hits for `.frame(`/`.randn(` — noisy); fitting.py uses the identities in 3 places.
- *Size*: about 60 lines of uniform geometry code and ~90 doc lines go; `_require_layer` halves.
- *Question for Nick*: **Is "which representation" a property of the data (inferred, like numpy/jax) or a choice the user names (a separate geometry object)?** The same principle decides whether `UT3Tangent` needs its own `probe_transpose` static constructors, and whether `fitting`'s ragged/uniform error paths are needed.

### F2. Mask holder classes, value hashing, and the re-wrap helpers

- *Category*: 1, 4 (three class names the user meets: `UT3Masks`, `UT3FrameMasks`, `UT3VariationsMasks`).
- *Where*: ut3:397–422, ufv:48–76, ufv:546–571; mixin `common.ValueHashedMasks` backend/base/common.py:599–632; re-wrap helpers `_from_data` ut3:1468, `_weights_from_data` ut3:1803, `_frame_weights_from_data` ufv:1443, `_frame_of` ufv:1570, `_ut3frame_from_data` um:73, `_ut3variations_from_data` um:77, `_ut3_from_data` um:884 (a copy of `ut3._from_data`; `_frame_of` is a copy of `_ut3frame_from_data`). 25 sites in the library construct a holder from a tuple (`UT3FrameMasks(*masks)` etc.: ufv 15, ut3 4, um 4, fitting 2).
- *What is there*: each holder is a frozen dataclass of 2 or 4 bool arrays with an identical `__post_init__` (copy, `setflags(write=False)`) and a `data` property; the mixin gives value hashing by the bytes of the masks. Each uniform class takes a holder; the backend returns plain tuples; so every frontend wrapper re-wraps.
- *Why it exists*: masks are jax `aux_data`, which must be hashable and compared by value, or a rebuilt-but-identical frame recompiles every optimization step (pinned by `tests/test_dispatch.py:2911 test_mask_rebuild_does_not_recompile`). That requirement is real and the value-hash is the right answer (docs/contributor/uniform_pytree_composition.md).
- *Why it may be more than is needed*: the requirement is on the **aux_data**, not on the user-facing field. The three classes differ only in field names. The read-only copy guards against a user mutating a mask array after construction (a stale cache key).
- *Options*:
  1. **Private key, plain fields**: the classes hold masks as a plain tuple of arrays (`UniformTuckerTensorTrain(tk, tt, shape, masks)` with `masks = (tucker_edge_mask, tt_edge_mask)`, the same tuple `.data[3]` already is). The pytree flatten wraps them in one private `_MaskKey(tuple)` (value hash, read-only copy); unflatten unwraps. The three public classes and all seven re-wrap helpers disappear; `UniformTuckerTensorTrain(*backend_result)` works directly. Mask equality checks (`self.masks != other.masks`, ufv:861, um:254, ut3:1862) become `cw.corewise_equal(a.masks, b.masks)`.
  2. **One holder class** `Masks(arrays: tuple)` for all three. Keeps a public class, removes two and their name differences.
  3. Status quo.
- *Lost, risk*: option 1 changes the constructor of every uniform class (a breaking change: 47 test references to the holder names; fitting.py 2 sites). Hashing cost is unchanged. The read-only copy moves to the key. Risk: someone mutating a mask in place after construction would now change the object's masks but not its jit key at flatten time — the key is built at flatten, so it would see the new value; the stale-key problem is actually removed.
- *Size*: ~45 lines of holders + ~20 of helpers; the 25 wrap sites shorten.
- *Question for Nick*: should the jit-cache plumbing be visible in the user's constructor, or private to the pytree registration?

### F3. `PackedVectors`

- *Category*: 3, 1.
- *Where*: class ut3:58–303 (71 code lines, 74 docstring lines excluding the class docstring of 60 lines); helpers ut3:306–394 (`_given_where_packed`, `_real_slots`, `_require_packed` 17 call sites, `_require_index_array` 6, `_require_no_edge` 6); pytree registration ut3:1893. Used by: every uniform `probe`/`apply` method and their transposes (ut3, um), `unscale_coordinates` ut3:609, fitting.py (20 references: `LeastSquaresBatch` members, `LocalModel._per_mode` fitting.py:900, `data_metric` fitting.py:458), 281 test lines.
- *What it is mathematically*: an element of `V_0 ⊕ … ⊕ V_{d−1}` stored as one padded array, plus `mode_sizes = (dim V_0, …)`.
- *Why it exists*: the design record (dev/refactor/04_DESIGN_data_space_and_packing.md §2.5, §3.1 "G1") says: a bare packed array of other mode sizes at the same `N` would be read against the tensor's sizes silently; carrying the sizes lets the frontend refuse it. Also: a packed fitting batch exists apart from any tensor and needs to know its sizes to `unpack()`.
- *Why it may be more than is needed*: wherever a `PackedVectors` meets a tensor, `mode_sizes` must equal the tensor's `shape` — it carries no information the tensor does not, it only checks. Every call is `x.probe(PackedVectors.pack(ww, N=x.N))`, and the result must be `.unpack()`ed or `.array`ed. The backend twin takes the bare array and states the mode sizes as the caller's precondition (the "G1 gap"). The class has no arithmetic (by design), so users compute on `.array` and re-wrap with `dataclasses.replace`.
- *Options*:
  1. **Bare arrays on the uniform frontend, as on the backend**: `x.probe(ww_packed)` with `ww_packed = packing.pack_vectors(ww, N=x.N)`; results are arrays; `packing.unpack_vectors(z, x.shape)`. The batch keeps its mode sizes as a field (`LeastSquaresBatch` already has a structure; it could carry `mode_sizes` once rather than per member). `_require_packed` becomes a one-line check that the argument is an array (a tuple gets a TypeError naming `pack_vectors`).
  2. Keep the class only for the fitting batch (where it is the only record of the sizes), and let tensor methods take bare arrays.
  3. Status quo.
- *Lost, risk*: the G1 check. A packed array built for other mode sizes at the same padded `N` would be accepted and read against the tensor's sizes; entries in what the tensor treats as padding would be ignored. That is a silent wrong answer for a user error (note: the same silent read already exists on the backend). Also lost: `PackedVectors.allclose`/`corewise_equal` (20 + 3 lines). Fitting and its tests change substantially (281 test lines mention the class).
- *Size*: ~110 code lines, ~300 docstring lines in ut3, plus every "is a PackedVectors" paragraph in uniform sampling docstrings.
- *Question for Nick*: **Is it worth a new public type to catch "data of other mode sizes at the same padded width"?** The same principle (carry redundant structure so a user error raises) decides `check_ufv_pair`'s mask broadcasting, the weights' mask-equality checks (F4), and the batch's checks.

### F4. Six "same masks?" checks

- *Category*: other (mask bookkeeping), 1.
- *Where*: `check_ufv_pair` ufv:1016–1097 (27 code lines), `check_ufw_pair` ufv:1466–1514 (23), `UT3FrameWeights.is_consistent_with` ufv:1326 + `ufv_absorb_weights`' check ufv:1525, `UT3Variations._check_same_tangent_structure` ufv:849, `UT3Tangent._check_same_tangent_space` um:246, `UT3Weights.is_consistent_with` ut3:1617 + `_check_weights_pair` ut3:1849.
- *What is there*: each asks "do these two objects declare the same rank masks", sometimes after shifting the frame's left/right masks to variation slots (`[:-1]`, `[1:]`, written out in 4 places: ufv:994, ufv:1090–1091, ufv:1500, and fitting.py:725 through `_variation_masks_of`) and broadcasting over `K` (ufv:1093, um:65).
- *Why it exists*: padding hides a rank mismatch that ragged would catch as a shape error; a mismatched mask silently zeroes a real slot (ut3:1622–1627). This is a genuine structural precondition and earns its keep.
- *Why it may be more than is needed*: six variants of one comparison, each with its own message; `check_ufw_pair` and `UT3FrameWeights.is_consistent_with` overlap (the latter delegates to backend `ufv_weights_consistent`; the former re-implements it with the exact-stack rule).
- *Options*: one private helper `_require_same_masks(a_masks, b_masks, K=())` plus one `_variation_masks(frame)` (already exists as `UT3Variations._variation_masks_of`). Each check becomes 2–4 lines.
- *Lost, risk*: per-site error wording. *Size*: ~110 → ~40 lines. Tests: the error tests check messages loosely (not verified line by line).

### F5. Public `apply_masks()` and redundant cleaning before conversion

- *Category*: 2ii.
- *Where*: `UniformTuckerTensorTrain.apply_masks` ut3:555, `UT3Frame.apply_masks` ufv:214, `UT3Variations.apply_masks` ufv:737; the two library calls: `UT3Frame.to_t3frame` ufv:384 and `UT3Variations.to_t3variations` ufv:767.
- *What is there*: "Zero the padded regions." The conversions call it, then hand the result to `ufv_conversions.ut3frame_to_t3frame` / `ut3variations_to_t3variations`, which gather the real slots with `np.argwhere` (ufv_conversions.py:171–181) and never read the padding. `UniformTuckerTensorTrain.to_t3` (ut3:587) does the same gather without masking first, confirming it is unneeded.
- *Why more than needed*: padding is don't-care; a public "clean the junk" method invites users to think junk matters. No library caller besides the two redundant ones; no example or docs page uses it; 36 test call lines.
- *Options*: delete the three methods and the two calls. Tests that need a clean padding to compare can mask themselves, or compare on real slots.
- *Lost*: nothing mathematical; a little speed gained in `to_t3frame`. *Size*: ~15 lib lines, ~36 test lines.

### F6. `reciprocal`/`sqrt` keep the padding finite (keep)

- *Where*: `UT3Weights.reciprocal` ut3:1658, `sqrt` ut3:1665, `UT3FrameWeights.reciprocal/sqrt` ufv:1337, 1344 (forwarders to `ut3_reciprocal_weights` etc.).
- *Assessment*: the zero padding of a weight would become `inf` under a naive `1/w`; downstream masking by multiplication then makes `nan`. Here the library itself manufactures the non-finite value, so "the caller supplies finite inputs" does not cover it; guarding at the source is the cheapest fix. The frontend only forwards. **Keep.** (Whether downstream should mask by selection instead is the backend lane's question.)

### F7. `zero_padding=`, `_keep_raw_padding`, and a corewise `project` that zeroes the padding

- *Category*: 2ii.
- *Where*: `UT3Variations.randn` ufv:949 and `randn_like` ufv:1005, `_filled(zero_padding)` ufv:914/930; `UniformManifoldGeometry.randn` um:974 and `randn_like` um:1005; `UniformCorewiseGeometry.randn` um:1183, `randn_like` um:1196; `_keep_raw_padding` um:923; `UniformCorewiseGeometry.project` um:1205–1214; plumbing into `shared_geometry.py:265–280` (7 mentions, including "uniform bases only" on a ragged-capable method).
- *What is there*: six random constructors take `zero_padding=True`; with `False` the padding keeps the raw Gaussian draw. For the manifold, `False` costs an extra `where` pass to put the raw draw back after projecting (`_keep_raw_padding`). `UniformCorewiseGeometry.project` is documented as "the identity" but returns new variations with the padding zeroed (`common._select_real_slots`), while ragged `CorewiseGeometry.project` (manifold.py:1427) is `return v`.
- *Who uses `zero_padding=False`*: tests only (test_uniform_manifold.py:50, 1307; test_uniform_frame_variations_format.py:760; test_fitting.py:584; tests/backend/test_uniform_fitting.py:70–71), to inject junk and check it is ignored — and `shared_geometry` to forward the option.
- *Options*: drop the parameter everywhere; each constructor returns whatever is cheapest (corewise `randn`: the raw draw; manifold `randn`: `project(raw)`); `UniformCorewiseGeometry.project` becomes `return v`. Tests that want junk in the padding write it in themselves (one `xnp.where` with `_supercore_real_slots`).
- *Lost*: a convenience for tests. *Size*: ~30 lib lines, 6 signature lines, ~10 in shared_geometry, ~50 test lines (the two "padding is exactly zero / is the raw draw" tests). *Confidence*: high.

### F8. The uniform corewise sampling family

- *Category*: 3.
- *Where*: ut3:894–1096: `apply/entries/probe_corewise_transpose`, `probe/apply/entries_corewise_tangent`, `probe/apply/entries_corewise_hessian`. Each: check arguments, call `ut3_sampling.ut3_<same name>`.
- *Who calls them*: no library code (the optimizers and `LocalModel` call the backend on `.data`); no example or how-do-I page; tests only: test_packed_frontend.py 29 lines, test_uniform_probing.py 12, test_ragged_sequences.py 6, test_frontend_sampling.py 5, tests/oracle_sweeps/o1_uniform.py 3, test_dispatch.py 3, test_packing.py 1.
- *Why more than needed*: they exist for twin completeness with the ragged `TuckerTensorTrain` corewise family. A user who wants corewise gradients on supercores at uniform speed works on `.data` with the backend (which is what a jit'd custom optimizer would do anyway), or uses `jax.grad` on `ux.apply(...)`.
- *Options*: remove the nine methods (backend twins stay); or keep only the three transposes (the gradient of a fit) if Nick wants the frontend to offer a hand-written corewise optimizer route.
- *Lost*: frontend convenience; tests move to the backend functions. *Size*: ~45 code, ~70 docstring, ~60 test call lines. *Question*: part of F15's principle.

### F9. Equality: seven `corewise_equal`, four copies of a masked `allclose`

- *Category*: 2i, 1.
- *Where*: `corewise_equal` on `PackedVectors` ut3:292, `UniformTuckerTensorTrain` ut3:698, `UT3Weights` ut3:1710, `UT3Frame` ufv:369, `UT3Variations` ufv:726, `UT3FrameWeights` ufv:1420, `UT3Tangent` um:284. The masked `allclose` written out: `PackedVectors.allclose` ut3:241 (20 lines), `UT3Weights.allclose` ut3:1683 (15), `UT3Variations.allclose` ufv:698 (16), `UT3FrameWeights.allclose` ufv:1395 (14).
- *What is there*: `corewise_equal` is bitwise equality of the stored real slots (via `common._supercore_real_slots`, backend/base/common.py:860, a "mask a tensor of ones" trick). The four `allclose` bodies are the same computation: masked squared norms of `a−b`, `a`, `b`; `diff <= atol + rtol*max`. Library callers of the uniform `corewise_equal`: none, except `UT3Tangent.corewise_equal` calling the other two. Tests: ~39 calls across ragged and uniform; how-do-I: 3 doc mentions.
- *Why more than needed*: Nick has said bitwise equality is not a goal. Comparing only the real slots is correct given junk-is-don't-care (it is not extra complexity on top of `corewise_equal`; it is what `corewise_equal` has to do), but the method itself serves tests.
- *Options*: (a) remove `corewise_equal` from the uniform classes (and ragged, by the same principle — other lanes); tests compare arrays or use `allclose` with `rtol=0`. (b) Keep it, and replace the four masked `allclose` bodies with one helper `cw.masked_allclose(a, b, masks, n_stack, rtol, atol)`.
- *Lost*: a bitwise check users rarely need. *Size*: (a) ~25 lib lines + docstrings; (b) ~50 lines → ~15.
- *Question for Nick*: does the library offer bitwise equality of representations as public API at all? (Decides 7 uniform + several ragged methods and the `ExplicitEquality` docstring's three-way taxonomy.)

### F10. Aliases

- *Category*: 3.
- *Where*: `UniformManifoldGeometry.frame` um:967 = `UT3Frame.from_ut3` ufv:393 = `ut3_orthogonal_representations(x)[0]` (and computes variations only to drop them). `UT3Tangent.minimal_ranks` um:402, `has_minimal_ranks` um:434, `has_numerically_minimal_ranks` um:441, `is_orthogonal` um:446, `structure` um:218: each `return self.frame.<same>`. `UT3Variations.zeros_like/randn_like` vs `UT3Tangent.zeros_like` vs geometry `randn_like`.
- *Options*: keep `UNIFORM_MANIFOLD.frame` (or `MANIFOLD.frame` after F1) and `ut3_orthogonal_representations`; drop `UT3Frame.from_ut3` (lib callers: 1, `orthogonalize`/`random_orthogonal`; tests 13). Drop the five tangent delegates (users write `v.frame.is_orthogonal()`; ragged has the same five, a cross-lane principle).
- *Size*: ~10 code lines, ~25 doc lines. The ragged twin has the same aliases; decide once for both.

### F11. `UT3Weights.from_ut3svd(n=, r=)`

- *Category*: 2ii (padding bookkeeping in the frontend), 3.
- *Where*: ut3:1721–1766 (22 code lines; 15 are padding singular values with zeros and masks with `False`).
- *Who uses `n=`/`r=`*: tests/test_uniform_weighted.py:455, 470; docs/weighting.md:183 (prose).
- *Options*: drop `n`, `r`; a user who needs the widths of a padded-above train uses `from_t3weights(…, n=, r=)` (which exists) or re-pads the train. Or move the padding to a backend `ut3_pad_weights` beside `ut3_pad_ranks` (ut3_operations.py:94), per "logic that takes thought goes in the backend".
- *Size*: ~18 lines.

### F12. Size descriptions

- *Category*: 4, 3.
- *Inventory* (frontend only):

| object | padded widths | real sizes | bundles |
|---|---|---|---|
| UniformTuckerTensorTrain | `d, n, N, r, stack_shape` | `shape` (field), `tucker_ranks`, `tt_ranks` | `uniform_structure = (d,N,n,r,stack)`, `structure = (shape, tucker_ranks, tt_ranks, stack)`; `minimal_ranks`, `oversampled_ranks` |
| UT3Weights | `d, n, r, stack_shape` | `tucker_ranks, tt_ranks` | — |
| UT3Frame | `d, N, nD, nU, rL, rR, stack_shape` | `shape`, `down/up/left/right_ranks` | `uniform_structure` (7-tuple), `uniform_variation_shapes = ((d,nU,N),(d,rL,nD,rR))`, `structure` (6-tuple) |
| UT3Variations | same 7 | `shape`, `down_ranks`, `up_ranks`, **`variation_left_ranks`, `variation_right_ranks`** | same three bundles |
| UT3FrameWeights | `d, nD, nU, rL, rR, stack_shape` | `down/up/left/right_ranks` | — |
| UT3Tangent | via frame | `shape` | `frame_stack_shape`, `tangent_stack_shape`, `stack_shape`, `structure` (= frame's) |
| PackedVectors | `d, N` | `mode_sizes` (= a tensor's `shape`) | — |

- *What is needed*: the real `shape`, the ranks (from masks), the stack shape(s). The padded widths are `array.shape[-k]` and are needed by users mainly to pad a second object to match (`from_t3(x, N=ux.N)`). The bundles: `uniform_structure` is used in the library only sliced `[:6]` to compare two objects' padded widths (ufv:1064, ufv:856, um:845); 1 example, 1 how-do-I mention. `uniform_variation_shapes` is the argument type of `UT3Variations.zeros/randn/unit`, an argument a mathematician would not think in; `UT3Tangent.zeros(frame)` and the geometries' `randn(frame)` already take a frame. `variation_left_ranks`/`variation_right_ranks` (0 library uses, 1 test) are named unlike every other `left_ranks`.
- *Options*: remove `uniform_structure` (compare padded widths by a private helper); remove `uniform_variation_shapes` by making `UT3Variations.zeros/randn/unit` take the frame (or dropping them in favour of the `UT3Tangent`/geometry constructors); rename the two variation rank properties to `left_ranks`/`right_ranks`. `structure` is shared with ragged: decide with the ragged lane. Also `N` vs `mode_sizes` vs `shape`: three names for the mode-size information (two for the real sizes).
- *Size*: ~25 accessor/bundle lines; ~40 doc lines; tests: ~10 lines.

### F13. The uniform weights' combine methods, and where gappy masks come from

- *Category*: 3, other (mask machinery).
- *Where*: `UT3Weights.concatenate` ut3:1670, `kronecker` ut3:1676; `UT3FrameWeights.concatenate` ufv:1349, `kronecker` ufv:1353.
- *What is there*: forwarders to `ut3/ufv_concatenate_weights`, `ut3/ufv_kronecker_weights`, the weights for `x + y` and `x * y`. On the uniform layer there is **no** `x * y` (`__mul__` refuses a train, ut3:658), and `uw.concatenate(uwy)` does **not** pair with `ux + uy`, because the frontend `+` squashes the tails: I ran `examples/howdoi/weights_uniform.py`; it prints `[2, 5, 4, 2] [1, 5, 4, 1]` and `False` for `uw.concatenate(uwy).is_consistent_with(ux + uy)`. docs/howdoi/weights.md:31–32 says the same ("fits `ut3_add`, not `+`"; "no uniform product to absorb into"). Library callers: none.
- *Consequence for the masks*: gappy (non-prefix) masks are produced at the frontend only by `+`/`-`/`sum_stack` on `UniformTuckerTensorTrain`, these four weight methods, and the block layout of `UT3Frame.padded`/`UT3Tangent.align_padded`. Fitting itself runs on prefix masks (SVD-prefix orthogonalization), and `ufv_aligned_padded_frame` returns compacted prefix frames. The "gappy vs prefix" vocabulary, `argwhere` gathers in the conversions, and the bytes-not-counts hash key all exist because of those producers.
- *Options*: remove the four weight methods (frontend), leaving backend twins for `ut3_add` users. Larger, cross-lane: if uniform `+` compacted its result (or were sent to ragged: `from_t3(ux.to_t3() + uy.to_t3())`), and padded frames compacted at the end of each step, masks could always be prefixes, and integer ranks would describe them — which would remove masks as a stored concept (docs/contributor/uniform_rank_masks_rationale.md argues against this for `+`; the argument is about `+` and `kronecker`, which this finding shows have little frontend use).
- *Size*: 4 methods (~4 code, ~10 doc lines); the larger option is a design change (not sized).
- *Question for Nick*: is the uniform layer meant to support tensor algebra (`+`, weights for sums/products), or only what fitting needs? (F15.)

### F14. A backend function that takes the frontend object

- *Category*: 1 (layering).
- *Where*: `backend/optimization/uniform_fitting.py:145 uniform_minimal(x0, sharing)` reads `x0.tucker_ranks`, `x0.shape`, calls `x0.t3svd(...)` and `.rank_adjustment_sweep(...)` (duck-typed frontend methods); called from optimizers.py:105, 319 and ufv:1600.
- *Option*: take `.data` and call `ut3_svd.ut3svd` / `ut3_rank_adjustment_sweep` (backend), return data; the frontend wraps. ~5 lines. (Belongs to the optimization lane; noted because it ties this lane's classes into the backend.)

### F15. Twin duplication, and the option of a much smaller uniform frontend

- *Category*: 3 (the large one).
- *How much of each uniform class is the ragged class again* (method bodies compared after renaming `UT3→T3`, `utv_→tv_`, `ufv_→fv_`; Appendix B):

| pair | identical | similar | same shape, different backend call | uniform-only | ragged-only |
|---|---|---|---|---|---|
| UT3Tangent / T3Tangent | 23 | 7 | 22 | 3 | 8 |
| UT3Frame / T3Frame | 10 | 7 | 17 | 13 | 6 |
| UniformManifoldGeometry / ManifoldGeometry | 2 | 6 | 3 | 0 | 0 |
| UniformCorewiseGeometry / CorewiseGeometry | 2 | 1 | 4 | 0 | 0 |
| UT3Variations / T3Variations | 1 | 5 | 21 | 19 | 6 |
| UniformTuckerTensorTrain / TuckerTensorTrain | 6 | 12 | 41 | 8 | 30 |
| UT3Weights / T3Weights | 2 | 4 | 9 | 7 | 4 |
| UT3FrameWeights / T3FrameWeights | 2 | 3 | 11 | 9 | 4 |

  "Different" here is mostly "the same one line, calling `ut3_x` instead of `t3_x`, re-wrapping with a mask holder". So: the uniform frontend is, member for member, the ragged frontend with each backend call swapped, plus mask plumbing (holders, `apply_masks`, mask-equality checks, `PackedVectors`, padded-width accessors). The uniform-only members are almost all mask/padding/structure ones (`n`, `N`, `r`, `nD`…, `uniform_structure`, `apply_masks`, conversions).

- *Which uniform members fitting, the optimizers, the examples and the how-do-I pages use*:
  - **fitting.py / optimizers.py / shared_geometry.py**: the class identities and constructors of `UniformTuckerTensorTrain`, `UT3Frame` (+`UT3FrameMasks`), `UT3Variations`, `UT3Tangent`; `.data`, `.shape`, `.N`, `.masks`, `.supercores`, `.tucker_ranks`/`.tt_ranks`; `t3svd`, `rank_adjustment_sweep`, `has_shared_tucker_factors` (through `uniform_minimal`, `_old_frame_data`); `PackedVectors` (constructor, `.array`, `.unpack`, `.mode_sizes`) and `_require_packed`, `_real_slots`, `_given_where_packed`; `UT3Variations._variation_masks_of`; `um._broadcast_variation_masks_over_K`, `um._ut3_from_data`; the `UNIFORM_*` singletons (as identities); `ufv_aligned_padded_frame`/`UT3Frame.padded` for rank continuation. No uniform sampling method, transpose, weight class, or equality method.
  - **examples/fit_*_uniform_*.py, fit_varied_rank_tensor_newton_cg.py**: `UniformTuckerTensorTrain.from_t3`, `UNIFORM_MANIFOLD`, `batch.pack()`, and the result's `to_t3`/`to_dense`.
  - **how-do-I**: by design almost all of it. 51 of 145 files in `examples/howdoi/` are uniform (`*_uniform.py`, `*_backend_uniform*.py`), one or two per page; the pages' tables have a uniform column for most tasks.

- *Options*:
  - **A. Status quo**: two parallel frontends, read side by side. Cost: every feature is added twice (and its tests, docstrings, how-do-I column).
  - **B. Shared base class / mixin** for the identical members (accessors, `to_jax`/`copy`, arithmetic with gauge-scale recording, the frame delegates). My view: it **would hurt** readability for Nick. It saves only the one-line members (the bodies that are more than one line differ in the backend call), and a reader must then look in two files and know the method-resolution order to find a method. It is the kind of pattern he has asked to avoid.
  - **C. Merge only where the mathematics is one object**: the geometries (F1). Keeps two data classes (the data really differ: tuples vs supercores + masks) and one set of maps. Small, and it follows the math.
  - **D. A much smaller uniform frontend**: keep what uniform is for — the point class (fields, `from_t3`/`to_t3`, `to_dense`, `t3svd`, `rank_adjustment_sweep`, ranks), the frame/variations/tangent classes as containers with conversions and the geometry maps that fitting uses, `ufv_aligned_padded_frame`, and the packed batch. Send everything else to `to_t3()` → ragged → `from_t3()` (algebra, orthogonalization helpers, weights and frame weights, corewise sampling (F8), `save`/`load`, `reverse`, tangent stacking, the weight functions). The backend keeps its uniform functions, so a user who needs uniform speed for a custom jit'd loop works on `.data` (the backend is meant to let raw-data users do everything).
    - New concepts it costs a mathematician: none; it removes some (holder classes, `uniform_structure`, …).
    - What would be lost: frontend convenience for uniform users outside fitting; per-method uniform-vs-ragged equivalence tests would move to the backend level (where most equivalence is checked anyway: docs/uniform_equivalence_contract.md). Roughly: of the 299 public members perhaps 150–200 go (my estimate, not counted per member); ~51 how-do-I example files and their page columns; a large part of `tests/test_uniform_*.py` (5,622 lines) moves or goes.
    - Risk: the uniform layer is advertised as "a faster ragged layer" (CLAUDE.md); D changes that promise to "a faster fitting layer, plus the backend".
  - **E. One class per object, representation inferred** (a `TuckerTensorTrain` holding either core tuples or supercores+masks). Follows "infer from the data" fully, but the uniform fields (`shape`, masks, padded widths) would be optional fields with branches in every method. I lean against.
- *Question for Nick*: **What is the uniform frontend for: a complete second user interface, or the fitting path plus containers?** The answer settles F1, F3 (partly), F8, F9, F13 and most of the how-do-I uniform column.

### F16. Asymmetries with the ragged twin, no mathematical reason

- `UNIFORM_MANIFOLD`/`UNIFORM_COREWISE` are not registered as pytrees; `MANIFOLD`/`COREWISE` are (manifold.py:1580–1583). Passing a uniform geometry through `jit` fails where the ragged one works.
- `UT3Tangent` lacks `__truediv__`, `save`/`load`; `UT3Weights`/`UT3FrameWeights` lack `reverse`/`stack`/`unstack`; `UniformTuckerTensorTrain.sum(axis)` and `sum_stack(axis)` raise `NotImplementedError` for a partial sum (ut3:1101, docstring ut3:736 "a documented deferred asymmetry").
- Ragged `T3Frame.variation_shapes` vs uniform `uniform_variation_shapes`; `UT3Variations.variation_left_ranks` vs `UT3Frame.left_ranks`/`UT3FrameWeights.left_ranks` (F12).
- `UT3Tangent.normalized` um:364 hand-broadcasts the per-stack norm (8 lines); ragged is 2 lines.
- The same-space check runs twice in `UniformManifoldGeometry.inner` (call stack ii).
- `UT3Tangent.tangent_space_dimension` um:408 loops in Python over the frame stack calling `ranks.compute_manifold_dim`; the ragged twin is one call (fine for small stacks; note only).
- Under F15-D most of these become moot.

### Shape validation (one line, per the brief)

About 190 code lines of shape validation in this lane: `UniformTuckerTensorTrain.validate` 31, `UT3Frame.validate` 26, `UT3Variations.validate` 19, `UT3Weights.validate` 21, `UT3FrameWeights.validate` 13, `PackedVectors.__post_init__`+`validate` 28, `check_ufv_pair` 27, `check_ufw_pair` 23 — the matcher arc's. The last two do more than shapes (mask equality, see F4).

---------------------------------------------------------------------------------------------------------------------

## 4. What is right and should stay

- **Masks as host numpy, in `aux_data`, value-hashed.** This is what makes a fixed-rank fit compile once and a rank change recompile once. The reasoning in docs/contributor/uniform_pytree_composition.md holds up, and `test_mask_rebuild_does_not_recompile` pins it. F2 questions only where the hashable wrapper lives, not the design.
- **Boolean masks as a rank constraint in fitting.** At a rank-deficient frame the projected gradient has content in the padded directions; the variation masks are what stop every edge growing to the padded size (docs/contributor/uniform_rank_masks_rationale.md). That is mathematics, not bookkeeping.
- **The mask-equality preconditions (F4) as such.** Padding hides a rank mismatch that would silently zero a real slot. Checking it is right; only the six copies are excess.
- **Frontend wrappers that only forward to the backend.** 102 of 299 members are one backend call. This is the stated frontend design ("unpack `.data`, call, re-wrap") and it keeps the logic findable for raw-data users. The cost is surface, not depth: call stacks are shallow (2–4 frontend layers), except where mask holders are rebuilt (call stack iii).
- **`reciprocal`/`sqrt` guarding the padding** (F6): the library makes the `inf`, so the library guards it.
- **`ut3_orthogonal_representations`, `ufv_aligned_padded_frame`, `UT3Frame.padded`, `UT3Tangent.align_padded`**: real functionality (rank continuation), thin over the backend.
- **The frame as a traced child of `UT3Tangent`** (um:870): a new frame does not recompile, and the same-frame check survives a jit round trip.

---------------------------------------------------------------------------------------------------------------------

## 5. Themes (as principles)

1. **Representation is a property of the data, not a choice the user names.** The library already infers numpy/jax. Applying the same rule to ragged/uniform removes the second geometry singletons and the "matching geometry" rule (F1), and is the natural test for any other `uniform_*` name that denotes the same mathematical map.
2. **Padding is don't-care, so nothing public should produce, preserve or remove it.** `apply_masks()`, `zero_padding=`, `_keep_raw_padding`, the zeroing corewise `project`, the `n=/r=` padding of `from_ut3svd` (F5, F7, F11) are all "control the junk" features. Inside the library, comparing and reducing on real slots stays (it is what junk-is-don't-care requires).
3. **Plumbing for jit belongs in the pytree registration, not in the user's constructor.** The mask holders (F2) and, arguably, `PackedVectors`' static `mode_sizes` (F3) are compilation-key machinery that the user has to name and construct.
4. **A check that exists only because padding hides a mismatch is legitimate, once.** F4: one helper, not six.
5. **The uniform frontend should be sized by what uniform is for.** It is currently a member-for-member mirror of the ragged frontend (F15), including members with no uniform partner (F13) and methods no caller uses (F8). Deciding its purpose settles a dozen smaller calls.
6. **Bitwise equality is a test utility, not API** (F9), if Nick confirms the 2i principle extends to the equality methods.

---------------------------------------------------------------------------------------------------------------------

## 6. Not determined

- **Counts for generic names.** Usage counts for members whose names the ragged twin shares (`probe`, `norm`, `frame`, `randn`, `structure`, …) are noisy; I did not resolve each call to its receiver type. Distinctive-name counts (F5, F7, F8, F11, F12, F13) are exact.
- **Whether anything depends on a zero padding** of a random tangent (F7) — e.g. a backend reduction that multiplies by a mask and would meet a nonfinite draw. Gaussian draws are finite, so I expect not; I did not trace every consumer. Running the uniform tests with `zero_padding=False` as the default would settle it.
- **F13's larger option** (always-prefix masks, integer ranks) depends on the backend: how `ut3_add`, `ut3_sum_stack` and the padded-frame block layout would compact, and the cost per stack element. Needs the backend-uniform lane.
- **F15-D's member-by-member list** (which ~150–200 members go) is an estimate; a real list needs Nick's answer to the purpose question first.
- **F3**: how many fitting-batch checks rely on `PackedVectors.mode_sizes` beyond the G1 check; I read fitting.py's uses but not the backend batch's (optimization lane).
- I did not run any tests; one example script was run (F13).

---------------------------------------------------------------------------------------------------------------------

## Appendix A. Every public member

Columns: module (ut3 / ufv / um), member, line, code lines (functions.csv), ragged twin (same-named member of the
twin class, or — ), class (a real logic, b forwarder, c one-liner from other members, d alias, e history, f
structure/accessor, m mask/padding bookkeeping, 2i/2ii as in the brief), backend function or note, tentative
recommendation.

| module | member | line | code | ragged twin | class | backend / note | rec |
|---|---|---|---|---|---|---|---|
| um | `UT3Tangent.__post_init__` | 129 | 1 | T3Tangent.__post_init__ | f | identical body to T3Tangent | keep |
| um | `UT3Tangent.validate` | 132 | 3 | T3Tangent.validate | a m | frame.validate, variations.validate, check_ufv_pair | keep |
| um | `UT3Tangent.align_padded` | 144 | 3 | T3Tangent.align_padded | b | uniform_padded_frames.utv_align_padded_frame | keep |
| um | `UT3Tangent.__repr__` | 183 | 3 | T3Tangent.__repr__ | f | identical body to T3Tangent | keep |
| um | `UT3Tangent.d` | 190 | 1 | T3Tangent.d | f | identical body to T3Tangent | keep |
| um | `UT3Tangent.shape` | 194 | 1 | T3Tangent.shape | f | identical body to T3Tangent | keep |
| um | `UT3Tangent.frame_stack_shape` | 198 | 1 | T3Tangent.frame_stack_shape | f | identical body to T3Tangent | keep |
| um | `UT3Tangent.tangent_stack_shape` | 203 | 2 | T3Tangent.tangent_stack_shape | f | identical body to T3Tangent | keep |
| um | `UT3Tangent.stack_shape` | 213 | 1 | T3Tangent.stack_shape | f | identical body to T3Tangent | keep |
| um | `UT3Tangent.structure` | 218 | 1 | T3Tangent.structure | c d | = frame.structure | needs discussion (F12) |
| um | `UT3Tangent.data` | 225 | 1 | T3Tangent.data | f | identical body to T3Tangent | keep |
| um | `UT3Tangent.to_jax` | 228 | 1 | T3Tangent.to_jax | f | identical body to T3Tangent | keep |
| um | `UT3Tangent.to_numpy` | 232 | 1 | T3Tangent.to_numpy | f | identical body to T3Tangent | keep |
| um | `UT3Tangent.copy` | 236 | 1 | T3Tangent.copy | f | identical body to T3Tangent | keep |
| um | `UT3Tangent.contains_jax` | 241 | 1 | T3Tangent.contains_jax | f | identical body to T3Tangent | keep |
| um | `UT3Tangent.__add__` | 271 | 2 | T3Tangent.__add__ | a | same-space check + gauge-scale record | keep |
| um | `UT3Tangent.__sub__` | 277 | 2 | T3Tangent.__sub__ | a | same-space check + gauge-scale record | keep |
| um | `UT3Tangent.corewise_equal` | 284 | 2 | T3Tangent.corewise_equal | 2i | frame and variations corewise_equal | needs discussion (F9) |
| um | `UT3Tangent.__mul__` | 293 | 1 | T3Tangent.__mul__ | b | UT3Variations * s + gauge-scale record | keep |
| um | `UT3Tangent.__neg__` | 300 | 1 | T3Tangent.__neg__ | b | UT3Variations * s + gauge-scale record | keep |
| um | `UT3Tangent.corewise_inner` | 303 | 3 | T3Tangent.corewise_inner | b | utv_operations.utv_corewise_inner | keep |
| um | `UT3Tangent.corewise_norm` | 315 | 2 | T3Tangent.corewise_norm | c | sqrt(corewise_inner(self)) | keep |
| um | `UT3Tangent.absorb_weights` | 323 | 2 | T3Tangent.absorb_weights | b | ufv_absorb_weights after check_ufw_pair | keep |
| um | `UT3Tangent.weighted_norm` | 337 | 3 | T3Tangent.weighted_norm | b | utv_operations.ufv_weighted_norm | keep |
| um | `UT3Tangent.weighted_inner` | 353 | 4 | T3Tangent.weighted_inner | b | utv_operations.ufv_weighted_inner | keep |
| um | `UT3Tangent.normalized` | 364 | 8 | T3Tangent.normalized | c | self / corewise_norm, by hand broadcasting | keep; 2 lines if * took a stack-shaped scalar |
| um | `UT3Tangent.allclose` | 378 | 7 | T3Tangent.allclose | a | corewise_norm of difference | keep |
| um | `UT3Tangent.minimal_ranks` | 402 | 1 | T3Tangent.minimal_ranks | d | = frame.<same> | needs discussion (F10) |
| um | `UT3Tangent.tangent_space_dimension` | 408 | 14 | T3Tangent.tangent_space_dimension | a | python loop over C calling ranks.compute_manifold_dim | keep |
| um | `UT3Tangent.has_minimal_ranks` | 434 | 1 | T3Tangent.has_minimal_ranks | d | = frame.<same> | needs discussion (F10) |
| um | `UT3Tangent.has_numerically_minimal_ranks` | 441 | 1 | T3Tangent.has_numerically_minimal_ranks | d | = frame.<same> | needs discussion (F10) |
| um | `UT3Tangent.is_orthogonal` | 446 | 1 | T3Tangent.is_orthogonal | d | = frame.<same> | needs discussion (F10) |
| um | `UT3Tangent.gauge_residual` | 460 | 1 | T3Tangent.gauge_residual | b | utv_operations.utv_gauge_residual | keep |
| um | `UT3Tangent.is_gauged` | 474 | 1 | T3Tangent.is_gauged | c | gauge_residual <= atol | keep |
| um | `UT3Tangent.to_ut3` | 484 | 3 | T3Tangent.to_t3 | b | utv_operations.utv_to_ut3 | keep |
| um | `UT3Tangent.to_dense` | 498 | 1 | T3Tangent.to_dense | c | to_ut3().to_dense() | keep |
| um | `UT3Tangent.to_t3tangent` | 508 | 4 | — | a | recursive unstack + to_t3frame/to_t3variations | keep |
| um | `UT3Tangent.from_t3tangent` | 521 | 9 | — | a | pad frame and variations to the same widths | keep |
| um | `UT3Tangent.reverse` | 548 | 1 | T3Tangent.reverse | c | frame.reverse, variations.reverse | keep |
| um | `UT3Tangent.probe` | 557 | 3 | T3Tangent.probe | b m | utv_sampling.utv_probe/apply/entries | keep |
| um | `UT3Tangent.apply` | 593 | 2 | T3Tangent.apply | b m | utv_sampling.utv_probe/apply/entries | keep |
| um | `UT3Tangent.entries` | 619 | 2 | T3Tangent.entries | b m | utv_sampling.utv_probe/apply/entries | keep |
| um | `UT3Tangent.probe_transpose` | 645 | 4 | T3Tangent.probe_transpose | b m | utv_sampling.utv_*_transpose | keep |
| um | `UT3Tangent.apply_transpose` | 696 | 4 | T3Tangent.apply_transpose | b m | utv_sampling.utv_*_transpose | keep |
| um | `UT3Tangent.entries_transpose` | 717 | 4 | T3Tangent.entries_transpose | b m | utv_sampling.utv_*_transpose | keep |
| um | `UT3Tangent.sum_tangents` | 734 | 3 | T3Tangent.sum_tangents | b | utv_operations.utv_sum_tangent_stack | keep |
| um | `UT3Tangent.zeros` | 746 | 7 | T3Tangent.zeros | a m | masks from frame, broadcast over K, UT3Variations.zeros | keep |
| um | `UT3Tangent.unit` | 764 | 5 | T3Tangent.unit | a m | UT3Variations.unit with frame masks | keep |
| um | `UT3Tangent.zeros_like` | 780 | 1 | T3Tangent.zeros_like | c | zeros(tangent.frame, K) | keep |
| um | `UT3Tangent.unstack_tangents` | 785 | 5 | T3Tangent.unstack_tangents | b | utv_operations.utv_unstack_* | keep |
| um | `UT3Tangent.unstack_frame` | 798 | 7 | T3Tangent.unstack_frame | b | utv_operations.utv_unstack_* | keep |
| um | `UT3Tangent.stack_tangents` | 814 | 12 | T3Tangent.stack_tangents | a | same-frame / layout check + utv_operations.utv_stack_* | keep |
| um | `UT3Tangent.stack_frame` | 836 | 13 | T3Tangent.stack_frame | a | same-frame / layout check + utv_operations.utv_stack_* | keep |
| um | `UniformManifoldGeometry.frame` | 967 | 1 | ManifoldGeometry.frame | d | = UT3Frame.from_ut3(x) | keep; see F10 |
| um | `UniformManifoldGeometry.randn` | 974 | 2 | ManifoldGeometry.randn | a 2ii | raw draw, project, optional raw padding back | drop zero_padding (F7) |
| um | `UniformManifoldGeometry.random_orthogonal` | 991 | 3 | ManifoldGeometry.random_orthogonal | c | UT3Frame.random_orthogonal + randn | keep (twin) |
| um | `UniformManifoldGeometry.randn_like` | 1005 | 1 | ManifoldGeometry.randn_like | c | randn(tangent.frame, K) | keep (twin) |
| um | `UniformManifoldGeometry.project` | 1014 | 3 | ManifoldGeometry.project | b | utv_operations.utv_orthogonal_gauge_projection | keep; F1 |
| um | `UniformManifoldGeometry.project_oblique` | 1029 | 3 | ManifoldGeometry.project_oblique | b | utv_operations.utv_oblique_gauge_projection | keep; F1 |
| um | `UniformManifoldGeometry.inner` | 1044 | 12 | ManifoldGeometry.inner | a | safe-mode ORTH+GAUGE checks + corewise_inner | keep; F1 |
| um | `UniformManifoldGeometry.norm` | 1070 | 10 | ManifoldGeometry.norm | a | safe-mode checks + corewise_norm | keep; F1 |
| um | `UniformManifoldGeometry.retract` | 1088 | 2 | ManifoldGeometry.retract | b | utv_operations.utv_retract | keep; F1 |
| um | `UniformManifoldGeometry.project_ambient` | 1101 | 9 | ManifoldGeometry.project_ambient | b | utv_operations.utv_project_ut3_onto_tangent_space | keep; F1 |
| um | `UniformManifoldGeometry.transport` | 1127 | 1 | ManifoldGeometry.transport | c | project_ambient(new_frame, v.to_ut3()) | keep; F1 |
| um | `UniformCorewiseGeometry.frame` | 1169 | 2 | CorewiseGeometry.frame | b | ufv_conversions.ut3_corewise_frame | keep; F1 |
| um | `UniformCorewiseGeometry.randn` | 1183 | 2 | CorewiseGeometry.randn | a 2ii | raw draw, then project (= zero the padding) | drop zero_padding (F7) |
| um | `UniformCorewiseGeometry.randn_like` | 1196 | 1 | CorewiseGeometry.randn_like | c |  | keep (twin) |
| um | `UniformCorewiseGeometry.project` | 1205 | 3 | CorewiseGeometry.project | m 2ii | the identity, plus zeroing the padding | make it the identity (F7) |
| um | `UniformCorewiseGeometry.inner` | 1216 | 1 | CorewiseGeometry.inner | c | = UT3Tangent.corewise_inner | keep; F1 |
| um | `UniformCorewiseGeometry.norm` | 1228 | 1 | CorewiseGeometry.norm | c | = UT3Tangent.corewise_norm | keep; F1 |
| um | `UniformCorewiseGeometry.retract` | 1236 | 1 | CorewiseGeometry.retract | b | utv_operations.utv_corewise_retract | keep; F1 |
| ufv | `UT3FrameMasks.__post_init__` | 65 | 4 | — | m | read-only copy so the cached hash cannot go stale | see F2 |
| ufv | `UT3FrameMasks.data` | 74 | 1 | — | f m | tuple of the mask arrays | see F2 |
| ufv | `UT3Frame.data` | 118 | 5 | T3Frame.data | f |  | keep |
| ufv | `UT3Frame.d` | 133 | 1 | T3Frame.d | f |  | keep |
| ufv | `UT3Frame.N` | 137 | 1 | — | f |  | keep |
| ufv | `UT3Frame.nD` | 141 | 1 | — | f |  | keep |
| ufv | `UT3Frame.nU` | 145 | 1 | — | f |  | keep |
| ufv | `UT3Frame.rL` | 149 | 1 | — | f |  | keep |
| ufv | `UT3Frame.rR` | 153 | 1 | — | f |  | keep |
| ufv | `UT3Frame.stack_shape` | 157 | 1 | T3Frame.stack_shape | f |  | keep |
| ufv | `UT3Frame.uniform_structure` | 161 | 1 | — | c | (d,N,nD,nU,rL,rR,stack) | remove (F12) |
| ufv | `UT3Frame.uniform_variation_shapes` | 173 | 3 | T3Frame.variation_shapes | c | ((d,nU,N),(d,rL,nD,rR)) | remove with the shape-tuple constructors (F12) |
| ufv | `UT3Frame.down_ranks` | 184 | 1 | T3Frame.down_ranks | f m | mask.sum(-1) | keep |
| ufv | `UT3Frame.up_ranks` | 188 | 1 | T3Frame.up_ranks | f m | mask.sum(-1) | keep |
| ufv | `UT3Frame.left_ranks` | 192 | 1 | T3Frame.left_ranks | f m | mask.sum(-1) | keep |
| ufv | `UT3Frame.right_ranks` | 196 | 1 | T3Frame.right_ranks | f m | mask.sum(-1) | keep |
| ufv | `UT3Frame.structure` | 200 | 5 | T3Frame.structure | c | tuple of the above | needs discussion (F12) |
| ufv | `UT3Frame.apply_masks` | 214 | 5 | — | m 2ii | ufv_masking.ufv_apply_frame_masks | remove (F5) |
| ufv | `UT3Frame.orthogonality_residual` | 225 | 1 | T3Frame.orthogonality_residual | b | ufv_operations.ufv_frame_orthogonality_residual | keep |
| ufv | `UT3Frame.padded` | 233 | 3 | T3Frame.padded | a | uniform_padded_frames.ufv_padded_frame (+ _old_frame_data) | keep |
| ufv | `UT3Frame.is_orthogonal` | 274 | 1 | T3Frame.is_orthogonal | c | comparisons of residuals / ranks | keep |
| ufv | `UT3Frame.minimal_ranks` | 281 | 1 | T3Frame.minimal_ranks | b | ranks.compute_minimal_ranks | keep |
| ufv | `UT3Frame.has_minimal_ranks` | 287 | 5 | T3Frame.has_minimal_ranks | c | comparisons of residuals / ranks | keep |
| ufv | `UT3Frame.has_numerically_minimal_ranks` | 297 | 1 | T3Frame.has_numerically_minimal_ranks | c | comparisons of residuals / ranks | keep |
| ufv | `UT3Frame.consistency_residual` | 306 | 1 | T3Frame.consistency_residual | b | ufv_operations.ufv_frame_consistency_residual | keep |
| ufv | `UT3Frame.is_consistent` | 314 | 1 | T3Frame.is_consistent | c | comparisons of residuals / ranks | keep |
| ufv | `UT3Frame.allclose` | 322 | 8 | T3Frame.allclose | a | to_ut3() difference norm | keep |
| ufv | `UT3Frame.from_t3frame` | 346 | 3 | — | b | ufv_conversions.t3frame_to_ut3frame | keep |
| ufv | `UT3Frame.corewise_equal` | 369 | 4 | T3Frame.corewise_equal | 2i m | bitwise on real slots | needs discussion (F9) |
| ufv | `UT3Frame.to_t3frame` | 380 | 7 | — | b 2ii | ufv_conversions.ut3frame_to_t3frame after a redundant apply_masks | keep; drop the apply_masks (F5) |
| ufv | `UT3Frame.from_ut3` | 393 | 1 | T3Frame.from_t3 | d | = ut3_orthogonal_representations(x)[0] = UNIFORM_MANIFOLD.frame(x) | keep one of the three (F10) |
| ufv | `UT3Frame.to_ut3` | 398 | 3 | T3Frame.to_t3 | a | re-wrap down + right supercores as a UT3 | keep |
| ufv | `UT3Frame.to_dense` | 406 | 1 | T3Frame.to_dense | c | to_ut3().to_dense() | keep |
| ufv | `UT3Frame.reverse` | 410 | 2 | T3Frame.reverse | b | ufv_operations.ufv_frame_reverse | keep |
| ufv | `UT3Frame.orthogonalize` | 418 | 1 | T3Frame.orthogonalize | c | from_ut3(to_ut3()) | keep |
| ufv | `UT3Frame.random_orthogonal` | 425 | 3 | T3Frame.random_orthogonal | c | from_ut3(UT3.randn(...)) | keep (twin) |
| ufv | `UT3Frame.random_orthogonal_like` | 439 | 2 | T3Frame.random_orthogonal_like | c | random_orthogonal(frame.shape, ...) | remove? (1 lib, 1 test) |
| ufv | `UT3Frame.save` | 445 | 1 | T3Frame.save | b | ufv_operations.ufv_save/ufv_load | keep |
| ufv | `UT3Frame.load` | 450 | 2 | T3Frame.load | b | ufv_operations.ufv_save/ufv_load | keep |
| ufv | `UT3Frame.supercores` | 457 | 2 | — | f |  | keep |
| ufv | `UT3Frame.contains_jax` | 463 | 1 | T3Frame.contains_jax | f |  | keep |
| ufv | `UT3Frame.to_jax` | 467 | 1 | T3Frame.to_jax | f |  | keep |
| ufv | `UT3Frame.to_numpy` | 471 | 1 | T3Frame.to_numpy | f |  | keep |
| ufv | `UT3Frame.copy` | 475 | 1 | T3Frame.copy | f |  | keep |
| ufv | `UT3Frame.__repr__` | 480 | 3 | T3Frame.__repr__ | f |  | keep |
| ufv | `UT3Frame.validate` | 485 | 26 | T3Frame.validate | a | 26 lines shape checks | keep; validator arc |
| ufv | `UT3Frame.__post_init__` | 527 | 1 | T3Frame.__post_init__ | f |  | keep |
| ufv | `UT3Frame.unstack` | 530 | 5 | T3Frame.unstack | b | ufv_operations.ufv_unstack/ufv_stack | keep |
| ufv | `UT3Frame.stack` | 539 | 3 | T3Frame.stack | b | ufv_operations.ufv_unstack/ufv_stack | keep |
| ufv | `UT3VariationsMasks.__post_init__` | 559 | 4 | — | m | read-only copy so the cached hash cannot go stale | see F2 |
| ufv | `UT3VariationsMasks.data` | 568 | 2 | — | f m | tuple of the mask arrays | see F2 |
| ufv | `UT3Variations.d` | 608 | 1 | T3Variations.d | f |  | keep |
| ufv | `UT3Variations.N` | 612 | 1 | — | f |  | keep |
| ufv | `UT3Variations.nD` | 616 | 1 | — | f |  | keep |
| ufv | `UT3Variations.nU` | 620 | 1 | — | f |  | keep |
| ufv | `UT3Variations.rL` | 624 | 1 | — | f |  | keep |
| ufv | `UT3Variations.rR` | 628 | 1 | — | f |  | keep |
| ufv | `UT3Variations.stack_shape` | 632 | 1 | T3Variations.stack_shape | f |  | keep |
| ufv | `UT3Variations.uniform_structure` | 636 | 1 | — | c | (d,N,nD,nU,rL,rR,stack) | remove (F12) |
| ufv | `UT3Variations.uniform_variation_shapes` | 648 | 3 | T3Variations.variation_shapes | c |  | remove (F12) |
| ufv | `UT3Variations.down_ranks` | 659 | 1 | — | f m | mask.sum(-1) | keep |
| ufv | `UT3Variations.up_ranks` | 663 | 1 | — | f m | mask.sum(-1) | keep |
| ufv | `UT3Variations.variation_left_ranks` | 667 | 1 | — | f m | mask.sum(-1); named unlike UT3Frame.left_ranks | rename to left_ranks/right_ranks or remove (0 lib uses) (F12) |
| ufv | `UT3Variations.variation_right_ranks` | 671 | 1 | — | f m | mask.sum(-1); named unlike UT3Frame.left_ranks | rename to left_ranks/right_ranks or remove (0 lib uses) (F12) |
| ufv | `UT3Variations.structure` | 675 | 5 | — | c |  | needs discussion (F12) |
| ufv | `UT3Variations.data` | 690 | 1 | T3Variations.data | f |  | keep |
| ufv | `UT3Variations.allclose` | 698 | 16 | T3Variations.allclose | a m | masked norm test (copy 3 of 4) | merge (F9) |
| ufv | `UT3Variations.corewise_equal` | 726 | 4 | T3Variations.corewise_equal | 2i m | bitwise on real slots | needs discussion (F9) |
| ufv | `UT3Variations.apply_masks` | 737 | 2 | — | m 2ii | ufv_masking.ufv_apply_variations_masks | remove (F5) |
| ufv | `UT3Variations.from_t3variations` | 744 | 3 | — | b | ufv_conversions.t3variations_to_ut3variations | keep |
| ufv | `UT3Variations.to_t3variations` | 763 | 7 | — | b 2ii | ufv_conversions.ut3variations_to_t3variations after redundant apply_masks | keep; drop apply_masks (F5) |
| ufv | `UT3Variations.supercores` | 776 | 1 | — | f |  | keep |
| ufv | `UT3Variations.contains_jax` | 781 | 1 | T3Variations.contains_jax | f |  | keep |
| ufv | `UT3Variations.to_jax` | 785 | 1 | T3Variations.to_jax | f |  | keep |
| ufv | `UT3Variations.to_numpy` | 789 | 1 | T3Variations.to_numpy | f |  | keep |
| ufv | `UT3Variations.copy` | 792 | 1 | T3Variations.copy | f |  | keep |
| ufv | `UT3Variations.__repr__` | 797 | 3 | T3Variations.__repr__ | f |  | keep |
| ufv | `UT3Variations.validate` | 802 | 19 | T3Variations.validate | a | 19 lines shape checks | keep; validator arc |
| ufv | `UT3Variations.__post_init__` | 830 | 1 | T3Variations.__post_init__ | f |  | keep |
| ufv | `UT3Variations.unstack` | 833 | 5 | T3Variations.unstack | b | ufv_operations.ufv_unstack/ufv_stack | keep |
| ufv | `UT3Variations.stack` | 842 | 3 | T3Variations.stack | b | ufv_operations.ufv_unstack/ufv_stack | keep |
| ufv | `UT3Variations.__add__` | 864 | 3 | T3Variations.__add__ | a m | mask-equality check + cw.corewise_add/sub | keep |
| ufv | `UT3Variations.__sub__` | 870 | 3 | T3Variations.__sub__ | a m | mask-equality check + cw.corewise_add/sub | keep |
| ufv | `UT3Variations.__mul__` | 876 | 2 | T3Variations.__mul__ | b | cw.corewise_scale/neg | keep |
| ufv | `UT3Variations.__neg__` | 883 | 2 | T3Variations.__neg__ | b | cw.corewise_scale/neg | keep |
| ufv | `UT3Variations.reverse` | 888 | 2 | T3Variations.reverse | b | ufv_operations.ufv_variations_reverse | keep |
| ufv | `UT3Variations.save` | 895 | 1 | T3Variations.save | b | ufv_operations.ufv_save/ufv_load | keep |
| ufv | `UT3Variations.load` | 900 | 2 | T3Variations.load | b | ufv_operations.ufv_save/ufv_load | keep |
| ufv | `UT3Variations.sum_stack` | 905 | 2 | T3Variations.sum_stack | b | ufv_operations.ufv_variations_sum_stack | keep |
| ufv | `UT3Variations.zeros` | 936 | 1 | T3Variations.zeros | a m | _filled: shape tuples, default all-True masks, zero_padding option | needs discussion (F7, F12) |
| ufv | `UT3Variations.randn` | 949 | 2 | T3Variations.randn | a m | _filled: shape tuples, default all-True masks, zero_padding option | needs discussion (F7, F12) |
| ufv | `UT3Variations.unit` | 963 | 13 | T3Variations.unit | a m | 13 lines, duplicates _filled's mask default | needs discussion (F7) |
| ufv | `UT3Variations.zeros_like` | 998 | 2 | T3Variations.zeros_like | c m | zeros/randn with _variation_masks_of(x) | needs discussion (F7) |
| ufv | `UT3Variations.randn_like` | 1005 | 3 | T3Variations.randn_like | c m | zeros/randn with _variation_masks_of(x) | needs discussion (F7) |
| ufv | `check_ufv_pair` | 1016 | 27 | check_fv_pair | a m | 27 lines: stack suffix + masks broadcast over K | keep (cost of masks) |
| ufv | `ut3_orthogonal_representations` | 1100 | 6 | t3_orthogonal_representations | b | ufv_conversions.ut3_orthogonal_representations | keep |
| ufv | `UT3FrameWeights.supercores` | 1245 | 2 | — | f |  | keep |
| ufv | `UT3FrameWeights.data` | 1251 | 1 | T3FrameWeights.data | f |  | keep |
| ufv | `UT3FrameWeights.d` | 1259 | 1 | T3FrameWeights.d | f |  | keep |
| ufv | `UT3FrameWeights.nD` | 1263 | 1 | — | f |  | keep |
| ufv | `UT3FrameWeights.nU` | 1267 | 1 | — | f |  | keep |
| ufv | `UT3FrameWeights.rL` | 1271 | 1 | — | f |  | keep |
| ufv | `UT3FrameWeights.rR` | 1275 | 1 | — | f |  | keep |
| ufv | `UT3FrameWeights.stack_shape` | 1279 | 1 | T3FrameWeights.stack_shape | f |  | keep |
| ufv | `UT3FrameWeights.down_ranks` | 1285 | 1 | T3FrameWeights.down_ranks | f |  | keep |
| ufv | `UT3FrameWeights.up_ranks` | 1289 | 1 | T3FrameWeights.up_ranks | f |  | keep |
| ufv | `UT3FrameWeights.left_ranks` | 1293 | 1 | T3FrameWeights.left_ranks | f |  | keep |
| ufv | `UT3FrameWeights.right_ranks` | 1297 | 1 | T3FrameWeights.right_ranks | f |  | keep |
| ufv | `UT3FrameWeights.validate` | 1301 | 13 | T3FrameWeights.validate | a | 13 lines | keep; validator arc |
| ufv | `UT3FrameWeights.__post_init__` | 1317 | 1 | T3FrameWeights.__post_init__ | f |  | keep |
| ufv | `UT3FrameWeights.__repr__` | 1320 | 3 | — | f |  | keep |
| ufv | `UT3FrameWeights.is_consistent_with` | 1326 | 2 | T3FrameWeights.is_consistent_with | b m | ufv_operations.ufv_weights_consistent | keep |
| ufv | `UT3FrameWeights.reciprocal` | 1337 | 1 | T3FrameWeights.reciprocal | b 2ii | ufv_operations.ufv_reciprocal/sqrt_weights | keep (F6) |
| ufv | `UT3FrameWeights.sqrt` | 1344 | 1 | T3FrameWeights.sqrt | b 2ii | ufv_operations.ufv_reciprocal/sqrt_weights | keep (F6) |
| ufv | `UT3FrameWeights.concatenate` | 1349 | 1 | T3FrameWeights.concatenate | b m | ufv_operations.ufv_concatenate/kronecker_weights | keep |
| ufv | `UT3FrameWeights.kronecker` | 1353 | 1 | T3FrameWeights.kronecker | b m | ufv_operations.ufv_concatenate/kronecker_weights | keep |
| ufv | `UT3FrameWeights.from_ut3weights` | 1359 | 1 | T3FrameWeights.from_t3weights | b | ufv_operations.ufv_weights_from_ut3_weights | keep |
| ufv | `UT3FrameWeights.from_t3frameweights` | 1375 | 2 | — | b | ufv_conversions.t3frameweights_to_ut3frameweights | keep |
| ufv | `UT3FrameWeights.allclose` | 1395 | 14 | T3FrameWeights.allclose | a m | masked norm test (copy 4 of 4) | merge (F9) |
| ufv | `UT3FrameWeights.corewise_equal` | 1420 | 3 | T3FrameWeights.corewise_equal | 2i m | bitwise on real slots | needs discussion (F9) |
| ufv | `UT3FrameWeights.to_t3frameweights` | 1430 | 5 | — | b | ufv_conversions.ut3frameweights_to_t3frameweights | keep |
| ufv | `ut3svd_orthogonal_representations` | 1449 | 3 | t3svd_orthogonal_representations | c | t3svd + ut3_orthogonal_representations | keep (twin) |
| ufv | `check_ufw_pair` | 1466 | 23 | check_fw_pair | a m | 23 lines: exact stack + 4 mask comparisons | keep, merge with is_consistent_with (F4) |
| ufv | `ufv_absorb_weights` | 1517 | 8 | fv_absorb_weights | b m | ufv_operations.ufv_absorb_weights + consistency check | keep |
| ufv | `ufv_aligned_padded_frame` | 1603 | 21 | fv_aligned_padded_frame | a | uniform_padded_frames.ufv_aligned_padded_frame + hint dispatch | keep |
| ut3 | `PackedVectors.__post_init__` | 123 | 9 | — | f m | structure check of the packed array | see F3 |
| ut3 | `PackedVectors.validate` | 134 | 19 | — | f m | structure check of the packed array | see F3 |
| ut3 | `PackedVectors.d` | 159 | 1 | — | f | array.shape[0], [-1] | keep if class kept |
| ut3 | `PackedVectors.N` | 164 | 1 | — | f | array.shape[0], [-1] | keep if class kept |
| ut3 | `PackedVectors.__repr__` | 169 | 2 | — | f m | structure check of the packed array | see F3 |
| ut3 | `PackedVectors.pack` | 175 | 15 | — | m | packing.pack_vectors + error re-wording | see F3 |
| ut3 | `PackedVectors.unpack` | 226 | 1 | — | b m | packing.unpack_vectors | see F3 |
| ut3 | `PackedVectors.allclose` | 241 | 20 | — | a m | masked norm test (4th copy) | merge into one masked allclose helper (F9) |
| ut3 | `PackedVectors.corewise_equal` | 292 | 3 | — | 2i m | bitwise on real slots | needs discussion (F9) |
| ut3 | `UT3Masks.__post_init__` | 411 | 4 | — | m | read-only copy so the cached hash cannot go stale | see F2 |
| ut3 | `UT3Masks.data` | 420 | 1 | — | f m | tuple of the mask arrays | see F2 |
| ut3 | `UniformTuckerTensorTrain.supercores` | 445 | 1 | — | f | shape read-outs / field tuples | keep |
| ut3 | `UniformTuckerTensorTrain.data` | 450 | 1 | TuckerTensorTrain.data | f | shape read-outs / field tuples | keep |
| ut3 | `UniformTuckerTensorTrain.d` | 461 | 1 | TuckerTensorTrain.d | f | shape read-outs / field tuples | keep |
| ut3 | `UniformTuckerTensorTrain.n` | 466 | 1 | — | f | shape read-outs / field tuples | keep |
| ut3 | `UniformTuckerTensorTrain.N` | 471 | 1 | — | f | shape read-outs / field tuples | keep |
| ut3 | `UniformTuckerTensorTrain.r` | 476 | 1 | — | f | shape read-outs / field tuples | keep |
| ut3 | `UniformTuckerTensorTrain.stack_shape` | 481 | 1 | TuckerTensorTrain.stack_shape | f | shape read-outs / field tuples | keep |
| ut3 | `UniformTuckerTensorTrain.uniform_structure` | 486 | 1 | — | c | (d,N,n,r,stack_shape) | remove (F12) |
| ut3 | `UniformTuckerTensorTrain.tucker_ranks` | 494 | 1 | TuckerTensorTrain.tucker_ranks | f m | mask.sum(-1) | keep |
| ut3 | `UniformTuckerTensorTrain.tt_ranks` | 499 | 1 | TuckerTensorTrain.tt_ranks | f m | mask.sum(-1) | keep |
| ut3 | `UniformTuckerTensorTrain.structure` | 504 | 1 | TuckerTensorTrain.structure | c | (shape, tucker_ranks, tt_ranks, stack_shape) | needs discussion (F12, shared with ragged) |
| ut3 | `UniformTuckerTensorTrain.validate` | 509 | 31 | TuckerTensorTrain.validate | a | 31 lines of shape checks | keep; validator arc |
| ut3 | `UniformTuckerTensorTrain.__post_init__` | 546 | 1 | TuckerTensorTrain.__post_init__ | f |  | keep |
| ut3 | `UniformTuckerTensorTrain.__repr__` | 549 | 3 | TuckerTensorTrain.__repr__ | f |  | keep |
| ut3 | `UniformTuckerTensorTrain.apply_masks` | 555 | 2 | — | m 2ii | ut3_masking.ut3_apply_masks | remove (F5) |
| ut3 | `UniformTuckerTensorTrain.to_dense` | 560 | 1 | TuckerTensorTrain.to_dense | b | ut3_conversions.ut3_to_dense | keep |
| ut3 | `UniformTuckerTensorTrain.from_t3` | 566 | 1 | (conversion) | b | ut3_conversions.t3_to_ut3 | keep |
| ut3 | `UniformTuckerTensorTrain.to_t3` | 587 | 5 | (conversion) | b | ut3_conversions.ut3_to_t3 + tree wrap | keep |
| ut3 | `UniformTuckerTensorTrain.reverse` | 601 | 1 | TuckerTensorTrain.reverse | b | ut3_operations.ut3_reverse | keep |
| ut3 | `UniformTuckerTensorTrain.squash_tails` | 605 | 1 | TuckerTensorTrain.squash_tails | b | ut3_operations.ut3_squash_tails | keep |
| ut3 | `UniformTuckerTensorTrain.unscale_coordinates` | 609 | 3 | TuckerTensorTrain.unscale_coordinates | b m | data_preparation.ut3_unscale_coordinates (+PackedVectors check) | keep (F3 decides the argument type) |
| ut3 | `UniformTuckerTensorTrain.__mul__` | 655 | 7 | TuckerTensorTrain.__mul__ | b | ut3_linalg.ut3_scale | keep |
| ut3 | `UniformTuckerTensorTrain.__truediv__` | 668 | 4 | TuckerTensorTrain.__truediv__ | c | via __mul__ / __add__ | keep |
| ut3 | `UniformTuckerTensorTrain.allclose` | 675 | 8 | TuckerTensorTrain.allclose | a | norm of difference | keep |
| ut3 | `UniformTuckerTensorTrain.corewise_equal` | 698 | 4 | TuckerTensorTrain.corewise_equal | 2i m | bitwise on real slots via _supercore_real_slots | needs discussion (F9) |
| ut3 | `UniformTuckerTensorTrain.__neg__` | 711 | 1 | TuckerTensorTrain.__neg__ | c | via __mul__ / __add__ | keep |
| ut3 | `UniformTuckerTensorTrain.__add__` | 714 | 11 | TuckerTensorTrain.__add__ | b | ut3_linalg.ut3_add, ut3_squash_tails | keep |
| ut3 | `UniformTuckerTensorTrain.__sub__` | 729 | 1 | TuckerTensorTrain.__sub__ | c | via __mul__ / __add__ | keep |
| ut3 | `UniformTuckerTensorTrain.sum_stack` | 732 | 1 | TuckerTensorTrain.sum_stack | b | ut3_linalg.ut3_sum_stack | keep |
| ut3 | `UniformTuckerTensorTrain.inner` | 742 | 8 | TuckerTensorTrain.inner | b | ut3_linalg.ut3_inner | keep |
| ut3 | `UniformTuckerTensorTrain.norm` | 753 | 1 | TuckerTensorTrain.norm | b | ut3_linalg.ut3_norm | keep |
| ut3 | `UniformTuckerTensorTrain.entries` | 760 | 2 | TuckerTensorTrain.entries | b | ut3_sampling.ut3_entries | keep |
| ut3 | `UniformTuckerTensorTrain.apply` | 808 | 2 | TuckerTensorTrain.apply | b m | ut3_sampling.ut3_apply | keep |
| ut3 | `UniformTuckerTensorTrain.probe` | 848 | 2 | TuckerTensorTrain.probe | b m | ut3_sampling.ut3_probe | keep |
| ut3 | `UniformTuckerTensorTrain.apply_corewise_transpose` | 894 | 5 | TuckerTensorTrain.apply_corewise_transpose | b | ut3_sampling.ut3_apply_corewise_transpose | needs discussion (F8): not used by fitting/optimizers/examples |
| ut3 | `UniformTuckerTensorTrain.entries_corewise_transpose` | 941 | 4 | TuckerTensorTrain.entries_corewise_transpose | b | ut3_sampling.ut3_entries_corewise_transpose | needs discussion (F8): not used by fitting/optimizers/examples |
| ut3 | `UniformTuckerTensorTrain.probe_corewise_transpose` | 957 | 6 | TuckerTensorTrain.probe_corewise_transpose | b | ut3_sampling.ut3_probe_corewise_transpose | needs discussion (F8): not used by fitting/optimizers/examples |
| ut3 | `UniformTuckerTensorTrain.probe_corewise_tangent` | 979 | 5 | TuckerTensorTrain.probe_corewise_tangent | b | ut3_sampling.ut3_probe_corewise_tangent | needs discussion (F8): not used by fitting/optimizers/examples |
| ut3 | `UniformTuckerTensorTrain.probe_corewise_hessian` | 999 | 7 | TuckerTensorTrain.probe_corewise_hessian | b | ut3_sampling.ut3_probe_corewise_hessian | needs discussion (F8): not used by fitting/optimizers/examples |
| ut3 | `UniformTuckerTensorTrain.apply_corewise_tangent` | 1022 | 4 | TuckerTensorTrain.apply_corewise_tangent | b | ut3_sampling.ut3_apply_corewise_tangent | needs discussion (F8): not used by fitting/optimizers/examples |
| ut3 | `UniformTuckerTensorTrain.apply_corewise_hessian` | 1039 | 6 | TuckerTensorTrain.apply_corewise_hessian | b | ut3_sampling.ut3_apply_corewise_hessian | needs discussion (F8): not used by fitting/optimizers/examples |
| ut3 | `UniformTuckerTensorTrain.entries_corewise_tangent` | 1062 | 3 | TuckerTensorTrain.entries_corewise_tangent | b | ut3_sampling.ut3_entries_corewise_tangent | needs discussion (F8): not used by fitting/optimizers/examples |
| ut3 | `UniformTuckerTensorTrain.entries_corewise_hessian` | 1077 | 5 | TuckerTensorTrain.entries_corewise_hessian | b | ut3_sampling.ut3_entries_corewise_hessian | needs discussion (F8): not used by fitting/optimizers/examples |
| ut3 | `UniformTuckerTensorTrain.sum` | 1098 | 5 | TuckerTensorTrain.sum | b | ut3_sampling.ut3_full_sum | keep |
| ut3 | `UniformTuckerTensorTrain.down_orthogonalize_tucker_cores` | 1112 | 1 | TuckerTensorTrain.down_orthogonalize_tucker_cores | b | ut3_orthogonalization.ut3_down_orthogonalize_tucker_cores | keep |
| ut3 | `UniformTuckerTensorTrain.up_orthogonalize_tt_cores` | 1116 | 1 | TuckerTensorTrain.up_orthogonalize_tt_cores | b | ut3_orthogonalization.ut3_up_orthogonalize_tt_cores | keep |
| ut3 | `UniformTuckerTensorTrain.left_orthogonalize_tt_cores` | 1120 | 1 | TuckerTensorTrain.left_orthogonalize_tt_cores | b | ut3_orthogonalization.ut3_left_orthogonalize_tt_cores | keep |
| ut3 | `UniformTuckerTensorTrain.right_orthogonalize_tt_cores` | 1124 | 1 | TuckerTensorTrain.right_orthogonalize_tt_cores | b | ut3_orthogonalization.ut3_right_orthogonalize_tt_cores | keep |
| ut3 | `UniformTuckerTensorTrain.is_left_orthogonal` | 1128 | 1 | TuckerTensorTrain.is_left_orthogonal | c | ut3_orthogonality_residual(...) <= atol | keep |
| ut3 | `UniformTuckerTensorTrain.is_right_orthogonal` | 1135 | 1 | TuckerTensorTrain.is_right_orthogonal | c | ut3_orthogonality_residual(...) <= atol | keep |
| ut3 | `UniformTuckerTensorTrain.minimal_ranks` | 1142 | 1 | TuckerTensorTrain.minimal_ranks | b | ranks.compute_minimal_ranks | keep |
| ut3 | `UniformTuckerTensorTrain.oversampled_ranks` | 1148 | 1 | TuckerTensorTrain.oversampled_ranks | b | ranks.oversampled_ranks | keep |
| ut3 | `UniformTuckerTensorTrain.has_minimal_ranks` | 1170 | 3 | TuckerTensorTrain.has_minimal_ranks | c | ranks == minimal_ranks | keep |
| ut3 | `UniformTuckerTensorTrain.t3svd` | 1178 | 11 | TuckerTensorTrain.t3svd | a | safe-mode sharing check + ut3_svd.ut3svd | keep |
| ut3 | `UniformTuckerTensorTrain.has_shared_tucker_factors` | 1205 | 1 | TuckerTensorTrain.has_shared_tucker_factors | b | sharing.ut3_tucker_factors_shared | keep |
| ut3 | `UniformTuckerTensorTrain.rank_adjustment_sweep` | 1232 | 8 | TuckerTensorTrain.rank_adjustment_sweep | a | safe-mode sharing check + ut3_svd.ut3_rank_adjustment_sweep | keep |
| ut3 | `UniformTuckerTensorTrain.unstack` | 1279 | 5 | TuckerTensorTrain.unstack | a | stacking + layout check | keep |
| ut3 | `UniformTuckerTensorTrain.stack` | 1288 | 13 | TuckerTensorTrain.stack | a | stacking + layout check | keep |
| ut3 | `UniformTuckerTensorTrain.contains_jax` | 1311 | 1 | TuckerTensorTrain.contains_jax | f |  | keep |
| ut3 | `UniformTuckerTensorTrain.to_jax` | 1314 | 2 | TuckerTensorTrain.to_jax | f |  | keep |
| ut3 | `UniformTuckerTensorTrain.to_numpy` | 1320 | 2 | TuckerTensorTrain.to_numpy | f |  | keep |
| ut3 | `UniformTuckerTensorTrain.copy` | 1325 | 2 | TuckerTensorTrain.copy | f |  | keep |
| ut3 | `UniformTuckerTensorTrain.zeros` | 1337 | 2 | TuckerTensorTrain.zeros | b | ut3_constructors.* | keep |
| ut3 | `UniformTuckerTensorTrain.ones` | 1363 | 1 | TuckerTensorTrain.ones | b | ut3_constructors.* | keep |
| ut3 | `UniformTuckerTensorTrain.randn` | 1383 | 2 | TuckerTensorTrain.randn | b | ut3_constructors.* | keep |
| ut3 | `UniformTuckerTensorTrain.save` | 1429 | 1 | TuckerTensorTrain.save | b | ut3_constructors.ut3_save/ut3_load | keep |
| ut3 | `UniformTuckerTensorTrain.load` | 1455 | 1 | TuckerTensorTrain.load | b | ut3_constructors.ut3_save/ut3_load | keep |
| ut3 | `UT3Weights.supercores` | 1538 | 1 | — | f |  | keep |
| ut3 | `UT3Weights.data` | 1543 | 1 | T3Weights.data | f |  | keep |
| ut3 | `UT3Weights.d` | 1553 | 1 | T3Weights.d | f |  | keep |
| ut3 | `UT3Weights.n` | 1558 | 1 | — | f |  | keep |
| ut3 | `UT3Weights.r` | 1563 | 1 | — | f |  | keep |
| ut3 | `UT3Weights.stack_shape` | 1568 | 1 | T3Weights.stack_shape | f |  | keep |
| ut3 | `UT3Weights.tucker_ranks` | 1574 | 1 | T3Weights.tucker_ranks | f |  | keep |
| ut3 | `UT3Weights.tt_ranks` | 1579 | 1 | T3Weights.tt_ranks | f |  | keep |
| ut3 | `UT3Weights.validate` | 1584 | 21 | T3Weights.validate | a | shape checks | keep; validator arc |
| ut3 | `UT3Weights.__post_init__` | 1609 | 1 | T3Weights.__post_init__ | f |  | keep |
| ut3 | `UT3Weights.__repr__` | 1612 | 2 | — | f |  | keep |
| ut3 | `UT3Weights.is_consistent_with` | 1617 | 1 | T3Weights.is_consistent_with | b m | ut3_operations.ut3_weights_consistent | keep |
| ut3 | `UT3Weights.has_shared_tucker_weights` | 1631 | 1 | T3Weights.has_shared_tucker_weights | b | sharing.ut3_tucker_weights_shared | keep |
| ut3 | `UT3Weights.reciprocal` | 1658 | 1 | T3Weights.reciprocal | b 2ii | ut3_operations.ut3_reciprocal/sqrt_weights (padding kept finite) | keep (F6) |
| ut3 | `UT3Weights.sqrt` | 1665 | 1 | T3Weights.sqrt | b 2ii | ut3_operations.ut3_reciprocal/sqrt_weights (padding kept finite) | keep (F6) |
| ut3 | `UT3Weights.concatenate` | 1670 | 1 | T3Weights.concatenate | b m | ut3_operations.ut3_concatenate/kronecker_weights | keep |
| ut3 | `UT3Weights.kronecker` | 1676 | 1 | T3Weights.kronecker | b m | ut3_operations.ut3_concatenate/kronecker_weights | keep |
| ut3 | `UT3Weights.allclose` | 1683 | 15 | T3Weights.allclose | a m | masked norm test (copy 2 of 4) | merge (F9) |
| ut3 | `UT3Weights.corewise_equal` | 1710 | 3 | T3Weights.corewise_equal | 2i m | bitwise on real slots | needs discussion (F9) |
| ut3 | `UT3Weights.from_ut3svd` | 1722 | 22 | T3Weights.from_t3svd | a m | t3svd + 15 lines padding svals and masks | drop n=/r= (F11) |
| ut3 | `UT3Weights.from_t3weights` | 1770 | 1 | — | b | ut3_conversions.t3weights_to_ut3weights | keep |
| ut3 | `UT3Weights.to_t3weights` | 1788 | 5 | — | b | ut3_conversions.ut3weights_to_t3weights | keep |
| ut3 | `ut3_absorb_weights` | 1811 | 2 | t3_absorb_weights | b m | ut3_operations.ut3_absorb_weights + mask check | keep |
| ut3 | `ut3_weighted_norm` | 1820 | 2 | t3_weighted_norm | b m | ut3_linalg.ut3_weighted_norm + mask check | keep |
| ut3 | `ut3_weighted_inner` | 1829 | 7 | t3_weighted_inner | b m | ut3_linalg.ut3_weighted_inner + mask check | keep |


## Appendix B. Twin body comparison (script output)

Method bodies compared after renaming UT3->T3, utv_->tv_, ufv_->fv_, ut3->t3; "similar" = difflib ratio > 0.75. Script: `laneC/twins.py`.

```
== UniformTuckerTensorTrain vs TuckerTensorTrain: identical 6, similar 12, different 41, uniform-only 8, ragged-only 30
  identical: ['structure', '__post_init__', '__truediv__', '__neg__', '__sub__', 'has_shared_tucker_factors']
  similar: ['stack_shape', 'squash_tails', 'norm', 'down_orthogonalize_tucker_cores', 'up_orthogonalize_tt_cores', 'is_left_orthogonal', 'is_right_orthogonal', 'oversampled_ranks', 'rank_adjustment_sweep', 'contains_jax', 'ones', 'randn']
  different: ['data', 'd', 'tucker_ranks', 'tt_ranks', 'validate', '__repr__', 'to_dense', 'reverse', 'unscale_coordinates', '__mul__', 'allclose', 'corewise_equal', '__add__', 'sum_stack', 'inner', 'entries', 'apply', 'probe', 'apply_corewise_transpose', 'entries_corewise_transpose', 'probe_corewise_transpose', 'probe_corewise_tangent', 'probe_corewise_hessian', 'apply_corewise_tangent', 'apply_corewise_hessian', 'entries_corewise_tangent', 'entries_corewise_hessian', 'sum', 'left_orthogonalize_tt_cores', 'right_orthogonalize_tt_cores', 'minimal_ranks', 'has_minimal_ranks', 't3svd', 'unstack', 'stack', 'to_jax', 'to_numpy', 'copy', 'zeros', 'save', 'load']
  uniform-only: ['supercores', 'n', 'N', 'r', 'uniform_structure', 'apply_masks', 'from_t3', 'to_t3']
  ragged-only: ['shape', 'ranks', 'get_core_shapes', 'core_shapes', 'size', 'data_size', 'get_minimal_ranks', 'has_numerically_minimal_ranks', 'segment', 'concatenate', 'resize', 'from_canonical', 'from_tensor_train', 'to_tensor_train', 'to_vector', 'from_vector', 't3m', 'sum_stack_corewise', 'down_svd_tucker_core', 'left_svd_tt_core', 'right_svd_tt_core', 'up_svd_tt_core', 'orthogonalize_relative_to_tucker_core', 'orthogonalize_relative_to_tt_core', 'probe_ambient_transpose', 'apply_ambient_transpose', 'entries_ambient_transpose', 'share', 'continuation_ranks', 't3svd_dense']
== UT3Weights vs T3Weights: identical 2, similar 4, different 9, uniform-only 7, ragged-only 4
  identical: ['__post_init__', 'has_shared_tucker_weights']
  similar: ['stack_shape', 'is_consistent_with', 'concatenate', 'kronecker']
  different: ['data', 'd', 'tucker_ranks', 'tt_ranks', 'validate', 'reciprocal', 'sqrt', 'allclose', 'corewise_equal']
  uniform-only: ['supercores', 'n', 'r', '__repr__', 'from_ut3svd', 'from_t3weights', 'to_t3weights']
  ragged-only: ['reverse', 'unstack', 'stack', 'from_t3svd']
== UT3Frame vs T3Frame: identical 10, similar 7, different 17, uniform-only 13, ragged-only 6
  identical: ['structure', 'orthogonality_residual', 'is_orthogonal', 'has_numerically_minimal_ranks', 'consistency_residual', 'is_consistent', 'to_dense', 'orthogonalize', 'random_orthogonal_like', '__post_init__']
  similar: ['data', 'd', 'stack_shape', 'padded', 'minimal_ranks', 'random_orthogonal', 'contains_jax']
  different: ['down_ranks', 'up_ranks', 'left_ranks', 'right_ranks', 'has_minimal_ranks', 'allclose', 'corewise_equal', 'reverse', 'save', 'load', 'to_jax', 'to_numpy', 'copy', '__repr__', 'validate', 'unstack', 'stack']
  uniform-only: ['N', 'nD', 'nU', 'rL', 'rR', 'uniform_structure', 'uniform_variation_shapes', 'apply_masks', 'from_t3frame', 'to_t3frame', 'from_ut3', 'to_ut3', 'supercores']
  ragged-only: ['shape', 'variation_shapes', 'size', 'data_size', 'from_t3', 'to_t3']
== UT3Variations vs T3Variations: identical 1, similar 5, different 21, uniform-only 19, ragged-only 6
  identical: ['__post_init__']
  similar: ['d', 'stack_shape', 'data', 'contains_jax', 'zeros_like']
  different: ['allclose', 'corewise_equal', 'to_jax', 'to_numpy', 'copy', '__repr__', 'validate', 'unstack', 'stack', '__add__', '__sub__', '__mul__', '__neg__', 'reverse', 'save', 'load', 'sum_stack', 'zeros', 'randn', 'unit', 'randn_like']
  uniform-only: ['N', 'nD', 'nU', 'rL', 'rR', 'uniform_structure', 'uniform_variation_shapes', 'down_ranks', 'up_ranks', 'variation_left_ranks', 'variation_right_ranks', 'structure', 'apply_masks', 'from_t3variations', 'to_t3variations', 'supercores', '_check_same_tangent_structure', '_filled', '_variation_masks_of']
  ragged-only: ['shape', 'variation_shapes', 'size', 'data_size', 'to_vector', 'from_vector']
== UT3FrameWeights vs T3FrameWeights: identical 2, similar 3, different 11, uniform-only 9, ragged-only 4
  identical: ['__post_init__', 'is_consistent_with']
  similar: ['stack_shape', 'concatenate', 'kronecker']
  different: ['data', 'd', 'down_ranks', 'up_ranks', 'left_ranks', 'right_ranks', 'validate', 'reciprocal', 'sqrt', 'allclose', 'corewise_equal']
  uniform-only: ['supercores', 'nD', 'nU', 'rL', 'rR', '__repr__', 'from_ut3weights', 'from_t3frameweights', 'to_t3frameweights']
  ragged-only: ['reverse', 'unstack', 'stack', 'from_t3weights']
== UT3Tangent vs T3Tangent: identical 23, similar 7, different 22, uniform-only 3, ragged-only 8
  identical: ['__post_init__', 'validate', '__repr__', 'd', 'shape', 'frame_stack_shape', 'tangent_stack_shape', 'stack_shape', 'structure', 'data', 'to_jax', 'to_numpy', 'copy', 'contains_jax', 'minimal_ranks', 'has_minimal_ranks', 'has_numerically_minimal_ranks', 'is_orthogonal', '_gauge_scale', 'gauge_residual', 'is_gauged', 'reverse', 'zeros_like']
  similar: ['align_padded', 'corewise_equal', 'corewise_inner', 'absorb_weights', 'weighted_norm', 'weighted_inner', 'unit']
  different: ['_check_same_tangent_space', '__add__', '__sub__', '__mul__', '__neg__', 'corewise_norm', 'normalized', 'allclose', 'tangent_space_dimension', 'to_dense', 'probe', 'apply', 'entries', 'probe_transpose', 'apply_transpose', 'entries_transpose', 'sum_tangents', 'zeros', 'unstack_tangents', 'unstack_frame', 'stack_tangents', 'stack_frame']
  uniform-only: ['to_ut3', 'to_t3tangent', 'from_t3tangent']
  ragged-only: ['size', 'data_size', 'to_t3', 'to_vector', 'from_vector', 'save', 'load', '__truediv__']
== UniformManifoldGeometry vs ManifoldGeometry: identical 2, similar 6, different 3, uniform-only 0, ragged-only 0
  identical: ['random_orthogonal', 'transport']
  similar: ['randn_like', 'project', 'project_oblique', 'inner', 'norm', 'retract']
  different: ['frame', 'randn', 'project_ambient']
  uniform-only: []
  ragged-only: []
== UniformCorewiseGeometry vs CorewiseGeometry: identical 2, similar 1, different 4, uniform-only 0, ragged-only 0
  identical: ['inner', 'norm']
  similar: ['randn_like']
  different: ['frame', 'randn', 'project', 'retract']
  uniform-only: []
  ragged-only: []
```
