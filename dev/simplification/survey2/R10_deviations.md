# R10 — Where the library deviates from a clean mathematical specification

Lane R10, round 2. Read-only survey of `/home/nick/repos/T3Toolbox/t3toolbox/` (branch `graded-messages`), by search
and targeted reading, with a few seconds-long snippets to confirm facts (marked **measured**). Every `file:line` is
relative to `t3toolbox/` unless it starts with `docs/`.

Words used below, defined once:

- **tails**: the first and last TT bonds `r0`, `rd`. The library contracts them with all-ones vectors, so a T3 with
  `r0, rd > 1` represents the sum over the boundary indices. **Squashing** the tails (`tt_squash_tails`) does that
  contraction into the first and last cores, giving `r0 = rd = 1`.
- **carriers**: the last left core `L[d-1]` and the first right core `R[0]` of a frame `(D, U, L, R)`. They hold the
  base point, are not orthonormal, and are not used by any tangent diagram (`frame_variations_format.py:80-83`).
- **structurally zero**: some Tucker rank or interior TT rank is 0, so the tensor is 0 whatever the core values.
- **degenerate point**: numerical rank below structural rank (e.g. a zero-padded warm start), or structural rank not
  minimal, or tails not 1.
- Judgement codes for special cases, as the lane asked: **(a)** the general formula would cover it if a lower-level
  function accepted the degenerate input; **(b)** the special case is the mathematics; **(c)** cannot tell.

---

## 1. Summary

| Kind | Sites catalogued | Of which (a): general formula would cover | Notable |
|---|---|---|---|
| 1. Special cases on degenerate structure (`d = 1`, `d = 0`, rank 0, tails, empty stack, `K = ()`) | 38 | 21 | the `d = 1` branches are almost all "an empty chain cannot read its boundary sizes"; `tv_to_t3`'s first/middle/last cores come from the carriers |
| 2. Refusals of mathematically valid input | 24 | — (11 implementation limits, 6 guards, 7 representation limits) | rank-0 truncation silently floored to 1; tolerance truncation of a stack refused on both layers; non-minimal start refused by the uniform geometry |
| 3. Contract exceptions between layers and tiers | 22 | — | **a measured ragged/uniform disagreement at a rank-0 cap (norm 46.0 vs 0.0)**; `d = 1` retraction fails on the uniform layer only; boundary ranks of `+` differ by layer |
| 4. Result type or meaning set by a flag, a string, a `None`, or the argument's type | 27 | — | `sum_over_samples` changes shape and has opposite defaults on sibling functions; `curvature_precompute` returns `None`, `()` or a dataclass |
| 5. One mathematical object in more than one form | 11 objects | — | corewise frame `(B,G)` / `(B,G,G,G)`; sharing partition in four forms with round trips; base point read from `(D,L)` in one place and `(D,R)` in another |
| 6. Degenerate-point mechanisms | 12 general mechanisms, 7 separate code paths | — | three different completion rules at a rank-deficient point (LAPACK, pad-safe SVD, pinned completion) |
| 7. Docstring admissions | 101 keyword hits read, 19 kept | — | one stale docstring contradicting the code (`algebra/ut3_linalg.py:183-190`) |

The single pattern under most of these: **the base point lives inside the frame (the carriers), and the tails are
handled in two ways (explicit squash, and the implicit ones-vector at a zipper's boundary)**. Many first/last-core and
`d = 1` cases, two forms of the corewise frame, two base-point reconstructions, and several redundant squashes trace
back to one of those two choices.

---

## 2. The catalogue by kind

### 2.1 Special-case branches on degenerate structure

#### `d = 1`

| `file:line` | What the special case does | Judgement |
|---|---|---|
| `backend/algebra/tv_operations.py:281-287` | `tv_to_t3` (tangent → doubled-rank T3): `d = 1` gets its own core `[H; U]`; the general code has a separate first core (`:289-298`), middle cores (`:300-317`) and last core (`:319-333`) | (a). The first core is the middle core with its R-block removed at bond 0, the last is the middle core with its L-block removed at bond `d`; the uniform twin says exactly this (`utv_operations.py:276-301`: "pad the R-block with zeros"). The blocks that must vanish are the carriers' bonds. With the carriers out of the frame (zero-width boundary blocks), the middle formula covers first, last and `d = 1`. Not tested. |
| `backend/algebra/utv_operations.py:306-312` | `utv_to_ut3` raises `NotImplementedError` for `d < 2` ("does not fit the square-bond uniform doubled-rank format") | (a). The uniform format pads every bond to one square width already; padding to `max(rL, rR)` works the same way at `d = 1`. **Measured**: `UNIFORM_MANIFOLD.retract` fails at `d = 1`; `MANIFOLD.retract` succeeds. |
| `backend/algebra/t3_linalg.py:737-745` | frame transpose of `<z, .>`: at `d = 1` the zipper environments are built by hand as ones matrices, "an empty zipper cannot read the stack/bond sizes off an empty tuple" | (a). `tt_zipper_left_to_right` (`tt_operations.py:175-193`) reads its boundary sizes from `coresA[0]`; given the boundary (or its initial ones matrix) as an argument, an empty chain's zipper is just that matrix. |
| `backend/algebra/t3_linalg.py:842-849` | inner-product sweep: same hand-built ones environments at `d = 1` | (a), same cause |
| `backend/algebra/t3_linalg.py:971-974` | Hessian from the sweep: hand-built zero environment tangents at `d = 1` | (a), same cause (`tt_zipper_tangent_left_to_right`) |
| `backend/algebra/ufv_operations.py:612-614` | uniform lift factors: at `d = 1` the bond pseudo-inverses are only the boundary block | (a): the stack of `d-1` bond factors is empty, and the concatenation is special-cased |
| `backend/optimization/geometry.py:520-521`, `:1081-1082` | `curvature_precompute` returns `None` at `d = 1` | (b) for the value (the docstring `:504-506` says the curvature term is exactly zero and "the formula needs no special case"), but it is a cost shortcut that changes the return type (see 2.4) |
| `backend/algebra/tt_operations.py:115-118` | uniform `tt_squash_tails`: at `d = 1` the one core is squashed on both sides rather than sliced as `[first, middle, last]` | (a): a slicing artifact |
| `backend/algebra/ut3_orthogonalization.py:57-60` | uniform orthogonality residual: skip the TT term at `d = 1` ("a max over the empty interior would raise") | (a): an empty reduction |
| `backend/algebra/ut3_orthogonalization.py:112-113` | pad masks for the TT sweep: `None` at `d <= 1` | (a): zero-length sweep |
| `backend/algebra/tt_orthogonalization.py:90-104` | left orthogonalization: skip the scan and the concatenation at `d = 1` | (a): zero-length scan, `concatenate(())` |
| `backend/algebra/uniform_padded_frames.py:504-505` | `_sweep` returns a prebuilt `empty` at `d = 1` | (a): zero-length scan |
| `backend/sampling/probing.py:521-524` | dense reference probe at `d = 1`: broadcast by hand ("the W letters would otherwise appear only in an einsum output, which numpy rejects") | (a): a numpy einsum restriction, in the reference module |

#### `d = 0`

| `file:line` | What | Judgement |
|---|---|---|
| `tucker_tensor_train.py:900-904`, `backend/algebra/t3_operations.py:159-163`, `backend/sampling/packing.py:323-326`, `uniform_tucker_tensor_train.py:148-149`, `backend/sampling/jets.py:471-472` | a T3, a packed array, a shape or a sample with no mode raises | (b) for the format: a 0-mode tensor (a scalar) has no core to hold its value. Low priority. |

#### Rank 0 and the zero tensor

| `file:line` | What | Judgement |
|---|---|---|
| `backend/base/linalg.py:226-227` | `truncated_svd`: `min_rank = 1 if None else max(1, min_rank)`, `r = max(max_rank, min_rank)`: the kept rank is never 0 | (a). Rank 0 is a valid SVD truncation (empty factors). **Measured**: `max_rank=0` keeps 1; the zero matrix with `atol` keeps 1; with `rtol` it keeps **all** (the test is `tail >= tol` with `tol = 0`, `:218-220`). See 3.1, item 1. |
| `backend/optimization/geometry.py:256-266`, `:456-457`, `:1004-1011`; `frame_variations_format.py:1720-1740`; `uniform_frame_variations_format.py:1594` | a structurally zero old point gets `fv_empty_frame` / `ufv_empty_frame` instead of its orthogonal representation | Ragged: (a). **Measured**: `t3_orthogonal_representations` of the rank-0 T3 returns exactly `fv_empty_frame`'s shapes. Uniform: (a) with a real cause. **Measured**: `ut3_orthogonal_representations` raises at padded Tucker width 0 (`numpy_scan` stacks outputs of unequal shapes, `tt_orthogonalization.py:91`). |
| `backend/optimization/geometry.py:263-265` | a stack that mixes structurally zero and nonzero old points raises | (a): a consequence of the row above. Through the general path each element would get its own frame. |
| `backend/algebra/ranks.py:133, :141, :146-151` | `compute_minimal_ranks` sets both tails to 1, then the left-to-right pass can lower only the last one. **Measured**: Tucker `(2,0,2)`, TT `(1,2,2,1)` gives `((0,0,0), (1,0,0,0))`, first tail 1, last tail 0 | (a): an asymmetry at the zero tensor. The clean answer is `(0,…,0)` with both tails 0, or both 1 by convention. |
| `backend/base/linalg.py:927-928, :992-995, :1074-1075` | pinned completions: `k = 0` and empty content return empty arrays | (b): these are the empty completions, stated as such |
| `backend/algebra/ranks.py:289-298` | `_edge_condition_number`: an empty edge or an all-zero edge has condition number 1, a rank-deficient edge has `inf` | (b): stated degenerate conventions |

#### Tails (`squash_tails`)

| `file:line` | Function | Why the squash is there | Judgement |
|---|---|---|---|
| `backend/algebra/t3_linalg.py:162`; `uniform_tucker_tensor_train.py:740` | `sum_stack` | contracting the tails with ones **is** the sum over the stack | (b) |
| `backend/algebra/t3_linalg.py:240`; `algebra/ut3_linalg.py:172`; `optimization/geometry.py:386` | the norm as the last core's norm after left orthogonalization | the formula `||X|| = ||G_last||` needs an isometric chain from a 1-dimensional boundary | (b) |
| `backend/algebra/t3_svd.py:101, :223, :342`; `algebra/ut3_svd.py:359-360, :517` | `t3svd`, the shared `t3svd`, the rank-adjustment sweep | "truncate the represented tensor"; the sweep does not SVD the boundary bonds | (b) for "the tensor, not the cores"; (a) in that a sweep treating bond 0 and bond `d` as edges would not need it |
| `backend/algebra/t3_linalg.py:362-363`, `:572-573` | truncating Hadamard products (`inplace_fused`, `swap`) | comments: "the sweep below never SVDs the last bond"; "the seam contraction … is only the represented-tensor product when both are 1" | (a): the lower step does not handle general tails |
| `backend/algebra/t3_linalg.py:196-197` | `t3_inner_product` | for the orthogonalized path; the zipper path already contracts the tails with ones (`:215`, `:226`) | redundant on the non-orthogonalized path |
| `backend/algebra/t3_linalg.py:727` | frame transpose of `<z, .>` | none needed. **Measured**: with `tt_squash_tails` patched to the identity, `t3_inner_product_corewise_transpose` gives the same result for `z` with tails `(3, 4)`, at `d = 3` and at `d = 1` | redundant: the zipper's ones boundary does the same contraction |
| `backend/algebra/t3_linalg.py:830`, `:958` | inner-product sweep and its Hessian | probably as `:727` | (c), not tested |
| `backend/algebra/ut3_linalg.py:148-149` | uniform inner product | then starts from `ones(rx, ry)` anyway (`:157`) | redundant, as `:196` |
| `uniform_tucker_tensor_train.py:727` | uniform `+` squashes; ragged `+` does not (`backend/algebra/t3_linalg.py:53-83`) | not stated | (c): see 2.3 |
| `backend/algebra/fv_conversions.py:135, :187-189`; `algebra/ut3_conversions.py:39, :55-56`; `algebra/t3_conversions.py:29, :79`; `frame_variations_format.py:1360`; `uniform_*:571, :1103` | conversions with a `squash_tails=True` flag | a default of the representation | (b), but the flag changes a return shape in `to_dense` (2.4) |

#### Empty stacks, `K = ()`, no axes

| `file:line` | What | Judgement |
|---|---|---|
| `backend/algebra/t3_linalg.py:132-133` | `t3_sum_stack` with no axis to sum returns copies **without squashing**; with any axis it squashes (`:162`) | (a): the boundary ranks of the output depend on whether an axis was summed. The general formula at `S = 1` would squash too. |
| `backend/algebra/ut3_linalg.py:108-109` | `ut3_sum_stack` of an unstacked train returns it unchanged (the frontend then squashes) | (a): a fast path |
| `backend/sampling/sampling_steps.py:895-896` | `_with_K`: no axis inserted when `lens.K == 0` | (a): a fast path the general code covers |
| `backend/optimization/optimizers.py:969` | `max_passes == 0` | (b): a stated option |

**Pattern.** Of the 13 `d = 1` branches, 11 exist because an empty sequence of cores cannot carry its own boundary
sizes or be reduced, scanned or concatenated. The fix lives in three or four lower functions: the zippers take their
boundary, the sweeps return empty outputs of the right shape, and empty reductions get an identity. Then the branches go.
The one `d = 1` case that is not a plumbing artifact, `tv_to_t3`'s first/middle/last split, is caused by the carriers.
The squashes split into three groups: those that **are** the mathematics (the stack sum, the norm through the last
core); those that stand in for a lower step which does not handle tails (truncating sweeps, the seam of `t3m_swap`);
and redundant ones, which repeat what the zipper's ones boundary already does.

### 2.2 Refusals of mathematically valid input

| `file:line` | What is refused | Why (from the code and comments) | Kind of limit |
|---|---|---|---|
| `backend/base/linalg.py:226-227` | rank 0 in `truncated_svd` (silently: floored to 1, no error) | not stated | implementation; **silent** |
| `backend/base/linalg.py:208-214`; `tucker_tensor_train.py:2213, :4521, :4600, :4717`, t3svd_dense (`:4905-4912`) | `rtol`/`atol` (and `continuation_ranks`) on a stacked tensor | "different stack elements could truncate to different ranks" | ragged representation: one structure per stack. The uniform layer could hold per-element ranks in its masks but refuses tolerances too (`algebra/ut3_svd.py:61-62`, "data-dependent shapes"). So per-element tolerance truncation exists on **neither** layer. |
| `backend/optimization/geometry.py:819-829` | a non-minimal start for `UniformManifoldGeometryOps.from_point` | "from a non-minimal point the retraction truncates to the realizable rank, which no longer matches the masks held here" | implementation (fixed masks vs the retraction's rank drop). The ragged geometry accepts the point but its first retraction changes the core shapes (`optimizers.py:73-75`: "adam's moments then broke at step 2"). The frontend hides both by reducing `x0` (`optimizers.py:71-81, :100-108`). |
| `backend/algebra/utv_operations.py:306-312` | `d = 1` doubled-rank uniform embedding (so uniform retraction at `d = 1`) | "does not fit the square-bond format" | implementation (2.1) |
| `backend/optimization/optimizers.py:673-702` | stacked points in every optimizer | Python `float()` reductions in the line searches and stopping tests | implementation; `local_model` supports stacks |
| `backend/optimization/regularization.py:30-48` | a regularizer on a stacked point | the regularizer collapses the stack while the misfit keeps it | implementation; a guard against a silent mis-weighting |
| `backend/algebra/fv_operations.py:723-728`; `algebra/ufv_operations.py:478-483` | a stacked template for the zero-point frame | the optimizers take an unstacked point | implementation (inherited from the row above) |
| `backend/algebra/ufv_operations.py:486-490` | a uniform template whose frame masks are not prefix masks | the packer cannot carry them | implementation |
| `backend/optimization/geometry.py:263-265` | a stack mixing structurally zero and nonzero old points | `_structurally_zero` must return one bool | implementation (2.1) |
| `uniform_tucker_tensor_train.py:654-663` | the Hadamard product of two uniform trains | "convert with .to_t3()"; ranks multiply | implementation |
| `uniform_tucker_tensor_train.py:1098-1105` | a partial sum (`axis` given) on the uniform layer | not implemented | implementation |
| `uniform_tucker_tensor_train.py:733-740` | `sum_stack(axis=)` on the uniform layer | "a documented deferred asymmetry (ruled 2026-08-24)" | implementation, ruled |
| `backend/algebra/tv_operations.py:390` | projecting a dense tensor onto the tangent space, uniform | "Ragged path only (uniform deferred)" | implementation |
| `backend/algebra/t3_svd.py:216-222` | unequal rank caps within a sharing group | one shared rank per group | (b): the mathematics |
| `uniform_frame_variations_format.py:1083-1097` | variation masks that vary along `K` or differ from the frame's | tangents at one frame share its tangent space | (b): the mathematics; but the masks are stored twice (2.5) |
| `manifold.py:1466-1475` | a MANIFOLD-frame tangent passed to `COREWISE.retract` | detectable only by shapes; "when the manifold frame happens to have identically-shaped slots the two frame kinds are structurally indistinguishable" | guard; a direct consequence of the corewise frame being four stores (2.5) |
| `backend/optimization/geometry.py:269-286` | the four-store corewise frame `(B,G,G,G)` given to a backend geometry | "read as a point it would pass G three times, a silent wrong answer" | guard against the same two-form problem |
| `tucker_tensor_train.py:2219-2226` | `oversample != 1` with a `t3m` method other than `swap` | the option only exists there | guard |
| `tucker_tensor_train.py:2539-2543` | `inner` with an operand that is neither T3 nor dense | | guard |
| `backend/optimization/geometry.py:644-646`, `:1248-1249` | `curvature_damping` on a corewise geometry | "there is no lift to damp" | guard |
| `tucker_tensor_train.py:900-904` et al. | `d = 0` | | representation (2.1) |
| `uniform_tucker_tensor_train.py:718-726`, `:745-750` | uniform `+` / `inner` with different padded `N` | "the same shape padded differently" | representation: padding is not mathematics, but the operands must share it |
| `backend/algebra/padded_frames.py:65` etc. | malformed option strings | | guard |

**Pattern.** The refusals that matter cluster around two facts. (i) **The ragged stack has one structure**, so
anything whose output ranks depend on the data (tolerance truncation, continuation ranks) is refused on a stack. The
uniform layer, built to hold varying ranks, refuses it too, because its masks are host-static. (ii) **The retraction
does not keep the nominal rank at a non-minimal or rank-deficient point**, so a fixed-rank geometry must refuse or
pre-reduce such points. The library's stated goal of handling degenerate points meets its limit here.

### 2.3 Contract exceptions between the layers and the tiers

The uniform contract (`docs/uniform_equivalence_contract.md:21`): `to_uniform → op → to_ragged` equals the ragged op on
the real entries.

| `file:line` | Exception | Admitted? |
|---|---|---|
| `backend/base/linalg.py:226-227` vs `backend/algebra/ut3_svd.py:93-99` | **A rank-0 cap.** **Measured** on a random `(4,5,6)` T3 with ranks `(2,3,2)`, `(1,2,2,1)` and `max_tucker_ranks=(2,0,2)`: ragged `t3svd` returns Tucker `(2,1,2)`, a tensor of norm 46.0; `ut3svd` returns Tucker `(2,0,0)`, TT `(1,2,0,0)`, the zero tensor | **no**: a contract violation |
| `docs/uniform_equivalence_contract.md:36-93` | gauge-carrying operations agree only up to gauge; at a numerically rank-deficient point the layers "are **required** to choose differently", and everything downstream of the tangent space (Newton step, retraction, trajectory) differs (`3.1e-04` after one step, `5.6e-01` after eleven) | yes; "every level of a rank continuation begins at exactly such a point" (`:70-72`) |
| `docs/numerical_contracts.md:240` | `MANIFOLD.retract` at a numerically rank-deficient frame "is **not** first-order accurate" | yes (a tier-wide exception, both layers) |
| `backend/algebra/fv_operations.py:913-918` | at a rank-deficient point the lift is `dPhi[θ̂] = E(Q v)` rather than `E v`, `Q` the projection off the clipped directions: the exact Hessian is exact only on a numerically full-rank frame | yes |
| `backend/algebra/utv_operations.py:306-312` | retraction at `d = 1`: ragged works, uniform raises (**measured**) | in the code only |
| `uniform_tucker_tensor_train.py:727` vs `tucker_tensor_train.py:2047` / `backend/algebra/t3_linalg.py:53-83` | uniform `+` squashes the tails; ragged `+` keeps `r0x + r0y`. Same tensor, different structure | not in the contract doc |
| `backend/algebra/t3_linalg.py:162` vs `:53-83` | inside the ragged layer: `sum_stack`, "the S-fold generalization of `t3_add`" (`:104-107`), squashes; `t3_add` does not | no |
| `backend/algebra/t3_linalg.py:318-319, :349-350` vs `:360-363` | `t3m`: with no truncation the result keeps the product tails `r0x·r0y`; with any truncation it squashes. The frontend docstring (`tucker_tensor_train.py:2190-2193`) says "every method canonicalizes both operands' boundary TT bonds to 1 on entry", which is false on the untruncated path | partly |
| `algebra/ut3_svd.py:61-62`; `docs/uniform_equivalence_contract.md:128-131` | uniform `t3svd` takes rank caps only | yes, "a deliberate narrowing" |
| `uniform_tucker_tensor_train.py:654-663` | Hadamard product ragged only | yes |
| `uniform_tucker_tensor_train.py:733-740`, `:1098-1105`; `backend/algebra/tv_operations.py:390` | partial stack sum, partial mode sum, dense tangent projection: ragged only | yes |
| frontend members, by `dir()` (**measured**) | ragged-only `TuckerTensorTrain` members: `apply_ambient_transpose`, `entries_ambient_transpose`, `probe_ambient_transpose`, `concatenate`, `segment`, `share`, `t3m`, `t3svd_dense`, `to_vector`/`from_vector`, `resize`, `from_canonical`, `from_tensor_train`/`to_tensor_train`, `continuation_ranks`, `orthogonalize_relative_to_*`, the four single-core `*_svd_*` steps. `T3Tangent`-only: `to_vector`/`from_vector`, `save`/`load` | partly |
| `algebra/t3_svd.py:73-78` | under truncation the shared `t3svd` differs from the unshared one even on exactly shared input; an all-singleton partition runs the unshared code (`:93-99`) | yes |
| `optimizers.py:71-81, :100-108` vs `backend/optimization/optimizers.py` | frontend optimizers reduce `x0` to minimal ranks; backend ones do not (and the uniform backend raises) | yes, in `optimizers.py:12-24` |
| `fitting.py:1155-1157` vs `backend/optimization/geometry.py:801-830` | the frontend local model accepts a non-minimal uniform point (`from_frame`); the backend geometry built from the point refuses it | yes |
| `manifold.py:1404-1408` vs `backend/optimization/geometry.py:567-576` | the corewise frame is `(B,G,G,G)` in the frontend, `(B,G)` in the backend (2.5) | yes |
| `frame_variations_format.py:721-731` vs `backend/optimization/geometry.py:335-343` | the frontend frame's base point is `T(D, R)`; the backend geometry's is `T(D, L)` (equal for a consistent frame) | partly (`:724-727`) |
| `algebra/ut3_linalg.py:183-190` | docstring: "there is no `ut3_norm`/`ut3_inner` twin"; both exist at `:251` and `:269` | stale docstring |

**Pattern.** The admitted exceptions are about **degenerate points**: the layers diverge exactly where rank continuation
operates. The unadmitted ones are about **tails**: each operation picks its own boundary convention for its output, so
the structure of `x + y`, `sum_stack`, `x * y` and `t3m` differs by layer and by option, though the tensor does not.

### 2.4 Result type or meaning set by a flag, a string, `None`, or the argument's type

| `file:line` | What varies |
|---|---|
| `tucker_tensor_train.py:958-972`; `backend/algebra/t3_conversions.py:29-30, :79-84` | `to_dense(squash_tails=False)` returns shape `stack + (r0, N0, …, rd)` rather than `stack + (N0, …)` |
| `backend/algebra/tt_orthogonalization.py:63-71, :109-112, :120-137` | `return_variation_cores=True` changes the return from a tuple of cores to a pair of tuples |
| `backend/algebra/fv_conversions.py:122-165` | `t3_orthogonal_representations`: return type is a union, ragged or uniform, by the input's type; `uniform_masks` (uniform only) switches every SVD to pad-safe |
| `backend/sampling/probing.py:134, :183, :306, :376`; `backend/sampling/apply.py:113`; `tucker_tensor_train.py:3810, :3876` | `sum_over_samples` changes the shape (`W` kept as a stack, or folded into a CP rank / summed). **Defaults disagree**: `False` on the ambient transposes (`probing.py:183`, `apply.py:113`, `tucker_tensor_train.py:3810`), `True` on the tangent and corewise transposes (`probing.py:134, :306, :376`, `tucker_tensor_train.py:3876`) |
| `backend/algebra/ranks.py:105-107, :168-173`; `:184-187` | `compute_minimal_ranks` (and `oversampled_ranks`) return int tuples for sequence input, arrays for array input |
| `backend/optimization/geometry.py:496, :520-521, :641-647, :1063, :1081, :1244-1250` | `curvature_precompute` returns `ManifoldCurvatureData`, `None` (manifold, `d = 1`) or `()` (corewise) |
| `backend/optimization/geometry.py:634-638, :657-659, :1238-1241, :1260-1262` | `zero_point_frame` and `tangential_curvature` return `None` on corewise geometries |
| `backend/optimization/geometry.py:311-325` vs `:567-576` | `frame()` returns `(frame, centers)` or `(point, None)` |
| `backend/optimization/geometry.py:433-439` | `aligned_padded_frame(timing=…)`: the fourth element is `None` or a tuple |
| `backend/optimization/fitting.py:112, :157`; `fitting.py:252` | `LeastSquaresBatch(kind, …)`: the shapes of `y` and of `block_weight` (`(d,)+F`, `F` or `()`) are set by the `kind` string |
| `backend/algebra/tv_operations.py:216` | `tv_to_t3(include_shift=…)`: `v` or `x + v` (same type, different tensor) |
| `tucker_tensor_train.py:2034-2060, :2141-2158, :2527-2537` | `+`, `*`, `inner`: a T3 for a T3 or scalar operand, a dense array for an array operand |
| `uniform_tucker_tensor_train.py:587-598` | `to_t3()`: one T3 unstacked, a nested tree of T3s stacked |
| `tucker_tensor_train.py:2219-2232` | `t3m(method=…)` selects the algorithm (same type); `oversample` meaningful for one method only |
| `manifold.py:1324, :1341-1351` | `project_ambient(method=…)`: honoured for a dense gradient, ignored for a T3 gradient |
| `backend/base/linalg.py:776-779` | `filtered_reciprocal(eps=None)` is the exact clipped `1/s`; `eps=0` is the same up to rounding through another formula |
| `backend/algebra/tt_orthogonalization.py:86-89`; `algebra/ut3_svd.py:333-335, :365-393, :407-413` | `pad_masks=None` / `content=None` select the plain-SVD step function over the pad-safe one (2.6) |
| `backend/optimization/geometry.py:422, :970` | `x_old=None` means the zero tensor, which also has a representation (the rank-0 T3) |
| `backend/algebra/tv_operations.py:216-217, :244` and the `shared_data=` family | `shared_data=None` selects unshared formulas; so does a partition with only singletons |
| `backend/algebra/t3_linalg.py:188, :232` | `use_orthogonalization` selects the algorithm (same value) |

**Pattern.** The worst cases are those where one flag changes the **shape or arity** of the result (`squash_tails` in
`to_dense`, `return_variation_cores`, `sum_over_samples`), and those where `None` stands in for "this case is trivial"
and so changes the return type (`curvature_precompute`, `zero_point_frame`). The `sum_over_samples` default flipping
between sibling functions is the clearest single example of one word carrying two contracts.

### 2.5 One mathematical object held in more than one form

| Object | Forms | Where converted | Functions accepting more than one |
|---|---|---|---|
| The corewise frame (the point as its own frame) | `(B, G)` in the backend (`backend/optimization/geometry.py:567-576`); `(B, G, G, G)` in the frontend (`manifold.py:1404-1408`, `uniform_manifold.py:1180`) and inside the backend (`backend/algebra/t3_linalg.py:794`, the doctests at `tv_operations.py:551`, `sharing.py:791`) | `fv_conversions.t3_corewise_frame`, `ufv_conversions.ut3_corewise_frame`, `fitting.py:970-983` | the engine reads both. `frame_form` (`backend/sampling/sampling_variables.py:1839-1894`): "a count of four is a ragged frame or a uniform point", so `(B,G,G,G)` is read as a manifold frame and computes the same answer with three sweeps instead of one (`backend/sampling/probing.py:267`, `apply.py:238`, `entries.py:254`). Two guards exist only because of the two forms (2.2). |
| The base point | inside the frame as the carriers; `T(D, L)` (`backend/optimization/geometry.py:343`, `:893`); `T(D, R)` (`frame_variations_format.py:731`); as a tangent `v_X` (last variation `= L[d-1]`, `backend/optimization/geometry.py:121-135`, `:138-156`); in `tv_to_t3(include_shift=True)` as `L[d-1] + H[d-1]` (`tv_operations.py:327-330`) | `consistency_residual` checks `T(D,L) = T(D,R)` (`frame_variations_format.py:750-771`) | every frame consumer |
| The sharing partition | per-mode labels (`sharing=`, 66 parameters in 16 files); groups with singletons (`validate_sharing`, `backend/algebra/sharing.py:70`); canonical groups, `()` when trivial (`sharing.py:135-150`, `groups=`, 21 parameters in 7 files); `SharedFrameData` (`shared_data=`, 22 parameters in 6 files); `None` | `groups_to_labels` (`sharing.py:172`), `geometry._sharing_labels` (`geometry.py:242-253`, a second labels-from-groups with other label values and `None` for `()`). Round trips groups → labels → groups at `tv_operations.py:890-893`, `utv_operations.py:369-372`, `geometry.py:461, :1015` | `t3svd`, `compute_minimal_ranks` accept labels; the geometries hold groups; `tv_*` take `shared_data` |
| "Is this point structurally zero?" | two definitions: `backend/optimization/geometry.py:256-266` (from rank arrays, stack-aware, raises on mixed stacks) and `frame_variations_format.py:1720-1726` (from rank tuples) | — | — |
| Ranks on the uniform layer | integer ranks; boolean masks. Masks are prefix masks except where they scatter (the doubled-rank `[R | L]` masks, `utv_operations.py:316-323`; `docs/uniform_equivalence_contract.md:113`) | `prefix_mask(` at 66 call sites; `mask.sum(axis=-1)` at about 29 | `ufv_zero_point_frame` refuses non-prefix masks (`ufv_operations.py:486-490`) |
| Frame masks and variation masks | the frame's `left`/`right` masks of length `d+1`; the variations' `left[:-1]`, `right[1:]` (`ufv_masking.py:29-37`), **stored again** on every `UT3Variations` with `K` broadcast, then checked equal (`uniform_frame_variations_format.py:1083-1097`). The corewise uniform frame uses the full `d+1` for both (`uniform_manifold.py:1171-1179`) | `ufv_variation_masks` | — |
| Per-mode vectors (samples, residuals, weights) | ragged tuple of `d` arrays; packed `(d,)+…+(N,)` array; `PackedVectors` in the frontend | `packing.pack_vectors`/`unpack_vectors` | the `RaggedOrPacked` TypeVar (`backend/base/common.py:81`): `jets.py:466-497, :1069-1076, :1770-1801`; `sampling_steps.py:871-905, :980-1030` |
| The block weight (one number per block) | `None` (= ones), a float, a `(d,)+F` table (probe), an `F` row (apply), a `()` number (entries) | — | `sampling_steps.py:871-881`, `jets.py:394, :1570` |
| Rank caps | `None`, an int, a per-position sequence with `None` entries, a `(d,)+C` array (uniform) | `ranks.normalize_max_ranks`, `ut3_svd._cap_ranks` (`ut3_svd.py:34`) | every truncating function |
| The ambient transpose of a sampling operation | CP factors with `c` folded into factor 0 (`backend/sampling/apply.py:113-137`), not a T3 | `t3_conversions.t3_from_canonical` | — |
| Pairing a frame tree with a variations tree | `_pair_frame_leaves` / `_unpair_frame_leaves` (`tv_operations.py:663-690`) and `_pair_leaves` / `_unpair_leaves` (`utv_operations.py:73-90`), duplicates | — | — |

**Pattern.** The two objects whose double form costs the most are the **corewise frame** (two guards, an
"indistinguishable" caveat, a count-based reader that cannot tell a ragged frame from a uniform point) and the
**base point inside the frame** (two reconstructions plus a consistency check, a `v_X` construction that reads a
carrier, `include_shift` that reads a carrier). Both disappear if the frame holds only the orthonormal stores and the
point travels beside it.

### 2.6 Degenerate points: mechanisms, and separate paths

General mechanisms are listed in section 4. Places where a degenerate point takes a **separate** code path:

| `file:line` | Regular path | Degenerate path | Could one path serve? |
|---|---|---|---|
| `backend/algebra/tt_orthogonalization.py:25-58, :86-89` | `_tt_left_step` (plain SVD) | `_tt_left_step_pad_safe` | yes, if the pad-safe step with all-real masks were used everywhere; cost: pad-safe is a sketch, a QR, a small SVD and another QR per step (`linalg.py:600-618`) |
| `backend/algebra/ut3_svd.py:197-282`, `:421-476` | `_ut3svd_step`, `_ut3svd_shared_step` | `_ut3svd_step_pad_safe`, `_ut3svd_shared_step_pad_safe` | every library caller passes `content=` (`ut3_svd.py:98-106, :181-187`), so the plain steps are reached only by a raw caller of `ut3svd_supercores` |
| ragged `truncated_svd` (`linalg.py:203`) vs uniform `pad_safe_svd` vs aligned frames' `pinned_completion` | LAPACK's null completion | pad-safe completion; pinned completion | **three rules for one choice** (the completion at a rank-deficient point); `docs/uniform_equivalence_contract.md:47-79` measures the divergence |
| `backend/optimization/geometry.py:456-457, :1004-1011` | orthogonal representation | `fv_empty_frame` / `ufv_empty_frame` | ragged yes (**measured** identical); uniform after fixing width-0 scans |
| `backend/optimization/geometry.py:520-521, :1081-1082` | curvature data | `None` at `d = 1` | yes (docstring says so) |
| `backend/algebra/fv_operations.py:627-` | — | the zero-point frame, for the Newton reference only | it is the mathematics (a chosen frame where every frame is valid) |
| `backend/optimization/optimizers.py:100-108` (frontend) | — | reduce a non-minimal `x0` before optimizing | a separate path in front of the geometry |

### 2.7 Docstring admissions

101 hits for `except` (26, outside `except` clauses), `unless` (30), `caveat` (11), `not supported` (10), `special case`
(7), `exception` (8), `not implemented` (6), `shortcut` (5), `future` (3), `deferred` (2), `asymmetry` (2),
`temporary` (2), `for now` (1), `not guaranteed` (1). No `TODO`, `FIXME`, `hack` or `workaround`. Most hits are
ordinary prose ("variations zero except a single entry"). The 19 that mark a real deviation:

| `file:line` | Admission |
|---|---|
| `manifold.py:1309-1314`; `uniform_manifold.py:1097` | retraction on a non-minimal frame drops the redundant rank; minimal rank "a documented caveat" |
| `docs/numerical_contracts.md:240` | retraction not first-order accurate at a numerically rank-deficient frame |
| `backend/algebra/fv_operations.py:913-918` | lift exact only at a numerically full-rank frame |
| `backend/algebra/fv_operations.py:922` | at the zero tensor "the lift is zero except the undamped last TT slot" |
| `backend/algebra/t3_svd.py:189-192` | "the same raw-sweep, non-minimal-caveat semantics" |
| `backend/algebra/t3_svd.py:73-78` | shared and unshared truncation differ on shared input |
| `backend/algebra/sharing.py:762` | singleton slots "carry the unshared lift's caveat (exact on a numerically full-rank frame)" |
| `backend/optimization/geometry.py:225, :505-506, :726, :1069` | the `d = 1` curvature shortcut ("the formula needs no special case") |
| `uniform_tucker_tensor_train.py:736-737` | "documented deferred asymmetry" (uniform `sum_stack`) |
| `algebra/ut3_linalg.py:183-190` | "an unfinished port", **stale**: the twins exist |
| `backend/algebra/tv_operations.py:390` | "Ragged path only (uniform deferred)" |
| `backend/optimization/optimizers.py:691` | stacked optimization "a possible future feature" |
| `backend/base/linalg.py:873, :958` | `pinned` assumed orthonormal, "a caveat, not checked" |
| `backend/base/linalg.py:955-956` | the pinned completion beyond the content's rank is "not determined by A" |
| `manifold.py:1469-1471` | corewise vs manifold frames "structurally indistinguishable" |
| `tucker_tensor_train.py:2190-2193` | "every method canonicalizes … to 1 on entry", contradicted by the untruncated path (2.3) |

---

## 3. The twelve deviations most worth Nick's attention

### 3.1 Rank 0 is not a rank the SVD can return, and the layers disagree because of it

```python
# backend/base/linalg.py:220-231
        K = int(xnp.sum(tail_fronorms >= tol))
    ...
    max_rank = K if max_rank is None else min(K, max_rank)
    min_rank = 1 if min_rank is None else max(1, min_rank)
    r = max(max_rank, min_rank)
```

**Measured:**
- `max_rank=0` keeps rank 1.
- On the zero matrix, `atol` keeps rank 1 and `rtol` keeps every rank (`0 >= 0`).
- `TuckerTensorTrain.zeros(...).t3svd(atol=1e-3)` has ranks `(1,1,1)`; with `rtol=1e-3` it keeps `(2,3,2)`.
- `t3svd(max_tucker_ranks=(2,0,2))`: ragged gives Tucker `(2,1,2)` and norm 46.0; `ut3svd` gives `(2,0,0)` and the zero
  tensor.

Elsewhere the library treats rank 0 as the zero tensor: `x_old` "rank 0 = the zero tensor"
(`frame_variations_format.py:304, :320`), and `compute_minimal_ranks` returns 0s.

**Clean specification.** `r = min(cap, smallest r with ||σ[r:]|| ≤ max(atol, rtol·||σ||))`, `r = 0` allowed. The
ragged layer already handles zero-width cores (**measured**: the orthogonal representation of the rank-0 T3 is
correct).

### 3.2 At a numerically rank-deficient point there are three completion rules and no shared one

Ragged sweeps take LAPACK's null-space completion (`backend/base/linalg.py:203`). Uniform sweeps take the pad-safe one
(`linalg.py:566-723`). The aligned padded frame takes the pinned completion of seeded directions
(`linalg.py:857-1091`). The contract doc records the effect: the layers "are **required** to choose differently", and a
Newton run from a zero-padded start diverges between layers to `5.6e-01` in eleven steps
(`docs/uniform_equivalence_contract.md:49-75`). The retraction is not first-order there
(`docs/numerical_contracts.md:240`), and the lift is exact only off the clipped directions
(`fv_operations.py:913-918`). This is exactly the point every rank-continuation level starts from.

**Clean specification.** At a rank-deficient point the frame is not a function of the point. One deterministic
completion rule, shared by both layers, makes it one: the pinned completion already is such a rule, and `pad_safe_svd`
already guarantees real-supported completions. Then the layers would agree at degenerate points and the "full-rank
qualifier" would be gone. Whether the retraction's first-order failure there is a property of the completion or of the
truncated SVD itself, I could not tell.

### 3.3 The fixed-rank geometry does not keep its rank at a non-minimal point

```python
# backend/optimization/geometry.py:819-829 (uniform)
        if not (np.array_equal(tucker_ranks, np.asarray(min_tucker)) and np.array_equal(tt_ranks, np.asarray(min_tt))):
            raise ValueError(
                'UniformManifoldGeometryOps.from_point requires a minimal-rank point ...'
```
```python
# optimizers.py:71-81 (frontend, ragged)
def _ragged_minimal(x0, sharing):
    """... A non-minimal ``x0`` is legal, but the first retraction drops the redundant rank anyway, and an optimizer
    that allocates state at ``x0``'s core shapes (adam's moments) then broke at step 2. ..."""
```

The same fact (`tv_retract`, `backend/algebra/tv_operations.py:886-894`, truncates by `t3svd`, which cannot return more
than the realizable rank) is handled three ways: the uniform geometry refuses, the ragged geometry silently changes
shape, the frontend pre-reduces. The local model accepts the point (`fitting.py:1155-1157`). The uniform retraction
already re-pads to the frame's widths (`utv_operations.py:377`), but its masks shrink.

**Clean specification, two candidates.** (i) The retraction to rank `r` returns ranks exactly `r`, zero-padded where
the truncation found less: the output is then a degenerate point, which the pad-safe and pinned machinery exists to
handle. (ii) State it: "the fixed-rank geometry is defined at minimal ranks; a non-minimal point is first reduced",
make the reduction part of `from_point` on both layers, and drop the refusal.

### 3.4 `tv_to_t3`: first, middle, last and `d = 1` cores, and a uniform refusal at `d = 1`

```python
# backend/algebra/tv_operations.py:281-287
    if num_cores == 1:
        H = tt_variations[0]
        U = up_tt_cores[0]
        if include_shift:
            H = left_tt_cores[0] + H
        G = xnp.concatenate([H, U], axis=-2)
        return (x_tucker_cores[0],), (G,)
```
followed by a first core (`:289-298`), a loop of middle cores (`:300-317`) and a last core (`:319-333`). The uniform
twin writes the first core as "the middle core with the R-block zeroed" and the last as "with the L-block zeroed"
(`utv_operations.py:276-301`), and refuses `d = 1` (`:306-312`).

The project guide says "every TT core is a 3-tensor and no function special-cases the first or last core". This
function does, for a reason. The blocks that must vanish at bond 0 and bond `d` are the bonds of the carriers `R[0]`
and `L[d-1]`. With the base point outside the frame (zero-width blocks there), the middle formula

```
G_i = [[R_i, 0  ],      over the Tucker axis [D_i | V_i]
       [H_i, L_i]]  ⊕  [[0, 0], [U_i, 0]]
```

covers every core and `d = 1`. `include_shift` becomes "add the base-point tangent `v_X`", which is already a function
(`geometry.py:121-135`). This is a reading of the code, not tested.

### 3.5 The corewise frame in two forms, read by counting

```python
# backend/sampling/sampling_variables.py:1870-1871
    uniform = is_ndarray(frame[0])                      # the layout first, then the count
    counts = {(False, 2): 'corewise', (False, 4): 'manifold', (True, 4): 'corewise', (True, 6): 'manifold'}
```

The frontend's corewise frame is `(B, G, G, G)` (`manifold.py:1408`). The backend's is `(B, G)`
(`geometry.py:567-576`). `fitting._frontend_frame` converts (`fitting.py:970-983`). `t3_linalg.py:794` still builds the
four-store form internally. Two guards exist because of the double form: `geometry._require_frame_form`, which says
"read as a point it would pass G three times, a silent wrong answer" (`geometry.py:269-286`), and
`COREWISE.retract`'s shape test, with its caveat that the two kinds are "structurally indistinguishable"
(`manifold.py:1466-1476`).

**Clean specification.** A corewise frame is the point. One form `(B, G)` in both tiers; the Section 6.3 substitution
`(U, L, R) → G` stays a statement about formulas, not a stored tuple.

### 3.6 The base point inside the frame: two reconstructions, a consistency check, carrier-reading code

`T3Frame.to_t3` returns `T(D, R)` (`frame_variations_format.py:731`). Every backend geometry returns `T(D, L)`
(`geometry.py:343, :893`). `consistency_residual` exists to check they agree (`frame_variations_format.py:750-771`),
"for hand-built frames". The point as a tangent reads `L[d-1]` (`geometry.py:135, :155`). The zero-point frame sets
both carriers to 0 "so both base-point reconstructions are the zero tensor" (`fv_operations.py:640, :657`). The aligned
padded frame keeps "right[0] = the old carrier, zero-padded" (`padded_frames.py:297, :324, :703`). Variation shapes take
their boundary bonds from carriers (`fv_operations.py:110-113`). Masks carry `d+1` entries and the variations slice them
`[:-1]`/`[1:]` (`ufv_masking.py:29-37`), the "gauge shift" that `fv_variation_shapes`' docstring warns "is how they
drift".

**Clean specification.** A frame is the orthonormal stores `(D, U, L[0:d-1], R[1:d])`; the point is `(D, L)` with
`L[d-1]` its center, held beside the frame. This matches Nick's remark that the grouping is wrong and gauge-incorrect.
It also removes 3.4's special cases and one of the two reconstructions.

### 3.7 The tails: two encodings, redundant squashes, and output structure that depends on the path

The zipper encodes the tails as its initial ones matrix (`tt_operations.py:190`). Many functions also squash first.
**Measured**: in `_inner_product_frame_transpose` (`t3_linalg.py:727`) the squash changes nothing, at `d = 3` and at
`d = 1`. `t3_inner_product` squashes, then multiplies by `ones(r0x, r0y)` and `ones(rd)` anyway
(`t3_linalg.py:196-226`).

The output's tails follow no rule:
- ragged `+` keeps `r0x + r0y` (`t3_linalg.py:53-83`); uniform `+` squashes (`uniform_tucker_tensor_train.py:727`);
- ragged `sum_stack` squashes (`t3_linalg.py:162`), except when no axis is summed (`:132-133`);
- `t3m` squashes when truncating and multiplies the tails when not (`t3_linalg.py:318-319, :349-350, :360-363`);
- `to_dense(squash_tails=False)` returns a different shape (`t3_conversions.py:79-84`).

**Clean specification.** The tails are part of the representation, not of the tensor. Either every operation's output
keeps the natural tails its formula produces (`+` gives sums, `*` gives products, `sum_stack` gives `S·r`), with the
squash only as a user-requested normalization; or every output is squashed. The zipper's ones boundary is the one
place the contraction happens; a squash before a zipper is redundant.

### 3.8 Tolerance truncation of a stack exists on neither layer

`truncated_svd` refuses tolerances on a stack (`linalg.py:208-214`). The frontend repeats the refusal in five places
(`tucker_tensor_train.py:2213, :4521, :4600, :4717, :4905-4912`). The uniform layer, whose masks were built to hold
per-element ranks ("Varying ranks across C work for free", `utv_operations.py:347-348`), refuses tolerances because
masks are host-static (`ut3_svd.py:61-62`).

**Clean specification.** `t3svd(x, rtol)` on a stack returns per-element ranks. That is a uniform T3 with varying
masks, computable eagerly. Under `jit` the limit stands, and is the traced-masks idea already noted for Part 2.

### 3.9 The zero tensor takes a separate path, and the uniform general path fails there

```python
# backend/optimization/geometry.py:256-266
def _structurally_zero(tucker_counts, tt_counts, who) -> bool:
    zero = np.any(np.asarray(tucker_counts) == 0, axis=0) | np.any(np.asarray(tt_counts)[1:-1] == 0, axis=0)
    if np.any(zero) and not np.all(zero):
        raise ValueError('%s: a stack mixes structurally zero and nonzero old points; ...' % who)
```

It is defined twice (here and `frame_variations_format.py:1720-1726`) and used to substitute `fv_empty_frame` /
`ufv_empty_frame` for the orthogonal representation. **Measured**: on the ragged layer the orthogonal representation
of the rank-0 T3 has exactly the empty frame's shapes, so the special case is redundant there. On the uniform layer
`ut3_orthogonal_representations` raises at padded Tucker width 0 (a scan stacking unequal shapes,
`tt_orthogonalization.py:91`), so the special case covers a bug. A mixed stack is refused only because the predicate
returns one bool. Related: `compute_minimal_ranks` gives the zero tensor first tail 1 and last tail 0
(`ranks.py:133-151`, **measured** `(1,0,0,0)`).

**Clean specification.** The orthogonal representation is defined at every rank including 0, on both layers; the
empty frame is what it returns there.

### 3.10 The sharing partition in four forms, with round trips and a duplicate converter

Labels, groups with singletons, canonical groups (`()` when trivial), `SharedFrameData`, and `None` (2.5). The
retraction converts groups back to labels so that `t3svd` can convert them to groups again (`tv_operations.py:890-893`,
`utv_operations.py:369-372`). `geometry._sharing_labels` (`geometry.py:242-253`) and `sharing.groups_to_labels`
(`sharing.py:172-188`) both turn groups into labels, with different label values. Every shared function then
re-dispatches on `nontrivial_groups(...)` to an unshared path (`t3_svd.py:93-99`, `ranks.py:96-101`,
`ut3_svd.py:84-104`, `tv_operations.py:244`). Under truncation the shared algorithm gives a different answer from the
unshared one even on exactly shared input (`t3_svd.py:73-78`).

**Clean specification.** A partition of the modes is one object, with singletons included. "Unshared" is the
all-singleton partition, not `None`. The shared algorithms at the all-singleton partition are the unshared ones;
wherever they are not, the difference (phase ordering of the truncation) is worth stating as a property of the
algorithm.

### 3.11 Flags that change the shape or type of the result

The four worst:

- `sum_over_samples` changes the output shape, defaults to `False` on the ambient transposes and `True` on the tangent
  and corewise transposes (`probing.py:134` vs `:183`; `tucker_tensor_train.py:3810` vs `:3876`).
- `to_dense(squash_tails=False)` adds two axes.
- `tt_left_orthogonalize(return_variation_cores=True)` returns a pair.
- `curvature_precompute` returns `None`, `()` or a dataclass by geometry and `d` (`geometry.py:496, :520, :641`).

By the strict-typing principle, the probe/apply/entries split was made for exactly this. The summed and per-sample
transposes are two mathematical functions (`J^T c` vs a stack of rank-1 back-projections) and would be two names.

### 3.12 `d = 1` handled by hand because an empty chain cannot read its boundary

Three sites in `t3_linalg.py` (`:737-745`, `:842-849`, `:971-974`), plus the lift (`ufv_operations.py:612-614`), the
uniform squash (`tt_operations.py:115-118`), the orthogonality residual (`ut3_orthogonalization.py:57-60`), the pad
masks (`:112-113`), the sweeps (`tt_orthogonalization.py:90-104`, `uniform_padded_frames.py:504-505`). Each re-derives
the boundary ones matrix that `tt_zipper_left_to_right` builds from `coresA[0]` (`tt_operations.py:189-190`).

**Clean specification.** The zipper of a chain of length 0 is its boundary matrix. If the zippers took the boundary
(or its two sizes) explicitly, and the sweeps returned zero-length outputs of the right trailing shape, every one of
these branches would be the general code. The T3 format already treats tails as arbitrary, so this is the same
principle one level down: no function special-cases an empty chain.

---

## 4. Mechanisms that handle degenerate points and must be preserved

| Mechanism | `file:line` | What it guarantees |
|---|---|---|
| Pad-safe SVD | `backend/base/linalg.py:566-723` | `pad → svd → unpad == svd of the real block`; the first `min(n,m)` singular vectors bitwise zero on padding; `ss` exactly 0 beyond; no rank tolerance anywhere; one compile for all mask patterns (masks may be traced) |
| Pad-safe sweep steps | `backend/algebra/tt_orthogonalization.py:36-58`; `algebra/ut3_svd.py:238-282, :449-476`; `algebra/ut3_orthogonalization.py:96-125` | each step's completion columns zeroed by the out-mask, so the chain stays bitwise clean for the next pad-safe SVD |
| Filtered reciprocal, damped pseudo-inverse | `backend/base/linalg.py:726-829` | relative clip to exactly 0 below `rcond·s_1` (zero-padded warm starts, the zero tensor), Tikhonov bound `1/(2 eps)`; no division by zero on any branch; no basis kept, so independent of the SVD's choice at a degenerate block |
| Lift factors with clips at the real dimensions | `backend/algebra/fv_operations.py:884-`; `algebra/ufv_operations.py:517-620` (`_real_rcond`, `:494`) | finite at any `eps` including 0; exact one-sided inverse on every numerically full-rank frame, minimal or not; uniform clip computed at each block's real size |
| Pinned completion, pinned leading columns, pad-safe pinned completion | `backend/base/linalg.py:857-1091` | an orthonormal completion orthogonal to the pinned block for every input (zero, dependent or missing seeds); no threshold; Gram-Schmidt order preserved in the padded twin |
| Aligned padded frame | `backend/algebra/padded_frames.py:758-`; `algebra/uniform_padded_frames.py:930-`; geometry members `backend/optimization/geometry.py:419-467, :967-1021` | the old frame bitwise in the leading slots, completions orthogonal to it, the frame represents the old point zero-padded; centers zero-padded |
| Zero-point frame | `backend/algebra/fv_operations.py:627-` | a deterministic frame at the zero tensor; rank-independent per mode, nested across ranks, one Haar draw per sharing group |
| Empty frame | `backend/algebra/padded_frames.py:224-`; `algebra/uniform_padded_frames.py:133-` | the frame of the rank-0 tensor (until 3.9 makes it the general path's output) |
| `ut3_norm` / `ut3_inner` derivative rule | `backend/algebra/ut3_linalg.py:195-282` | value through the orthogonalized path, derivative through the multilinear zipper with the other side held fixed; finite gradients on padded trains (an SVD JVP would give NaN) |
| Structural minimal ranks and raw-sweep ranks | `backend/algebra/ranks.py:53-175`; `ut3_orthogonalization.py:62-66` | static rank recurrences, so the uniform masks shrink to the structural minimum the SVD produces ("minimal for free") without reading values |
| Continuation conventions at degenerate edges | `backend/algebra/ranks.py:286-298, :505-521` | an all-zero edge is well conditioned, a rank-deficient edge never grows, the uniform bump gets a degenerate start off the ground |
| Frame consistency and orthogonality residuals | `frame_variations_format.py:750-771`; `fv_operations.py` residuals | detect a frame that does not represent its point; check-free in the backend |

Separate code paths for degenerate points are in 2.6. The one that matters is the **three completion rules**. Any change
should preserve the guarantees of each, and could make one of them the rule for both layers.

---

## 5. Not determined

- Whether the squashes at `backend/algebra/t3_linalg.py:830` and `:958` are redundant like `:727`. Not tested.
- Why uniform `+` squashes the tails (`uniform_tucker_tensor_train.py:727`): no comment states it. Perhaps the masks'
  boundary entries, perhaps convention.
- Whether the middle-core formula of `tv_to_t3`, with the carriers' blocks of width 0, reproduces the first, last and
  `d = 1` cores exactly, including `include_shift` and the shared (`shared_data`) branch. This is a reading, not tested.
- Whether a rank-preserving retraction (3.3 (i)) would leave Newton-CG well behaved: it would start every step at a
  degenerate point, where the lift is exact only off the clipped directions (`fv_operations.py:913-918`).
- Whether the retraction's lack of first order at rank-deficient points (`docs/numerical_contracts.md:240`) comes from
  the completion choice or from the truncated SVD of the shifted embedding itself.
- The sampling engine's internal special cases (`sampling_variables.py`, `sampling_steps.py`, `jets.py`) were searched
  but not read in depth. Only `_with_K` and the ragged/packed dispatch are catalogued. The dense reference module and
  the weighted geometry (`T3FrameWeights`, `UT3Weights`) were not surveyed.
- The keys of the optimizers' `stats` dict by flag were not checked, so whether it is another flag-dependent result
  type is open.
- Whether the plain (non-pad-safe) uniform step functions are reachable from any public entry point. Every library
  caller of `ut3svd_supercores` passes `content=`; a raw backend caller may not.
