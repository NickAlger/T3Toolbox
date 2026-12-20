# G. The `'...'` einsums, and where broadcasting is accepted on purpose

Census of `t3toolbox/` as it stood in the working tree on 2026-12-03 (branch `graded-messages`, uncommitted
changes included). Facts and file:line; no recommendation beyond what the evidence shows.
Scripts and their saved outputs are in `dev/validator/tools/`: `ellipsis_census.py` (+ `ellipsis_census_output.txt`,
`ellipsis_census.json`), `ellipsis_classify.py` (+ `ellipsis_classify_output.txt`), `ellipsis_summary_numbers.txt`.

## One-page summary

**Q1. The raw `'...'` machinery is large but almost entirely one shape of thing.**

- 163 raw `einsum` calls remain (26 with the uniform `d...` form; 8 have a non-literal subscripts argument, inside `contract`'s own
  interpreter and two dense references), against 121 `contract(...)`
  calls. None is in a frontend file: the frontend never calls einsum. 109 of the 163 are inside public functions
  (64 distinct functions in all). Beside them: 226 `x[..., :n]`-style indexings, 114 negative-axis
  `concatenate`/`stack`, 64 negative `swapaxes`, 26 `reshape(x.shape[:-k] + ...)`, 27 `linalg.*` calls.
- 79 public functions use the machinery (plus 4 that broadcast without an einsum token, found by hand). Classified by
  reading (table in section 1b):

| category | count | what |
|---|---|---|
| (i) one named stack `C` on every operand | **40** | mechanical rewrite to `C+(...)` and named-group `contract` |
| (ii) two groups that can be told apart | **17** | `K+C` variations against `C` frame (14), `W+C` (2: the two `*_ambient_transpose`), `K+C` dots against `C` cores (1) |
| (iii) prefix unspecified by design | **19** | `backend/linalg.py` (13), `ut3_orthogonalization` supercore SVDs (2), `prefix_mask`, `index_to_one_hot`, `unpack_vectors`, `PackedVectors.allclose` |
| (iv) numpy broadcasting between different prefixes of the SAME group | **6** (2 found by the census, 4 by hand) | `t3_broadcast_to_common_stack`, `t3_to_dense`, `fv_to_t3`, `t3_absorb_weights`, `t3_kronecker_weights`, `ut3_kronecker_weights`; plus 10 functions of other categories that carry a secondary (iv) argument (`scale`, `rcond`, `eps`, masks) |
| n/a | 1 | `contract` itself |

- **Broadcasting is relied on by the library's own callers**, not only permitted. The frontend `validate()` of one
  object requires one stack, but a *pair* is heterogeneous by construction: `T3Tangent` carries `(frame C, variations K+C)`
  and calls `tv_*`/`fv_*` with both; a `T3Weights` of stack `()` over a stacked train is accepted by an explicit
  frontend guard (`tucker_tensor_train.py:5125`) and tested (`tests/test_weighted.py:488`).
- Only one of the (iv) rules is documented as intended and tested end to end (the weights `()`); the
  heterogeneous-T3 broadcast (`t3_broadcast_to_common_stack`) is documented (`docs/batching_and_stacking.md` §5) and exercised
  through `fv_to_t3`/`tv_to_dense` (`tests/test_frame_variations_format.py:253`) but no test names it.

**Q2. Broadcasting accepted on purpose: 3 classes.** (A) exact: the default, 12 distinct rules listed; (B) same number
of axes, a named group's axes may be 1: **3 rules** (data `y` on `C`, full weight on `W` and `C`, the `contract`
interpreter's size-1 rule); (C) numpy-style, axes may be absent: **11 rules**, of which 5 are `C`-over-`K+C`
(a frame, a weight or a mask family replicated over the tangent stack) and 6 are other (weights `()`,
heterogeneous T3 cores, `scale`, `rcond`/`eps`, masks, rank specs). Section 2.

---

## 1. Question 1: the `'...'` einsums

### 1a. The census (`tools/ellipsis_census.py`)

ast-based. Flags: `einsum` calls (any alias, literal subscripts recorded), `x[..., ...]` subscripts (type-hint
subscripts such as `Tuple[X, ...]` excluded), `swapaxes/moveaxis/transpose` with a negative argument, `reshape` of a
`.shape[a:b]` slice, `concatenate/stack` with `axis=-k`, `xnp.linalg.*`, `broadcast_shapes/broadcast_to` and `contract`
(for reference). "Public" = listed in the module's `__all__`, or a public method of a public frontend class.

Totals (all of `t3toolbox/`): `einsum` 163 (+2 without `...`: `t3_conversions.py`, `ut3_linalg.py`), `contract` 121,
`ellipsis_index` 226, `concat_negaxis` 114, `swapaxes_neg` 64, `broadcast_call` 55, `linalg` 27, `reshape_shape_prefix` 26.

Where the raw einsums are (count): `t3_linalg.py` 27, `utv_operations.py` 19, `tv_operations.py` 18, `ut3_svd.py` 16,
`t3_orthogonalization.py` 10, `fv_operations.py` 9, `t3_svd.py` 9, `linalg.py` 8, `t3_operations.py` 8,
`ut3_orthogonalization.py` 7, `sharing.py` 6, `ufv_operations.py` 6, then 4 or fewer in 10 other files. The sampling
engine (`sampling_*.py`, `jets.py`, `apply.py`, `entries.py`, `probing.py`) has 4 in total (3 in
`sampling_definitions.py`, 1 in `probing.py:453`, a dense reference). Where `contract` is used: `padded_frames.py` 36,
`uniform_padded_frames.py` 33, `t3_linalg.py` 24 (the `t3m` and orthogonal-frame code), then a handful each.

Per file and per public function: `ellipsis_census_output.txt` ("PER FILE", "PER PUBLIC FUNCTION", then every row with
file:line, function, public flag, kind and the subscripts string).

The raw einsum strings are all of the form `...<letters>,...<letters>-><...letters>` (or `d...` for uniform
supercores, where `d` leads and the stack follows). No string has two named groups.

### 1b. Classification of the 79 public functions (`tools/ellipsis_classify.py`, output in `ellipsis_classify_output.txt`)

Method: I read the function, its signature comment and docstring for what the leading prefix is. (i) means every operand's
prefix is the same `C` (the function either guards equality, as `t3_add/t3_inner_product/t3_mult` do at
`t3_linalg.py:70,208,272`, or assumes it). The full lists with file:line are in the output file; the counts:

| category | count |
|---|---|
| (i) | 40 |
| (ii) | 17 |
| (iii) | 19 |
| (iv), by the census | 2 |
| (iv), found by hand (no einsum token) | 4 |
| n/a (`contract`) | 1 |

(i), 40: all of `t3_linalg.py` (`t3_add`, `t3_inner_product`, `t3_mult`, `t3_sum_stack`, `t3m_inplace_fused`),
`t3_operations.py` (`t3_sum`, `t3_absorb_tucker_into_tt`, `t3_concatenate_weights`), `t3_orthogonalization.py` (4),
`t3_svd.py` (3), `t3_conversions.py:151`, `tt_operations.tt_reverse`, `fv_operations` (`fv_frame_orthogonality_residual`,
`fv_concatenate_weights`), `ut3_*` (add, inner_product, squash_tails, absorb/concatenate weights, residual, masks,
`ut3svd`, `ut3svd_supercores`, `ut3_up_orthogonalize_tt_cores`), `ufv_*` (lift_factors, concatenate_weights,
frame_orthogonality_residual, padded/compact frame), `tv_align_padded_frame`, `utv_align_padded_frame`,
`fv_shared_frame_data`, `t3_orthogonal_representations`, `UT3Weights.from_ut3svd`, `require_frame_structure`.

(ii), 17: `tv_orthogonal_gauge_projection`, `tv_oblique_gauge_projection`, `tv_project_dense_onto_tangent_space`,
`tv_to_t3`, `tv_gauge_residual`, `fv_absorb_weights`, `fv_share_tucker_variations`, `ufv_absorb_weights`,
`ufv_weights_consistent`, the five `utv_*` twins, `tt_zipper_tangent_left_to_right` (`K+C` dots over `C` cores, `tt_operations.py:275`),
`t3_apply_ambient_transpose`, `t3_probe_ambient_transpose` (`W+C`). Their contract is "frame/weights/factors `C`,
variations `K+C`". The relation is right-aligned numpy broadcasting today (the frame has no `K` axes), so a named-group
version states `K` and `C` separately and the frame operand's `C` is the suffix of the variations' `K+C`.

(iii), 19 (generic by design; the prefix is anonymous in the signature comments, `(...,N,M)`):
- `backend/linalg.py:203 truncated_svd`, `:311 right_svd`, `:350 up_svd`, `:400 left_svd_pair`, `:441 right_svd_pair`,
  `:492 up_svd_pair`, `:540 down_svd_pair`, `:679 pad_safe_svd`, `:778 filtered_reciprocal`, `:826 damped_pseudo_inverse`,
  `:934 pinned_completion`, `:999 pinned_leading_columns`, `:1065 pad_safe_pinned_completion`: SVD/QR/pinv helpers "over any leading axes".
  The last four-five and `pad_safe_svd` also take broadcastable masks/`rcond`/`eps` (secondary (iv)).
- `ut3_orthogonalization.py:144 down_orthogonalize_tucker_supercores`, `:208 up_orthogonalize_tt_supercores`: bare batched
  SVD on supercores, masks "broadcastable to (d,)+stack+(N,)" (`:129-131`, `:186-188`).
- `common.py:835 prefix_mask` (ranks of any shape), `jets.py:1681 index_to_one_hot` (any index shape `W`),
  `packing.py:370 unpack_vectors` (any prefix between the `d` axis and the edge), `uniform_tucker_tensor_train.py:288 PackedVectors.allclose`.

(iv), 6 (one sentence each; all have the same-named group differ between operands):
- `t3_operations.py:54 t3_broadcast_to_common_stack`: `np.broadcast_shapes` of all core stacks, then `broadcast_to`; its whole purpose.
- `t3_conversions.py:38 t3_to_dense`: calls the above first, because its reshape-based contraction needs one stack (the comment at `:35`).
- `fv_conversions.py:44 fv_to_t3`: returns a T3 with one `K+C` core among `C` cores (the frontend `frame_variations_format.py:1372` then materializes).
- `t3_operations.py:351-358 t3_absorb_weights`: `...i,...io->...io`; weights of stack `()` against cores of stack `C` (frontend guard `tucker_tensor_train.py:5125`).
- `t3_operations.py:417-420 t3_kronecker_weights` and `ut3_operations.py:420-421 ut3_kronecker_weights` (also `ufv_operations.py:876-877`): `broadcast_shapes(a.shape[:-1], b.shape[:-1])`, "shared C stack broadcast".
- Secondary (iv) argument on a function of another category (10): `scale` "broadcastable to K+C" in `tv_gauge_residual`/`utv_gauge_residual`;
  `rcond`/`eps` in `filtered_reciprocal`, `damped_pseudo_inverse`, `fv_share_tucker_variations`; masks in `pad_safe_svd`,
  `pinned_completion`, `pad_safe_pinned_completion`, the two supercore SVDs.

### 1c. Category (iv): documented, tested, used?

**Documented as intended.**
- `docs/batching_and_stacking.md` §5 (lines 257-290): "a single T3's cores may have different (but broadcastable) stacks ...
  This is a deliberate, valid layout"; "Backend functions take raw tuples and tolerate heterogeneous stacks.
  Heterogeneous-but-broadcastable tuples are first-class there"; "Frontend dataclasses validate a UNIFORM stack"; rule of
  thumb "bare-array output -> broadcast lazily; validated-class-instance output -> materialize the broadcast".
  Also §0 lines 104-108 and the mnemonic at line 202.
- `t3_conversions.py:35-37`: "Cores may carry different (but broadcastable) leading stack axes (e.g. a tangent term mixes a V+G-stacked variation core with G-stacked frame cores)".
- `t3_operations.py:47-50` docstring of `t3_broadcast_to_common_stack`.
- Weights: `tucker_tensor_train.py:5108-5110` "its stack must be `x`'s (or `()` -- one metric broadcast over the stack)"; message at `:5125`.
  Note the backend docstring of `t3_absorb_weights` (`t3_operations.py:345`) says only "weights share the cores' C stack", and the backend predicate `t3_weights_consistent` (`:364-386`) is exact; so the `()` allowance exists in the frontend guard alone.
- Frame over `K`: `fv_operations.py:1007-1015` (the "trailing rule": the weight's stack must be the trailing part of `K+C`), `tv_operations.py:255-262`.
- `linalg.py:731-737` (`rcond` "broadcastable to C+(1,)"), `tv_operations.py:768`/`utv_operations.py:533` (`scale`).

**Tested.**
- Weights `()` over a stacked train: `tests/test_weighted.py:488 test_stack_mismatch_raises_but_broadcast_is_kept` (and the mismatch raises).
- Frame `C` against variations `K+C`: `tests/test_frame_variations_format.py:253 test_fv_to_t3_tangent_stacked` (`BASE_G=()` and `(2,)` against `V=(2,)`), `tests/test_manifold.py:485,668,770,797`
  (tangent-stacked inner/transpose/heavy ops/project), `tests/test_weighted.py:278 test_frame_like_stack` (tiling the metric over `K` changes nothing),
  `tests/backend/test_tv_operations.py:50-85`, uniform: `tests/test_uniform_manifold.py:162-168,544,1318`.
- `scale`: `tests/backend/test_tv_operations.py:204 test_scale_broadcasts_over_the_stack` (scalar, `C`, `K+C`), `:219 test_bad_scale_shape_raises`, `tests/test_uniform_manifold.py:1421`.
- No test names `t3_broadcast_to_common_stack` or `t3_kronecker_weights` with differing stacks (grep of `tests/`); `t3_to_dense` of a mixed-stack T3 is covered only through `tv_to_dense`/`fv_to_t3`.
- `rcond`/`eps` arrays and the broadcastable masks: no test passes a stacked `rcond` array in `tests/backend/test_linalg.py` (no `rcond` there); `test_linalg.py:64-80` passes 1-D masks for an unstacked matrix. The uniform lift passes the per-block `rcond` array (documented `linalg.py:737`).

**Used by the library's own callers: yes.**
- The frontend pair `T3Tangent = (T3Frame C, T3Variations K+C)` calls `tv_to_dense`, `tv_*gauge*`, `tv_project_*`, `tv_to_t3`, `fv_to_t3` with the two stacks (`manifold.py:293`; `frame_variations_format.py:1372`). `validate()` enforces one stack *per object*, not across the pair.
- `tv_to_dense` (`tv_operations.py:70-88`) builds 2d mixed-stack terms with `fv_to_t3` and sums `t3_to_dense` of each, so it needs `t3_broadcast_to_common_stack` for every call with `K != ()`.
- `t3_absorb_weights` is called with `T3Weights` of stack `()` over a stacked train through `t3_weighted_norm/inner` (guard at `tucker_tensor_train.py:5133-5165`).
- `fv_absorb_weights`/`ufv_absorb_weights`: a `C` metric over `K+C` variations is the shipped design (`T3FrameWeights`, "batches with the frame").
- The sampling engine does NOT rely on it: `_check_stacks` (`sampling_variables.py:1122`) and `_read_K` check tuple equality (see 2A), and every stack there is a named group in a `contract` call.

### 1d. Could the (i)/(ii) functions move onto `contract` with named groups? Five cases

Notation: `C` frame/core stack, `K` tangent stack, `W` sample stack; the letters are as in the existing strings.

1. **`t3_inner_product`** (`t3_linalg.py:217-220`, `:226`). Today `...ai,...bi->...ab`; `...sat,...ab->...sbt`; `...sp,...sbt->...pbt`; `...pbt,...pbq->...tq`;
   final `...tq,t,q->...`. Named: `'Cai,Cbi->Cab'`, `'Csat,Cab->Csbt'`, `'Csp,Csbt->Cpbt'`, `'Cpbt,Cpbq->Ctq'`, `'Ctq,t,q->C'`.
   Not contractions, which stay `...`-style: `tt_squash_tails`, the left-orthogonalization (QR) of both operands before the loop,
   `M_sp = ones(stack_shape + (r0x, r0y))` and the guard `vsx != vsy`. It is already a pure (i) case: the guard enforces
   exact equality, so `C` would be declared once for both operands.
2. **`t3_absorb_weights`** (`t3_operations.py:351-358`). `...i,...io->...io`, `...iaj,...j->...iaj`, `...i,...iaj->...iaj`. Named: `'Ci,Cio->Cio'`
   etc. is exact; to keep the accepted `()` weights, the weights operand needs its own group (`'Vi,Cio->Cio'` with `V` zero axes or `C` axes):
   that is a category (iv) rule, not a mechanical one, and `contract` would need `V` declared "empty or equal to `C`" (a relation the grouped-einsum interpreter does not state; today the size-1/absent rule is numpy's).
   The loop over cores and the `k == 0` boundary special case stay as they are.
3. **`tv_orthogonal_gauge_projection`** (`tv_operations.py:130,137`). `...iaj,...iak->...jk` then `...iaj,...jk->...iak` with `L` (frame, `C`) and `H` (variations, `K+C`). Named:
   `'CiaJ,KCiak->KCJk'`-style: concretely `contract('Ciaj,KCiak->KCjk', L, H)` then `contract('Ciaj,KCjk->KCiak', L, gram)`, and for Tucker
   `'KCjo,Cko->KCjk'`, `'KCjk,Cko->KCjo'`. Category (ii): `K` and `C` are told apart and the frame's missing `K` is stated
   instead of implied. Nothing in the function is other than a contraction, besides the `V - parallel` subtraction (a broadcasting
   subtraction of two `K+C` arrays, same stack) and the `shared_data` post-pass.
4. **`t3_down_svd_tt_core` / `_down_orthogonalize_tucker_cores_step`** (`t3_orthogonalization.py:158-160,324-325`). `...x,...xi->...xi` and `...aib,...xi->...axb`. Named:
   `'Cx,Cxi->Cxi'`, `'Caib,Cxi->Caxb'`. Not contractions: `Bio.swapaxes(-1,-2)`, `xnp.linalg.svd(Boi)` (a batched SVD over `C`
   with the matrix axes last, which is category (iii) once it leaves the function), `Uox.swapaxes(-1,-2)`. So the einsum lines
   become named, the SVD and the two transposes keep negative-axis indexing.
5. **`tv_to_t3`** (`tv_operations.py:205-336`; uniform twin `utv_to_ut3` `:228-265`). No einsum: it `concatenate`s `[D; V]` along the rank axis (negative
   axis, 16 `concat_negaxis` rows) after `broadcast_to` of every frame core to `K+C` (`:262-264`). Category (ii) but a concatenation
   along a bond is not a contraction: it keeps `axis=-k` indexing, with the `K+C` split stated for the frame cores to broadcast.
   (Also `ufv_padded_frame`, `ut3_add`, `t3_add`, `*_concatenate_weights`: all (i) and all concatenation.)

What always stays outside `contract`: SVD/QR/pinv (`xnp.linalg.*`, 27 calls), `swapaxes(-1,-2)` (64), `concatenate/stack` along a
bond (114), `reshape(x.shape[:-k] + ...)` (26: `t3_mult` `t3_linalg.py:280,291` merges `ij` into one rank axis), and `x[..., :n]` slicing (226).
So a named-group `contract` would replace the raw einsums and leave the rest of the
prefix handling to negative-axis indexing, whose prefix is "any leading axes" by construction.

---

## 2. Question 2: where a public function accepts broadcasting on purpose

Grouping uses the plan's letters: `C` frame stack, `W` sample stack, `K` tangent stack.

### 2A. Class A: exact only (the default)

The sampling engine enforces it. `_check_stacks` (`sampling_variables.py:1122-1146`), docstring: "The stacks `W` and `C` are read once, `W` from
`w[0]` and `C` from `D[0]`; every other operand that carries one must have exactly it (tuple equality, not broadcast
compatibility) ... A size-1 axis where another operand has more would otherwise broadcast in a contraction and give a wrong
answer with no error (as for `K`, `_read_K`)". The module doc (`:299-300`) repeats it for `K`.

Distinct exact rules (12):
1. engine `W` and `C` on every operand: `sampling_variables.py:1122 _check_stacks`.
2. engine `K` on every direction: `sampling_variables.py:1048 _read_K`, tested `tests/test_sampling_variables.py:210`.
3. block weight is the block shape exactly: `sampling_definitions.py:745`, `sampling_variables.py:1291 _check_block_weight`; `tests/test_engine_data_space.py:312`.
4. ragged index members all of one shape `W` ("they are not broadcast"): `packing.py:402-418`, `entries.py:51,95,155...`, `manifold.py:898,990`, `tucker_tensor_train.py:3456,3992,4111,4194,4271`; `tests/test_packing.py:397-398`.
5. jets of a sample and `ww`: exact `W` after the jet axes (`jets.py:73`, `jets.py:364`, `:952`).
6. a probe object's `d` arrays have one pattern of size-1 axes: `packing.py:928-936` (`np.broadcast_to` named in the refusal); `test_engine_data_space.py:285,557`.
7. the minibatch scale is one number: `jets.py:326`.
8. `t3_add`, `t3_inner_product`, `t3_mult`: stack equality (`t3_linalg.py:70,208,272`), message "stack_shape mismatch".
9. `t3_weights_consistent` backend predicate (`t3_operations.py:364-386`) and `check_fw_pair` (`frame_variations_format.py:1662`: "the stack must match `frame.stack_shape` exactly").
10. each frontend object: `TuckerTensorTrain`, `T3Frame`, `T3Variations` `validate()` require one stack on all cores (`batching_and_stacking.md:277-278`).
11. uniform: the masks' `C` equals the frame's (`sampling_variables.py:1195-1198`), `check_ufv_pair` same-stack part.
12. `T3Tangent` `+`/`-`/`stack_tangents`: same frame (numerical) and same `K` (`test_manifold.py:388,1074`).

### 2B. Class B: same number of axes, a named group's axes may be 1 (3 rules)

| # | rule | where (checker, line) | argument against which | axes | size-1 only? | enforced by | tests |
|---|---|---|---|---|---|---|---|
| B1 | data `y`: each `C` axis may be 1 ("data shared by a stack"; a size-1 `W`, jet or edge axis is refused) | `packing.py:~875 _check_against_z` called by `check_probe_data` (`:682`), `check_apply_data` (`:728`), `check_entries_data` (`:761`); engine `sampling_variables.py:1232 _check_y`; `fitting.py:432` batch check | `y` against `z`'s shape `F+W+C` | `C` | yes: rank exact, `K` never allowed; an absent axis is refused ("Without it `z - y` would right-align a `y` of another rank", `sampling_variables.py:1238`) | the checkers above (structural, always on) | `tests/test_engine_data_space.py:211 test_a_y_without_C_on_a_stack_raises_where_plain_broadcasting_would_not`, `:227`, `:285`; `tests/test_packing.py:480` |
| B2 | full weight: each `W` and each `C` axis may be 1 | `packing.py:800-855 check_{probe,apply,entries}_full_weight`; engine `sampling_variables.py:1261 _check_full_weight`; `fitting.py:530-541` (`LeastSquaresBatch.take`: "each axis 1 or its size", broadcast to `W`); `jets.py:70-74`, `sampling_definitions.py:116-121` | weight against `z`'s shape | `W`, `C` | yes (jet axes, mode, edge, `K` refused) | same | `test_engine_data_space.py:113-146 (keep_W_of_1)`, `:557` |
| B3 | `contract` group axes: mismatched sizes raise "except that a size-1 axis broadcasts (standard einsum semantics)" | `contractions.py:386` (docstring); the interpreter itself `:432-435` | any two operands sharing a group | any group | yes | none specific (it is einsum's behaviour) | `tests/test_contractions_interpreter.py` (not read for this point) |

Counts: B = 3 rules, implemented by 1 shared helper (`_check_against_z`), 6 public checkers in `packing.py`, 2 engine copies (`_check_y`, `_check_full_weight`) and the batch's `take`/`check`.
Related, not acceptance: `optimizers.py:188,268` converts old-format data "one dataset for a stacked point" into size-1 `C` axes (a producer of B1 data).

### 2C. Class C: numpy-style, axes may be absent (11 rules)

| # | rule | where | argument against which | axes | enforced where | tests |
|---|---|---|---|---|---|---|
| C1 | frame/factors `C` over variations `K+C`: the frame has no `K` axes; right-aligned | `tv_operations.py:130-200,423-444` (gauge, oblique, project dense), `tv_to_t3 :255-264` (materializes), `fv_conversions.py:44 fv_to_t3` (returns mixed), `tt_operations.py:275`, `geometry.py:1117`, uniform twins `utv_*`, `utv_operations.py:204,344,386` | frame `C` vs variations `K+C` | `K` absent on frame | frontend pair check `check_fv_pair` (`frame_variations_format.py`; uniform `:1021,1077`), backend: none (numpy error if not a suffix) | `test_frame_variations_format.py:253`; `test_manifold.py:485,668,770,797`; `test_uniform_manifold.py:162,544,1318` |
| C2 | heterogeneous T3 cores to dense | `t3_conversions.py:35-38 t3_to_dense`, `t3_operations.py:38 t3_broadcast_to_common_stack` | cores of one T3 with different stacks | any leading | none beyond numpy | indirect (C1 tests); none by name |
| C3 | T3 weights `()` over a stacked train | `t3_operations.py:351-358 t3_absorb_weights`; frontend guard `tucker_tensor_train.py:5108-5126` | weights vs cores | whole stack absent | frontend guard `:5124-5127` (stack must be `x`'s or `()`), backend: none | `test_weighted.py:488` |
| C4 | frame weights `C` over variations `K+C` ("trailing rule") | `fv_operations.py:1007-1031 fv_weights_consistent`, `fv_absorb_weights :992-993`; uniform `ufv_operations.py:726-790 ufv_weights_consistent`, `:744-745` | weights vs variations | `K` absent | `fv_weights_consistent` predicate (a suffix test, `:1026`); frontend `check_fw_pair` is the stricter exact-`C` check | `test_weighted.py:278,294` |
| C5 | gauge residual `scale` "broadcastable to `K+C` (trailing axes), >= 0" | `tv_operations.py:768 tv_gauge_residual`; `utv_operations.py:533`; check `tv_operations.py:838 _check_gauge_scale_shape` (broadcast must not grow the stack: scalar, `C`, or `K+C`) | scale vs `K+C` | `K` absent or all but `C` absent | yes, structural, always on (`:826`, `utv :565`) | `test_tv_operations.py:204,219`; `test_uniform_manifold.py:1421` |
| C6 | `rcond` scalar or array "broadcastable to `C+(1,)`" | `linalg.py:731-737,786 filtered_reciprocal/damped_pseudo_inverse`; `sharing.py:652 fv_share_tucker_variations` | `rcond` vs `s` | scalar or `C+(1,)` (axes absent or 1) | none (numpy) | none found |
| C7 | `eps` "shape=C (broadcast over k)" | `linalg.py:778 filtered_reciprocal` (`eps[..., None]`), `damped_pseudo_inverse :826` | `eps` vs `C+(k,)` | the `k` axis absent | none | none found |
| C8 | masks "broadcastable to (...,N)", "to C+(s,)" | `linalg.py:568-569 pad_safe_svd`, `:1005-1008 pad_safe_pinned_completion`; `ut3_orthogonalization.py:129-131,186-188` | HOST bool masks vs the matrix stack | any leading absent/1 | none | `test_linalg.py:64-80` passes unstacked masks only |
| C9 | frame masks over `K` (uniform; `d` leads, so `K` is inserted by reshape after `d`, not right-aligned) | `uniform_manifold.py:53 _broadcast_variation_masks_over_K`, `ufv_masking.py:200-223`, `ufv_operations.py:783-788`, `uniform_frame_variations_format.py:1021-1087 check_ufv_pair`, `utv_operations.py:231,265,361,405`, `geometry.py:667,865,1117` | frame masks vs variation masks | `K` absent | `check_ufv_pair` (broadcast-equal over `K`), `ufv_weights_consistent` | `test_uniform_manifold.py:420-425` |
| C10 | rank specs: a `(length,)` sequence broadcast over the stack, or a full `(length,)+C` array | `uniform_padded_frames.py:56-69` | rank spec vs `C` | `C` absent | the same function (two accepted shapes, else `ValueError`) | padded-frame tests (not verified by name) |
| C11 | Kronecker weights: shared stacks broadcast, A-major | `t3_operations.py:412-420`, `ut3_operations.py:402-421`, `ufv_operations.py:871-877` | weights A vs B | any leading | none | `test_weighted.py`/`test_uniform_weighted.py` (uniform stacks only; not verified) |

Counts: C = 11 rules. By the type of axis that is absent: `K` absent on a frame-like operand: C1, C4, C5, C9 (4 rules, plus C2 as its
materializing consumer); the whole stack absent: C3, C10; trailing `k`/matrix axes absent or 1: C6, C7, C8; unspecified shared stacks: C11.
Of the 11, 4 have a check that enforces the rule (C3 frontend, C5, C9, C10), 1 an exact stricter check at the frontend (C4's `check_fw_pair`),
and 6 none (C1 backend, C2, C6, C7, C8, C11).

Not stack broadcasting, noted so as not to count them: `data_preparation.py:420,515,663` (a coordinate scale of length 1 broadcast over modes or over
a mode's coordinates; a per-mode list-length rule), `optimizers.py:277-299` (a weight row broadcast to `(d,)`/`(d, n+1)` blocks), `apply.py:115-131`
and `probing.py:241` (internal broadcasts inside a function; the argument shapes are exact).

### 2D. Totals

| class | rules | what |
|---|---|---|
| A, exact | 12 listed (the default; everything not named in B or C) | engine `W`/`C`/`K`, block weight, index members, `t3_add/inner/mult`, per-object `validate` |
| B, same rank, a group's axes may be 1 | 3 | `y` on `C`; full weight on `W` and `C`; `contract` size-1 |
| C, numpy-style, axes may be absent | 11 | frame/weights/masks over `K`, T3 cores, `scale`, `rcond`, `eps`, masks, rank specs, Kronecker weights |

The plan's three marks map as: `G` = A, `~G` = B (B1 and B2 are the only two that name a group), `*G` = C. C1 to C4 and C9 are the cases in which the
absent axes are exactly one named group (`K`), which an (ii)-style `K+C` against `C` declaration would state without `*`.
