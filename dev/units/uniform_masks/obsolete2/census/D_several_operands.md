# Census D: functions of several operands, and where "mask, then call" is a trap

Read on branch `uniform-masks` with pieces 3a to 3e built (`939411794`). Facts only; no design is
recommended. "Run" = shown by a few lines of numpy; "read" = reasoned from the code. Numbers are from small random T3s
(`d = 3`, `N = 7`, `n = r = 4`, junk outside the masks), so their size means nothing, only that they are wrong and silent.

**Bare** = the function on masked arrays with no masks. **Bundled** = today's frontend. **Ragged** = the ragged twin on the same
cores cut out by the masks. "Refuses" = raises.

## 0. The kinds

| Kind | Meaning here |
|---|---|
| A | one operand; closing vectors and numbers do not count as operands (they have no mask; section 6, row 6) |
| B | several operands, returns a chain (or a vector, or weights), and a function of the masks stands or is planned beside it |
| C | several operands, tier 2 and up: takes the masks |
| D | several operands, tier 0 or 1, and no function of the masks the caller has to call |
| other | none of these; section 1e says why |

Not counted: plumbing (`data`, `to_jax`, `copy`, widths, ranks), conversions, constructors (but `unit` is in D, for its index), save
and load, tier 2 functions of one operand, and functions of masks alone. A method of a shared base class is counted once, as in
`A2_placement.md`; a geometry's three overloads are one method.

## 1. Kinds B, D and other, tiers 0 and 1

### 1a. Kind D, the frontend methods (43)

| Family | Methods | Operands | Shared edges | Ragged, edges differ | Bundled today, edges differ | Bare, edges differ | Shown |
|---|---|---|---|---|---|---|---|
| T3 | `inner` | `x`, `y` | modes always; a boundary leg if it is `'open'`; no leg if closed by ones or a matrix; stack `C` | refuses, by sizes: "contracts the left legs of x and y, so they need one size" | refuses: modes "disagree on N[2]"; legs "do not fit: their real slots differ at slots [1]" | computes the sum over the slots real in both: section 2, rows 1 to 4 | run |
| T3 | `allclose` | `x`, `y` | the same | refuses | refuses, the same two messages | a verdict; **True** when the slots real in one only hold zeros: section 2, rows 5, 6 | run |
| frames | `UT3Frame.allclose` | two frames | every edge: mode, down, up, left, right | refuses ("disagree on nD[0]") | refuses ("disagree on the mask mnD[0]") | `False` for frames of other ranks | run |
| base points | `UT3BasePoint.allclose` | two points | as frames | refuses | refuses, the same | as frames, `False` | read |
| tangents, cotangents | `+`, `-`, `stack_tangents`, `UT3Tangent.coordinate_dot`, `UT3Cotangent.coordinate_dot` | two vectors, each with its frame | every edge of the frame | refuses, from shapes, also in unsafe mode | refuses, from the masks, also in unsafe mode | safe mode: refuses, by the numbers of the two frames ("at different frames"). Unsafe mode and a jax trace: computes. dot -2.79 with `abs(u)*abs(v)` = 33.9; `+` a tangent of norm 8.40 where the two tensors add to 8.34 | run |
| tangents, cotangents | `unit` | a frame, an index | the slot named by the index | refuses (`IndexError`) | refuses ("is in the padding") | a vector of coordinate norm 1 whose tensor is 0 (a rank slot), or is 1 outside the real box (a mode slot) | run |
| corewise vectors | `+`, `-`, `allclose`, `UT3CorewiseTangent.coordinate_dot`, `UT3CorewiseCotangent.pair`, `COREWISE.inner` | two vectors at one point | every edge of the point | refuses ("disagree on n[0]") | refuses ("disagree on the mask mn[0]") | computes: `+` a vector outside the point's slots (norm 19.2, one summand 8.2); dot over the slots real in both | run |
| sampling | `apply`, `probe`, their `_corewise_transpose`, `_corewise_tangent`, `_corewise_hessian` (8); `UT3Tangent.apply`, `probe`; `UT3Frame.apply_transpose`, `probe_transpose` | T3, frame or tangent; `ww`; for a probe transpose or Hessian `c` | modes | refuses ("disagree on N[2]") | refuses: `ww.mode_sizes` against `shape` | a sample too long is cut, one too short is extended by zeros: section 2, row 7 | run (`apply`); the rest read |
| sampling | `entries`, its three corewise derivatives; `UT3Tangent.entries`; `UT3Frame.entries_transpose` | T3, frame or tangent; `index` | modes | refuses (`IndexError`) | refuses (`IndexError`, `uniform_index`) | 0 for an index past the real size; 0 for a negative one: section 2, rows 8, 9 | run |
| sampling (in the rows above) | the 3 `_corewise_tangent` and 3 `_corewise_hessian` | also a direction | every edge of the point | refuses | refuses ("disagree on the mask mn[0]") | section 2, rows 10, 11 | run (`apply`) |
| sampling | `unscale_modes` | T3; `scales` | modes | refuses | refuses ("data of other widths are not data of this tensor") | scales too short: the slices past them become 0 (relative error 0.24) | run |
| weights | `UT3Weights.allclose`, `UT3FrameWeights.allclose` | two sets of weights | every edge they weight | refuses | refuses | a verdict (as `UT3Frame.allclose`) | read |
| weights | `ut3_absorb_weights`, `ut3_weighted_norm` | T3; weights | Tucker and TT edges, legs included | refuses ("disagree on n[0]") | refuses ("disagree on the mask mn[0]") | the T3 cut to the weights' slots: norm 52.9, with weights on every real slot 520 | run |
| weights | `ut3_weighted_inner` | two T3s, two sets of weights | modes; each T3 with its weights | refuses | refuses | both effects | read |
| weights | `absorb_weights`, `weighted_norm`, `weighted_inner` | tangents; frame weights; for the last a second tangent | the frame's four edges | refuses | refuses ("disagree on the mask mnD[0]") | cut to the weights' slots: 42.6 against 90.1 | run (norm) |

### 1b. Kind D, the public backend functions (34)

None has a function of the masks beside it, but for the checks `ut3_require_same_slots` and `uniform_index`, which the caller has to
know of.

| Family | Functions | State now | The frontend method that shows the trap |
|---|---|---|---|
| T3 | `ut3_inner`, `ut3_inner_product` | bare (3e); the comparison is in the private `_masked_to_meet`, which the frontend calls | `inner` |
| T3 | `ut3_inner_product_corewise_transpose`, `ut3_precompute_inner_product_sweep`, `ut3_inner_product_corewise_hessian_from_sweep`, `ut3_inner_product_corewise_hessian` | bundled until 3f; modes and open legs compared | none; the ragged twins refuse |
| tangents, corewise vectors | `utv_corewise_inner` | takes **one** set of masks for both operands: vectors of other slots are masked to it, silently, today | `coordinate_dot`, `pair` |
| tangents | `utv_stack_tangent_stack` | bare since before the unit; compares nothing | `stack_tangents` |
| sampling | the 12 `ut3_` functions `ut3_entries`, `ut3_apply`, `ut3_probe` and their `_corewise_transpose`, `_corewise_tangent`, `_corewise_hessian`; the 6 `utv_` ones; `ut3_unscale_modes`; the engine `sampling_variables` | bare (3b, 3c) | the methods of the same names |
| weights | `ut3_absorb_weights`, `ut3_weighted_norm`, `ut3_weighted_inner`, `ufv_absorb_weights`, `ufv_weighted_norm`, `ufv_weighted_inner` | bundled; they stay so until step 7 | the methods of the same names |

`allclose` of T3s has no public backend function (`_ut3_difference_norm` is private).

### 1c. Kind B, the frontend methods (21)

"Mask half compares" = the comparison of shared edges made by the function of the masks, today.

| Family | Methods | Shared edges | Function of the masks | Mask half compares | Ragged, edges differ | Bundled, edges differ | Cores half alone, edges differ | Shown |
|---|---|---|---|---|---|---|---|---|
| T3 | `concatenate` | the seam; stack | `ut3_concatenate_masks` | yes | refuses, by size | refuses ("at bond 2 ... do not fit") | a chain; section 2, row 12 | run |
| T3 | `direct_sum` | modes; stack | `ut3_direct_sum_masks` | yes (`shape`) | refuses | refuses | the sum of the two tensors extended by zeros | run |
| T3 | `stack` | modes (ranks may differ) | `ut3_stack_masks` | yes (`shape`) | refuses, also for ranks | refuses for modes | a stack of the tensors extended by zeros | run |
| T3 | `corewise_equal` | every edge | the comparison of the two masks | yes, it is the comparison | `False` | `False` | `True` if the arrays agree | run, but for the last |
| T3 | `pushforward`, `pushforward_on_point_legs` | every edge of the point, with the direction | planned (3g), from the point's masks | **no**: it is not given the direction's masks | refuses | refuses ("a vector at a point of other ranks") | as the corewise tangents, section 2, row 10 | refusal run; rest read |
| frames | `UT3Frame.concatenate` | the seam, left and right masks | planned (3h) | yes today (`_join_bond_masks`) | refuses, by size | refuses | cores joined at other slots | refusal run; rest read |
| frames | `UT3Frame.stack` | modes | planned (3h) | yes today (`shape`) | refuses | refuses | as `stack` | refusal run; rest read |
| base points | `concatenate`, `stack` | as frames | as frames | as frames | refuses | refuses | as frames | read |
| tangents, cotangents | `concatenate`, `stack_frame` | the seam; modes, stack `K` | as frames | as frames | refuses | refuses | as frames | `stack_frame` run |
| corewise vectors | `stack` | modes | `ut3_stack_masks` on the points' masks | `shape` only; **other ranks are stacked without a word today** | refuses | computes for other ranks, refuses other modes | as `stack` | run |
| corewise vectors | `COREWISE.retract` | every edge of the point, with the vector | `ut3_corewise_add_masks(masks, K)` | **no**: it is not given the vector's masks | refuses | refuses ("disagree on the mask mn[0]") | section 2, row 13 | run |
| weights | `concatenate`, `kronecker` of `UT3Weights` and `UT3FrameWeights`; `UT3Weights.stack` | stack only | in the same function today | nothing to compare | `stack` refuses other ranks; the rest compute | computes | right | `concatenate`, `stack` run |
| weights | `corewise_equal` of both | every edge | the comparison of the two masks | yes | `False` (read) | `False` | as `corewise_equal` | read |

### 1d. Kind B, the public backend functions (15)

| Family | Cores half | Mask half |
|---|---|---|
| T3 (5) | `ut3_concatenate`, `ut3_direct_sum`, `ut3_stack`; `ut3_pushforward`, `ut3_pushforward_on_point_legs` | the first three exist; the last two in 3g, without the direction's masks |
| frames (3) | `ufv_concatenate`, `ufv_stack`, `ufv_stack_axes` | in 3h; one bundled function today |
| tangents and base points (2) | `utv_concatenate`, `utv_stack_frame_stack` | in 3h |
| corewise vectors (1) | `ut3_corewise_add` | `ut3_corewise_add_masks`, without the vector's masks |
| weights (4) | `ut3_concatenate_weights`, `ut3_kronecker_weights`, `ufv_concatenate_weights`, `ufv_kronecker_weights` | step 7; nothing to compare |

### 1e. Other (3 frontend, 13 backend)

| Functions | Why |
|---|---|
| `pushforward_boundaries`; `ut3_pushforward_boundaries` | closing vectors and widths; the direction gives the stack `K` only |
| `PackedVectors.allclose`, `corewise_equal` | each operand carries its own `mode_sizes`, so the comparison is made, and stays |
| `ufv_centers_consistency_residual`, `ufv_point_cores`, `utv_to_ut3`, `utv_to_ut3_on_point_legs`, `utv_to_ut3_boundaries`, `utv_squash_tails`, `utv_segment`, `utv_unstack_tangent_stack`, `utv_unstack_frame_stack` | a frame and its coordinates or centers: one object in two arguments. Coordinates never had masks of their own, so coordinates of another frame at the same widths pass today, in the backend and in `UT3Tangent(frame, coordinates)` and `UT3BasePoint(frame, centers)` (run; ragged refuses by shape). For a base point the consistency residual shows it: 1.35 against 1e-14 |
| `ut3_zipper_boundary` | takes widths, no second operand; an open leg needs one width |
| `ut3_require_same_slots`, `uniform_index` | they are the checks |

## 2. The silent answers, with numbers

Every row is run. "Today" is the bundled frontend.

| # | Bare call | Real slots | Bare gives | Ragged on the same cores | Today |
|---|---|---|---|---|---|
| 1 | `inner(x, y, 'open', 'ones')` | left legs `1010`, `1110` (sizes 2, 3) | 216.6 | refuses | refuses |
| 2 | the same | `1010`, `1100` (sizes 2, 2) | -74.8 | -25.9 (pairs by order) | refuses |
| 3 | the same | `1010`, `0101` (no slot in common) | 0.0 | -309.2 | refuses |
| 4 | `inner(x, y)`, closed | shapes `(5,6,7)`, `(5,6,4)` | 96.02, the inner product of `y` with the corner of `x` | refuses | refuses |
| 5 | `allclose` | shapes `(5,6,6)`, `(5,6,7)`; `y` is `x` with a zero slice | `True` (difference 2e-14, norm 14.9) | refuses | refuses |
| 6 | `allclose(..., 'open')` | legs `1010`, `1110`; the third slot holds zeros | difference 1e-13 | refuses | refuses |
| 7 | `apply(ww)`, T3 of shape `(5,6,4)` | `ww` packed from sizes `(5,6,7)`; from `(5,6,3)` | the value at the vectors cut to 4; at the vectors extended by a zero | refuses both | refuses both |
| 8 | `entries`, index 5 in a mode of size 4 | past the real size, below `N = 7` | 0.0 | refuses | refuses |
| 9 | `entries`, index -1 | read from `N`, not from 4 | 0.0 | -1.640, the last entry | -1.640 |
| 10 | `apply_corewise_tangent`, a direction masked by other masks than the point's | more slots on every edge and on the legs; on interior edges only | relative error 0.092; **exactly 0** | refuses | refuses |
| 11 | `apply_corewise_hessian`, masked on the way out | the same two | 0.38; **exactly 0** | refuses | refuses |
| 12 | cores half of `concatenate`, then `norm` or `to_dense` | seam `1010`, `1100` | 1883, tensor off by 0.74 relative | 2715 | refuses |
| 13 | `ut3_corewise_add(x, p)`, `p` at more interior slots | | norm 1023 | refuses | refuses. With the result masked by the point's masks: 450, the value for `p` cut to the point's slots |

With legs closed by ones and one `shape`, `inner` of two T3s of any two leg masks is the ragged value to 1e-13 (run): nothing meets.
In rows 10 and 11, "interior only" is exact at the masked point because a new row of one core meets zeros of the next; it is not a claim
for a point that has numbers there.

## 3. Kind A

51 frontend methods, 27 backend functions. For most, forgetting to mask is the only risk (unmasked `norm` 91 times too large, `apply`
off by a factor 80, in the example). The exceptions:

| Function | The other risk | Bare | Ragged | Bundled |
|---|---|---|---|---|
| `to_dense(shape=)` | the `shape` of another T3 | a smaller `shape` cuts, a larger one up to `N` shows zeros, no `shape` gives the `N`-box; refused only past `N` (run) | the shape is the cores' | the shape is the object's |
| `has_shared_tucker_factors` (`ut3_sharing_residual`, `ut3_tucker_factors_shared`), `has_shared_tucker_weights` | the modes of a group share a Tucker edge and a mode size **inside one operand** | a residual 0.48 for ranks 3 and 2; **0, "shared"**, if the third row is zero, or if the mode sizes are 5 and 7 and the factor is zero past 5 (run) | refuses ("must have equal Tucker ranks") | refuses ("rank masks must be equal within a sharing group") |
| `to_dense`, `norm`, `squash_tails` of T3s, frames, points and tangents | a closing vector | a vector of the wrong width is refused; numbers at slots that are not real meet zeros (run) | a vector of the wrong size is refused | the same as bare: no loss |
| `T3 of a tangent` closed with `'ones'` | the default closing of the two-block chain is not ones on every slot | another tensor unless the chain is masked by its own masks (0.53 relative, `steps/S3.md`) | another chain (its own block order) | right: the end masks close it |
| `masked` itself, so every function | the mask of another T3 at the same widths | the tensor of the wrong slots: norm 8.0 for 76.2 (run) | cannot happen | cannot happen: they are one object |

`entries` is not here: its index is an operand, so it is in D.

## 4. Kind C

16 frontend methods, 16 backend functions.

| Family | Functions | Has the masks it would compare? |
|---|---|---|
| projection of a T3 | `project_ambient` of `MANIFOLD` and `shared`; `utv_project_ut3_onto_tangent_space` | yes: the frame's and the T3's own; compares modes and both legs today. Lost if the T3 is handed over already masked, with an all-true mask |
| `transport` | of both geometries | needs two: source and target frame. Yes in the plan |
| augmented centers | `at_augmented_frame`; `ufv_augmented_centers` | old and new frame's masks: yes, compared at the legs |
| aligned frame | `ufv_aligned_augmented_frame` (frontend and backend), `utv_align_augmented_frame` | the old frame's: yes. The hint is passed to the caller's `project`; its slots are compared only there |
| retraction | `retract`; `utv_retract` | one mask, the point's. The vector comes as arrays at that frame: a vector of another frame is caught by numbers in safe mode, not by its masks |
| two vectors at one frame | `inner`, `pair`, `UT3Tangent.allclose`, `UT3Cotangent.allclose`, `riesz`, `project_tied` | one mask for both operands (the plan's reading). Same: a second operand at other slots is caught by the same-frame check on numbers, which unsafe mode and a trace skip; today the masks are compared in every mode |
| one vector at its frame | gauge projections and residual, lifts and their factors, the shared-factor functions (backend) | one frame's masks; coordinates and centers have none and never had |
| shared factors | the `shared` geometries' `shared_data` | the companion holds numbers at one point; compared by numbers in safe mode, and by its groups |
| all | all | under `jit` with traced masks no comparison can raise (rule R12), so having the masks is enough only for concrete ones |

## 5. The counts

| Family | Frontend A | B | C | D | other | Backend A | B | C | D | other |
|---|---|---|---|---|---|---|---|---|---|---|
| T3 | 13 | 6 | 0 | 2 | 1 | 13 | 5 | 0 | 6 | 3 |
| frames | 4 | 2 | 0 | 1 | 0 | 6 | 3 | 0 | 0 | 0 |
| base points | 8 | 2 | 1 | 1 | 0 | 1 | 0 | 4 | 0 | 2 |
| tangents, cotangents | 14 | 2 | 4 | 6 | 0 | 3 | 2 | 11 | 2 | 7 |
| manifold geometries | 0 | 0 | 11 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| corewise vectors, `COREWISE` | 8 | 2 | 0 | 6 | 0 | 0 | 1 | 1 | 0 | 0 |
| sampling | 0 | 0 | 0 | 19 | 2 | 1 | 0 | 0 | 20 | 1 |
| weights (experimental) | 4 | 7 | 0 | 8 | 0 | 3 | 4 | 0 | 6 | 0 |
| **all** | **51** | **21** | **16** | **43** | **3** | **27** | **15** | **16** | **34** | **13** |

Kind D of the frontend by what differs silently:

| What the two share | Methods | Count |
|---|---|---|
| modes, and legs when open | `inner`, `allclose` | 2 |
| modes only: a packed array | 12 of sampling, `unscale_modes` | 13 |
| modes only: an index | 6 of sampling | 6 |
| the edges of one frame, numbers compared in safe mode | `+`, `-`, `stack_tangents`, two `coordinate_dot` | 5 |
| the edges of one point, nothing left to compare | the corewise vectors' 6 | 6 |
| edges and their weights | 6 functions of the weights module | 6 |
| every edge, result a verdict | `allclose` of frames, points, two kinds of weights | 4 |
| a slot named by an index | `unit` | 1 |

Six of the sampling methods (tangents and Hessians) also share the edges of the point with a direction. Without weights, 35 of 43.

## 6. The two special cases

### 6a. Pairs that fall on different sides

| One operand | Its sibling | Sides | Relation |
|---|---|---|---|
| `x.norm()` | `x.inner(y)` | A, D | `norm(x)^2 = inner(x, x)`; `norm(use_orthogonalization=False)` calls `ut3_inner_product` |
| `ut3_norm`, `ut3_norm_orthogonalized` | `ut3_inner`, `ut3_inner_product` | A, D | the same in the backend |
| `x.norm()`, `x.to_dense()` | `x.allclose(y)` | A, D | the norm of a difference |
| `x.norm()` | `ut3_weighted_norm(x, w)` | A, D | the second operand is the weights |
| `COREWISE.norm`, `UT3CorewiseTangent.coordinate_norm` | `COREWISE.inner`, `coordinate_dot`, `pair` | A, D | |
| `UT3Tangent.coordinate_norm` | `UT3Tangent.coordinate_dot` | A, D | |
| `s * v`, `-v`, `sum_tangents` | `u + v`, `u - v`, `stack_tangents` | A, D | one vector space's operations; also for corewise vectors |
| `x.sum()` | `x.apply(ww)` | A, D | `sum` is `apply` at vectors of ones |
| `x.to_dense()` | `x.entries(index)`, `probe` | A, D | entries of the same tensor |
| `direct_sum_stack` | `direct_sum`; and `inner` | A, B, D | |
| `corewise_equal` | `allclose` | B, D | two comparisons of the same two objects |
| `COREWISE.retract` (`x + v`) | `u + v` of corewise vectors | B, D | |
| `UT3Cotangent.pair`, `UT3Tangent.allclose` | `UT3Cotangent.coordinate_dot`, `UT3Frame.allclose` | C, D | the first need an orthonormal frame |
| `MANIFOLD.norm` | `MANIFOLD.inner` | not split | both take the mask |

### 6b. The sampling engine

It has taken no masks since piece 3c. The three kinds differ only where the table says so. "Must" = for the answer to be today's.

| Operand | Kind | The caller must, before or after | If not, silently | Bundled frontend |
|---|---|---|---|---|
| cores, frame, coordinates, centers | all | mask, each by its own masks | the value of another tensor: `apply` off by a factor 80 (run) | masks |
| sample `ww` | probe, apply | nothing for its padding: it meets zeros (change 0, run). The mode sizes: compare them | another length is cut or zero-extended (section 2, row 7) | compares `mode_sizes` with `shape` |
| `index` | entries | `uniform_index(index, shape)` | past the real size: 0; negative: read from `N`, 0. At unmasked cores, junk. Past `N`: numpy refuses, jax reads the last column | does it, and refuses; a jax index cannot be refused, but negative ones are right |
| direction (corewise) | all | mask by the **point's** masks | section 2, rows 10, 11 | compares its masks with the point's, then masks |
| `c` of a transpose or Hessian | probe | nothing for its padding, if the result is masked (raw off by 0.45 in the Tucker part, 0 after masking, run). The mode sizes: compare them | cut or zero-extended (the cut run) | compares `mode_sizes` |
| `c` | apply, entries | nothing: no edge | | |
| the result of a transpose or Hessian, `g`, `JtJp`, `Kp` | all | mask **after** | nonzero at slots that are not real: TT part off by 1.5 relative (run); at a frame both parts, 0.41 and 1.28 (run) | masks |
| data `y`, in `f`, `r` and the norms of `y` | probe | mask (by `shape`); compare the mode sizes | junk in the padding counts: `f` 642.5 for 634.0. Data of other sizes: 122448 for 122434 (run) | `local_model` compares the batch's `mode_sizes` with `shape`; `fit_variables` masks |
| `y` | apply, entries | nothing: no edge | | |
| full weight | probe | mask: it is squared before it meets a zero | nothing for moderate numbers when `y` is masked; 1e200 in the padding gives `nan` (run) | masks |
| full weight, block weight | apply, entries; block weight of all | nothing: no mode edge | | |
| closing vectors | all | nothing: one number for each slot, those not real meet zeros (run for `norm`). The width is checked | | the same |
| messages | all | nothing for the numbers. Whether the sending piece's leg has the same real slots: **nobody compares, today either** | the sum over the slots real in both (run: a piece with a leg `1110` into one with `1010`; `concatenate` refuses that pair, ragged refuses the message) | does not refuse |
| held variables | all | nothing. `mu`, `nu` made by a bare call hold ones at the leg slots that are not real (run) | they meet zeros; `JtJp` from them, masked on exit, is today's exactly (`steps/S3.md`) | in the optimization layer only |

`fit_variables`, given raw arrays, cuts a batch of other mode sizes to the point's without a word today (run: the same `f` as the
truncated batch); the refusal is in the frontend, where the `PackedVectors` carry their sizes. The plan relaxes that check, since a chain
has no `shape` to compare with.

## 7. Where the line fits badly

| # | Case | Facts |
|---|---|---|
| 1 | **Kind B has the trap after all, whenever the next step is bare too.** | The line says the caller must call the mask half to get the result's masks. But `u.masked(m1).concatenate(v.masked(m2)).norm()` needs no masks: the result is already zero outside. Only a conversion, a change of rank or tier 2 needs them. Section 2, row 12: 1883 for 2715, no error. The same for `direct_sum(...).to_dense()` and `stack(...).apply(ww)`. |
| 2 | Two mask halves do not see the second operand | `ut3_corewise_add_masks` and the planned half of `pushforward` are functions of the point's masks. Calling both halves does not compare a direction with its point. |
| 3 | Kind D is harmless when the legs are closed and `shape` is one | then nothing is shared but the modes; `inner` is right for any two sets of ranks. The trap needs two mode sizes at one width `N`, or an open leg. |
| 4 | Kind D is partly harmless for directions | a first or second derivative at a masked point ignores a direction's extra interior slots exactly; only the legs matter (section 2, rows 10, 11). |
| 5 | Kind D is caught by numbers for tangents | in safe mode the same-frame check refuses. What is lost is the refusal in unsafe mode and under a trace, where the ragged layer still refuses by shape. |
| 6 | Closing vectors and messages | they share an edge with the T3 but have no mask, so by the brief's words they are operands and by rule R9 there is nothing to compare. I counted functions with closing vectors only as A. A message comes from another chain, whose leg had a mask; that comparison is missing today. |
| 7 | Kind A has a trap when two edges of one operand meet | a sharing group (section 3): the test of ties can answer "shared" where every other layer refuses. |
| 8 | "Mask zero-extends" makes some answers defensible | on modes the bare answer is the right one for the tensors extended by zeros (section 2, rows 4, 5, 7), which is what sentence 3 of the statement says a masked T3 is. On legs too, but the ragged layer pairs by order, so rows 2 and 3 differ from it even where the sizes agree. |
| 9 | A verdict | `allclose` that answers `False` where today refuses misleads little; `True` can happen only when the extra slots hold zeros. I counted all of them in D. |
| 10 | Not a chain and not a value | `stack_tangents`, `u + v`, `ut3_absorb_weights` return an object of the same slots as an operand. There is no mask half to call, so I put them in D, though they return no value. |
| 11 | One object in two arguments | a frame and its coordinates (section 1e). The raw backend and the constructors do not compare them today, so unbundling loses nothing; the ragged layer refuses by shape. |
| 12 | Having the masks is not comparing them | `utv_corewise_inner` takes one set for two operands and masks both to it. Kind C with "one mask for both operands" is in the same position (section 4). |
