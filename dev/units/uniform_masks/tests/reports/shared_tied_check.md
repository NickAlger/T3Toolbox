# Shared factors, one: a check of the tests

Checked: `tests/uniform/test_shared_tied.py` (frontend, 38 tests, 2 of them expected failures) and `tests/uniform/test_backend_shared_tied.py` (backend, 19, 4 expected failures).

- 44 faults were planted, chosen before the tests were read. The frontend file sees 30, the backend file 22. **Five are seen by neither.**
- **The points "where a factor is badly determined" do not test the clip they are there for** (mark C1). The clip is seen by other cases, through their padding, at all seven seeds tried.
- I found no error of the library beyond the writer's two findings.
- On the unchanged library both files pass, at their own seeds and at 10 others.

`M_g` is the matrices `S[i]` of a group on top of each other, as in the test files.

## 1. The faults

Each is an edit of a copy of `t3toolbox/`. For each I checked with an input of my own that it changes a result or a refusal on a valid input. That the copy is what was imported was checked in every run.

Where: S `backend/algebra/sharing.py`; M `uniform/manifold.py`; T `uniform/tucker_tensor_train.py`.

| Fault | What is wrong | Where | Frontend file | Backend file |
|---|---|---|---|---|
| `res_first_two` | residual: of a group of three modes, the third is not looked at | S | seen | seen |
| `res_consecutive` | residual: each factor compared with the one before it, not with the first | S | not seen | seen |
| `res_mode_padding` | residual: what is stored past the mode sizes counts | S | seen | seen |
| `res_last_group` | residual: only the last group counts | S | seen | seen |
| `res_scale_of_stack` | residual: relative to the largest factor of the stack, not the element's own | S | not seen | seen |
| `res_zero_factor` | residual: 0, not infinite, where only the first factor is zero | S | not seen | seen |
| `res_no_groups_shape` | residual: with nothing shared the stack is lost from the shape | S | not seen | seen |
| `shared_whole_stack` | `ut3_tucker_factors_shared`: one answer for the whole stack | S | seen | seen |
| `tie_last_drift` | tie: wrong mean for three modes or more | S | seen | seen |
| `tie_no_mask_check` | tie: groups with different real slots accepted | S | not seen | seen |
| `masks_counts_only` | mask check: compares ranks, not slots | S | seen | seen |
| `masks_first_element` | mask check: first stack element only | S | seen | seen |
| `masks_second_mode` | mask check: the third mode of a group is not looked at | S | **not seen** | **not seen** |
| `masks_first_group` | mask check: only the first group is looked at | S | **not seen** | **not seen** |
| `comp_centers_unmasked` | companion: centers not masked | S | seen | seen |
| `comp_frame_unmasked` | companion: frame not masked | S | seen | seen |
| `comp_no_mask_check` | `ufv_shared_frame_data`: groups with different real slots accepted | S | not seen | seen |
| `centers_no_down` | `ufv_companion_centers`: down slots not masked, so a right companion is refused | S | seen | seen |
| `proj_adjacent` | projection: the modes of a group taken to be neighbours | S | seen | seen |
| `proj_no_clip` | projection: singular values at rounding level are not clipped | S | seen | seen |
| `proj_coarse_clip` | projection: default clip 1e-6 of the largest singular value | S | **not seen** | **not seen** |
| `proj_absolute_clip` | projection: default clip 1e-12, not relative | S | **not seen** | **not seen** |
| `tied_res_den_unmasked` | tied residual: norm of `V` taken with its padding | S | not seen | seen |
| `tied_res_zero_vector` | tied residual: nan for a zero vector | S | not seen | seen |
| `tied_res_with_tt` | tied residual: relative to `(V, H)`, not to `V` | S | not seen | seen |
| `groups_sorted` | groups in the order of their labels | S | seen | not seen |
| `sizes_first_two` | mode sizes: the third mode of a group is not looked at | S | seen | not seen |
| `eq_any_shared` | `==`: the base geometry does not count | M | seen | not its subject |
| `hash_labels` | `hash` by the labels | M | seen | not its subject |
| `labels_unchecked` | labels without a hash are accepted | M | seen | not its subject |
| `groups_nontrivial` | `groups` is `()` where every mode is alone | M | **not seen** | not its subject |
| `base_first_factor` | tie: the first factor, not the mean | S | seen | seen |
| `comp_groups_unchecked` | companion of other groups accepted in unsafe mode | M | seen | not its subject |
| `comp_first_element` | companion of another point: first stack element only | M | seen | not its subject |
| `riesz_oblique` | `riesz`: the covector gauged as a vector | M | seen | not its subject |
| `project_orthogonal_gauge` | `project_tied`: the vector gauged orthogonally, which changes it | M | seen | not its subject |
| `inner_one_gauged` | `inner`: only one vector gauged | M | seen | not its subject |
| `norm_not_gauged` | `norm`: not gauged | M | seen | not its subject |
| `riesz_untied_point` | `riesz`: down cores that are not tied accepted | M | seen | not its subject |
| `project_untied_point` | `project_tied`: the same | M | seen | not its subject |
| `riesz_other_frame` | `riesz`: covector at another frame accepted | M | seen | not its subject |
| `companion_any_frame` | `shared_frame_data`: any frame accepted | M | seen | not its subject |
| `rtol_zero` | `has_shared_tucker_factors`: `rtol=0` read as the default | T | seen | not its subject |
| `reshare_corewise` | `shared`: a shared `COREWISE` can be shared again | M | seen | not its subject |

### The five that no test saw

They stay unseen at three more seeds. The lines run with the frontend file's own helpers (`t` is that file, `ref` the reference module).

```python
rng = np.random.default_rng(0)
def one_mask_rolled(sharing, shape, i):              # equal masks in each group, but for mode i
    x, m = ref.random_t3(rng, shape, junk=1.0, tucker_ranks=2)
    m = ref.tied(x, m, sharing)[1]
    mn = m.tucker_edge_mask.copy(); mn[i] = np.roll(mn[i], 1)
    return ut3.has_shared_tucker_factors(x, ut3.UT3Masks(mn, m.tt_edge_mask), sharing)

one_mask_rolled((0, 0, 0), (4, 4, 4), 2)             # right: ValueError      masks_second_mode: False
one_mask_rolled((0, 1, 0, 1), (4, 5, 4, 5), 3)       # right: ValueError      masks_first_group: False
ut3.shared(ut3.MANIFOLD, (0, 1, 2)).groups((4, 5, 6))   # right: ((0,), (1,), (2,))      groups_nontrivial: ()

p, masks = t.random_point(rng, (5, 4, 5), (0, 1, 0), t.RANKS[0])
v, geom = ref.random_tangent(rng, p.frame, masks), ut3.shared(ut3.MANIFOLD, (0, 1, 0))
def norm_of_projection(change):                      # the norm of the tensor, after a change of the TT centers of p
    H = p.centers[1].copy(); change(H)
    w = geom.project_tied(t.POINT(p.frame, (p.centers[0], H)), v, masks)
    return np.linalg.norm(ref.dense_tangent_element(w, masks, (), 'open', 'open'))

def tiny(H): H *= 1e-13
def small(H):                                        # one column of M_g times 1e-7
    for i in (0, 2): H[i][:, np.flatnonzero(masks.down_mask[i])[2]] *= 1e-7
```

| Change of the centers | Right | `proj_absolute_clip` | `proj_coarse_clip` |
|---|---|---|---|
| none | 10.336141 | 10.336141 | 10.336141 |
| `tiny` | 10.336141 | **9.832889** | 10.336141 |
| `small` | 10.336141 | 10.336141 | **10.072114** |

Neither change alters the range of `M_g`, so the projection stays the same. The case `small` covers both faults if the two centers are also scaled by 1e-7 as a whole.

What would close them: a misfit of the masks at the last mode of `(0, 1, 0, 1, 0)` and at mode 3, in the refusals; one line in `TestGroups`; one case of a point with a small singular value.

## 2. The reading

`w` is the result, `P` the projection of a group's stacked `V[i]` onto the range of `M_g`, `B[i]` a Tucker factor. The marks are explained below the tables.

### Frontend

| Test | Its claim in one line | Marks |
|---|---|---|
| `HasShared.test_each_factor_of_each_group` | true where all `B[i]` of each group are equal at the real slots; a factor `1 + 1e-4` at one mode of one element makes that element false | |
| `HasShared.test_rtol` | true iff the relative residual is at most `rtol`; default 1e-9 in both modes, or that of `safety.safe`; scaling all `B` changes nothing | A1, B1 |
| `HasShared.test_without_masks_every_slot_is_real` | with `None` every stored slot counts, but not what is past the mode sizes | |
| `HasShared.test_nothing_shared` | all labels different: true | |
| `HasShared.test_refuses_groups_that_cannot_share` | mode sizes or real slots that differ in a group, or too few labels: `ValueError` | G1 |
| `HasShared.test_nan` (xfail) | a nan in the first factor: false | |
| `HasShared.test_very_small` (xfail) | `B[2] = 2 B[0]` at size 1e-200: false | B3 |
| `SharingLabels.test_equal_by_the_grouping` | geometries are equal, with equal hash, iff the partitions are | |
| `SharingLabels.test_the_base_counts` | the two bases, and a base and its shared form, are different | |
| `Shared.test_gives_the_geometry_of_the_base` | the class follows the base; labels are kept as a tuple | |
| `Shared.test_refuses` | shared twice, or labels without a hash: `ValueError`; not a geometry: `TypeError` | |
| `Repr.test_is_the_call_that_makes_it` | `eval(repr(g)) == g`, with the labels as given | |
| `Groups.test_definition` | the partition by label, ordered by first mode | G2 |
| `Groups.test_refuses_a_shape_that_does_not_fit` | sizes that differ at the third mode of a group, or a wrong length: `ValueError` | |
| `BasePoint.test_definition` | the point has an orthonormal frame, tied `D`, the legs of `x`, and each of its `2d` centers gives the tensor of the means | A2 |
| `BasePoint.test_a_tied_t3_stays_as_it_is` | if `x` is tied, the point's tensor is that of `x` | F1 |
| `BasePoint.test_without_masks_every_slot_is_real` | the definition, with `None` | |
| `BasePoint.test_refuses_groups_that_cannot_share` | as for `HasShared` | G1 |
| `SharedFrameData.test_spectra` | `svd_s` is the singular values of the unfoldings of a group side by side | |
| `SharedFrameData.test_without_masks_every_slot_is_real` | the same, with `None` | |
| `SharedFrameData.test_refuses` | any one core not orthonormal in one element: `ValueError` in safe mode; real slots of `D` that differ: in every mode | |
| `ProjectTied.test_definition` | `w` is gauged and tied, and `v - w` is orthogonal to the tied vectors | B4, D1, G3, G4 |
| `ProjectTied.test_the_tied_vectors_are_the_derivatives_of_tied_t3s` | `v - w` is orthogonal to the derivative of the tensor along a tied change of the cores | D2 |
| `ProjectTied.test_a_point_where_a_factor_is_badly_determined` | the definition where `M_g` has rank 2 of 3, or 0 | C1 |
| `ProjectTied.test_without_masks_every_slot_is_real` | the definition, with `None` | |
| `Riesz.test_definition` | `w` is gauged and tied, and `<w, u> = g(u)` for tied `u` | B4, D1 |
| `Riesz.test_without_masks_every_slot_is_real` | the same, with `None` | |
| `Refuse.test_a_frame_that_is_not_orthonormal` | one core not orthonormal in one element: refused in safe mode, computed in unsafe | E1 |
| `Refuse.test_down_cores_that_are_not_tied` | `D[2] = -D[0]` in one element: the same | |
| `Refuse.test_a_vector_at_another_frame` | `v` at a frame with one `U` negated: the same | |
| `Refuse.test_the_companion_of_another_point` | centers that differ in one element: the same | |
| `Refuse.test_the_companion_of_another_geometry` | a companion of other groups, another stack or the other layer: refused in every mode | |
| `Refuse.test_groups_that_cannot_share` | real slots or mode sizes that differ in a group: refused in every mode | C2, E2 |
| `Refuse.test_masks_left_out_or_that_do_not_fit` | masks missing, or one of the four too narrow: refused in every mode | |
| `InnerAndNorm.test_inner` | `inner(u, v)` is the dot of the dense tensors | F2 |
| `InnerAndNorm.test_norm` | `norm(v)` is the norm of the dense tensor | |
| `InnerAndNorm.test_without_masks_every_slot_is_real` | both, with `None` | |
| `InnerAndNorm.test_refuse_a_wrong_frame` | a frame not orthonormal, or two frames: refused in safe mode | |

### Backend

| Test | Its claim in one line | Marks |
|---|---|---|
| `Tie.test_definition` | each `B[i]` becomes the mean over its group; the TT cores stay | |
| `Tie.test_a_mode_alone_keeps_its_factor` | `B[i]` stays where `i` is alone | |
| `Tie.test_refuses_groups_that_cannot_share` | as in the frontend | G1 |
| `Residual.test_definition` | the largest of `norm(B[i] - B[first]) / norm(B[first])`, for each element | |
| `Residual.test_each_mode_counts` | one factor `1 + t` gives `t`, or `t / (1 + t)` at a first mode | |
| `Residual.test_zero` | 0 for tied, all zero, or nothing shared; infinite if only the first factor is zero | A3 |
| `Residual.test_refuses_groups_that_cannot_share` | as above | G1 |
| `Residual.test_nan` (xfail) | a nan does not give 0 | |
| `Residual.test_very_small` (xfail) | `B[2] = 2 B[0]` at size 1e-200 gives 1 | B3 |
| `FactorsShared.test_definition` | residual at most `rtol`, default 1e-9 | B1 |
| `FactorsShared.test_refuses_groups_that_cannot_share` | as above | G1 |
| `SharedFrameData.test_definition` | `U diag(s) Vt = M_g` at the real rows and columns, with orthonormal factors | |
| `SharedFrameData.test_refuses_groups_that_cannot_share` | real slots of `D` that differ: `ValueError` | G1 |
| `CompanionCenters.test_definition` | the TT centers of each group; the same for any padding, and the same as in the companion | B2 |
| `Share.test_definition` | the stacked `V[i]` become `P V`; the rest stays | C1 |
| `TiedResidual.test_definition` | `norm(P V - V) / norm(V)` over all modes | C1 |
| `TiedResidual.test_zero` | `V = 0` gives 0 | |
| `TiedResidual.test_very_large_and_very_small` (xfail) | the residual of `s v` is that of `v`, `s = 1e200, 1e-200` | B3 |
| `TiedResidual.test_nan` (xfail) | a nan does not give 0 | |

### The marks

**A. Several claims (3).**
- A1. `test_rtol` holds four: the default, the ambient tolerance, zero is not the default, and relative to the size.
- A2. `assert_definition` of the point: four properties. Together they are what a point is, so I would leave it.
- A3. `test_zero`: four inputs with one idea. It reads well.

**B. A correct implementation could fail (8).**
- B1 (2 tests). With `rtol=0.0` equal factors must give a residual of exactly 0. A residual that rounds once more (`B[i] * (1 / 3) * 3 - B[first]`) fails both tests and is right to 1e-16. That unequal factors are refused at `rtol=0.0` shows the point alone; the `True` can go.
- B2. `CompanionCenters` compares padding. The function's purpose is to be compared, and its docstring says so, which is a defence. But an implementation that leaves other finite numbers there, and a check that compares real slots only, would be right and fail.
- B3 (3 tests, all xfail). Sizes 1e-200 and 1e200. `np.linalg.norm` also gives 0 and inf there, so this asks more than the definition written in numpy. Whether it is wanted is a decision; the writer reports it as one with older findings. `test_very_large_and_very_small` also takes its expected value from the function itself.
- B4 (2 tests). `assertIs(w.frame, p.frame)`. An equal copy of the frame would be right too.

**C. An input that cannot show the mistake (4).**
- C1 (3 tests). For `M_g` of rank 2 or 0 the centers are set to zero in whole down slots, so the lost singular value comes out as an exact 0. The danger is a value at rounding level that is divided by. With the clip removed (`proj_no_clip`) none of these cases fails, at their own seeds and at six others. The fault is seen only because padding happens to give such a value in some ordinary cases. A lost direction that is no slot does show it: with a unit vector `z` and `H[:, s] -= einsum('asb,s,t->atb', H[:, s], z, z)`, `s` the real slots, the library passes at three seeds and `proj_no_clip` fails at all three.
- C2. `test_groups_that_cannot_share`, second half: modes 0 and 1 differ in size, and also in their real slots. With the check of the sizes removed, the test stays green. With equal down masks in modes 0 and 1 it would be wrong in one respect only.

**D. Proved in the test (3).**
- D1 (2 tests). One random tied `u` is enough, and gauged `u` are enough. Both arguments hold. The second stands only in the writer's report; the docstring of `random_tied` states it without the reason.
- D2. What is checked holds, but it is half of the title. It shows that every derivative is orthogonal to `v - w`, so the derivatives lie in the tied vectors. That each tied vector is a derivative is not checked. The module docstring says that it is.

**E. Helpers to study (2).**
- E1. `members()` yields a lambda with five defaults, one of them the vector's frame, and a starred `masks`. Seven tests depend on it. Two plain calls in each would be longer and need no study.
- E2. `test_groups_that_cannot_share` replaces `self.geometry` inside the loop, which `members()` reads later, and puts it back.

`random_tied` takes a while too, but it is the definition. `every_slot` is not used.

**F. Claimed twice (2).**
- F1. `test_a_tied_t3_stays_as_it_is` is `test_definition` with equal factors. No fault was seen by it, alone or with others.
- F2. In `test_inner` the case "one of them tied" is an instance of "any".

**G. Expected and not found (4).**
- G1. Real slots that differ at the third mode of a group, or in the second group. Every refusal has one group of two modes. Two of the unseen faults.
- G2. `groups` where every mode is alone. One unseen fault.
- G3. A point whose `M_g` has a small but real singular value, or is small as a whole. Two unseen faults.
- G4. Edges: one mode; every mode shared; a shared Tucker edge of rank zero. I ran `project_tied` on each and the library is right.

### Counts

| | A | B | C | D | E | F | G |
|---|---|---|---|---|---|---|---|
| Marks, one for each test concerned; G by claim | 3 | 8 | 4 | 3 | 2 | 2 | 4 |

| File | Lines of tests | Lines of helpers | Lines in all |
|---|---|---|---|
| frontend | 319 | 172 | 649 |
| backend | 163 | 85 | 352 |

`RANKS`, `FIVE`, `random_point` and `points` stand in both files, nearly alike. The writer suggests a point with tied down cores and a tied vector for the reference module; I agree.
