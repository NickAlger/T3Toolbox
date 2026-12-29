# Check of the tests of the point of a T3

Tests: `tests/uniform/test_base_point.py` (frontend, 13) and `tests/uniform/test_backend_base_point.py` (backend, 11). Both pass, also at 30 other seeds.

**In short.** 39 faults were planted before the test files were opened; 37 are seen, and the two that are not are in the frontend: a cap given for each stack
element (f38), and `MANIFOLD.base_point` of an `x` that is already left-orthogonal (f36). All 24 faults in the backend functions are seen by the backend file.
Five more were planted after the reading, to confirm gaps seen there; three of those are not seen. No function was found wrong.

## 1. The faults

Each is one small edit in its own copy of the package, checked to change a result or a refusal on a valid input, against a probe written from the mathematics
that the unchanged library passes in full. The edits are in `scratch/c58_check/_tools/plant.py`, the probe beside it. Every fault was also run at four other
seeds: each file sees the same faults there. Two candidates were dropped, because they changed no result: a plain SVD in the down step, and the stored width in
place of the mode size in that step's row mask.

`conv` = `ut3_orthogonal_representations`, `fv` = `t3_orthogonal_representations`, which it calls. "yes" is followed by the test where only one test method sees it.

| | What | Where | Frontend file | Backend file |
|---|---|---|---|---|
| f01 | masks not applied when `already_left_orthogonal` | conv | yes: `already_left_orthogonal` | yes: `already_left_orthogonal` |
| f02 | the padding past a mode's size is read | conv | yes | yes |
| f03 | the left leg's mask returned as a prefix | conv | yes | yes |
| f04 | the right leg's mask returned as a prefix | conv | yes | yes |
| f05 | `left_mask[d]` is the leg of `x` | conv | yes | yes |
| f06 | ranks: the largest over the stack, for every element | conv | yes | yes |
| f07 | ranks from the stored mode width `N`, not from `shape` | conv | yes | yes |
| f08 | rank 0 becomes 1 | conv | **no** | yes |
| f09 | up rank without the cap `rL rR` | conv | yes | yes |
| f10 | real slots not moved first when `already_left_orthogonal` | conv | yes: `already_left_orthogonal` | yes: `already_left_orthogonal` |
| f11 | real slots moved first on the legs too | `_real_slots_first` | yes | yes: `already_left_orthogonal` |
| f12 | `Vc` without its singular values when `already_left_orthogonal` | conv | yes | yes: `already_left_orthogonal` |
| f13 | `Hc[j]`, `j < d-1`, is `L[j]` with two stack axes | conv | yes | yes |
| f14 | one mode: `Hc` is `L` | conv | yes | yes |
| f15 | end core: the size-one formula for all if any element has a leg of one | `_end_core` | yes | yes |
| f16 | end core of the zero tensor is zero | `_end_core` | yes | yes: `cores_without_the_rank_...` |
| f17 | one mode: `R[0]` not orthonormalized | fv | yes | yes |
| f18 | plain SVD in the up step | fv | yes | yes: `cores_without_the_rank_...` |
| f20 | right bond padded in front | `ufv_point_cores` | yes | yes: `definition` |
| f21 | one mode: the last core is `L`, not `Hc` | `ufv_point_cores` | yes: `definition` | yes: `definition` |
| f22 | last bond's mask is the left one if `rL = rR` | `ufv_point_cores_masks` | **no** | yes: `definition` |
| f23 | last bond's mask as a prefix | `ufv_point_cores_masks` | yes: `definition` | yes: `definition` |
| f24 | `None` closes the legs to one slot | `orthogonal_representations` | yes | (not its function) |
| f25 | `None` closes the right leg to one slot | `base_point_to_ut3` | yes: `without_masks` | (not its function) |
| f26 | check of left-orthogonality dropped | `orthogonal_representations` | yes: `..._is_checked` | (not its function) |
| f27 | check looks at the first stack element | `safety` | yes: `..._is_checked` | (not its function) |
| f28 | check does not look at the Tucker cores | `ut3_orthogonality_residual` | yes: `..._is_checked` | (not its function) |
| f29 | check looks at the first TT core only | `ut3_orthogonality_residual` | yes: `..._is_checked` | (not its function) |
| f30 | check also runs in unsafe mode | `safety` | yes: `..._is_checked` | (not its function) |
| f31 | the T3-SVD's bases swept again | `t3svd_orthogonal_representations` | yes | (not its function) |
| f32 | `sharing` dropped | `t3svd_orthogonal_representations` | yes: `sharing` | (not its function) |
| f33 | `max_tucker_ranks` dropped | `t3svd_orthogonal_representations` | yes: `one_edge_capped` | (not its function) |
| f34 | `assume_orthogonal` dropped | `t3svd_orthogonal_representations` | yes: `assume_orthogonal` | (not its function) |
| f35 | wide legs closed first | `MANIFOLD.base_point` | yes: `definition` | (not its function) |
| f36 | an `x` already left-orthogonal is passed on without its masks | `MANIFOLD.base_point` | **no** | (not its function) |
| f37 | plain SVD in the left sweep | fv | yes | yes: `cores_without_the_rank_...` |
| f38 | a cap for each stack element: the first element's used for all | `t3svd_orthogonal_representations` | **no** | (not its function) |
| f39 | `right_mask[0]` is the leg of `x` | conv | yes | yes |
| f40 | check reads the padding | `safety` | yes | (not its function) |

Planted after the reading, so not counted above:

| | What | Where | Seen |
|---|---|---|---|
| r01 | check looks at the last stack element only | `safety` | **no** |
| r02 | with a cap, the singular values come back as zeros | `t3svd_orthogonal_representations` | **no** |
| r03 | end core at a leg of size one: squares taken without scaling | `_end_core` | **no** |
| r04 | `rL[d]` is the leg's rank unless the rest has rank 0 | `ranks` | yes, both files |
| r05 | pad-safe SVD: squares taken without scaling | `linalg.pad_safe_svd` | yes, backend: `norms_...` |

### What no test saw

`x, m` are from `random_t3(rng, stack=(2,), tucker_ranks=3, tt_ranks=[2, 4, 4, 3])`. The script is `_tools/unseen.py`.

**f38.** `max_tt_ranks` "one per bond and stack element, `(d+1,)+C`" is a stated form, and no test gives it.

```python
caps = np.array([[9, 9], [3, 1], [2, 3], [9, 9]])
_, masks, _, _ = ut3.t3svd_orthogonal_representations(x, m, max_tt_ranks=caps)
masks.left_ranks.T      # right: [[2, 3, 2, 3], [2, 1, 3, 3]]      f38: [[2, 3, 2, 3], [2, 3, 2, 3]]
```

**f36.** Only cores without any property are given to `base_point`.

```python
y = orthogonal_t3(x, m, 2)
ut3.MANIFOLD.base_point(y, m)      # right: the point               f36: ValueError
```

**r01.** `test_already_left_orthogonal_is_checked` spoils element 1 only.

```python
z = orthogonal_t3(x, m, 2);  z.tucker_supercore[0, 0] *= 1.1        # element 0
ut3.orthogonal_representations(z, m, already_left_orthogonal=True)  # right: ValueError       r01: accepted
```

**r02.** `test_one_edge_capped` throws the singular values away.

```python
_, _, _, ss_tt = ut3.t3svd_orthogonal_representations(x, m, max_tt_ranks=caps)
ss_tt[1][:, 0]          # right: [855.7, 565.5], the largest singular values of bond 1        r02: [0, 0]
```

**r03.** `test_norms_whose_square_...` has legs of ranks 2 and 3, where the end core comes from the SVD. The formula for a leg of size one has its own scaling.

```python
x, m = random_t3(rng, stack=(3,), legs=(1, 1))                      # then G[2] *= 1e-160, 1, 1e160
ut3_orthogonal_representations(...)      # right: L[d-1], R[0] orthonormal      r03: at the huge tensor both are zero, at the tiny one the norm is off by 3e-4
```

## 2. The reading

Marks: **S** several claims, or none that fits a line. **C** a correct implementation could fail it. **I** an input that cannot show what it is there for.
**B** a bound or an identity the test argues for itself. **H** a helper that has to be studied. **T** claimed twice.

"`p` is the point `T`" stands for: `D, U, L, R` orthonormal; `T = L..Hc[j]..R` and `T = L..U[j]..R` with `Vc[j]`, for every `j`; the chains `D, L` and `D, R` span `T`
from its right and left leg; the legs' masks are those of `x`.

### `test_base_point.py`

| Test | Its claim | Marks |
|---|---|---|
| `OrthogonalRepresentations.definition` | `p` is the point `T(x)` | C1 |
| `.ranks` | `nD, nU, rL, rR` are the numbers worked out by hand, each mask a prefix | |
| `.already_left_orthogonal` | with the option, on a left-orthogonal `x`, `p` is the point `T(x)` | |
| `.already_left_orthogonal_is_checked` | one core not orthonormal: refused in safe mode; not in unsafe; the last TT core is free | S, I1 |
| `.refuses_masks_that_do_not_fit` | masks of another `n`, `r`, `C` or `d` raise | |
| `T3svdOrthogonalRepresentations.without_caps` | `p` is the point `T(x)`; `ss` are the singular values at each edge; `D_i` and the left chains are the singular vectors | S, B1, H1 |
| `.one_edge_capped` | with rank 2 at one edge, `p` is the point `P T`, `P` the projector on the two leading singular vectors there | B2 |
| `.sharing` | the same as `without_caps` for the matricizations of a group side by side, and `D_0 = D_2` | S |
| `.assume_orthogonal` | not right-orthogonal: refused; right-orthogonal: as `without_caps` | S |
| `BasePoint.definition` | `p` is the point `T(x)` | T1 |
| `BasePointToUt3.definition` | `T(y) = D, L[0..d-2], Hc[d-1]`; `r = max(rL, rR)`; masks `mD`, `(mL[0..d-1], mR[d])` | S |
| `.without_masks` | the same tensor from all slots, for `None` | |
| `.refuses_masks_that_do_not_fit` | masks of another `nD`, `nU`, `rL`, `rR`, `C` or `d` raise | |

### `test_backend_base_point.py`

| Test | Its claim | Marks |
|---|---|---|
| `Ut3OrthogonalRepresentations.definition` | `p` is the point `T(x)` | T2 |
| `.ranks` | `nD_i = rank B_i`, `nU_i = rank T_(i)`, `rL_k =` rank of the cores left of `k`, `rR_k = rank T_<k>`; prefixes | S, B3, I2 |
| `.widths` | `nD = min(n, N)`, `nU = min(nD, r^2)`, `rL = rR = r` | |
| `.cores_without_the_rank_of_their_size` | at cores of rank one or zero `p` is the point, and the masks are those of generic cores | S |
| `.norms_whose_square_...` | `p` is the point `T(x)` for `\|\|T\|\|` about 1e-160 and 1e160 | I3 |
| `.already_left_orthogonal` | `p` is the point, and `D = B`, `L[i] = G[i]` for `i < d-1` | S, C2 |
| `.refuses_what_does_not_fit` | another `d`, `C`, `n` or `r` in one argument raises | |
| `UfvPointCores.definition` | `T(B, G) = D, L[0..d-2], Hc[d-1]` on all slots, zero on leg slots past `rL`, `rR` | |
| `.refuses_what_does_not_fit` | centers of another width, `C` or `d` raise | |
| `UfvPointCoresMasks.definition` | masks are `mD`, `(mL[0..d-1], mR[d])` at width `max(rL, rR)` | |
| `.refuses_masks_that_are_not_a_frames` | `d` rows in a bond mask, or two stacks, raise | |

### The marks

**S, several claims (8).** Mild in `BasePointToUt3.definition` (one object, its tensor and its masks) and in `sharing`. The one worth splitting is `assume_orthogonal`: a refusal and a
definition. In `..._is_checked` the three parts are the three sides of one precondition, but the `if (k, i) != (1, 2)` inside the loop hides that the last core is the
exception. In unsafe mode the test asserts only that nothing raises.

**C, a correct implementation could fail it (2).**
- C1. `assert_point`, in both files, asks that the whole chains span the tensor, so that `L[d-1]` and `R[0]` are particular cores. The uniform docstrings and signatures
  promise only an orthonormal frame. It is stated in the backend docstring of `t3_orthogonal_representations`, and the test files state it as a fact. The claim is good;
  it wants a sentence in the docstring of `orthogonal_representations`.
- C2. Backend `already_left_orthogonal` compares `D` and `L[i]` with the cores of `x` entry by entry, signs and order of slots included. That is a gauge. The writer's report says why (its
  item 4): it is what the promise about singular bases rests on, and nothing states it. Spans of the basis vectors, one by one, would ask no more than that promise.

**I, inputs (3).**
- I1. `..._is_checked` spoils element 1 only. A check of the last element passes (r01).
- I2. The comment on `TT_RANKS` says of the third element "bond 1 is more than its right side allows". It is not: `r_1 = 2 <= n_1 r_2 = 3`, and it comes out 2 on both sides. What a right side
  cuts is bond 2 of the second element, so the case is covered, and only the comment is wrong. Also, no named case has a leg wider than the rest can fill at a rank above zero
  (`0 < rL[d] < r[d]`), which is the case with a second size at an end. "One mode, legs wider than it" does not have it (0 of 20 seeds). It comes only by the draw of "no stack", 11 of 20
  seeds, and in the frontend by "two stack axes", 18 of 20. `tucker_ranks=[2, 2, 1], tt_ranks=[2, 2, 1, 4]` always has it.
- I3. `norms_...` shows the scaling in the SVD (r05), and not that of the end core at a leg of size one (r03), the commonest leg. One more case with `legs=(1, 1)` does.

**B, arguments (3). All hold.**
- B1. In a basis `Q` of left singular vectors `Q^T M M^T Q` is diagonal with the squares. The converse holds where the values differ, and where they do not the test asks nothing more. So it is free of signs and ties.
- B2. The projector is unique if `s_2 > s_3`. The test asserts `s_3 > 1e-3 s_1`, that the cap cuts, and not the gap; with random cores a tie has probability zero. That one capped edge gives
  this projection: the other edges are only re-based.
- B3. The four ranks are those of random cores with probability one, since each contraction multiplies a generic core by matrices of full rank. The docstring says "random cores" and gives no argument.
  Held at 30 seeds.

**H, helpers (2).** H1: `assert_exact`, 24 lines, is where the four T3-SVD tests make their claims. The slice `[:p.frame.nD][down]` (the singular values are `n` wide, the mask `nD`) and
`of_group` need working out. H2: `with_zero_slots`, 12 lines, for one kind of input; the backend file gets cores of deficient rank in one line, with ones or zeros at every real slot.
`assert_point` reads well with the picture in the module docstring.

**T, twice (2).** T1: `BasePoint.definition` is `OrthogonalRepresentations.definition`, line for line, over the same inputs. `base_point` is a call of that function, so one or two inputs would do. T2:
`assert_orthonormal` and `assert_point` / `assert_point_of` are nearly the same text in both files, and could stand once in the reference module.

**Expected and not found (6).**
1. A cap for each stack element, `(d+1,)+C` or `(d,)+C` (f38).
2. The singular values returned under a cap (r02).
3. `base_point` of an `x` that is already orthogonal (f36).
4. Frontend: an edge of rank zero (f08). The frontend's `assert_orthonormal` could not take one, with its `reshape(k, -1)`; the backend's can.
5. Frontend: `base_point_to_ut3` with `rL = rR` and different masks at the last bond (f22). These are the widths that `orthogonal_representations` gives.
6. Frontend: refusal of masks that do not fit by `t3svd_orthogonal_representations` and `MANIFOLD.base_point`.

### Lines

Non-blank lines, docstrings included; `setUp` is not counted.

| File | Helpers | Tests |
|---|---|---|
| `test_base_point.py` | 71 | 134 |
| `test_backend_base_point.py` | 36 | 121 |
