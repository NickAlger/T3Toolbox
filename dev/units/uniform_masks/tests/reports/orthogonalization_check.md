# A check of the tests of the orthogonalizations of a uniform T3

`tests/uniform/test_orthogonalization.py` (frontend, FE) and `tests/uniform/test_backend_orthogonalization.py` (backend, BE). The faults were chosen and planted before the tests were read. Everything ran in numpy.

**In short.** 43 faults, 2 seen by neither file: singular values cut at an absolute size, and `atol=0` read as no `atol`. The backend file alone misses 10 faults in code it reaches; the frontend file sees 9 of those. The unchanged library passes both files at the seeds given and at 12 other sets.

## 1. The faults

"-" : the file cannot see it, because the fault is in frontend code or in something the frontend does not offer. Files: `FE` `uniform/tucker_tensor_train.py`, `orth` `backend/algebra/ut3_orthogonalization.py`, `tt` `backend/algebra/tt_orthogonalization.py`, `linalg` `backend/base/linalg.py`. Each was checked to give a wrong result or refusal on a valid input, on which the unchanged library is right.

| | Fault | Where | FE file | BE file |
|---|---|---|---|---|
| R1 | residual: along the last of two stack axes, only the first element's TT cores count | orth, `ut3_orthogonality_residual` | seen | seen |
| R2 | residual, left: TT core 0 not checked if there are more | same | seen | seen |
| R3 | residual, right: last TT core not checked if there are more | same | seen | seen |
| R4 | residual, right: Tucker cores not checked | same | seen | seen |
| R5 | residual: 0 for one mode, whatever the Tucker core | same | seen | seen |
| R6 | residual: Tucker rows checked for norm one, not for being orthogonal to each other | same | **no** | seen |
| R7 | residual, right: TT cores read with their padding | same | seen | seen |
| R8 | residual: no absolute value on the TT term, so a core that is too small passes | same | **no** | seen |
| R9 | residual: Tucker cores read past the mode sizes | same | seen | seen |
| R10 | residual: Frobenius norm in place of the largest entry | same | **no** | seen |
| R11 | residual: `'LEFT'` refused | same | - | seen |
| R12 | residual: any other `side` taken as `'right'` | same | - | seen |
| C1 | `is_*_orthogonal`: `atol=0` read as `None` | FE, `_is_orthogonal` | **no** | - |
| C2 | the default `atol` is 1e-9 in single precision too | same | seen | - |
| C3 | the default `atol` is 1e-5 in double precision too | same | seen | - |
| G1 | `masks=None`: only the first slot of each boundary leg is real | FE, `_given` | seen | - |
| O1 | the result's `shape` is the padded one, `(N,)*d` | FE, `_orthogonalized` | seen | - |
| O2 | left: the match of arguments dropped in both layers | FE, orth | seen | **no** |
| O3 | residual and `is_*`: the match dropped in both layers | FE, orth | seen | **no** |
| D1 | down: the SVD is told that every mode slot is real, so extra rows of a deficient core can land past the mode size | orth, `ut3_down_...` | seen | **no** (2 of 5 seeds) |
| D2 | down: new rank not lowered to the mode size | same | seen | seen |
| D3 | down: new ranks those of the widest element along the last stack axis | same | seen | seen |
| D4 | down: mode sizes broadcast for one stack axis only | same | seen | seen |
| D5 | down: fails where `n > N` | same | seen | seen |
| D6 | down: TT cores come back in double precision | orth, `down_..._supercores` | seen | **no** |
| M1 | left: the last TT core of the input is overwritten | orth, `ut3_left_...` | seen | seen |
| U1 | up: plain SVD, no masks | orth, `ut3_up_...` | seen | seen |
| U2 | up: the left leg counted as size one in the new rank | same | seen | seen |
| U3 | up: new rank not lowered to `r_i r_{i+1}` | same | seen | seen |
| U4 | up: fails where `n > r^2` (padded widths) | same | seen | **no** |
| S1 | up, one-core step: the two bonds swapped where their widths differ | orth, `up_..._supercores` | - | seen |
| L1 | left: the left leg counted as size one in the first new rank | orth, `_left_orthogonalized_tt_ranks` | seen, by random ranks | **no** |
| L2 | right: new ranks from the old neighbour, not the new one | orth, `_right_orthogonalized_tt_ranks` | seen | seen |
| L3 | left: plain SVD, no masks | orth, `ut3_left_...` | seen | seen |
| L4 | right: plain SVD, no masks | orth, `ut3_right_...` | seen | seen |
| L5 | left and right: orthogonal cores come back in double precision | tt, `_tt_left_step_pad_safe` | seen | **no** |
| L6 | left and right: gaps in the first leg of the sweep forgotten in the SVD | orth, `_tt_left_sweep_pad_masks` | seen | seen |
| L7 | left and right: the right leg's mask comes back as a prefix | orth, `_rebased_bond_masks` | seen | seen |
| L8 | left: new inner ranks at least one, also where an edge has rank zero | orth, `_left_orthogonalized_tt_ranks` | seen | **no** |
| L9 | left and right: fail for one mode | orth, `_tt_left_sweep_pad_masks` | seen | seen |
| L10 | left: last Tucker core and last TT core both change sign | orth, `ut3_left_...` | seen | seen |
| L11 | singular values below 1e-10 set to zero | linalg, `pad_safe_svd` | **no** | **no** |
| L12 | the guard for an all-zero matrix removed | linalg, `pad_safe_svd` | seen | **no** |

| | Seen | Not seen | Out of reach |
|---|---|---|---|
| FE | 35 | 5: R6, R8, R10, C1, L11 | 3: R11, R12, S1 |
| BE | 28 | 10: O2, O3, D1, D6, U4, L1, L5, L8, L11, L12 | 5: C1, C2, C3, G1, O1 |
| either | 41 | 2: C1, L11 | |

### The two that neither file sees

```python
import numpy as np, t3toolbox.uniform as ut3, _uniform_reference as R
rng = np.random.default_rng(7)
x, m = R.random_t3(rng, tucker_ranks=np.array([2, 3, 2]), tt_ranks=np.array([2, 3, 3, 2]))
```

**L11, singular values cut at an absolute size.** No input is small.

```python
s = ut3.UT3Supercores(x.tucker_supercore, x.tt_supercore * 1e-12, x.shape)
y, ym = ut3.left_orthogonalize_tt_cores(s, m)
R.dense(y, ym)      # faulty copy: the zero tensor.  Right: R.dense(s, m), whose largest entry is 4.1e-35
```

A small input alone is not enough in the frontend file: see mark C5.

**C1, `atol=0` read as `None`.** No test passes `atol=0`.

```python
q = R.orthogonal_t3(x, m, 2)                    # its deviation is 8.9e-16, not 0
ut3.is_left_orthogonal(q, m, atol=0.0)          # faulty copy: True.  Right: False
```

### Those that only the backend file misses

| Fault | Input that shows it, and what comes back |
|---|---|
| D1, L12 | a core that is all zero. Down, `shape=(2, 5, 6)`, `tucker_ranks=(2, 3, 2)`, `B_0 = 0` (D1); left, `G_0 = 0` (L12). One core comes back with `M^T M - I` of size 1; it should be 0 |
| U4 | `n=5, r=2`, `tucker_ranks=(2, 3, 2)`, `tt_ranks=(1, 2, 1, 1)`: `ValueError` from a broadcast; it should compute |
| L1 | `tucker_ranks=(2, 3, 2)`, `tt_ranks=(2, 4, 3, 2)`: `r_1` becomes 2 and the tensor is off by 13 of 21; `r_1 = min(2*2, 4) = 4` is right |
| L8 | `tt_ranks=(2, 0, 3, 2)`: TT ranks `(2, 1, 3, 2)`; `(2, 0, 0, 2)` is right |
| D6, L5 | single precision in: one of the two arrays comes back in double precision |
| O2 | cores with stack `(2,)`, masks without a stack: a result; it should be a `ValueError` |
| O3 | two modes, cores with stack `(1,)`, masks without a stack: an answer of shape `(2,)`; it should be a `ValueError` |

The frontend file misses R6, R8 and R10 (mark C3 and C2), which the backend file sees.

## 2. The reading

### What each test claims

`T(x)` is the tensor with open legs. FE has 11 test methods, 16 when run: `TestIsRightOrthogonal` inherits five. BE has 13. Marks are explained below.

| Test | Its claim | Marks |
|---|---|---|
| FE Down `test_definition` | `T(y) = T(x)`, `B_i B_i^T = I`, `n_i' = min(n_i, N_i)`, `r' = r` | A1 |
| FE Up `test_definition` | `T(y) = T(x)`, `sum_ab G_i[a,j,b] G_i[a,k,b] = I`, `n_i' = min(n_i, r_i r_{i+1})`, `r' = r` | A1 |
| FE Left `test_definition` | `T(y) = T(x)`, `G_i` left-orthogonal for `i < d-1`, `r'_{i+1} = min(r'_i n_i, r_{i+1})`, `B' = B` | A1, C1 |
| FE Right `test_definition` | the mirror image | A1 |
| FE IsLeft/IsRight `test_each_core` | true for orthogonal cores; for `1.1 M_i` in one element, false there only, unless `M_i` is the centre | C3 |
| FE IsLeft/IsRight `test_orthogonal_the_other_way` | cores orthogonal toward the other end: false in every element | F1 |
| FE IsLeft/IsRight `test_tolerance` | `B B^T = (1+e) I`: true iff `e <= atol`; default 1e-9, or 1e-5 in single precision | C2 |
| FE IsLeft/IsRight `test_one_mode` | `d = 1`: true iff `B_0 B_0^T = I` | |
| FE IsLeft/IsRight `test_no_masks` | `None` means every slot; a slot left out by masks does not count | A2, D3 |
| FE Laws `test_prefix_masks_stay_prefix_masks` | prefix masks in, prefix masks out, on Tucker edges and inner bonds | |
| FE Laws `test_refuses_masks_that_do_not_fit` | masks with another `d`, `C`, `n` or `r`: `ValueError` | |
| BE Down/Up supercores `test_without_masks` | `GB` stays, `min(n, N)` orthonormal rows; `min(rL rR, n)` orthonormal slices | |
| BE Down/Up supercores `test_with_masks` | the same on real slots, and the rows outside `out_mask` are zero | A4, B2, B3 |
| BE Down/Up supercores `test_row_mask_alone` (expected failure) | `col_mask=None` means every slot is real | B1 |
| BE ut3 Down, Up, Left, Right `test_definition` | as FE | A1; C1 (Left), C4 (Down) |
| BE Residual `test_definition` | `max_i max abs(M_i^T M_i - I)` for each element | |
| BE Residual `test_each_core` | 0 for orthogonal cores; `abs(s^2-1)` for `s M_i`; 1 for a repeated slice; the centre does not count | A3, E1 |
| BE Residual `test_refuses_another_side` | `'up'`: `ValueError` | |

### The marks

**A. Several claims in one test (4)**

- **A1**, the eight `test_definition`. Four claims each, and in FE also the dtype and the masks of the legs, which stand in `assert_same_tensor` and not in the docstring. They are the parts of one definition, so I would leave them together and name the dtype.
- **A2**, `test_no_masks`: "`None` reads every slot" and "masks can leave one out". The second is there to show that the spoiled slot is what decides.
- **A3**, BE `test_each_core`: a scaled core, a repeated slice, and `side` in capitals, which only `side.upper()` in the middle of a line says.
- **A4**, `test_with_masks`: the result on the real slots, with and without `out_mask`, and the zeros outside it.

**B. A correct implementation could fail (3)**

- **B1**, `test_row_mask_alone`, both. No text says what one mask without the other means, so refusing it would be as right as the reading tested. I made that change in a copy: the tests are still "expected failures", since any exception counts, so nobody would be told that they are out of date. The behaviour itself is confirmed: zero cores, silently.
- **B2**, `test_with_masks` with `out_mask=None`: the result is read at the first `min(...)` slots. That the real ones come first is documented for `pad_safe_svd` and not for these two functions.
- **B3**, the same test asserts exact zeros in padding. This is what `out_mask` is documented to do, so it holds; I would keep it.

No test compares bits of a computed number, uses the ragged layer, or tests the wording of an error beyond the name of the function or argument.

**C. An input that cannot show the mistake (5)**

- **C1**, the size of the left leg in the left sweep. In the stack of three elements, `min(r_0 n_0, r_1)` and `min(n_0, r_1)` are the same in every element (4, 2, 2). So BE cannot see L1 at any seed. FE sees it through the random ranks of other cases ("single precision", "a bond of rank zero"), at 392 of the seeds 0 to 399. Fixed ranks with `n_0 < r_1` and `r_0 > 1` would show it always. The right sweep has such an element (`n_2 = 4`, `r_2 = 5`, `r_3 = 3`).
- **C2**, `test_tolerance` says that `atol` bounds the entries of `B B^T - I`. At `e = 1e-3` the largest entry is 1e-3 and the Frobenius norm 1.41e-3; both lie between the two tolerances 5e-4 and 2e-3. `atol=1.2e-3` would tell them apart.
- **C3**, FE `test_each_core` spoils a core only by the factor 1.1. That cannot show a check that misses rows that are not orthogonal to each other (R6), or a core that is too small (R8).
- **C4**, BE Down: cores of rank one show D1 at 2 of 5 seeds. In FE they show it at 4 of 5, and the all-zero cores, which BE does not have, at all 5.
- **C5**, FE `assert_same_tensor` allows `1e-9 * (1 + max abs(T))`, so it cannot fail for a small tensor. For one of size 6e-15, minus the tensor passes. The 1 is needed only where `T = 0`.

**D. What a test proves for itself (4; all hold)**

- **D1**, the rank formulas: `k` orthonormal vectors in a space of dimension `m` need `k <= m`, and a reduced factorization has `min` of the two sizes. They are also in the signatures.
- **D2**, `abs(s^2 - 1)` and 1: `(sM)^T(sM) = s^2 I`; with slice `l` replaced by unit slice `k`, the entry `(k, l)` is 1 and all other deviations are 0. It needs two real slots in element 1, which its ranks give.
- **D3**, `test_no_masks`: without the spoiled Tucker slot, the other rows are still orthonormal, and the only TT core that loses a slice is the centre, which is not checked.
- **D4**, the comment on the rank table: right for down, up, left and right, the last bond of a sweep falling only because the one before did. It does not say that the left leg never decides (C1).

**E. What I had to study (3)**

- **E1**, BE `test_each_core`: 19 lines with a view through `moveaxis`, `k, l = (0, 1)` for the core that does not count, and three expected values in one loop. Two tests, scaled and repeated, would read better.
- **E2**, the rank table with its three-line comment: each column has to be worked through to see what it is for.
- **E3**, the docstring of BE `inputs` says `(name, cores, masks)`; it returns `(name, cores, shape, masks)`. In FE, "Every inner edge has two real slots at least" in `orthogonal_input` is used by no test there.

**F. A claim made twice (1)**

- **F1**, `test_orthogonal_the_other_way`. The first assertion of `test_each_core` already fails if the two sides are exchanged, and its loop shows that each TT core but the centre is checked. I found no fault that only this test sees: in the runs above it was never red.

The definitions of the four orthogonalizations stand in both files, as the guidance asks.

**G. Expected and not found (5)**

- **G1**, a small tensor (L11), compared at its own size.
- **G2**, `atol=0` (C1).
- **G3**, in BE: masks that do not fit (O2, O3). The functions do refuse them today, by name.
- **G4**, in BE: an edge of rank zero, single precision, all-zero cores, more Tucker slots than `r^2`, and several modes without a stack. FE has them all; the backend functions are public too.
- **G5**, `is_left_orthogonal` with an edge of rank zero. It gives the right answer today.

Also: that the input is left alone is claimed by no test. M1 was seen because the tests compute the expected tensor after the call, from what the call left.

`test_refuses_masks_that_do_not_fit` looks for the name `left_orthogonalize_tt_cores`, which is also part of `ut3_left_orthogonalize_tt_cores`. With the match dropped in the frontend function only, the refusal comes from the backend and the test passes. The misfit is still refused, so I do not count this.

### Lines

| File | Helpers | Test classes | Whole file |
|---|---|---|---|
| FE | 43 (6 functions) | 144 | 245 |
| BE | 23 (6 functions) | 184 | 264 |

## How to repeat it

In `/media/nick/Expansion/t3toolbox_work/scratch/h26_check`: `plant.py` makes the faulty copies, `rundemo.sh <fault>` shows one beside the unchanged library, `runtests.sh <fault>` runs both files on it, `seeds.sh` runs other seeds. `results.txt` and `seeds.txt` are the outcomes.
