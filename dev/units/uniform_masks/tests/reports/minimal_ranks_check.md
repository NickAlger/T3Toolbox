# A check of the tests of the ranks that a uniform T3 can use

What was checked: `tests/uniform/test_minimal_ranks.py` (20 tests, "frontend") and `tests/uniform/test_backend_minimal_ranks.py` (5 tests, "backend").

- **Faults.** 36 were planted, all thought of before the tests were opened. 6 were seen by no test, and a 7th was seen only by accident.
- **The library.** No wrong result was found. In 3851 sweeps of random inputs the tensor and the ties were kept, and the cores were orthogonal where the signature says so.
- **Stability.** Both files pass at 29 other seeds. They stay green when results are nudged by rounding or, for the frontend, when the returned padding is filled with junk (`tools/planted_faults.py`).

# 1. The faults

Each was shown to change a result or a refusal on a valid input before the tests were run on it. "Seen" gives the number of failing tests and subtests.

Files: `ranks` is `backend/algebra/ranks.py`, `svd` is `backend/algebra/ut3_svd.py`, `t3` is `uniform/tucker_tensor_train.py`, `masking`, `orth` and `sharing` are `backend/algebra/ut3_masking.py`, `ut3_orthogonalization.py` and `sharing.py`.

The backend file tests the sweep only, so it cannot see the faults in rank arithmetic. They are marked "n/a" there.

| Fault | Where | Frontend | Backend |
|---|---|---|---|
| **Rank arithmetic** | | | |
| the last bond is bounded as if the right leg had size one | ranks, `compute_minimal_ranks` | seen (8) | n/a |
| a right leg larger than its core can fill is lowered | ranks, same | seen (4) | n/a |
| the same, on the path with sharing | ranks, same | seen (1) | n/a |
| ranks are compared with the padded `N`, not with `N_i` | t3, `minimal_ranks` | seen (3) | n/a |
| the ceiling of a group adds its first two modes only | ranks, `compute_minimal_ranks` | seen (2) | n/a |
| **1. the ceiling of a group is evaluated at its first mode only** | ranks, same | **not seen** | n/a |
| `sharing` is ignored when there is a stack | t3, `minimal_ranks` | seen (3) | n/a |
| a Tucker rank never goes below one | ranks, `compute_minimal_ranks` | seen (2) | n/a |
| `masks=None`: the legs have one real slot | t3, `_given` | seen (4) | n/a |
| the bonds are looked at over the first stack axis together | ranks, `has_minimal_ranks` | seen (2) | n/a |
| the last inner bond is not looked at | ranks, same | seen (1) | n/a |
| a group with two ranks raises, instead of giving `False` | ranks, same | seen (1) | n/a |
| oversampled ranks are bounded as if the legs had size one | ranks, `oversampled_ranks` | seen (5) | n/a |
| oversampled bonds may fall below the present ones | ranks, same | seen (6) | n/a |
| a negative `p` is accepted | ranks, same | seen (1) | n/a |
| **The sweep** | | | |
| right to left, the labels are not reversed with the modes | svd, `ut3_rank_adjustment_sweep` | seen (7) | seen (1) |
| **2. gaps are looked for in the bond masks only** | masking, `_real_slots_first` | **not seen** | **not seen** |
| **3. gaps are looked for in the first stack element only** | masking, same | **not seen** | **not seen** |
| the mask of the leg where the sweep ends becomes a prefix | orth, `_rebased_bond_masks` | seen (24) | seen (8) |
| **4. `n_i > N_i` is noticed only above the largest mode size** | svd, `ut3_rank_adjustment_sweep` | **not seen** | **not seen** |
| where `n_i > N_i`, what is stored past the mode size is read | orth, `ut3_down_orthogonalize_tucker_cores` | seen (10) | seen (4) |
| an SVD that does not know the padding | svd, `_reduce_left_to_right` | seen (3) | not seen |
| **5. a chain of one mode is returned as it came** | svd, `ut3_rank_adjustment_sweep` | **not seen** | **not seen** |
| **6. an input whose ranks are minimal is returned as it came** | svd, same | **not seen** | by accident (1) |
| a Tucker rank zero comes back as one | svd, `_reduce_left_to_right` | seen (2) | not seen |
| single precision comes back in double | svd, same | seen (4) | not seen |
| the ranks are those after an orthogonalization that was not done | svd, same | seen (2) | seen (1) |
| every stack element gets the largest Tucker rank of the stack | svd, same | seen (19) | seen (4) |
| **7. where `n > N`, the result has a smaller padded width** | svd, `ut3_rank_adjustment_sweep` | **not seen** | **not seen** |
| any other word is taken as `'left_to_right'` | svd, same | seen (1) | seen (1) |
| with sharing, the direction is ignored | t3, `rank_adjustment_sweep` | seen (3) | n/a |
| **The sweep with tied factors** | | | |
| the padding of the TT cores is read | svd, `_reduce_left_to_right` | seen (4) | seen (2) |
| the bonds are cut to their final ranks too early | svd, same | seen (3) | seen (1) |
| the common basis is that of the first two modes of a group | svd, `_ut3svd_shared_supercores` | seen (6) | seen (2) |
| a group may have different real slots, if as many | sharing, `_validate_group_tucker_rank_masks` | seen (1) | seen (1) |
| safe mode: one tied stack element is enough | `safety.py`, `_require_tied` | seen (1) | n/a |

## The faults that were not seen

Each was also tried at 10 other seeds. Only fault 1 is a matter of luck: `test_sharing` sees it at 5 of the 10. Faults 2, 3, 4, 5 and 7 were seen at none, and 6 only by the accident described there.

The snippets start from:

```python
import numpy as np, t3toolbox.uniform as ut3
from _uniform_reference import *
rng = np.random.default_rng(0)
```

**1. The ceiling of a group is evaluated once.** A bond that is lowered at mode 1 lowers what the group of modes 0 and 2 can use, so the ceiling has to be taken again at mode 2.

```python
x, masks = tied(*random_t3(rng, (3, 3, 3), n=3, r=3, tucker_ranks=[3, 1, 3], tt_ranks=[1, 1, 2, 1], junk=1.0), (0, 1, 0))
ut3.minimal_ranks(x, masks, sharing=(0, 1, 0))[0]      # right: [2 1 2], the rank of the two matricizations side by side.  faulty: [3 1 3]
```

In `many_t3s` with `SHARING` about 1 element in 135 shows it, so a stack of 60 often has none. With `SHAPE` and `SHARING`, the ranks `(5, 2, 5, 5)` and `(1, 1, 5, 1, 1)` do.

**2. Gaps are looked for in the bonds only.** Every random input has a gap in some bond, and then everything is moved. Here only the Tucker edges have gaps.

```python
x, masks = random_t3(rng, (4, 5, 5), n=4, r=5, tucker_ranks=2, tt_ranks=[2, 3, 3, 2], junk=1.0)
mn, mr = masks.tucker_edge_mask.copy(), masks.tt_edge_mask.copy()
mn[:], mr[1:-1] = [False, True, False, True], np.arange(5) < 3
x, masks = tied(x, ut3.UT3Masks(mn, mr), (0, 1, 1))
y, y_masks = ut3.rank_adjustment_sweep(x, masks, sharing=(0, 1, 1))     # relative error of the tensor: right 1e-15, faulty 1.0
```

Without `sharing` this fault keeps the tensor. It loses the orthonormal Tucker cores where a TT core is zero.

**3. Gaps are looked for in the first stack element only.** In the tests every element has gaps.

```python
x, masks = random_t3(rng, (4, 5, 6), (2,), n=4, r=5, tucker_ranks=2, tt_ranks=[2, 3, 3, 2], junk=1.0)
mn, mr = masks.tucker_edge_mask.copy(), masks.tt_edge_mask.copy()
mn[:, 0], mr[1:-1, 0] = np.arange(4) < 2, np.arange(5) < 3              # element 0 has its real slots first, element 1 has gaps
masks = ut3.UT3Masks(mn, mr)
y, y_masks = ut3.rank_adjustment_sweep(x, masks)        # relative error of the elements: right 1e-15, 2e-15; faulty 1e-15, 1.0
```

**4. `n_i > N_i` is noticed only above the largest mode size.**

```python
x, masks = random_t3(rng, (3, 6), n=5, r=4, tucker_ranks=[5, 2], tt_ranks=[3, 3, 2])
y, y_masks = ut3.rank_adjustment_sweep(x, masks)
z, z_masks = ut3.rank_adjustment_sweep(y, y_masks, 'left_to_right')     # z_masks.tucker_ranks: right [3 2], faulty [5 2]
```

The step for `n_i > N_i` is taken for the whole stack as soon as one element needs it. In `test_there_and_back` some of the 60 elements have rank 6, above every mode size, so the step is always taken. `test_same_tensor` has the right input, rank 6 in a mode of size 4, but asserts only that the ranks are no larger.

**5. A chain of one mode is returned as it came.**

```python
x, masks = random_t3(rng, (5,), n=7, tucker_ranks=6, legs=(2, 2))
y, y_masks = ut3.rank_adjustment_sweep(x, masks)        # y_masks.tucker_ranks: right [4], faulty [6], and its real slots have a gap
```

The case "one mode" of `test_same_tensor` has such an input (rank 7, size 5), and the input returned unchanged meets all that is asserted there.

**6. An input whose ranks are minimal is returned as it came.** It is then neither orthogonal the other way round nor are its real slots first.

```python
x, masks = random_t3(rng, tucker_ranks=2, tt_ranks=[2, 3, 3, 2])
x = orthogonal_t3(x, masks, toward=2)
ut3.is_right_orthogonal(*ut3.rank_adjustment_sweep(x, masks))           # right True, faulty False
```

Orthogonality is asserted only of inputs that have surplus ranks. The backend's red line is `direction='up'`: that input is minimal, so the faulty function returns before it reads the direction.

**7. The padded width shrinks where `n > N`.**

```python
x, masks = random_t3(rng, (4, 5, 6), n=9, tucker_ranks=[6, 3, 5])       # n = 9, N = 7, and a Tucker rank above its mode size
ut3.rank_adjustment_sweep(x, masks)[0].n                                # right 9, faulty 7
```

# 2. The reading

`T` is the tensor of one stack element with its legs open. `need(T)` are the ranks of its matricizations and unfoldings, with the legs at their sizes. The marks are explained below the table:

- **S** several claims in one test
- **I** an input that cannot show the mistake it is there for
- **A** an argument that does not hold as written
- **H** a helper to study
- **D** a claim made twice
- **w** wording, or a line that does nothing

| Test | Its claim in one line | Marks |
|---|---|---|
| **Frontend, `minimal_ranks`** | | |
| `test_definition` | `minimal_ranks = need(T)` for random cores | H1 |
| `test_sharing` | the same with tied factors, where the Tucker edge of a group is `[X_(i) \| X_(j) \| ...]` | H1, I1 |
| `test_a_group_has_one_rank` | `n_i ≠ n_j` in a group raises; `N_i ≠ N_j` in a group raises | S, I2 |
| **Frontend, `has_minimal_ranks`** | | |
| `test_definition` | `has_minimal_ranks[c] = (ranks[c] == need(T_c))`, with and without sharing | H1 |
| `test_one_surplus_rank` | `False` as soon as one edge exceeds what its neighbours allow, whichever it is; a wide leg is no surplus | |
| `test_every_slot_real` | `masks=None` means ranks equal to the widths | |
| `test_unequal_ranks_in_a_group` | `n_i ≠ n_j` in a group gives `False` | |
| **Frontend, `oversampled_ranks`** | | |
| `test_definition` | `max(ranks, need(T'))`, `T'` random with `p` more at each Tucker edge and inner bond | H1 |
| `test_every_slot_real` | one example worked by hand, `masks=None` | |
| `test_refusals` | `p < 0`, `n_i ≠ n_j` and `N_i ≠ N_j` in a group raise | w |
| **Frontend, `rank_adjustment_sweep`** | | |
| `test_minimal_from_orthogonal` | from the opposite orthogonality: `T(y) = T(x)`, `ranks(y) = need(T)`, `y` orthogonal, legs at their slots | S, H2, D1 |
| `test_the_default_is_for_a_left_orthogonal_t3` | with the default direction, `ranks(y) = need(T)` for a left-orthogonal `x` | H2, D1, w |
| `test_minimal_with_sharing` | as the one above it, with tied factors, and `B_i = B_j` within the group afterwards | S, H2, D1 |
| `test_there_and_back` | two sweeps in opposite directions, on any `x`: `T(z) = T(x)`, `ranks(z) = need(T)` | A1, I3, D2 |
| `test_same_tensor` | `T(y) = T(x)`, ranks no larger, legs at their slots, on any `x` | D1, D2 |
| `test_singular_values_that_are_zero` | where `T` has lower rank than the structure, or is zero: `T(y) = T(x)` and `y` still has orthonormal cores | S, H2, w |
| `test_rank_zero` | rank 0 somewhere: `T(y) = 0`, ranks no larger, legs at their slots | w |
| `test_masks_widths_and_precision` | the masks are prefixes inside the chain; `n, r, N` stay; the dtype stays | S, H2, I4 |
| `test_tied_factors_are_checked` | untied in one element: raises in safe mode, not in unsafe mode | |
| `test_structural_refusals` | a wrong direction, width, group slots or group sizes raise in both modes | |
| **Backend, `ut3_rank_adjustment_sweep`** | | |
| `test_minimal_from_orthogonal` | as in the frontend | S, D1 |
| `test_minimal_with_sharing` | as in the frontend | S, D1 |
| `test_the_default_is_for_left_orthogonal_cores` | with the default direction, one example has bonds `[2, 3, 2, 1]` | D1, w |
| `test_same_tensor` | `T(y) = T(x)` and ranks no larger, on any cores, with and without sharing | D1 |
| `test_structural_refusals` | a wrong direction, group slots or group sizes raise | I5, w |

## The marks

**S, several claims (7 tests).**

- In the four `test_minimal_*` the claims belong together: a result that is right in one and wrong in another is not minimal. The assertions fail separately, so a red test still says which claim broke.
- `test_a_group_has_one_rank`, `test_masks_widths_and_precision` and `test_singular_values_that_are_zero` hold claims that have nothing to do with each other, or that could stand alone.

**I, inputs that cannot show the mistake (5).** I2 and I5 were tried by taking the check of the sizes out of `validate_sharing`.

- **I1, `test_sharing`.** Whether an element needs the ceiling of its group a second time is left to the draw (fault 1). It is there at 5 of 10 other seeds and not at the seed in use.
- **I2, `test_a_group_has_one_rank`, sharing `(0, 0, 1)`.** Modes 0 and 1 differ in size, and in rank too (3 and 2). Without the check of the sizes the test stays green.
- **I3, `test_there_and_back`.** The step for `n_i > N_i` is always taken, because of one rank 6 somewhere in the stack (fault 4).
- **I4, `test_masks_widths_and_precision`.** "The widths stay" is tried with `n = N = 6` and no `n_i > N_i`. The width can only change where both are otherwise (fault 7).
- **I5, backend `test_structural_refusals`, sharing `(0, 0, 1)`.** The sizes differ, and so do the real slots of modes 0 and 1, drawn at random. Without the check of the sizes the test stays green. The frontend's case makes every slot real and does notice.

**A, arguments that the tests make for themselves (2, of which 1 does not hold as written).**

- *Random cores need the largest ranks that the structure allows* (top of the frontend file). It holds. Less than the largest rank at an edge is an algebraic condition on the entries, there are finitely many edges, and tied factors are free parameters too. It is also in `docs/t3svd_minimal_ranks.md`. The tests need it for orthonormalized cores as well. There it holds because each core is changed only by an invertible matrix at one bond or Tucker edge.
- **A1, `test_there_and_back`: "the first leaves the T3 orthogonal for the second".** The claim of the test holds, but not for this reason. The result of a sweep is orthogonal only if the Tucker cores of `x` are orthonormal, and those here are random. With `random_t3(rng, tucker_ranks=[3, 2, 3])`, `is_right_orthogonal` is `False` after `'right_to_left'`. In the test it happens to be true for all 60 elements, because of the step in I3. What carries the claim is that the TT cores come out orthogonal, or the count of ranks alone. The count was tried on 20000 random sets of ranks, with and without sharing, both ways round: always minimal after two sweeps.

**H, helpers to study (3).**

- **H1, `needed_ranks`.** It is the definition, and worth its lines. What takes time is the case with sharing.
- **H2, `surplus_t3` and `surplus_tied_t3` with `DIRECTIONS`.** To see that a surplus appears only after its neighbour's, the ranks have to be worked out by hand for two elements, from two arrays whose columns are the elements. The `step` that mirrors them is a second thing to learn. The ranks that should come out, in a comment, would help.

**D, claims made twice (2).**

- **D1.** The two files make the same four claims of the sweep, two of them with the same arrays of ranks. `rank` and `needed_ranks` are written out in both. The guidelines ask for tests of both layers, so this is a cost and not a mistake.
- **D2.** That the tensor stays on any input is asserted in `test_there_and_back` and in `test_same_tensor`.

**A claim that a correct implementation could fail: none found.** No test reads padding, compares bits or looks at the wording of an error. The gauges asserted (orthonormal cores, prefix masks) are stated in the signature.

**w, small things.**

- `test_rank_zero` says "one edge of rank 0", and two have it: Tucker edge 1 and bond 2.
- `test_singular_values_that_are_zero`: `np.where(G[1, c] == 0.0, 0.0, 1.0)` is `1.0` everywhere, as no entry is zero. `G[1] = 1.0` says the same without the inner loop.
- Four tests have no line that states the claim: both tests of the default, `TestOversampledRanks.test_refusals` and the backend's `test_structural_refusals`.

## Claims that I expected and did not find (8)

1. The sweep on an input that is minimal already: orthogonal the other way round, real slots first (fault 6).
2. Gaps in the Tucker edges alone, and gaps in one stack element alone (faults 2 and 3).
3. After one sweep `n_i ≤ N_i` in every mode, with `n_i` above its own mode size and below the largest (fault 4).
4. The ranks after a sweep of a chain of one mode (fault 5).
5. The widths where `n > N` (fault 7).
6. The TT cores come out orthogonal on any input, also where the Tucker cores are not orthonormal. `docs/t3svd_minimal_ranks.md` states it; the signature states only the case of orthonormal Tucker cores.
7. The tensor in single precision. Only the dtype is compared. The library is right here: a case I tried agreed to 1e-4.
8. `has_minimal_ranks` with a group whose ranks differ in one stack element only: `False` there and nowhere else. The library is right here too.

## Lines

Without blank lines between functions, `setUp`, imports and the header.

| File | Helpers | Tests |
|---|---|---|
| frontend | 64 | 178 (20 tests) |
| backend | 30 | 48 (5 tests) |
