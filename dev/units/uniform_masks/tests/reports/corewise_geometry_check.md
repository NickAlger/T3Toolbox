# `COREWISE`, plain and shared: a check of the tests

Checked: `tests/uniform/test_corewise_geometry.py` (frontend, 24 tests, one an expected failure) and `tests/uniform/test_backend_corewise_geometry.py` (backend, 6).

- 47 faults were planted, chosen before the tests were read. The frontend file sees 37, the backend file 14. **Five are seen by neither.** Three of them are in the check that the
  masks of a group are equal.
- One more gap turned up while reading (G2): no test says that the shared `retract` gives a tied point where its operands were not tied.
- I found no error of the library.
- On the unchanged library both files pass, at their own seeds and at five others.

## 1. The faults

Each is an edit of a copy of `t3toolbox/`. With inputs of my own I checked that each changes a result or a refusal on a valid input or a misfit. Every run printed which copy it imported.

Where: M `uniform/manifold.py`; S `backend/algebra/sharing.py`; F `safety.py`; O `backend/algebra/ut3_operations.py`; K `backend/algebra/ut3_masking.py`. "Projection" is
`ufv_share_tucker_coordinates_corewise`. The backend file does not test M and F, nor `base_point`, so "not seen" there is no reproach.

| Fault | What is wrong | Where | Frontend file | Backend file |
|---|---|---|---|---|
| `repr_groups` | `repr` shows the groups in place of the labels | M | seen | not seen |
| `repr_nothing_shared` | `repr` is `ut3.COREWISE` where all labels differ, though that geometry is not equal to it | M | **not seen** | **not seen** |
| `base_first_factor` | shared `base_point`: the first Tucker core of a group, not the mean | M | seen | not seen |
| `base_none_masks` | `base_point`, `masks=None`: gives back `None` and not the masks | M | seen | not seen |
| `base_none_shared` | the same, only when shared | M | seen | not seen |
| `tie_three` | shared `base_point`: wrong mean for a group of three | S | seen | not seen |
| `tie_in_place` | shared `base_point`: the mean is written into `x` | S | seen | not seen |
| `tie_over_stack` | shared `base_point`: the mean is taken over the stack too, if it has two axes | S | seen | not seen |
| `share_neighbours` | projection: the modes of a group taken to be neighbours | S | seen | seen |
| `share_three` | projection: wrong mean for a group of three | S | seen | seen |
| `share_first_group` | projection: only the first group is made equal | S | seen | seen |
| `share_right_bond` | projection: `dG` read through the left mask at both bonds | S | seen | seen |
| `share_no_mask_check` | projection: groups with different real slots accepted | S | not seen | seen |
| `masks_counts_only` | mask check: compares ranks, not slots | S | **not seen** | **not seen** |
| `masks_third_mode` | mask check: the third mode of a group is not looked at | S | **not seen** | **not seen** |
| `masks_first_group` | mask check: only the first group is looked at | S | **not seen** | **not seen** |
| `riesz_sizes` | `riesz`: mode sizes in a group and the number of labels are not checked | M | seen | not seen |
| `metric_once_a_group` | `riesz` the sum over a group, and `inner`, `norm` count a group once: consistent with each other | M | seen | not seen |
| `inner_ties_first` | shared `inner`: the first vector is projected onto the tied ones | M | seen | not seen |
| `norm_ties_first` | shared `norm`: the same | M | seen | not seen |
| `inner_no_group_check` | shared `inner`: any sharing accepted | M | seen | not seen |
| `norm_no_group_check` | shared `norm`: any sharing accepted | M | seen | not seen |
| `inner_none_raw` | `inner`, `masks=None`: what is stored past the mode sizes counts | M | seen | not seen |
| `norm_none_raw` | `norm`: the same | M | seen | not seen |
| `norm_of_stack_K` | `norm`, `K` of two axes: the first row repeated | M | seen | not seen |
| `retract_untied_x` | shared `retract`: a point that is not tied accepted | M | seen | not seen |
| `retract_untied_v` | shared `retract`: a vector that is not tied accepted | M | seen | not seen |
| `retract_no_tie` | shared `retract`: the sum is not tied, and the masks are not checked | M | seen | not seen |
| `retract_K_from_front` | `retract`: `K` read from the wrong end of the stack | M | seen | not seen |
| `retract_K_shared` | shared `retract`: the masks lack the stack `K` | M | seen | not seen |
| `retract_none_stack` | `retract`, `masks=None`: the masks lack the stack `C` | M | seen | not seen |
| `retract_v_other_shape` | `retract`: a vector of other mode sizes accepted | M | seen | not seen |
| `check_any_element` | tied check: one good stack element is enough | F | seen | not seen |
| `check_in_unsafe` | tied check: runs in unsafe mode too | F | seen | not seen |
| `check_loose` | tied check: tolerance 1e-4 in place of 1e-9 | F | seen | not seen |
| `check_vector_padding` | tied check: the padding of the vector counts | F | seen | not seen |
| `check_first_vector` | tied check: only the first of the `K` vectors | F | seen | not seen |
| `add_in_place` | `ut3_corewise_add`: with no `K`, writes into the point | O | seen | seen |
| `add_one_axis` | `ut3_corewise_add`: at most one axis `K` | O | seen | seen |
| `add_K_after_C` | `ut3_corewise_add`: `K` put after `C` (silent if they are equal) | O | seen | seen |
| `add_dG_any_stack` | `ut3_corewise_add`: `dG` may have another stack than `dB` | O | not seen | seen |
| `add_any_width` | `ut3_corewise_add`: `dB` may have another width `n`, and is broadcast | O | **not seen** | **not seen** |
| `addm_one_axis` | `ut3_corewise_add_masks`: at most one axis `K` | K | seen | seen |
| `addm_K_list` | `ut3_corewise_add_masks`: `K` as a list fails | K | not seen | seen |
| `addm_legs_prefix` | `ut3_corewise_add_masks`: real slots of the two legs moved to the front | K | seen | seen |
| `addm_any_dtype` | `ut3_corewise_add_masks`: masks that are not boolean accepted | K | not seen | seen |
| `addm_any_stack` | `ut3_corewise_add_masks`: the two masks may have different stacks | K | not seen | seen |

### The five that no test saw

```python
import numpy as np, t3toolbox.uniform as ut3, _uniform_reference as ref
from t3toolbox.backend.algebra.ut3_operations import ut3_corewise_add
rng = np.random.default_rng(0)

def rolled(sharing, shape, i):                       # equal masks in each group, but for mode i: the same rank, other slots
    x, m = ref.random_t3(rng, shape, junk=1.0, tucker_ranks=2)
    m = ref.tied(x, m, sharing)[1]
    mn = m.tucker_edge_mask.copy(); mn[i] = np.roll(mn[i], 1)
    v = ref.random_corewise_vector(rng, x, m)
    return ut3.shared(ut3.COREWISE, sharing).norm(v, ut3.UT3Masks(mn, m.tt_edge_mask))

B, G = rng.standard_normal((3, 4, 6)), rng.standard_normal((3, 5, 4, 5))
```

| Call | Right | With the fault |
|---|---|---|
| `repr(ut3.shared(ut3.COREWISE, 'abc'))` | `ut3.shared(ut3.COREWISE, ('a', 'b', 'c'))` | `repr_nothing_shared`: `ut3.COREWISE` |
| `rolled('aba', (4, 5, 4), 2)` | `ValueError` | `masks_counts_only`: a number |
| `rolled('aaa', (4, 4, 4), 2)` | `ValueError` | `masks_third_mode`: a number |
| `rolled('abab', (4, 5, 4, 5), 3)` | `ValueError` | `masks_first_group`: a number |
| `ut3_corewise_add((B, G), (B[:, :1], G))` | `ValueError` | `add_any_width`: row 0 of `dB` is added to every row of `B` |

At three other seeds four of the five stay unseen. `masks_counts_only` is seen at two of the three: that is luck (C1).

What would close them: in the two refusals of masks, a sharing `aabab` with the slots of one element rolled, at mode 3 and at mode 4, with a rank between 1 and 3; `'abc'` in `TestRepr`;
and `dB` alone with `n` of one.

## 2. The reading

`x = (B, G)` is a point, `v = (dB, dG)` a vector, `g` a covector, all at the real slots; `m` the masks; `mean` the mean over each group of modes. The marks are explained below the tables.

### Frontend

| Test | Its claim in one line | Marks |
|---|---|---|
| `Repr.test_is_the_expression_that_makes_it` | `eval(repr(geometry))` is the geometry, with its labels | G1 |
| `BasePoint.test_definition` | `base_point(x, m) = (x, m)` | |
| `BasePoint.test_shared` | `base_point(x, m) = ((mean B, G), m)` | D1 |
| `BasePoint.test_without_masks_every_slot_is_real` | both, with `None`; the masks returned are true everywhere | |
| `Riesz.test_definition` | `riesz(g) = g`, as a vector | |
| `Riesz.test_shared` | `riesz(g) = (mean gB, gG)` | |
| `Riesz.test_shared_represents_the_covector` | `<riesz(g), v> = g(v)` for a tied `v` | D1, F1 |
| `Riesz.test_without_masks_every_slot_is_real` | both, with `None` | |
| `Inner.test_definition` | `inner(u, v)` is the dot of the real entries, for each element of `K + C` | |
| `Inner.test_shared` | the same when shared, also for vectors that are not tied | |
| `Inner.test_without_masks_every_slot_is_real` | both, with `None` | |
| `Norm.test_definition` | `norm(v)` is the root of the dot of `v` with itself | |
| `Norm.test_shared` | the same when shared, also for a vector that is not tied | |
| `Norm.test_without_masks_every_slot_is_real` | both, with `None` | |
| `Norm.test_very_large_and_very_small` (xfail) | `norm(s v) = s norm(v)` for `s = 1e200, 1e-200` | B1, F2 |
| `Retract.test_definition` | `retract(x, v) = x + v`, with the masks of `x` at each place of `K` | |
| `Retract.test_shared` | the same for a tied `x` and `v`, whatever their padding, and for `v = 0` | E1 |
| `Retract.test_without_masks_every_slot_is_real` | both, with `None` | |
| `Retract.test_shared_refuses_what_is_not_tied` | one Tucker core off by 1e-6 in one element: refused in safe mode; about `x + v` in unsafe mode; the plain geometry gives `x + v` | A1, D2, G2 |
| `Refuse.test_the_operands_are_left_alone` | no member writes into its operands or masks | C3 |
| `Refuse.test_masks_that_do_not_fit` | masks of another width, `d` or stack, bare or missing: refused in both modes | E2 |
| `Refuse.test_the_wrong_kind` | point, vector and covector are not taken for each other: `TypeError` in both modes | |
| `Refuse.test_two_operands_that_do_not_fit` | an operand that differs in one size: `ValueError` in both modes | |
| `Refuse.test_a_sharing_that_does_not_fit` | mode sizes or Tucker masks that differ in a group, or a label too few: `ValueError` in both modes | B2, C1, C4, G3 |

### Backend

| Test | Its claim in one line | Marks |
|---|---|---|
| `Add.test_definition` | `result[i, k, c] = x[i, c] + v[i, k, c]` | |
| `Add.test_refuses_what_does_not_fit` | directions that differ from the cores in one size: `ValueError` | C2 |
| `AddMasks.test_definition` | `result[i, k, c] = m[i, c]`, for `K` a tuple or a list | |
| `AddMasks.test_refuses_masks_that_do_not_fit` | masks of a wrong length or stack, not boolean, or none: refused | |
| `Share.test_definition` | `(dB, dG)` becomes `(mean dB, dG)` | |
| `Share.test_refuses_what_does_not_fit` | Tucker masks that differ in a group, or one of the four masks too narrow, or none: refused | C1, G3 |

### The marks

**A. Several claims (1).**
- A1. Three claims: safe mode refuses, unsafe mode computes, the plain geometry takes both. The first two belong together. The third could go: `TestRetract.test_definition` already gives the
  plain geometry points and vectors that are not tied.

**B. A correct implementation could fail (2).**
- B1. Sizes 1e200 and 1e-200, where `np.linalg.norm` gives inf and 0 too. It asks more than the definition written in numpy. Whether it is wanted is a decision; the writer reports it as a
  known finding (row 54).
- B2. The refusals are recognised by the words `size`, `sharing` and `mask`. A message with "dimensions" or "rank slots" would be right and fail. The writer's finding C is the reason: the
  message does not name the member. The word does work here, see C4.

**C. An input that cannot show the mistake (5).**
- C1 (2 tests). The mask of one element is replaced by its complement. With `n = 4` slots and a rank of 2 the rank stays the same, and otherwise it changes. At the seed of the frontend file
  it changes (rank 3), so a check of the ranks alone passes. Over 20 seeds the rank was 2 at 10. Rolling the slots by one shows it always.
- C2. `n of one` narrows `dB` and `dG` together, and `r of one` both bonds of `dG`. So each input is wrong in two places, and a check of one of them is enough to pass. `add_any_width` is
  not seen for this reason, nor is a fault that leaves the left bond of `dG` unchecked (planted later, not in the table).
- C3. `retract` is called with `K = (4,)` only. Writing into the point is a danger where there is no `K`, since only then have the point and the result one shape. `add_in_place` passes this
  test. `TestRetract` and the backend file see it, because they compute the expected sum after the call.
- C4. `two mode sizes`, sharing `aab`: modes 0 and 1 also have different Tucker masks (they are equal for `aba`), so the input is wrong in two respects. The word `size` is what tells the
  two refusals apart, in the first half. The second half, in safe mode, asks for any `ValueError`.

**D. Proved in the test (3).**
- D1 (2 tests). The mean over a group is the orthogonal projection onto the tied vectors, so it is the nearest tied point, and it represents `g` on them. The argument in the module docstring
  holds. One random tied `v` is enough: a wrong `riesz(g)` fails with probability one.
- D2. In unsafe mode the result is `x + v` to 1e-4. The docstring says "to about that accuracy" (1e-6). It holds: a mean of numbers that differ by a relative 1e-6 is that close to each.

**E. Helpers to study (2).**
- E1. The zero vector with junk in its padding is one expression of 150 characters. It earns its place: without the guard against 0/0 in the residual, only this case fails (tried). A line of
  comment that says so would help.
- E2. `calls` with `for member, *operands in ...`, and `assert_refused(error, names, member, *arguments)`. Three tests use each. Learnt once, they are fine.

**F. A claim made twice (2).**
- F1. Given `test_shared`, the identity follows; none of the faults was seen by it alone. As the reason for the mean it is worth its six lines.
- F2. The same claim, with the same expected failure, stands in `test_core_space_vectors.py` for `coordinate_norm`, which `norm` calls. One repair turns both. One of them is enough.

**G. A claim I expected and did not find (4).**
- G1. A sharing in which all labels differ (`'abc'`), on the frontend: its `repr`, and that the members then agree with `COREWISE`. The backend file has this case for the projection.
- G2. That the shared `retract` gives a **tied** point also in unsafe mode. The signature states it (`tied if sharing`) and so does the docstring ("The result is tied"). The one test there
  compares with `x + v` to 1e-4 and passes with either. A `retract` that checks the masks and returns `x + v` as it is passes both files (planted later, not in the table); it gives
  `has_shared_tucker_factors(...) = False`, where the library gives `True`. The mean of the sum, for operands far from tied, is the check. The writer left it out because the docstring does not say
  which tied point it is; that it is tied is stated.
- G3 (2 tests). Masks that differ at the third mode of a group, or in the second group. See the faults.

### Lines, without blank ones

| File | Helpers | Tests | `setUp` |
|---|---|---|---|
| frontend | 67 | 194 | 16 |
| backend | 10 | 71 | 6 |
