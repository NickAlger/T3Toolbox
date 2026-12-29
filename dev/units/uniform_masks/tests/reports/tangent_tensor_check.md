# A check of the tests of `tangent_to_dense`, `tangent_to_ut3`, `tangent_to_ut3_boundaries`

Files read: `tests/uniform/test_tangent_tensor.py` (16 tests, 1 an expected failure), `tests/uniform/test_backend_tangent_tensor.py` (18 tests, 2 expected failures). Both are as they should be on the library as it is, and at 8 other seeds each.

## The faults

35 faults, one edit each in a copy of the package: 31 planted before the test files were opened, 4 (`late_...`) that came from reading them. Each was first seen to change a result or a refusal on a valid input; tensors were compared with a sum of `2 d` chains written for this check. **Seven were seen by neither file:** `tied_third_mode`, `tied_center_of_first`, `mask_tied_check`, `mask_bond_rank_zero`, `late_open_one_mode`, `late_open_rank_zero`, `late_companion_ties_nothing`.

`utv` is `backend/algebra/utv_operations.py`, `ops` is `backend/algebra/ut3_operations.py`, `front` is `uniform/tangent_vectors.py`. A dash: the fault is in code that the file does not reach.

| Fault | What | Where | Frontend file | Backend file |
|---|---|---|---|---|
| `open_left_axis_K` | the open left leg is cut on the wrong axis where there is a stack `K` | utv `utv_to_dense` | not seen (the frontend takes the real slots of the leg afterwards, which repairs it unless the first axis of `K` is longer than `rL`) | seen |
| `open_right_width` | the open right leg is cut at `rR` and not at `rL` | utv `utv_to_dense` | seen | seen |
| `bnd_open_right_block` | right `'open'` gives `(I, 0)` | ops `_two_block_boundaries` | seen | seen |
| `bnd_per_frame_right_first` | right vectors, one for each frame: the first is used for all | ops `_two_block_boundaries` | seen | seen |
| `bnd_C_two_axes` | with a two-axis `C`, the vectors of the frames are permuted | ops `_two_block_boundaries` | seen | seen |
| `bnd_open_row_axis` | the row axis of an open leg stands before the stack | ops `_two_block_boundaries` | seen | seen |
| `bnd_ones_both_blocks` | `'ones'` closes both blocks | front `tangent_to_ut3_boundaries` | seen | - |
| `size_of_first` | the last TT core is multiplied by the size of the first vector of the stack | utv `utv_to_ut3` | seen | seen |
| `size_zero_vector` | the size of a zero vector is 0: nan | `tv_operations._power_of_2_scale` | seen | seen |
| `size_one_mode` | `d = 1`: the size is not multiplied back | utv `utv_to_ut3` | seen | seen |
| `frame_K_C_order` | `R` is repeated over `K` in the order `C + K` | utv `utv_to_ut3` | seen | seen |
| `frame_K_two_axes` | the frame gets one new axis for `K`, however many it has | utv `utv_to_ut3` | seen | seen |
| `H_first_K_with_C` | with both stacks, every vector has the `H` of the first | utv `utv_to_ut3` | seen | seen |
| `tied_third_mode` | a third mode of a group is left untied | utv `utv_to_ut3` | - | **not seen** |
| `tied_center_of_first` | a third mode of a group gets the center of the second | utv `utv_to_ut3` | - | **not seen** |
| `tied_second_group` | only the first group is tied | utv `utv_to_ut3` | - | seen |
| `mask_tied_second_group` | only the first group is treated as tied | utv `utv_to_ut3_masks` | - | seen |
| `mask_tied_width` | the second block of a tied mode has the width of `up`, also where `down` is wider | utv `utv_to_ut3_masks` | - | seen |
| `mask_tied_check` | the slots of a third mode of a group are not compared | `sharing._validate_group_tucker_rank_masks` | - | **not seen** |
| `mask_down_over_stack` | a down slot real at one frame is marked at all | utv `utv_to_ut3_masks` | seen | seen |
| `mask_bond_rank_zero` | an inner right bond of rank 0 gets one real slot | utv `utv_to_ut3_masks` | **not seen** | **not seen** |
| `mask_in_place` | without `K`, the caller's own right mask is changed | utv `utv_to_ut3_masks` | not seen (its masks are read-only) | seen |
| `up_left_leg_unmasked` | `U` is not masked on its left bond | `ufv_masking.ufv_apply_frame_masks` | seen | - |
| `fe_coordinates_unmasked_K` | with a stack `K` the coordinates are not masked | front `tangent_to_dense` | seen | - |
| `fe_open_right_prefix` | the real slots of the open right leg are taken to be the first ones | `tucker_tensor_train._open_legs_at_real_slots` | seen | - |
| `fe_open_right_stack` | a stack of frames with an open right leg gets past the check | front `tangent_to_dense` | seen (an `IndexError` comes instead) | - |
| `fe_none_K` | `masks=None` loses `K` in the masks returned | front `tangent_to_ut3` | seen | - |
| `fe_vector_packed` | the entries of a left vector are read in the order of the real slots | front `tangent_to_dense` | seen | - |
| `fe_covector_dense` | a covector is accepted | front `tangent_to_dense` | seen | - |
| `fe_covector_ut3` | a covector is accepted | front `tangent_to_ut3` | seen | - |
| `fe_covector_boundaries` | a covector is accepted | front `tangent_to_ut3_boundaries` | seen | - |
| `late_open_one_mode` | `d = 1`: the open right leg is not cut to its block | utv `utv_to_dense` | **not seen** | **not seen** |
| `late_open_rank_zero` | an open leg of rank 0 is an axis of size 1 | `tucker_tensor_train._open_legs_at_real_slots` | **not seen** | - |
| `late_companion_ties_nothing` | a companion whose groups all have one mode widens the second block | utv `utv_to_ut3` | - | **not seen** |
| `late_coordinates_in_place` | the caller's coordinates are divided by their size | utv `utv_to_ut3` | not seen (the frontend passes masked copies) | seen |

All snippets below start from:

```python
import numpy as np, t3toolbox.uniform as ut3, _uniform_reference as ref
from t3toolbox.backend.algebra.utv_operations import utv_to_dense, utv_to_ut3, utv_to_ut3_masks
from t3toolbox.backend.algebra.sharing import ufv_shared_frame_data
rng = np.random.default_rng(0)
```

### `tied_third_mode`, `tied_center_of_first`: a group of three modes

Every group in the tests is a pair.

```python
shape, groups = (4, 4, 4, 5), ((0, 1, 2), (3,))
m = ut3.UT3FrameMasks(*(np.ones((e, k), dtype=bool) for e, k in [(4, 3), (4, 2), (5, 4), (5, 4)]))
f, _ = ref.random_frame(rng, shape, masks=m, junk=0.0)
f = ref.orthonormal_frame(ut3.UT3FrameSupercores(f.supercores[0][[0, 0, 0, 3]], *f.supercores[1:], shape), m)
St = rng.standard_normal((4, 2, 3)); Hc = np.einsum('iarb,irj->iajb', f.supercores[1], St)
V, H = (A.copy() for A in ref.random_tangent(rng, f, m, junk=0.0).coordinates)
V[:3, :, :4] = St[:3] @ rng.standard_normal((3, 4))
tk, tt = utv_to_ut3(f.supercores, (V, H), ufv_shared_frame_data(f.supercores, (V, Hc), shape, m.data, groups))
```

| | The tensor, relative error | `tk[2] - tk[0]`, largest entry |
|---|---|---|
| right | 5e-16 | 0 |
| `tied_third_mode` | 3e-16 | 1.7 |
| `tied_center_of_first` | 0.39 | 0 |

### `mask_tied_check`: the third mode of a group

```python
down = np.array([[1, 1, 0], [1, 1, 0], [0, 1, 1]], dtype=bool); up, bond = np.ones((3, 3), dtype=bool), np.ones((4, 4), dtype=bool)
utv_to_ut3_masks((down, up, bond, bond), groups=((0, 1, 2),))          # returns masks; right: ValueError, mode 2 has other slots than mode 0
```

### `mask_bond_rank_zero`: an inner bond of rank 0

The frontend tests have such a frame, but look at its tensor only, and the slot claimed holds zeros. The masks are compared at positive ranks.

```python
m = [np.ones((e, k), dtype=bool) for e, k in [(3, 4), (3, 3), (4, 5), (4, 6)]]; m[3][1] = False
f, m = ref.random_frame(rng, masks=ut3.UT3FrameMasks(*m))
ut3.tangent_to_ut3(ref.random_tangent(rng, f, m), m)[1].tt_edge_mask.sum(-1)          # [5 6 11 6]; right: [5 5 11 6]
```

### `late_open_one_mode`: an open leg on a chain of one mode

```python
f, m = ref.random_frame(rng, (5,)); v = ref.random_tangent(rng, f, m)
ut3.tangent_to_dense(v, m, 'open', 'open')                              # (3, 5, 2), largest entry 2.42; right: the same shape, 3.57
utv_to_dense(f.supercores, v.coordinates, (5,), 'ones', 'open').shape   # (5, 11); right: (5, 6)
```

### `late_open_rank_zero`: an open leg of rank 0

```python
f, m = ref.random_frame(rng, legs=(0, 2))
ut3.tangent_to_dense(ref.random_tangent(rng, f, m), m, 'open').shape    # (1, 4, 5, 6); right: (0, 4, 5, 6)
```

### `late_companion_ties_nothing`: groups of one mode each

`test_groups_of_one_mode` has this for the masks. The cores are not tried, so nothing says that the two fit.

```python
f, m = ref.random_frame(rng, junk=0.0, orthonormal=True); v = ref.random_tangent(rng, f, m, junk=0.0); g = ((0,), (1,), (2,))
companion = ufv_shared_frame_data(f.supercores, v.coordinates, f.shape, m.data, g)
utv_to_ut3(f.supercores, v.coordinates, companion)[0].shape, utv_to_ut3_masks(m.data, groups=g)[0].shape   # (3, 8, 7), (3, 7); right: (3, 7, 7), (3, 7)
```

## The reading

`T(v; a, b)` is the sum of the `2 d` chains with the legs closed by `a`, `b`; `1` is ones.

### `test_tangent_tensor.py`

| Test | Its claim | Marks |
|---|---|---|
| `TestTangentToDense.test_definition` | `tangent_to_dense(v) = T(v; 1, 1)` at each `K + C`, also with one mode or a rank 0 | |
| `.test_boundary_legs` | with `a` or `a_c`, `b` or `b_c`: `T(v_kc; a_c, b_c)` | |
| `.test_open_legs` | an open leg is an axis: `T[k][α, ..., β] = T(v_k; e_α, e_β)`, α, β the real slots in order | missing (1, 2) |
| `.test_every_slot_real` | `masks=None` is the masks that are all true, closed and open | |
| `.test_vectors_of_any_size` | `T(s v) = s T(v)` for `s = 0, 1e200, 1e-200` in one stack | several claims |
| `.test_refuses_a_stack_of_frames_with_an_open_leg` | `C ≠ ()` and an open leg: `ValueError` | |
| `.test_refuses_what_does_not_fit` | no vector, or masks of another layout: refused | |
| `.test_refuses_a_closing_vector_that_does_not_fit` | a vector that is not `(rL,)` or `C + (rL,)`: refused, naming its side | |
| `TestTangentToUt3.test_definition` | the chain closed by `(a, 0)`, `(0, b)` is `T(v; a, b)` | argument |
| `.test_every_slot_real` | the same with `masks=None` | |
| `.test_masks` | `mm = mD⊕mU`, `mq = mL⊕mR` inside, and each leg's own block at the ends | missing (3) |
| `.test_the_legs_have_both_blocks` (expected failure) | `mq = mL⊕mR` at the ends as well | |
| `.test_refuses_what_does_not_fit` | as above | |
| `TestTangentToUt3Boundaries.test_definition` | `(a, 0)`, `(0, b)`, or `(I, 0)`, `(0, I)`, at each `K + C` | |
| `.test_default` | the defaults are `(1, 0)`, `(0, 1)` | twice |
| `.test_refuses_what_does_not_fit` | a vector of another shape, or no tangent vector: refused | |

### `test_backend_tangent_tensor.py`

| Test | Its claim | Marks |
|---|---|---|
| `TestUtvToDense.test_definition` | `utv_to_dense(v) = T(v; 1, 1)`, every slot real | |
| `.test_boundary_legs` | the same for each form of `a`, `b`, open legs included | missing (1) |
| `.test_refuses_what_does_not_fit` | vectors, coordinates or a mode size that do not fit: refused | input |
| `TestUtvToUt3.test_definition` | the chain closed by `(a, 0)`, `(0, b)` is `T(v; a, b)` | |
| `.test_messages_of_order_epsilon` (expected failure) | closed by `(a, a')`, `(b', b)`: `a dX b + a' (R...R) b + a (L...L) b'` | argument |
| `.test_tied` | with the companion the same tensor, and `B_i = B_j` for `i, j` in a group | several claims; correct could fail; argument; missing (4, 5) |
| `.test_a_zero_vector` | `T(0) = 0`, beside a vector that is not zero | |
| `.test_refuses_what_does_not_fit` | coordinates of another layout: refused | |
| `TestUtvToUt3Masks.test_definition` | `mn = mD⊕mU`, `mr = mL⊕mR` inside, and each leg's own block at the ends | missing (3) |
| `.test_tied_modes` | at a tied mode `mn = mD⊕mD`, at the wider of the two widths; the bonds as before | several claims; missing (4) |
| `.test_groups_of_one_mode` | groups of one mode each: the masks without groups | |
| `.test_the_legs_have_both_blocks` (expected failure) | `mr = mL⊕mR` at the ends as well | |
| `.test_they_are_the_masks_of_the_chain` | the chain at these masks, closed by `(a, 0)`, `(0, b)`, is `T(v; a, b)` at the frame's masks | helper |
| `.test_leaves_the_masks_it_is_given` | the caller's masks do not change | |
| `.test_refuses_what_does_not_fit` | masks of another layout, or unequal slots at tied modes: refused | missing (4) |
| `TestUtvToUt3Boundaries.test_definition` | `(a, 0)`, `(0, b)`, or `(I, 0)`, `(0, I)`, at each `K + C` | |
| `.test_default` | the defaults are `(1, 0)`, `(0, 1)` | twice |
| `.test_refuses_what_does_not_fit` | vectors or stacks that do not fit: refused | |

### The marks

**Several claims (3).**
- `test_vectors_of_any_size`: a zero vector, and vectors of sizes far apart. The backend has the first as a test of its own.
- `test_tied`: the tensor, and the equal Tucker cores.
- `test_tied_modes`: the slots of the second block, its width, and the bonds.

**A correct implementation could fail (1).** `test_tied`, at `nU = 5` and a down width of 3. The second block of a tied mode is 5 wide. Its last 2 slots are appended: the TT cores are zero there, and `utv_to_ut3_masks` does not mark them. The test compares the Tucker cores there too. With other finite numbers in those slots, different at the modes of a group, the tensor is right and the test is red (tried). Comparing the first `nD + 3` slots of the tied modes would do. In the same loop modes 0, 1 and 4 are compared with themselves.

**An input that cannot show its mistake (1).** `TestUtvToDense.test_refuses_what_does_not_fit` gives `(3, 5)` and `(3, 6)` to both sides. On the right `(3, 5)`, and on the left `(3, 6)`, are wrong in width as well as in stack. The two good pairs are among the four, so nothing is lost; the other two show nothing.

**An argument that the test makes itself (3); all hold.**
- Random `a`, `b` stand for every slot (header of the frontend file): both sides are bilinear in `(a, b)`, and a bilinear form that is not zero vanishes at a random pair with probability 0.
- `a dX b + a' X b + a X b'`: the product of the blocks `[[L, H], [0, R]]` and `[[0, U], [0, 0]]`, between `(a, a')` and `(b', b)`.
- The tied tensor: `U_i` over `V_i = S_i^T E` is `U_i S_i^T` over `E`. The library recovers `E` by least squares, which is unique only if the `S_i^T` of a group, stacked, have rank `nD`; the inputs have at least that many rows.

**A helper to study (1).** `random_tied_vector`, 16 lines: the frame, `S_i^T`, the centers and `E` have to be put together to see that its vector is tied. The header of the file gives the formula. `test_they_are_the_masks_of_the_chain` adds its own masks to it, with ranks chosen so that an orthonormal frame exists.

**A claim made twice (2).** `test_default`, in each file: `'ones'` on both sides is a case of the `test_definition` above it. New is only that it is the default.

**Expected and not found (5).** Each has a fault above that no test saw.
1. An open leg on a chain of one mode.
2. An open leg of rank 0: an axis of size 0.
3. The masks where an inner bond has rank 0.
4. A group of three modes: the tied chain, its masks, and the refusal at the third mode.
5. A companion whose groups tie nothing: the cores without it, of the widths that the masks have.

### The expected failures

In a copy with both causes repaired (both blocks marked at the ends; the coordinates not divided by their size), the three expected failures pass and every other test stays green. So they fail for the reason they give, and the other tests do not stand in the way of the repair. The factor of `test_messages_of_order_epsilon` was 2 or 4 in 200 random draws of that size, and never 1, so that the failure does not depend on the seed.

### Lines

| File | Tests | Helpers, with the tables of inputs |
|---|---|---|
| `test_tangent_tensor.py` | 140 | 49 |
| `test_backend_tangent_tensor.py` | 174 | 52 |
