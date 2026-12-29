# A check of the tests of `augmented_base_point`, `base_point_at_augmented_frame`

Files read: `tests/uniform/test_augmented_point.py` (18 tests, one an expected failure) and `tests/uniform/test_backend_augmented_point.py` (15). Both pass on the library as it is, and at 6 other sets of seeds.

**In short.** 35 faults were planted before the test files were opened. 31 are seen; **four are seen by neither file**: `a_zero_N`, `a_mixed_forms`, `f_block_up`, `f_block_right`. Two more were planted after the
reading, to confirm gaps seen there, and neither is seen: `late_haar_second`, `late_zero_sharing`. One test, `test_same_tensor`, fails on a correct implementation. No new fault of the library was found.

## 1. The faults

Each is one small change in its own copy of the package, checked to change a result or a refusal on a valid input, against a probe written from the mathematics before the tests were opened. The unchanged library
passes the probe. The edits are in `scratch/n63_check/make_faults.py`, the probe in `probe.py` beside it. Seven first candidates were dropped or rewritten: they changed no result, broke nearly every
call, or were refused further down by another `ValueError`.

`front` is `uniform/augmented_frames.py`, `back` is `backend/algebra/uniform_augmented_frames.py`. A dash: the fault is in code that the file does not call. "yes" is followed by the test that sees it, where it is only one.

| Fault | What | Where | Frontend file | Backend file |
|---|---|---|---|---|
| `a_mixed_stack` | a stack that mixes zero tensors and others is not refused | front `augmented_base_point` | yes, `test_limitations` | - |
| `a_zero_N` | from the zero tensor, the result is `max(shape)` wide on the mode axis, and not `x.N` | front `augmented_base_point` | **no** | - |
| `a_none` | `masks=None` is not read as "every slot is real" | front `augmented_base_point` | yes, `test_definition` | - |
| `a_mixed_forms` | Tucker ranks per mode beside TT ranks per bond and element are taken as both per edge | `uniform/masks.py` `_manifold_ranks` | **no** | - |
| `a_lower_unshared` | ranks are lowered as if no factor were shared | front `augmented_base_point` | yes, `test_sharing` | - |
| `a_tt_block` | the default width of the new TT blocks is that of the Tucker blocks | front `augmented_base_point` | yes, `test_widths` | - |
| `a_split` | `split` is `(Rb, Na)` | front `augmented_base_point` | yes | - |
| `a_tied_check` | untied factors are not refused | front `augmented_base_point` | yes, `test_sharing_is_checked` | - |
| `a_no_warning` | ranks are lowered in silence | front `augmented_base_point` | yes, `test_ranks_of_no_manifold_are_lowered` | - |
| `p_none` | `p_masks=None` is read at the widths of the new frame | front `base_point_at_augmented_frame` | yes, `test_without_masks` | - |
| `p_frame_none` | `masks=None` is not read as "every slot is real" | front `base_point_at_augmented_frame` | yes, `test_without_masks` | - |
| `e_legs_swapped` | the two legs are swapped when they have one width | back `ufv_empty_frame` | yes, `test_definition` | no |
| `e_N_check` | `N` is compared with the first mode size only | back `ufv_empty_frame` | no (`x.N` is never too small) | yes, `test_refuses_a_mode_axis_too_short` |
| `e_N_default` | the default `N` is the last mode size, and a short `N` is accepted | back `ufv_empty_frame` | no (it gives `N`) | yes, `test_refuses_a_mode_axis_too_short` |
| `f_rank_array` | ranks for each element: all take those of the first | back `_rank_array` | yes | yes |
| `f_left_pins` | new left columns are not made orthogonal to every old one | back `ufv_augmented_frame` | yes | yes |
| `f_group_masks` | shared modes with other real slots are not refused | back `ufv_augmented_frame` | no (its frames have prefix masks) | yes, `test_sharing_needs_one_layout` |
| `f_sharing_partial` | factors are tied only when all modes share one | back `ufv_augmented_frame` | yes, `test_sharing` | yes |
| `f_not_haar` | the new directions come from positive numbers, and are not uniform | `algebra/augmented_frames.py` `_seed_rows` | no | yes, `test_new_directions_are_uniform` |
| `f_end_slot0` | from the zero tensor, the unit end core has its one at slot 0, real or not | back `_end_core` | yes, `test_definition` | yes, `test_from_the_zero_tensor` |
| `f_zero_end` | from the zero tensor, the first right core stays zero | back `ufv_augmented_frame` | yes, `test_definition` | yes, `test_from_the_zero_tensor` |
| `f_below_check` | ranks below the old ones are looked for in the first element only | back `ufv_augmented_frame` | yes, `test_refuses_ranks_below_those_of_x` | yes, `test_refuses` |
| `f_block_up` | an up block too small cuts the ranks in silence | back `ufv_augmented_frame` | **no** | **no** |
| `f_block_right` | the same for a right block | back `ufv_augmented_frame` | **no** | **no** |
| `f_target_leg` | a right boundary rank other than 1 is not refused | back `ufv_augmented_frame` | yes, `test_limitations` | yes, `test_limitation_boundary_legs` |
| `f_layout_check` | of the old masks, only the down ones are compared with what the ranks give | back `ufv_augmented_frame` | no (its frames fit) | yes, `test_refuses_ranks_of_no_point` |
| `f_up_legs` | the new up directions are laid out on the left masks at their right bond | back `ufv_augmented_frame` | yes | yes |
| `f_mode_size` | the new down directions reach past the mode size | back `ufv_augmented_frame` | yes | yes |
| `f_two_axes` | a stack with two axes is not lined up with the mode sizes | back `ufv_augmented_frame` | yes, `test_definition` | yes, `test_definition` |
| `f_width_max` | the old block is as wide as `D` and `L`, though `U` or `R` is wider | back `ufv_augmented_frame` | no (its frames have one width) | yes |
| `c_place_up` | `Vc` goes to the first slots, and not to the first real ones | back `ufv_augmented_centers` | yes | yes, `test_definition` |
| `c_first_right` | the right axis of `Hc` is read from the first slots, and not the first real ones | back `ufv_augmented_centers` | yes | yes, `test_definition` |
| `c_junk` | the padding of the old `Hc` is not cleared, and lands in real slots | back `ufv_augmented_centers` | yes | yes, `test_definition` |
| `c_rank_check` | a frame with fewer right slots is not refused | back `ufv_augmented_centers` | yes, `test_refuses_smaller_ranks` | yes, `test_refuses` |
| `c_leg_right` | a frame with other slots at the right leg is not refused | back `ufv_augmented_centers` | yes, `test_refuses_other_legs` | yes, `test_refuses` |
| `late_haar_second` (after reading) | of several new directions on an edge, all but the first are the same for every seed | `algebra/augmented_frames.py` `_seed_rows` | **no** | **no** |
| `late_zero_sharing` (after reading) | from the zero tensor, `sharing` is forgotten | front `augmented_base_point` | **no** | - |

### Those that no test saw

All with `rng = np.random.default_rng(0)` drawn on in this order (`scratch/n63_check/demo.py`), and `random_t3`, `tied`, `frame_blocks` from the reference module.

**`a_zero_N`**

```python
x, m = random_t3(rng, (4, 5, 6), N=9, tucker_ranks=0, tt_ranks=np.array([1, 0, 0, 1]))
p, _, _ = ut3.augmented_base_point(x, m, (2, 3, 2), (1, 2, 2, 1))
print(x.N, p.frame.N, p.centers[0].shape)
```

Returned: `9 6 (3, 4, 6)`. Right: `9 9 (3, 4, 9)`, since the signature has one `N` for `x`, the frame and the centers. `test_widths` has this input, with `N=7`, and compares the four rank widths but not `p.frame.N`. One more entry in its
last line sees it.

**`a_mixed_forms`**

```python
y, ym = random_t3(rng, (4, 5, 6, 4), (2,), tucker_ranks=2, tt_ranks=np.array([1, 2, 2, 2, 1]))
ut3.augmented_base_point(y, ym, (3, 3, 3, 3), np.array([[1, 1], [3, 3], [3, 4], [3, 3], [1, 1]]))
```

Returned: `TypeError: manifold_ranks: tt_ranks must be a sequence of integers`. Right: a frame of these ranks. In every test the two rank arguments have one form. A row in `augmentations` sees it.

**`f_block_up`**

```python
z, zm = random_t3(rng, (4, 5, 6), tucker_ranks=2, tt_ranks=np.array([1, 1, 2, 1]))         # up ranks (1, 2, 2)
_, masks, _ = ut3.augmented_base_point(z, zm, (2, 2, 2), (1, 2, 2, 1), tucker_block=0)
```

Returned: up ranks `(1, 2, 2)`. Right: `ValueError`, since the up ranks at these ranks are `(2, 2, 2)` and there is no slot for the new one. No down core gains a slot here, so only the up check can refuse.

**`f_block_right`**

```python
w, wm = random_t3(rng, (4, 5, 6), tucker_ranks=np.array([2, 2, 1]), tt_ranks=np.array([1, 2, 3, 1]))    # left (1, 2, 3, 1), right (1, 2, 1, 1)
_, masks, _ = ut3.augmented_base_point(w, wm, (3, 3, 3), (1, 3, 3, 1), tt_block=1)
```

Returned: right ranks `(1, 3, 2, 1)` beside left ranks `(1, 3, 3, 1)`. Right: `ValueError`, since bond 2 gains two right slots.

**`late_haar_second`**

```python
x, m = random_t3(np.random.default_rng(0), (6, 6, 6), n=4, r=4, tucker_ranks=1, tt_ranks=1)
q = []                                              # the second new direction of mode 0
for seed in range(200):
    p, masks, _ = ut3.augmented_base_point(x, m, (3, 3, 3), (1, 3, 3, 1), seed=seed)
    q.append(frame_blocks(p.frame, masks)[0][0][2])
print(np.abs(np.mean(q, axis=0)).max())
```

Returned: `0.64`. Right: `0.03`, since the mean of a uniform direction is zero. `test_new_directions_are_uniform` has one new direction on each edge it reads. Whether a second one is worth a test is a judgement.

**`late_zero_sharing`**

```python
v, vm = tied(*random_t3(rng, (4, 5, 4), tucker_ranks=0, tt_ranks=np.array([1, 0, 0, 1]), junk=1.0), 'aba')
p, masks, _ = ut3.augmented_base_point(v, vm, (3, 3, 3), (1, 3, 3, 1), sharing='aba')
D = frame_blocks(p.frame, masks)[0]
```

Returned: `D[0]` and `D[2]` differ by up to 1.4. Right: they are equal. `sharing` and the zero tensor are each tested, and not together, though the zero tensor has a branch of its own.

## 2. The reading

| Test | Its claim in one line | Marks |
|---|---|---|
| **frontend** `TestAugmentedBasePoint.test_definition` | the frame is orthonormal, has the ranks asked for and the legs of `x`, and each of the `2d` centers gives `T(x)` with open legs | helper |
| `test_split` | on the slots before `split` alone it is a point of `x`, at the ranks of `x`; elsewhere the centers are 0 | |
| `test_widths` | `split = (min(n, N), r)`, or `(0, r)` for the zero tensor, and the widths are `split` plus the blocks, for any ranks | |
| `test_refuses_a_block_too_small` | a gain of 2 fits a block of 2 and not one of 1 | |
| `test_seed` | equal seeds give equal `D_i^T D_i`, another seed another, and still a point of `x` | |
| `test_ranks_of_no_manifold_are_lowered` | `(5,5,5), (1,5,5,1)` on `(3,6,7)` becomes `(3,5,5), (1,3,5,1)`, with a warning | |
| `test_sharing` | `D_0 = D_2`, of rank 4 where mode 0 alone allows 2, and still a point of `x` | |
| `test_sharing_is_checked` | `D_0 != D_2` in one element raises in safe mode, and not in unsafe mode | |
| `test_ranks_of_x_not_minimal_from_the_right` | ranks at least those of `x` are accepted, also when `x` has slack on its right (expected failure) | |
| `test_refuses_ranks_below_those_of_x` | one rank below that of `x`, in one element, raises | |
| `test_limitations` | a leg of rank other than 1, of `x` or asked for, raises; so does a stack that mixes rank 0 and others | several claims |
| `test_refuses_masks_that_do_not_fit` | masks of another layout than `x` raise in unsafe mode too | |
| **frontend** `TestBasePointAtAugmentedFrame.test_definition` | the frame is the one given, and the real blocks of the centers are the old ones, padded with 0 | helper |
| `test_without_masks` | the same with `None` for either masks, or both | |
| `test_same_tensor` | at a frame that holds that of `p`, the point has the tensor of `p` | a correct implementation could fail; made twice |
| `test_refuses_smaller_ranks` | an edge with fewer real slots than that of `p`, in one element, raises | |
| `test_refuses_other_legs` | a leg with as many real slots, but other ones, raises | |
| `test_refuses_what_does_not_fit` | other mode sizes or stack, or masks of another width, raise | |
| **backend** `TestUfvEmptyFrame.test_definition` | no Tucker slots, and real bonds only at the two legs, which are as given | |
| `test_use_jax` | `use_jax` picks the kind of array | |
| `test_refuses_a_mode_axis_too_short` | `N < max(shape)` raises | |
| **backend** `TestUfvAugmentedFrame.test_definition` | the masks are `[old, new first]` with the ranks expected; in the old slots each core is the old one padded with 0; all is orthonormal | several claims |
| `test_from_the_zero_tensor` | from the empty frame: orthonormal, of the ranks asked for, with its legs | an input that cannot show |
| `test_widths` | `nD = nU = Na + Ka`, `rL = rR = Rb + Kb`, for any ranks | |
| `test_new_directions_are_uniform` | `E q = 0`, `E q q^T = (I - Q^T Q) / p` over 200 seeds | identity (holds) |
| `test_sharing` | `D_0 = D_2`, orthonormal, with the old rows first | |
| `test_sharing_needs_one_layout` | modes of one label with other slots, ranks or sizes raise | |
| `test_refuses` | a block too small, a rank below the old one, or ranks of a wrong form or type, raise | several claims; an input that cannot show |
| `test_refuses_ranks_of_no_point` | up, left or right ranks that the down and TT ranks do not give raise | |
| `test_limitation_boundary_legs` | a leg of rank other than 1, old or asked for, raises | |
| **backend** `TestUfvAugmentedCenters.test_definition` | the real blocks of the centers are the old ones, padded with 0 | helper |
| `test_zero_tensor` | `None` gives centers of 0 | |
| `test_refuses` | an edge with fewer real slots, or a leg with other ones, in one element, raises | |

### The marks

**Several claims (3).** `test_limitations` has three limitations under one name, each in named rows: a light mark. The backend's `test_refuses` is a table of eight options against four rules, and its label is the
option and not the rule. The backend's `test_definition` compares `split`, where the old slots are, the order of the new ones, the ranks, the old cores and the orthonormality. Its docstring needs three sentences. The masks (the first
four) and the cores (the last two) would make two tests.

**A claim that a correct implementation could fail (1).** `test_same_tensor` takes `p` from `ut3.MANIFOLD.base_point(x)` and the frame from `ut3.augmented_base_point(x)`, and relies on the two choosing the same basis for the frame of `x`. No signature
says so. A copy in which `augmented_base_point` turns the sign of the first Tucker direction (`D`, `L`, `R` and `Hc` together, so that it is as good a frame of the same point) passes every other test and fails this one. The slots before `split` give a `p`
whose frame is held for certain: `test_split` has the lines.

**An input that cannot show its mistake (2).** The backend's `test_refuses` says "one of the four kinds of edges", but `tucker_block=1` is refused at the down cores and `tt_block=0` at the left ones, before the up and the right ones are looked at: `f_block_up` and `f_block_right`
pass. The two inputs above are refused at the up and at the right edge alone. In `test_from_the_zero_tensor` the expected legs are read from the masks that `ufv_empty_frame` returned, so legs swapped there are swapped on both sides
(`e_legs_swapped`); comparing with `legs` itself would see it. Light, since the test of `ufv_empty_frame` has legs of two widths. The other inputs do what they are there for, at the other seeds as well.

**A bound or identity that the test proves for itself (1, it holds).** The moments of a uniform direction: by symmetry the mean is 0 and the second moment is a multiple of the projector onto the complement, of trace 1. An entry of `q` has variance at most `1/p`, and `q_a q_b` at most
`E q_a^2 q_b^2 <= 3 / (p (p + 2)) <= 1/p`. So the room is at least five standard deviations of the mean. It sees the two moments of one new direction in mode 1.

**A helper to study (3).** `assert_point`: that each of the `2d` centers alone gives the tensor is the definition, and the module docstring has the picture; the reshape with `np.delete` took a moment (it is for cores with an axis of size 0). `larger_frame`, with the
branch `if name == 'narrower'` in the test that uses it: `p` is drawn, its masks are widened, and it is drawn again. I had to work out that the slots now lie beyond the new width. The backend's `old_and_new` returns four things and does the same as `larger_frame`.

**A claim made twice (1).** `test_same_tensor` follows from the two definitions, but for the choice of basis above.

**Expected and not found (6).**

- The mode width of the result, `p.frame.N == x.N`: `a_zero_N`.
- Ranks per edge for one argument and per element for the other: `a_mixed_forms`.
- A block too small at the up edges, or at the right ones, alone: `f_block_up`, `f_block_right`.
- `sharing` together with the zero tensor: `late_zero_sharing`.
- Two or more new directions on an edge being uniform: `late_haar_second`.
- That traced masks are refused by `augmented_base_point`, which its docstring states. Not tried here (numpy only); perhaps a row of the table for jax.

The expected failure fails for the reason its comment gives. It asserts that the call should work. If the finding is settled as a limitation instead, the test turns into a refusal.

A copy with other junk in all the padding of the frames and centers that the backend returns passes both files, as it should.

### Lines

Lines that are not blank. `setUp` is not counted.

| File | Helpers | Tests | Tables of inputs |
|---|---|---|---|
| `test_augmented_point.py` | 55 | 190 | 3 (and `augmentations`, 12, counted with the helpers) |
| `test_backend_augmented_point.py` | 20 | 169 | 9 |
