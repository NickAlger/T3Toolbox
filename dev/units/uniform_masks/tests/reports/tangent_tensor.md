# Tests of `tangent_to_dense`, `tangent_to_ut3` and `tangent_to_ut3_boundaries`

`tests/uniform/test_tangent_tensor.py` (frontend, 17 tests) and `tests/uniform/test_backend_tangent_tensor.py` (backend, 20 tests); about 2 to 3 s each, start-up included. Three are expected failures: two for finding 64, one for finding A below.

The expected tensor is the reference module's `dense_tangent_element`, the sum of the `2d` chains. The chain of `tangent_to_ut3` is closed by `(a, 0)` and `(0, b)` with random `a`, `b`, which shows the claim for every slot of the frame's legs.

## Findings

No wrong tensor was found for the closings `(a, 0)`, `(0, b)`.

### A. A message of order ε comes out multiplied by the size of the coordinates

The chain should be the coefficient of ε in `(a + ε a')(X + ε dX)(b + ε b')`, that is `a dX b + a' X b + a X b'`. `utv_to_ut3` divides `V` and `H` by `s`, a power of 2 near their largest entry, and multiplies the last TT core by `s`. That is right for `a dX b`, which has one coordinate in every term. The other two terms have none, and come out as `s a' X b` and `s a X b'`.

```python
frame, m = ref.random_frame(rng); v = ref.random_tangent(rng, frame, m)
y, y_masks = ut3.tangent_to_ut3(v, m)      # then both blocks marked real at the two legs, as finding 64 asks
# closed on the left by (0, a') and on the right by (0, 1):  the result / (a' X 1) = 2.0 at every entry, and s = 2.0
```

- It does not show in the frontend today, since the masks drop those slots (finding 64). **Repairing the masks alone would make it a wrong answer.** The two belong to one repair.
- In the backend, where there are no masks, it shows today. There `s` is also read from the entries past the mode sizes: with `N > shape[i]` and junk of size 1e3 there, the factor was 1024.
- `ut3_pushforward` has no such factor (ratio 1.0).
- The docstring of `utv_to_ut3` says that the last core is multiplied by `s`, and not that this changes what the second block of the left leg and the first block of the right leg mean. It says that the ragged `tv_to_t3` scales in the same way; I did not run that one.
- Held by the expected failure `TestUtvToUt3.test_messages_of_order_epsilon`.

### B. Finding 64 holds here, and two things rest on it

The end masks have one block each. Held by `test_the_legs_have_both_blocks` in both files. When it is repaired:

- The docstring of `tangent_to_ut3` says "Closed with ones, the result is the vector's tensor closed with ones", and its example calls `to_dense(y, y_masks)`. With both blocks marked, that differs from the vector's tensor by 54 % on a random input. `(1, 0)` and `(0, 1)` still give it. My tests do not assert the sentence.
- `tests/uniform/test_pushforward.py::test_definition` closes the legs with random vectors in **both** blocks and expects only the halves `a` and `b` to count. It holds only because the masks drop the rest: with both blocks marked it is off by 25 %. It should close with `(a, 0)` and `(0, b)`, as its backend twin does.

### C. Small things

- Two refusals do not name the function called. `utv_to_dense` with a mode size above `N` says `ut3_to_dense: shape=(4, 5, 9) does not fit ...`. `utv_to_ut3_masks` with unequal down masks in a group says `Tucker rank masks must be equal within a sharing group ...`. The refusal of a closing vector names no function either, as `pushforward.md` reports.
- The docstring of `utv_to_dense` defines it as "the uniform twin of `tv_to_dense`", and the example of `utv_to_ut3_boundaries` imports the old `uniform_tucker_tensor_train`.

## Results that stand only in the tests

- The tied chain has the tensor of the vector: with `Hc_i = U_i S_i^T` and `V_i = S_i^T E`, the term `U_i` over `V_i` equals `Hc_i` over `E`. One line, and used by the library too.
- `a dX b + a' X b + a X b'`, where `X` on the left of the varied core is the chain of the `L` and on its right that of the `R`: the product of the block cores `[[L, H], [0, R]]`, written out.

## In the older tests and left out

Reading them added one row: the masks of a T3 given for those of a frame (`TestTangents`).

- `TestTheChainOfATangent.test_every_site_is_one_block_core`: every core entry by entry, with the place of `s`. The cores are one of many representations, and the test would forbid a repair of finding A. What this leaves untested is what the scaling is for, blocks of comparable size; it cannot show in the tensor, and belongs with the accuracy of the retraction.
- The same class, `test_cut_in_two`: a claim about `segment` and `concatenate`, on any T3. `test_projected_onto_the_points_frame` and `test_transported`: the family of `project_ambient` and `transport`. `test_joined_to_the_points_legs`: here `(I, 0)` and `(0, I)` are compared themselves.
- `to_dense()` of the chain with plain ones (`test_closed_by_the_points_vectors`): see B.
- The end masks with one block `False` (`TestExactMasks`, `test_the_masks`, `TestDoubledRankToDense`): finding 64. The own block of each leg is compared exactly.
- `TestDoubledRankToDense`: the point plus the vector is a sum of coordinates, for `tangent_add`; the zero tensor concerns the T3-SVD and the retraction; `jit` is a row of `test_dispatch.py`; four modes show nothing that three do not.
- `TestJunkInTheEndCores`: `L[d-1]` and `R[0]` do not matter, bit for bit. Here they are random, and the expected tensor does not read them.
- Comparisons with the ragged layer: the layers are not compared.

## The fault script

Each function against its own test class. Every line is as wanted, so none needs an answer.

| Target | Red, as wanted | Green, as wanted |
|---|---|---|
| `tangent_to_dense` | `forget:masks`, `ignore:left_boundary`, `ignore:right_boundary` | `nudge`; `junk` (nothing to change) |
| `tangent_to_ut3` | `forget:masks` | `nudge`, `junk` |
| `tangent_to_ut3_boundaries` | `ignore:left_boundary`, `ignore:right_boundary` | `nudge`; `junk` (nothing to change) |
| `utv_to_dense` | `ignore:left_boundary`, `ignore:right_boundary` | `nudge`; `junk` (nothing to change) |
| `utv_to_ut3` | `ignore:shared_data` | `nudge`; `junk` (nothing to change) |
| `utv_to_ut3_masks` | `forget:frame_masks`, `ignore:K`, `ignore:groups` | `nudge`, `junk` (nothing to change) |
| `utv_to_ut3_boundaries` | `ignore:left_boundary`, `ignore:right_boundary` | `nudge`; `junk` (nothing to change) |

Ten faults planted by hand in the backend (a block dropped, `s` not restored, `s = 0` for a zero vector, another group's center, the masks of `up` at a tied mode, the group check dropped, ...) are all seen by the backend file. A change that is allowed, another value of `s`, stays green. The files pass at five other sets of seeds, and the signature check has no finding.

## The guidance page and the reference module

- The reference module has no tied vector at a frame. `random_tied_vector` here does nearly what `tied_point` and `random_tied_tangent` in `test_backend_project_ambient_transport.py` do; the retraction and the gauge projections will want it too.
- `dense_tangent` takes a closing vector for all or for each frame, and `dense` takes one for each element of the stack. So comparing a chain at random closings needs a loop over `dense_tangent_element`, which each file has.
- A frame on which every slot is real needs its masks written out; `random_frame` could take a word for it.

## After the check (`tangent_tensor_check.md`)

The seven faults that neither file saw were planted again in a copy of the package. Each is now seen: the first three and the last by the backend file, `late_open_rank_zero` by the frontend file, the other two by both. The fault script was run again on the seven functions, with the same table as above. The files pass at five other sets of seeds, and the signature check has no finding.

Changed:

- `tied_third_mode`, `tied_center_of_first`: the tied inputs have six modes, a group of three, a group of two and a mode alone.
- `mask_tied_check`: the refusal is tried with each of the three modes of a group as the one that differs.
- `mask_bond_rank_zero`: the frontend's `test_masks` has an inner edge of rank 0 of each kind at one frame, and the backend has `test_rank_zero`.
- `late_open_one_mode`: the tests of open legs, in both files, also have a chain of one mode.
- `late_open_rank_zero`: a frontend test that such an axis has size 0, on each side.
- `late_companion_ties_nothing`: a backend test of the cores with such a companion, their widths and their tensor.
- "A correct implementation could fail", `test_tied`: right, the test looked at padding. It now compares the first `nD + 3` slots, and no mode with itself. With random numbers in the appended rows of `V`, different at each mode, both files stay green.
- "An input that cannot show its mistake": the vector for each `K` now has the width of its side.
- "A helper to study": the docstring of `random_tied_vector` gives the construction in order. The 16 lines are the definition of a tied vector, and two tests use them.

Not taken:

- "Several claims", `test_vectors_of_any_size`: it is one claim, `T(s v) = s T(v)`, and `s = 0` is a case of it.
- "Several claims", `test_tied` and `test_tied_modes`: the first is the stated return of one call, a tied T3 with the tensor of the vector; the second is one mask, whose width, slots and unchanged bonds are read together. Split, each half would build the same input again.
- "A claim made twice", `test_default`: which closing is the default is a claim of its own, and no other test calls the function without arguments.
- The frontend file does not see `mask_in_place`, `late_coordinates_in_place` and `open_left_axis_K`: at the frontend nothing is wrong then, except for `open_left_axis_K` with a first axis of `K` longer than `rL`. The backend file sees all three.
- The arguments that the tests make themselves: they hold, as the check says, and the files or this report give each. The check adds one condition, that the stacked `S_i^T` of a group have rank `nD`; the random ones do.
