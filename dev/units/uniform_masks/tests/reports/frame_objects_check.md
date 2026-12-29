# Check of the tests of frames, points, vectors and covectors as objects

Files: `tests/uniform/test_frame_objects.py` (32 tests) and `tests/uniform/test_backend_frame_objects.py` (19 tests). Both pass on the library as it is, and at 8 other sets of seeds. Two tests are expected failures, and fail for the reason written beside them.

73 faults were planted before the tests were opened. **2 are seen by neither file**, f06 and f52. Three more, planted after the reading to try a gap it suggested, are seen by neither file; they are counted apart (section 2).

## 1. The faults

Files: T `uniform/tangent_vectors.py`, M `uniform/masks.py`, K `backend/algebra/ufv_masking.py`, O `backend/algebra/ufv_operations.py`, V `backend/algebra/utv_operations.py`. "At a frame" is the class `_AtFrame`, which points, vectors and covectors share. The backend file is not expected to see faults of T and M, and the frontend file does not call `ufv_make_frame_masks`, `ufv_frame_widths` or `ufv_coordinate_shapes`. **no** marks a fault that neither saw.

| | What is wrong | Where | Frontend file | Backend file |
|---|---|---|---|---|
| f01 | `nD` of the right cores is not compared | T `UT3FrameSupercores.validate` | seen | no |
| f02 | `rR` of the up cores is not compared | T same | seen | no |
| f03 | the two bonds of a left core may differ | T same | seen | no |
| f04 | the stack of the up cores is not compared | T same | seen | no |
| f05 | a mode may be larger than `N` | T same | seen | no |
| f06 | `shape` is held as it was given, a list or numpy integers | T `UT3FrameSupercores`, when made | **no** | **no** |
| f07 | the largest mode size, not the width | T `N` | seen | seen |
| f08 | `nD` for `nU` | T `nU` | seen | no |
| f09 | `rL` for `rR` | T `rR` | seen | no |
| f10 | the first axis of the stack alone | T `UT3FrameSupercores.stack_shape` | seen | seen |
| f11 | `nD` for `nU` in the shape of `V` | T `coordinate_shapes` | seen | no |
| f12 | looks at `D` alone | T `UT3FrameSupercores.contains_jax` | seen | no |
| f13 | `shape` becomes `(N, ..., N)` | T `UT3FrameSupercores.to_numpy` | seen | no |
| f14 | the right cores stay on numpy | T `UT3FrameSupercores.to_jax` | seen | no |
| f15 | the copy shares the right cores | T `UT3FrameSupercores.copy` | seen | no |
| f16 | `shape` becomes `(N, ..., N)` | T same | seen | no |
| f17 | `rL` and `rR` exchanged in the text | T `UT3FrameSupercores` `repr` | seen | no |
| f18 | `C`, without `K` | T `stack_shape` of a vector | seen | no |
| f19 | does not look at the frame | T `contains_jax` at a frame | seen | no |
| f20 | the frame stays on numpy | T `to_jax` at a frame | seen | no |
| f21 | the frame stays on jax | T `to_numpy` at a frame | seen | no |
| f22 | the copy shares the frame | T `copy` at a frame | seen | no |
| f23 | the copy shares the pair | T same | seen | no |
| f24 | a covector comes back as a vector | T `to_numpy` at a frame | seen | no |
| f25 | a pair given as a list stays a list | T points, vectors, covectors, when made | seen | no |
| f26 | `stack[:-len(C)]`, which is `()` where there is no `C` | T `tangent_stack_shape` | seen | no |
| f27 | the first axis of `K` alone | T same | seen | no |
| f28 | a covector prints as a vector | T `repr` of a covector | seen | no |
| f29 | a stack `K` of centers is taken | T `UT3BasePointSupercores.validate` | seen | no |
| f30 | `rR` of `Hc` is not compared | T same | seen | no |
| f31 | the stack need not end in the frame's | T `UT3TangentSupercores.validate` | seen | no |
| f32 | `nD` of `H` is not compared | T same | seen | no |
| f33 | `nU` of `V` is not compared | T `UT3CotangentSupercores.validate` | seen | no |
| f34 | with `None` the frame is returned, not zero past the mode sizes | T `frame_apply_masks` | seen | no |
| f35 | the masks for `None` have `rL` and `rR` exchanged, so a frame with `rL != rR` is refused | T `_given` | seen | no |
| f36 | the masks for `None` have one stack axis, so a frame with two is refused | T `_given` | seen | no |
| f37 | `shape` becomes `(N, ..., N)` | T `frame_apply_masks` | seen | no |
| f38 | the frame keeps its padding | T `tangent_apply_masks` | seen | no |
| f39 | no parse: a covector is taken | T same | seen | no |
| f40 | the right mask is not copied | M `UT3FrameMasks`, when made | seen | no |
| f41 | the masks can be written to | M same | seen | no |
| f42 | the number of right masks is not compared with `d + 1` | M `validate` | seen | no |
| f43 | the stack of the up mask is not compared | M same | seen | no |
| f44 | the left mask need not be boolean | M same | seen | no |
| f45 | the place of the last real slot, which is the rank if there are no gaps | M `left_ranks` | seen | no |
| f46 | rank 0 is read as 1 | M `down_ranks` | seen | no |
| f47 | the first axis of the stack alone | M `stack_shape` | seen | no |
| f48 | left and right exchanged in the text | M `repr` | seen | no |
| f49 | the ranks of the first stack element alone | M `repr` | seen | no |
| f50 | the right mask stays on numpy | M `to_jax` | seen | no |
| f51 | `right[:-1]` for `right[1:]` | K `ufv_coordinate_masks` | seen | seen |
| f52 | the rank of the leg `right[d]` is not compared with `rR` | K `ufv_make_frame_masks` | **no** | **no** |
| f53 | an up rank 0 is made 1 | K same | no | seen |
| f54 | every stack element gets the largest left rank of the stack | K same | no | seen |
| f55 | `L` is not masked on its right bond | K `ufv_apply_frame_masks` | seen | seen |
| f56 | `D` is not masked past the mode sizes | K same | seen | seen |
| f57 | the leg `right[d]` is taken as all real | K same | seen | seen |
| f58 | the real right slots are taken to come first | K same | seen | seen |
| f59 | with two stack axes, the up mask of the first element of the second axis is used for all | K same | seen | seen |
| f60 | `R` is masked in place, so the caller's array changes | K same | seen | seen |
| f61 | no parse: a mode larger than `N`, or masks of numbers, are taken | K `ufv_apply_coordinates_masks` | no | seen |
| f62 | `V` is not masked past the mode sizes | K same | seen | seen |
| f63 | the leg `left[0]` of `H` is taken as all real | K same | seen | seen |
| f64 | `H` is not masked on its down edge | K same | seen | seen |
| f65 | broadcast to `C + K` and reshaped to `K + C` | K `ufv_coordinate_masks_over_stack` | seen | seen |
| f66 | without `K` the right masks are `right[:-1]` | K same | seen | seen |
| f67 | a stack that does not end in `C` is taken | K same | no | seen |
| f68 | `nU = min(n, r r)`, without `N` | K `ufv_frame_widths` | no | seen |
| f69 | `nD = n`, without `N` | K same | no | seen |
| f70 | `rL` and `rR` exchanged | O `ufv_coordinate_shapes` | no | seen |
| f71 | the first axis of the stack alone | O same | no | seen |
| f72 | where there is a `K`, the frame keeps its padding | V `utv_apply_masks` | seen | seen |
| f73 | `V` keeps its padding | V same | seen | seen |

The faults f34 to f39, f45, f46 and f51 to f73, 31 in all, were also run at three other sets of seeds: the same ones are seen, so none is seen by the luck of a draw.

### The two that no test saw

**f06, `shape` held as it was given.** The class makes `shape` a tuple of Python integers when a frame is made. Every test gives it as such a tuple, so nothing would notice if it stopped.

```python
cores = [np.random.randn(3, *c) for c in ((4, 9), (6, 5, 7), (6, 4, 6), (7, 4, 7))]
ut3.UT3FrameSupercores(*cores, [7, 8, 9]).shape             # right: (7, 8, 9), with a hash.      With the fault: [7, 8, 9], no hash
ut3.UT3FrameSupercores(*cores, np.array([7, 8, 9])).shape   # right: (7, 8, 9), Python integers.  With the fault: array([7, 8, 9])
```

**f52, a leg wider than its width.** `test_refuses_a_width_below_a_rank` puts the rank that is too large at edge 1 of each kind, which is never a boundary leg.

```python
ufv_make_frame_masks((1, 2), (1, 2), (1, 2, 1), (1, 2, 4), nD=2, nU=2, rL=2, rR=3)   # right[d] has rank 4, and there are 3 slots
# right: ValueError, rR=3 is too small.   With the fault: masks whose right ranks are 1, 2, 3
```

## 2. Three more, planted after the reading

| What is wrong | Where | What it does | What would see it |
|---|---|---|---|
| the masks for `None` get a stack `(1,)` where there is none | T `_given` | `frame_apply_masks(frame, None)` raises `ValueError` for every frame without a stack | the two tests `test_every_slot_real` with `stack=()` too |
| every number is 0.05 too large | T `UT3FrameSupercores.to_jax` | the frame on jax is another frame | numbers of one size in `test_to_jax_and_to_numpy`, see I1 |
| the rank of the leg `left[0]` is not compared with `rL` | K `ufv_make_frame_masks` | `left_ranks=(4, 2, 1)` with `rL=3` gives ranks 3, 2, 1 | the first and the last edge as well as the middle one, as for f52 |

## 3. The reading

The letters are explained below the tables.

### `test_frame_objects.py`

| Test | Its claim | Marks |
|---|---|---|
| **UT3FrameSupercores** | | |
| `test_parts_and_sizes` | the fields are the arrays given; `d, N, nD, nU, rL, rR, C, shape` are 3, 9, 4, 5, 6, 7, C, (7, 8, 9) | H1, N1 |
| `test_coordinate_shapes` | `((d, nU, N), (d, rL, nD, rR))`, whatever `C` is | |
| `test_repr` | the text holds the class, and each size as `name=number` | W |
| `test_refuses_parts_that_do_not_fit` | a size that two parts share, wrong in one of them, raises; safe and unsafe | H3 |
| `test_parts_are_not_replaced` | assigning to a field raises | |
| `test_copy` | `copy(F) = F`, and writing to `F` afterwards does not change the copy | H1 |
| `test_to_jax_and_to_numpy` | `to_jax(F) = F` with jax arrays, `to_numpy(to_jax(F)) = F` with numpy arrays | S, I1, H1 |
| `test_contains_jax` | true if and only if one of `D, U, L, R` is on jax | |
| `test_equality_is_refused` | `F == F`; `F == copy(F)` raises and names the function to use; `F` has no hash | S |
| **Points, vectors, covectors** | | |
| `test_parts_and_sizes_of_vectors_and_covectors` | the frame and `(V, H)` are those given; `d`, `shape`, whole stack `K + C`, tangent stack `K` | H1 |
| `test_parts_and_sizes_of_points` | the same for `(Vc, Hc)`, with stack `C` | H1 |
| `test_repr` | the text holds the class, the text of the frame, and `K` | W |
| `test_a_pair_given_as_a_list` | a list of two arrays is held as a tuple | |
| `test_refuses_parts_that_do_not_fit` | a size the pair shares with the frame, or `V` with `H`, wrong in one, raises; safe and unsafe | |
| `test_parts_are_not_replaced` | assigning to a field raises | |
| `test_copy` | as for a frame, with the class kept and the frame copied too | H1 |
| `test_to_jax_and_to_numpy` | as for a frame, with the class kept | S, I1, H1 |
| `test_contains_jax` | true if one of `V`, `H`, `R` is on jax, or all; false if none | |
| `test_equality_is_refused` | as for a frame | S |
| **UT3FrameMasks** | | |
| `test_parts_stack_and_ranks` | the masks are those given; rank of an edge = number of real slots, from 0 to the width; stack `C` | N3 |
| `test_repr` | the text holds the widths, the stack, and the rank of each edge or its range over the stack | W |
| `test_repr_while_jax_traces` | masks can be printed while jax traces (expected failure) | |
| `test_refuses_parts_that_do_not_fit` | `d`, `C`, `d + 1` bonds, booleans: wrong in one mask raises; safe and unsafe | |
| `test_never_changes` | writing to the arrays given does not change the masks; writing to the masks raises; assigning to a field raises | S |
| `test_equality` | equal entries give `==` and one hash; one slot moved in one mask gives `!=`; not equal to a bare tuple | S |
| `test_to_jax_and_to_numpy` | the same entries on the other library, there and back | S |
| **The functions** | | |
| `frame_apply_masks`, `test_definition` | each core is itself where its three (for `D`, two) legs are real and 0 elsewhere; the argument is not written to | S, P |
| `frame_apply_masks`, `test_every_slot_real` | with `None`: `D[i, :, j] = 0` for `j >= N_i`, and the rest as given | H1, N2 |
| `tangent_apply_masks`, `test_definition` | the same for the frame and for `(V, H)`, the masks repeated over `K` | S, P, H2, T |
| `tangent_apply_masks`, `test_every_slot_real` | with `None`: `D` and `V` are 0 past the mode sizes, and the rest as given | H1, N2 |
| `test_masks_that_do_not_fit` | masks that differ from the frame in one width, `d` or `C`, bare masks, no masks: raises | |
| `test_the_wrong_kind` | a frame is not a vector, a covector or a point, and the reverse: `TypeError` | |

### `test_backend_frame_objects.py`

| Test | Its claim | Marks |
|---|---|---|
| `ufv_coordinate_masks`, `test_definition` | row `i` is `down[i], up[i], left[i], right[i+1]` | |
| `test_refuses_masks_that_are_not_a_frames` | `d` rows of left or right, two stacks, three masks: raises | |
| `ufv_coordinate_masks_over_stack`, `test_definition` | at `(i, k, c)`: `down[i, c], up[i, c], left[i, c], right[i+1, c]`, for every `k` | |
| `test_refuses_stacks_that_do_not_fit` | the whole stack must end in `C`, and `C` be that of the masks | |
| `ufv_frame_widths`, `test_definition` | the widths are the ranks of the four matrices that a random point `(B, G)` of widths `N, n, r` gives | B |
| `ufv_make_frame_masks`, `test_from_sequences` | slot `j` is real if and only if `j < rank`; four small masks written out | N3 |
| `test_ranks_that_vary_over_a_stack` | the same at each edge of each element | |
| `test_refuses_a_width_below_a_rank` | a width one below a rank raises and names the width | I2 |
| `test_refuses_ranks_that_do_not_fit` | `d` against `d + 1`, one stack, integers: wrong in one of four raises | |
| `test_refuses_a_negative_rank_in_a_sequence` | `rank >= 0` | |
| `test_refuses_a_negative_rank_in_an_array` | the same in an array (expected failure: it is read as 0) | |
| `ufv_apply_frame_masks`, `test_definition` | as `frame_apply_masks` | S, P |
| `test_refuses_what_does_not_fit` | one width, `d`, `C` or a mode size wrong, or no masks: raises | |
| `ufv_apply_coordinates_masks`, `test_definition` | `V` is itself where `up` and the mode are real, `H` where `left, down, right` are, and 0 elsewhere; the argument is not written to | S, P, H2 |
| `test_refuses_what_does_not_fit` | one width, the stack or a mode size wrong, a frame's masks, or no masks: raises | |
| `ufv_coordinate_shapes`, `test_definition` | `((d,) + C + (nU, N), (d,) + C + (rL, nD, rR))` | |
| `test_refuses_what_is_not_a_frame` | cores whose widths differ, or two arrays: raises | |
| `utv_apply_masks`, `test_definition` | the frame and `(V, H)` masked as above, the masks repeated over `K` | S, P, H2, T |
| `test_refuses_what_does_not_fit` | one width, the stack of the coordinates or a mode size wrong, or no masks: raises | |

### The marks

| | Kind | Tests | What |
|---|---|---|---|
| S | several claims | 12 | The three equality tests and `test_never_changes` hold three claims each. The three `test_to_jax_and_to_numpy` test two functions at once, so a broken `to_jax` fails the test of `to_numpy`. The five definitions of masking also claim that the argument is not written to. All are short and can be followed; none needs splitting to be understood. |
| W | the text of a `repr` | 3 | `nD=4` and `down_ranks=[1-3 2 0-4]` pin a format, which a correct class could print otherwise. That each number is there, beside the right name, is the claim; it cannot be tested without some of the format. Mildest in points and vectors, where the text of the frame is compared with `repr(frame)`. |
| P | reads padding | 5 | "The input stays as it was" compares every slot of the argument. Masking in place (f60) changes only slots that are not real, so what is seen there is the padding of the caller's arrays, and nothing else could see it. I would keep it: the arrays are the caller's, and padding is what these functions are for. That the padding of the *result* is zero is likewise their stated purpose. |
| I1 | an input that hides a mistake | 2 | The two `test_to_jax_and_to_numpy` of arrays draw them with `random_frame`, junk of size 1000 included, and compare all slots together. `assert_close` scales its tolerance by the largest number, and on jax it is 1e-4: so an error of 0.2 to 0.4 passes in real entries of size 3 (measured 0.23, 0.39, 0.32, 0.29 for `D, U, L, R`). The conversion itself is right to 1e-7. No masks are used there, so `random_arrays` and `random_pair`, already in the file, would do, and the tolerance would be about 3e-4. |
| I2 | an input that hides a mistake | 1 | The rank that is too large is always at edge 1, never at a boundary leg or the last mode (f52, and the third fault of section 2). |
| B | a bound the test proves for itself | 1 | `ufv_frame_widths`: the argument holds. For random `B` and `G` the four ranks are `min(n, N)`, `min(r r, n, N)`, `r` and `r`, and each of `n`, `N`, `r r` is the smallest in some case. That a frame needs no more is shown; that the function gives no more is its docstring's statement, "the widths of the frame `ut3_orthogonal_representations` gives". |
| H1 | a helper to study | 9 | `assert_same` compares the first array within the mode sizes and the others everywhere. The reader has to look up why, and in `test_every_slot_real` the claim rests on it. |
| H2 | a helper to study | 3 | `coordinate_real_slots` is in both files with different arguments (a frame's masks; the four masks of the legs), and `random_tangent` of the reference module holds the same two lines. One function there, beside `frame_real_slots`, would serve all three. |
| H3 | a helper to study | 1 | The cases of `UT3FrameSupercores.test_refuses_parts_that_do_not_fit` are built by a loop over cores with functions in tuples and conditions on the name. The list written out for vectors is easier to read. |
| T | a claim made twice | 2 | The frame's half of the two definitions for a tangent repeats that of `*_apply_frame_masks` on the same seven frames, for each of three `K`: 21 cases a file. The claim is needed (f38, f72); three or four of the cases would hold it. |
| N1 | not found | | `shape` given as a list or as numpy integers becomes a tuple of Python integers (f06). |
| N2 | not found | | `None` for the masks of a frame without a stack, the commonest input (section 2). |
| N3 | not found | | Ranks on jax give masks on jax, as the docstring of `ufv_make_frame_masks` says; and the ranks of masks that are on jax. Neither is in `tests/test_dispatch.py`. |

No test asserts equal bits, agreement with the ragged layer, or a gauge. Errors are tested by type and by the name in them.

### Lines

| File | Helpers and constants | Tests | All |
|---|---|---|---|
| `test_frame_objects.py` | 53 | 364 | 515 |
| `test_backend_frame_objects.py` | 31 | 193 | 295 |

`setUp` is counted with the helpers. The rest is docstrings, imports and blank lines.
