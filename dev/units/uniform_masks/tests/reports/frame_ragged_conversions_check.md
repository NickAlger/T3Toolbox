# Check of the tests of to and from the ragged layer: frames, points, vectors, covectors

Checked: `tests/uniform/test_frame_ragged_conversions.py` (frontend, 14 test methods, 26 when run, since points, vectors and covectors share theirs) and
`tests/uniform/test_backend_frame_ragged_conversions.py` (backend, 20). Both pass on the library, at their own seeds and at 12 other sets of seeds.

32 faults were chosen before the test files were opened, and two were not seen (`a05`, `a07`). Five more were planted after the reading, to try gaps it suggested; four of those were
not seen (`g01`, `g02`, `g04`, `g05`). So 6 of 37 were not seen. Five of the six are gaps in the inputs; `g04` changes memory and no number. No function was found to give a wrong
number. Two statements about default widths are false (last section).

## 1. The faults

Each was first shown to change a result or a refusal on a valid input. "n/a": the fault cannot show through the functions that file calls. Every entry, "yes" and "no", came out the
same at three other sets of seeds.

| Name | What | Where | Frontend file | Backend file |
|---|---|---|---|---|
| a01 | the down slots are read as a prefix, not through the mask | `ut3frame_to_t3frame` | yes | yes |
| a02 | every stack element is read through the masks of element 0 | `ut3frame_to_t3frame` | yes | yes |
| a03 | the last left core ends on the right mask of bond `d` | `ut3frame_to_t3frame` | yes | yes |
| a04 | two stack axes come back exchanged in the nested tuple | `ut3frame_to_t3frame` | yes | yes |
| **a05** | **an up edge of rank 0 comes back with rank 1** | `ut3frame_to_t3frame` | **no** | **no** |
| a06 | one mode: the right leg is read at bond 0 | `ut3frame_to_t3frame` | yes | yes |
| **a07** | **a stack axis of size one is dropped from the nested tuple** | `ut3frame_to_t3frame` | **no** | **no** |
| a08 | the shapes of the arguments are not checked | `ut3frame_to_t3frame` | n/a, the frontend checks first | yes |
| a09 | the first right core starts on the left mask of bond 0 | `ut3frame_to_t3frame` | yes | yes |
| b01 | the up mask claims the largest rank on every edge (the tensor is unchanged) | `t3frame_to_ut3frame` | yes | yes |
| b02 | the right mask at bond `d` has the left rank | `t3frame_to_ut3frame` | yes | yes |
| b03 | the left leg's mask has at most one real slot | `t3frame_to_ut3frame` | yes | yes |
| b04 | an `nU` that is too small is widened, not refused | `t3frame_to_ut3frame` | yes | yes |
| b05 | the last left core, which no tangent's tensor uses, is zero | `t3frame_to_ut3frame` | yes | yes |
| b06 | the default `rL` does not cover the right leg | `t3frame_to_ut3frame` | **no**, though it shows there | yes |
| c01 | `V` is not cut to the mode sizes | `ut3coordinates_to_t3coordinates` | yes | yes |
| c02 | the first and the last stack axis come back exchanged | `ut3coordinates_to_t3coordinates` | yes | yes |
| c03 | the down mask of stack element 0 is used for every element | `ut3coordinates_to_t3coordinates` | yes | yes |
| d01 | the default `rL` does not cover the right leg | `t3coordinates_to_ut3coordinates` | n/a, given the frame's widths | yes |
| d02 | an `nD` that is too small cuts `H`, and is not refused | `t3coordinates_to_ut3coordinates` | n/a, the frame refuses first | yes |
| d03 | an `N` that is too small is widened, not refused | `t3coordinates_to_ut3coordinates` | n/a, the frame refuses first | yes |
| e01 | the nested tuple has the order `C + K` | `ut3tangent_to_t3tangent` | yes | yes |
| f01 | a covector comes back as a vector | `to_t3cotangent` | yes | n/a |
| f02 | a covector becomes a vector | `from_t3cotangent` | yes | n/a |
| f03 | `nD` and `nU` exchanged | `from_t3cotangent` | yes | n/a |
| f04 | `rL` and `rR` exchanged | `from_t3basepoint` | yes | n/a |
| f05 | the TT centers are computed from the Tucker centers, as at a consistent point with an orthonormal frame | `from_t3basepoint` | yes | n/a |
| f06 | an orthonormal frame is demanded | `_to_ragged` | yes | n/a |
| f07 | `masks=None`: the down and up widths exchanged | `_given` | yes | n/a |
| f08 | `masks=None`: the right leg has one real slot | `_given` | yes | n/a |
| f09 | a stack with two axes is unpacked one level deep, and raises | `to_t3frame` | yes | n/a |
| f10 | two axes of `K` are laid down in the other order | `from_t3tangent` | yes | n/a |
| *after the reading* | | | | |
| **g01** | **a down edge of rank 0 comes back with rank 1** | `ut3frame_to_t3frame` | **no** | **no** |
| **g02** | **a given `rL` that holds every left bond is refused if the right leg is wider** | `t3frame_to_ut3frame` | **no** | **no** |
| g03 | the right slots of `H` are read as a prefix | `ut3coordinates_to_t3coordinates` | yes | yes |
| **g04** | **the vectors at one frame each get a copy of its arrays** | `ut3tangent_to_t3tangent` | **no** | **no** |
| **g05** | **a stack axis of size one is dropped from the nested tuple** | `ut3coordinates_to_t3coordinates` | **no** | **no** |

Two changes that a correct function may make were tried as well, and all tests stayed green, as they should: junk in the padding that `_pad_stack` makes, and a nudge of relative
size 1e-14 there.

### The six that were not seen

```python
import numpy as np, t3toolbox as t3t, t3toolbox.uniform as ut3
from t3toolbox.backend.algebra.ufv_conversions import *
R = np.random.default_rng(0).normal
def uniform(d=2, C=(), K=()):                        # every rank width is 2, both modes have size 3
    F = [R(size=(d,) + C + t) for t in ((2, 3), (2, 2, 2), (2, 2, 2), (2, 2, 2))]
    return F, (R(size=(d,) + K + C + (2, 3)), R(size=(d,) + K + C + (2, 2, 2))), [np.ones((n,) + C + (2,), bool) for n in (d, d, d + 1, d + 1)]

r = (1, 1, 5)                                        # a ragged frame f: left ranks 1, 1, 1 and right ranks 1, 1, 5
f = t3t.T3Frame((R(size=(2, 3)),) * 2, tuple(R(size=(1, 2, r[i + 1])) for i in (0, 1)), (R(size=(1, 2, 1)),) * 2, tuple(R(size=(r[i], 2, r[i + 1])) for i in (0, 1)))
```

| Fault | Input | The faulty copy returns | Right |
|---|---|---|---|
| a05 | `F, x, m = uniform(); m[1][0] = False; ut3frame_to_t3frame(F, (3, 3), m)` | `U[0]` of shape `(2, 1, 2)`, made of padding | `(2, 0, 2)` |
| g01 | the same with `m[0][0] = False` | `D[0]` of shape `(1, 3)`, made of padding | `(0, 3)` |
| a07 | `F, x, m = uniform(C=(1,)); ut3frame_to_t3frame(F, (3, 3), m)` | the four families of cores, without the outer tuple; `ut3.to_t3frame` then raises `TypeError` | a tuple of length 1 that holds them |
| g05 | `F, x, m = uniform(K=(1,))`, then `ut3.to_t3tangent` of that vector | `ValueError` | a tuple with one `T3Tangent` |
| g02 | `ut3.from_t3frame(f, rL=1)` | `ValueError`, "needs rL >= 5" | a frame with `rL = 1`: every left rank is 1 |
| g04 | `F, x, m = uniform(K=(2,)); a, b = ut3tangent_to_t3tangent(F, x, (3, 3), m)` | `a[0][0][0] is b[0][0][0]` is `False` | `True`: "the vectors at one frame share its arrays" (docstring) |

And `b06`, which the backend file sees and the frontend file does not: `ut3.from_t3frame(f)[0].rL` is 1 in the faulty copy and 5 in the library.

## 2. The reading

F is the frontend file, B the backend file. "Real blocks" are the entries at the real slots, core by core, read by the reference module.

| Test | Its claim in one line | Marks |
|---|---|---|
| F `TestFromT3Frame.test_definition` | real blocks of `from(a)` at `c` = cores of `a[c]`; masks are the first `rank` slots; widths = `max(1, largest rank)` | several claims; not true of the function in general; input |
| F `TestFromT3Frame.test_widths` | a given width is the width, the others keep their default, and the real blocks are the same | input |
| F `TestFromT3Frame.test_refuses_a_width_that_would_truncate` | width = largest size - 1 raises, naming the width | |
| F `TestFromT3Frame.test_refuses_what_is_not_a_ragged_frame` | a uniform frame, a ragged vector and bare arrays raise `TypeError` | |
| F `TestToT3Frame.test_definition` | `to(F, m)[c]` = real blocks of `F[c]`, nested like `C` | input |
| F `TestToT3Frame.test_without_masks_every_slot_is_real` | `to(F, None)` = `to(F, all true)`, by the blocks | |
| F `_FromRagged.test_definition` (3 classes) | as for the frame, and the real blocks of the pair at `s` in `K + C` = the ragged pair at `s` | several claims; not true of the function in general; input; helper |
| F `_FromRagged.test_widths` (3) | as for the frame, with a stack `K + C` | input |
| F `_FromRagged.test_refuses_a_width_that_would_truncate` (3) | as for the frame | |
| F `_FromRagged.test_refuses_the_other_kinds` (3) | the other two of point, vector, covector raise `TypeError` | |
| F `_ToRagged.test_definition` (3) | leaf `k + c` holds the real blocks of frame `c` and of the pair at `k + c`, in the right class | input; helper |
| F `_ToRagged.test_without_masks_every_slot_is_real` (3) | the same with `None`, against masks that are all true | |
| F `TestWhatToRaggedRefuses.test_masks_that_do_not_fit` | masks of another width, `d` or stack raise `ValueError`; bare arrays and no masks raise `TypeError` | several claims |
| F `TestWhatToRaggedRefuses.test_the_other_kinds` | each of the four functions refuses the other three classes | |
| B `TestT3FrameToUt3Frame.test_definition` | as in the frontend, on arrays, with a right leg wider than every left bond | several claims |
| B `TestT3FrameToUt3Frame.test_widths` | as in the frontend | input |
| B `TestT3FrameToUt3Frame.test_refuses_a_width_that_would_truncate` | as in the frontend | |
| B `TestT3FrameToUt3Frame.test_refuses_cores_that_do_not_fit` | one family from a frame that differs in one rank, or in the stack, raises | |
| B `TestUt3FrameToT3Frame.test_definition` | tree at `c` = real blocks of `F[c]` | input |
| B `TestUt3FrameToT3Frame.test_refuses_masks_of_another_layout` | one mask of another width, or masks of another stack, raise | |
| B `TestUt3FrameToT3Frame.test_refuses_a_mode_wider_than_the_arrays` | `N_i > N` raises | |
| B `TestT3CoordinatesToUt3Coordinates.test_definition` | `V[i]`, `H[i]` in the first slots = the ragged arrays; default widths = the largest sizes that `V` and `H` show, at least 1, and `rL >= rR[d]` | several claims |
| B `TestT3CoordinatesToUt3Coordinates.test_widths` | a given width is the width, and the first slots hold the arrays | |
| B `TestT3CoordinatesToUt3Coordinates.test_refuses_a_width_that_would_truncate` | as for the frame | |
| B `TestUt3CoordinatesToT3Coordinates.test_definition` | leaf `s` = `V[i, s][up, :N_i]`, `H[i, s][left, down, right]` | input; helper |
| B `TestUt3CoordinatesToT3Coordinates.test_refuses_masks_of_another_layout` | another width, another stack, or `d + 1` rows raise | |
| B `TestUt3CoordinatesToT3Coordinates.test_refuses_a_mode_wider_than_the_arrays` | `N_i > N` raises | |
| B `TestT3TangentToUt3Tangent.test_definition` | the frame and the coordinates hold the ragged arrays, at one set of widths, the frame's; prefix masks | several claims |
| B `TestT3TangentToUt3Tangent.test_widths` | as for the frame | input |
| B `TestT3TangentToUt3Tangent.test_refuses_a_width_that_would_truncate` | as for the frame | |
| B `TestT3TangentToUt3Tangent.test_refuses_coordinates_of_another_frame` | coordinates that differ from the frame in one size, or whose stack does not end with `C`, raise | |
| B `TestUt3TangentToT3Tangent.test_definition` | leaf `k + c` = the real blocks of frame `c` and of the coordinates at `k + c` | input |
| B `TestUt3TangentToT3Tangent.test_refuses_parts_that_do_not_fit` | masks of another width or stack, or coordinates of stack `C + K`, raise | |
| B `TestUt3TangentToT3Tangent.test_refuses_a_mode_wider_than_the_arrays` | `N_i > N` raises | |

### The marks

| Mark | Tests | How many |
|---|---|---|
| Several claims, or no single line | the five `from` definitions, F `test_masks_that_do_not_fit` | 6 |
| A claim that a correct implementation could fail | F `TestFromT3Frame.test_definition`, F `_FromRagged.test_definition` | 2 |
| An input that cannot show the mistake | the five `to` definitions, the two frontend `from` definitions, four `test_widths` | 11 |
| A bound or identity the test proves for itself | | 0 |
| A helper to study | F `_FromRagged` and `_ToRagged` definitions, B `TestUt3CoordinatesToT3Coordinates.test_definition` | 3 |
| A claim made twice | | 0 |
| A claim expected and not found | not tied to one test | 3 |

**Several claims.** The five `from` definitions state the blocks, which slots are real, and the default widths. `b01` shows why the masks stand beside the blocks: a mask that claims slots
holding zeros keeps the tensor. The default widths are a separate statement and could be a test of their own. The docstrings of the two backend tests of a frame and of a tangent do not
mention the default widths they assert. `test_masks_that_do_not_fit` is a table of misfits with two other things in it, bare arrays and an argument left out.

**Could fail for a correct implementation.** Both frontend docstrings say that by default the widths are the largest sizes. The library does not do that when `rR[d]` is larger than every
left rank: `rL` is then `rR[d]`. The tests are green because their frames have no such leg. They also assert that a rank width is at least 1, which no frontend signature says.

**Inputs.**
- *Rank 0* (`a05`, `g01`): in the four `to` definitions that start from `random_frame`, only boundary legs have rank 0. The backend test of the coordinates has it on all four legs, so the
  same slip is seen there and not in the frame.
- *A stack axis of size one* (`a07`, `g05`): in none of the five `to` definitions. One case `stack=(1,)` in the frame's, and one `K = (1,)` in the vector's, would show it.
- *A wide right leg* (`b06`): `WIDE_RIGHT_LEG` is in the backend's list of frames and not in the frontend's.
- *A width given as small as is allowed* (`g02`): every given width is larger than the default. The two frontend tests of widths and the backend's for a frame and a tangent.
- The random masks have what they are there for. `assert_hard` asks for one gap and one difference of rank in any of the four masks, which is weak, and the test of the coordinates has no
  such check. In 200 draws, with a stack of `(2, 3)` every mask had both each time; with one mode and a stack of 2, the down ranks were equal in 70. The faults seen here were seen at every seed tried.

**Helpers.** `_FromRagged` and `_ToRagged` are read together with the class attributes `convert`, `ragged_class`, `uniform_class` and `stacks_K` below them, and `pair_blocks` wraps a point as a
vector. In the test of the coordinates, `(V, H), (down, up, left, right) = coordinates, masks = ...` takes a second look.

**Not found.**
- That the vectors at one frame share its arrays (`g04`). The writer's report leaves it out on purpose, as a matter of memory.
- The `TypeError` for traced masks, which `host_masks` raises. Also left out on purpose, since nothing compiles here.
- The default left width at a wide right leg, in the frontend (`b06`).

Not marked: six tests have no docstring; their names say the claim. The refusals of a width look repeated between the frame, the coordinates and the tangent, but each names its own
function, and `d02` and `d03` are seen by the test of the coordinates alone.

### Lines

| File | Lines of tests | Lines of helpers | |
|---|---|---|---|
| frontend | 127 in 14 methods | 67 | |
| backend | 162 in 20 methods | 73 | |

Six helpers stand in both files, nearly word for word: `ragged_frame`, `element`, `assert_same`, `assert_first_slots_real`, `assert_hard`, `elements`.

## 3. Two statements in the library that are false

The writer's report has both; I ran them again.

- `t3coordinates_to_ut3coordinates` says its default widths are those of `t3frame_to_ut3frame` for the frame of the coordinates. For the point of a T3 with ranks `(3, 3, 3), (4, 2, 2, 1)` the
  default `rR` is 4 for the frame and 2 for the centers, since `right[0]` is on no coordinate.
- The four `from_t3*` say `default max(rL[i])`. For the frame of a T3 with TT ranks `(1, 1, 1, 8)`, whose left ranks are `1 1 1 3`, the default `rL` is 8.
