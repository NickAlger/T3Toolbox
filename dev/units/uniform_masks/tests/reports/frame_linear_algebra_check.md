# Check of the tests of linear algebra at a uniform frame

Files: `tests/uniform/test_frame_linear_algebra.py` (frontend) and `tests/uniform/test_backend_frame_linear_algebra.py` (backend). The faults were written down
and planted before the test files were opened. On the library as it is, both files pass (22 tests and 2 expected failures; 5 tests), also at 25 other sets of
seeds.

## 1. The faults

37 faults. Each was first shown to change a result or a refusal on a valid input. The number beside "yes" is how many tests and subtests fail. `-`: the file
does not call the changed code. The import was confirmed: the copy is what the tests ran on.

| | What | Where | Seen by the frontend file | Seen by the backend file |
|---|---|---|---|---|
| f01 | zeros: a stack K of two axes comes out in the opposite order | `tangent_vectors.py` | yes, 6 | - |
| f02 | zeros_like: keeps only the first axis of K | `tangent_vectors.py` | yes, 4 | - |
| f03 | zeros_like: of the class of other, not of cls | `tangent_vectors.py` | yes, 12 | - |
| f04 | *: a 0-d array is refused | `tangent_vectors.py` | yes, 1 | - |
| f05 | *: an array of shape (1,) is taken | `tangent_vectors.py` | yes, 4 | - |
| f06 | * (and /, -): a covector becomes a vector | `tangent_vectors.py` | yes, 24 | - |
| f07 | *: times 0 loses the stack K | `tangent_vectors.py` | **no** | - |
| f08 | 2.0 / v is v / 2.0 and no longer a TypeError | `tangent_vectors.py` | **no** | - |
| f09 | array * v with the array on the left is broadcast by numpy into an array of objects | `tangent_vectors.py` | yes, 4 | - |
| f10 | as_tangent: Hc[0] in the first slot (the same tensor at a consistent point, not gauged) | `ufv_operations.py` | yes, 5 | yes, 2 |
| f11 | as_tangent: with one mode the Tucker center is not zeroed | `ufv_operations.py` | yes, 1 | yes, 1 |
| f12 | as_tangent: on a stack, takes the last element of the stack where it means the last mode | `ufv_operations.py` | yes, 4 | yes, 2 |
| f13 | cotangent_add: covectors at two frames are added | `tangent_vectors.py` | yes, 5 | - |
| f14 | tangent_add: the check of the frames reads the padding | `tangent_vectors.py` | yes, 1 | - |
| f15 | the check of the frames looks at the first element of the stack C only | `tangent_vectors.py` | yes, 16 | - |
| f16 | the check of the frames does not look at the up cores | `tangent_vectors.py` | yes, 4 | - |
| f17 | the check of the frames does not look at the right cores | `tangent_vectors.py` | yes, 4 | - |
| f18 | the check of the frames raises in unsafe mode too | `tangent_vectors.py` | yes, 16 | - |
| f19 | tangent_add: K = (1,) is broadcast against K = (3,), not refused | `tangent_vectors.py` | yes, 25 | - |
| f20 | tangent_add: right sum, but written into u | `tangent_vectors.py` | yes, 12 | - |
| f21 | tangent_unit: an entry real at the first stack element only is taken | `ufv_operations.py` | **no** | **no** |
| f22 | tangent_unit: an entry of V past the mode size is taken | `ufv_operations.py` | yes, 35 | yes, 12 |
| f23 | tangent_unit: the right leg of H[i] is looked up at right[i], not right[i+1] | `ufv_operations.py` | yes, 29 | yes, 15 |
| f24 | tangent_unit: on a stack C of two axes, 1 only at index 0 of the second axis | `ufv_operations.py` | yes, 108 | yes, 12 |
| f25 | tangent_unit: an index with an entry too many is taken, and read as one of the stack | `ufv_operations.py` | yes, 1 | yes, 2 |
| f26 | ufv_coordinates_unit: V has the width nD, not nU | `ufv_operations.py` | **no** | yes, 2 |
| f27 | masks=None: fails for a stack C of two axes | `tangent_vectors.py` | yes, 101 | - |
| f28 | the two dots read the padding past the mode sizes | `tangent_vectors.py` | yes, 24 | - |
| f29 | tangent_coordinate_norm reads the padding past the mode sizes | `tangent_vectors.py` | yes, 14 | - |
| f30 | tangent_coordinate_norm: the square root of the dot, so inf at 1e200 | `tangent_vectors.py` | yes, 1 | - |
| f31 | tangent_coordinate_norm: nan at the zero vector | `corewise.py` | yes, 1 | - |
| f32 | the dots and the norm take the masks of element k and not c, where K and C have one shape | `tangent_vectors.py` | **no** | - |
| f33 | cotangent_coordinate_dot gauges the vector at an orthonormal frame: it is then tangent_pair | `tangent_vectors.py` | **no** | - |
| f34 | tangent_coordinate_dot: vectors at two frames are taken | `tangent_vectors.py` | yes, 5 | - |
| f35 | cotangent_coordinate_dot: a covector and a vector at two frames are taken | `tangent_vectors.py` | yes, 5 | - |
| f36 | utv_scale: on a stack of two axes the numbers go to the wrong elements | `utv_operations.py` | - (not called) | yes, 2 |
| f37 | utv_scale: s of the shape of the last axes of S is broadcast, not refused | `utv_operations.py` | - (not called) | yes, 4 |

**Five were seen by neither file: f07, f08, f21, f32, f33.** f26 was seen by the backend file only, and there by luck (below).

### The faults no test saw

**f21. `tangent_unit` and `ufv_coordinates_unit`: the check of the entry looks at the first element of the stack only.** The one that matters most, since the
tests set out to show it.

    frame, masks = ref.random_frame(np.random.default_rng(0), (4, 5, 6), (3,))
    masks.up_mask[0]                                         # [[0, 0, 1], [1, 1, 0], [0, 1, 1]]: slot 2 is padding at the second element
    ut3.tangent_unit(frame, (False, 0, (2, 0)), masks)       # faulty: a vector; right: ValueError

Both `test_definition` take the masks `m | m[first]`, "the real slots of the first element are real in all". So an entry that is real at the first element is
real at every element, and to look at the first alone is right on these inputs. The test asserts that some entries are padding in some elements only, and they
are; but they are always padding in the first too. Making one slot real in all, in place of the first element's, keeps the entries that the test needs and shows
the fault: with `m | (np.arange(m.shape[-1]) == 1)`, and `nD=2` for f26, the class passes on the library, and 10 (frontend) and 16 (backend) subtests fail on f21.

**f07. `0.0 * v` loses the stack `K`** (a shortcut that returns `zeros(frame)`). No test multiplies by 0.

    (0.0 * v).stack_shape                                    # K = (3,), C = (2,). Faulty: (2,); right: (3, 2)

**f08. `2.0 / v` is `v / 2.0`** (`__rtruediv__ = __truediv__`, one line below the same line for `*`, where it is right). A number over a vector has no meaning,
and today it raises `TypeError`. The table of refusals has `v * s`, `s * v` and `v / s`, not `s / v`.

    2.0 / v                                                  # faulty: a vector; right: TypeError

**f32. The dots and the norm use the masks of element `k` where they mean element `c`**, when `K` and `C` have one shape. (Where the shapes differ, the same
mistake fails to broadcast, and the tests would see that. So this is the part of the mistake that is silent.) The inputs have `K = (4,)` on `C = (2, 3)` and
`K = (3,)` on `C = (2,)`; none has equal shapes.

    v = ref.random_tangent(rng, frame, masks, (2,))          # C = (2,)
    ut3.tangent_coordinate_norm(v, masks)                    # faulty: [[10.0, 7654.6], [4803.2, 8.1]]; right: [[10.0, 7.0], [9.5, 8.1]]

**f33. `cotangent_coordinate_dot` gauges the vector when the frame is orthonormal**, so that it is `tangent_pair`. Every frame in the tests of the dots is a
random one that is not orthonormal; the two functions differ, and are confused, at the orthonormal ones.

    frame, masks = ref.random_frame(rng, orthonormal=True)   # v not gauged
    ut3.cotangent_coordinate_dot(g, v, masks)                # faulty: 3.294; right: 3.040, the sum over the real entries

**f26, seen by the backend file only. `V` gets the width `nD` in place of `nU`.** Both `test_definition` have `nD = nU = 3`. The backend file sees it in
`test_what_a_refusal_names`, where the widths differ and the error comes from another function. The frontend file does not see it. With `nD=2, nU=3` both
definitions do.

### One more, found while reading, and not counted above

`safety._arrays_allclose` made to ask for equal bits (`np.array_equal`): both files stay green, though frames within `1e-14` of each other, relative to each
entry, are then refused. The only test about rounding, `test_one_frame_up_to_rounding`, is an expected failure, so it is as happy with a check that is
stricter still. A second case that passes today, `A * (1 + 1e-14)` for the four cores, would hold what already works.

## 2. The reading

Marks: **S** several claims; **I** an input that cannot show the mistake; **H** something to study before the test can be followed; **T** a claim made twice;
**O** other. No test makes a claim that a correct implementation could fail: results are read through the masks, and errors by type and by the name of the
function or class.

| Test | Claim | Marks |
|---|---|---|
| **Frontend** | | |
| `TestZeros.test_zeros` | `zeros(F, K)` is at `F`, has stack `K + C`, is of the class asked, and `V = 0`, `H = 0` | |
| `test_zeros_like` | the same with the `F` and `K` of another vector or covector | |
| `test_refuses_what_is_no_frame` | `zeros(vector)` and `zeros(point)` raise `TypeError` | |
| `test_at_a_frame_on_jax` | zeros at a jax frame are jax arrays | O |
| `TestMultiples.test_definition` | `v*s = s*v = s(V, H)`, `v/s = (1/s)(V, H)`, `-v = -(V, H)`, at `F`, of the class of `v` | |
| `test_kinds_of_numbers` | the same for `s` an `int`, an `np.float64`, a 0-d array | |
| `test_a_tiny_divisor` (expected failure) | `(1e-305 v) / 1e-310 = 1e5 v` | |
| `test_refuses_what_is_not_a_number` | `v*s`, `s*v`, `v/s` raise for an array with axes, a list, `None`, a vector | |
| `test_plus_and_minus_are_refused` | `v + w`, `v - w` and their mirror images raise `TypeError` and name the function to use | |
| `TestAsTangent.test_tensor` | `T(p.as_tangent()) = L_0 ... L_{d-2} Hc_{d-1}` over the `D`, legs open, at `F` | I |
| `test_gauged` | `V_i D_i^T = 0`; `L_i^T H_i = 0` for `i < d-1` | |
| `TestTangentUnit.test_definition` | `e = 1` at the entry and 0 elsewhere in each element, where the entry is real in all; otherwise `ValueError` | S, I, I, H |
| `test_refuses_an_index_of_another_length` | two indices for `H`, three for `V`: `ValueError` | |
| `TestSums.test_definition` | `(V, H) = (V_u + V_v, H_u + H_v)`, at `F`, of the same class | |
| `TestCoordinateDots.test_definition` | `<V_a, V_v> + <H_a, H_v>` over the real entries, for each element | |
| `TestTangentCoordinateNorm.test_definition` | `(sum of the squares of the real entries)^(1/2)`, for each element | |
| `test_zero` | `\|0\| = 0` with junk in the padding | |
| `test_very_large_and_very_small` | `\|s v\| = s \|v\|` for `s = 1e200, 1e-200` | |
| `TestWhatTheFunctionsRefuse.test_masks_that_do_not_fit` | masks that do not have the layout of `F`, or are no `UT3FrameMasks`, raise in both modes | |
| `test_the_wrong_kind` | an operand of another class raises `TypeError` in both modes | |
| `test_two_that_do_not_fit` | operands that differ in one size of the layout raise in both modes | H |
| `test_two_frames` | `F != F'` in one entry raises; in unsafe mode the result is that of the coordinates | S |
| `test_one_frame_in_other_arrays` | `F = F'` at the real slots is accepted, and refused where every slot is real | |
| `test_one_frame_up_to_rounding` (expected failure) | `\|F - F'\| = 1e-16` is one frame | |
| **Backend** | | |
| `TestUtvScale.test_definition` | `(s_c V_i[c], s_c H_i[c])` | |
| `test_refuses_numbers_that_are_not_one_for_each_element` | `s` of a shape other than `S` raises | |
| `TestUfvPointCoordinates.test_definition` | `V = 0`, `H_i = 0` for `i < d-1`, `H_{d-1} = Hc_{d-1}` | |
| `TestUfvCoordinatesUnit.test_definition` | as `TestTangentUnit.test_definition` | S, I, I, H |
| `test_what_a_refusal_names` | an index of the wrong length, padding, a misfit mask: `ValueError` that names `who` | S, T |

### The marks

**S, several claims (4).**
- The two `test_definition` of the unit vector: the value where the entry is real, and the refusal where it is not. The two are one loop, with an early
  `continue`, over all entries, two arrays, two kinds of masks and three inputs. Two tests would each be one claim, and the refusal could then have an input of its own.
- `test_two_frames`: refused in safe mode, computed in unsafe mode.
- `test_what_a_refusal_names`: which inputs are refused, and whom the error names.

**I, an input that cannot show the mistake (5, in 3 tests).**
- Both `test_definition` of the unit vector, the masks `m | m[first]`: see f21.
- Both again, `nD = nU = 3`: a mixed-up width cannot show; see f26.
- `TestAsTangent.test_tensor`, the case "legs of rank 0, and of the width". The first element has left rank 0 and the second right rank 0, so both tensors have no
  entries, `(0, 4, 5, 6, 6)` and `(5, 4, 5, 6, 0)`, and `assert_close` returns at once. With every coordinate replaced by `1000 A + 7`, the comparison still
  passes. Only the class, the frame and the stack are tested there. The same input is a good one for the other tests, which compare coordinates: the second
  element has real entries of `H` in the first two modes and the first element in the last.

**H, something to study (3).** The construction of `some_shared` / `masks` and the five nested levels in the two unit tests: the mark `I` above went unseen in it.
The table of eleven rows of slices in `test_two_that_do_not_fit`: each row is right and wrong in one respect only (each was refused in unsafe mode too), but one
has to work out which cores carry which width. The module's helpers (`all_real`, `real_part`, `dots`, `assert_at`) read at once.

**T, made twice (1).** The refusal of an entry in the padding by `ufv_coordinates_unit`, by its name: in `test_definition` and again in `test_what_a_refusal_names`.

**O, other (1).** `test_at_a_frame_on_jax`: the guidelines keep "runs under jax" to one row of a table elsewhere. The claim is a fair one, as `zeros` infers the
library from the frame, but its place may be `tests/test_dispatch.py`.

**Arguments a test makes for itself.** They hold. The norm is homogeneous, and the two scales `1e200` and `1e-200` sit in different elements, so one cannot hide
the other. The gauge conditions are those of the library's gauge, and at the last mode `H` has none. For `test_a_tiny_divisor`: `1e-310` is subnormal, with a
relative spacing near `5e-14`, so the quotient is good to the tolerance `1e-9`; `V / s` gave `5e-15`. Both expected failures fail for the reason they state.

**Claims expected and not found (5).**
- A frame that differs by rounding at nonzero entries is accepted (above).
- `s / v` is refused (f08).
- `s = 0`, with a stack `K` (f07).
- A dot at an orthonormal frame with a vector that is not gauged: the dot is of the coordinates as they are, not the metric and not the pairing (f33).
- `K` and `C` of one shape, with ranks that differ over `C` (f32).

What an index of `tangent_unit` may be (negative, past the width, a slice) has no test. The writer's report lists it as not settled, so it is not counted.

### Lines

| File | Helpers (with `setUp`) | Tests |
|---|---|---|
| frontend | 44 | 280, in 24 tests |
| backend | 7 | 59, in 5 tests |

The table `INPUTS` of the frontend file, 8 lines, is in neither count.
