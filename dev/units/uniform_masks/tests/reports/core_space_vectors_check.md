# Vectors and covectors of the core space: a check of the tests

Checked: `tests/uniform/test_core_space_vectors.py` (30 tests, "F") and `tests/uniform/test_backend_core_space_vectors.py` (4 tests, "B").

- **38 faults, 4 not seen.** 36 were planted before the test files were opened (2 not seen), and 2 after, to confirm a gap found by reading (neither seen).
- **34 tests, 11 marks.** No test claims anything false of the library. Both files pass at the given seeds and at six others.
- The two expected failures are real and can be met: with `_utv_corewise_norm` in place of the root of the dot, both tests pass.

## 1. The faults

Each was first shown to change a result, or a refusal, on an input that meets the signature or that the original accepts. The copy was checked to be the package imported.
Files: CV `t3toolbox/uniform/corewise_vectors.py`, FM `backend/algebra/ufv_masking.py`, OP `backend/algebra/utv_operations.py`. A dash: not seen by that file. The backend
file does not reach CV, so a dash there is expected.

| Fault | Where | F | B |
|---|---|---|---|
| left and right bond masks swapped | FM `ufv_corewise_coordinate_masks` | seen | seen |
| with one mode, the right mask is the left one | FM, same | seen | seen |
| real slots taken to be the first ones (gaps closed) | FM, same | seen | seen |
| boundary legs taken to have size one | FM, same | seen | seen |
| slots past the mode sizes counted | OP `utv_corewise_inner` | seen | seen |
| **`up` mask replaced by `down` where the two have one shape** | OP, same | - | **-** |
| keeps the last `n_stack` axes, not the first | OP, same | - | seen |
| `masks=None` sums the raw arrays, mode padding too | CV `_dot` | seen | - |
| with a stack `K`, every point is read through the masks of the first | CV `_masks_over_the_stack` | seen | - |
| an edge of rank 0 read as full | CV, same | seen | - |
| `masks=None` returns the vector as it is | CV `corewise_apply_masks` | seen | - |
| mode padding kept | CV, same | seen | - |
| compares with `norm(v)`, not the larger norm | CV `corewise_allclose` | seen | - |
| `<` for `<=` (0 is not close to 0) | CV, same | seen | - |
| one scale for the whole stack | CV, same | seen | - |
| the tolerance of `safety.safe` ignored | CV, same | seen | - |
| `atol` multiplied by the norm | CV, same | seen | - |
| a vector compared with a covector | CV, same | seen | - |
| a vector plus a covector accepted | CV `_combined` | seen | - |
| two different `shape`s accepted | CV, same | seen | - |
| an array of one number accepted as a factor | CV `__mul__` | seen | - |
| `__array_ufunc__ = None` removed | CV | seen | - |
| stack axes in reverse order | CV `unstack` | seen | - |
| elements of two `shape`s accepted | CV `stack` | seen | - |
| new axes behind the stack of the elements | CV `stack` | seen | - |
| `K` behind `C` | CV `zeros` | seen | - |
| `shape` is the stored width | CV `zeros` | seen | - |
| `dG` shared with the original | CV `copy` | seen | - |
| **`shape` kept as given, not made a tuple of int** | CV `__post_init__` | **-** | - |
| the Tucker width of `dG` not compared with that of `dB` | CV `validate` | seen | - |
| `n` and `r` swapped | CV `__repr__` | seen | - |
| looks at `dB` only | CV `contains_jax` | seen | - |
| converts `dB` only | CV `to_numpy` | seen | - |
| arguments not matched | CV `pair` | seen | - |
| arguments not matched | CV `coordinate_dot` | seen | - |
| arguments not matched | CV `coordinate_norm` | seen | - |
| After reading: **the axes in reverse order, for elements that have no stack** | CV `stack` | **-** | - |
| After reading: **`coordinates` kept as given, not made a tuple** | CV `__post_init__` | **-** | - |

### The four not seen

**`up` read as `down`.** The generator draws `down` 4 slots wide and `up` 3 wide, so no test has the two in one shape. One mode, `N = 1`, bonds of one slot:

    V, H = np.array([[[1.], [10.]]]), np.array([[[[1.], [10.]]]])
    one = np.ones((1, 1), bool)
    down, up = np.array([[True, False]]), np.array([[False, True]])
    utv_corewise_inner((V, H), (V, H), (1,), (down, up, one, one), 0)      # 2.0; right is 10^2 + 1^2 = 101

In the core space the two masks are equal, so only the backend file could see it. The fault is a narrow one: it is guarded by the shapes being equal, and without the guard the
shapes would not fit and every test would fail.

**`stack` of elements without a stack.** `test_stack` stacks elements that have a stack `C = (4,)`. What `unstack` returns has none.

    T = ut3.UT3CorewiseTangentSupercores
    el = [[T((np.ones((2, 2, 4)), np.ones((2, 3, 2, 3))), (3, 4)) for j in range(3)] for i in range(2)]
    T.stack(el).stack_shape                                                # (3, 2); right is (2, 3)

**`shape` and `coordinates` as given.** The class turns both into tuples. Without that, a list stays a list, and the object fails later:

    dB, dG = np.ones((2, 2, 4)), np.ones((2, 3, 2, 3))
    u, v = T((dB, dG), [3, 4]), T((dB, dG), (3, 4))
    u + v                   # shape kept as given: ValueError, two different layouts; right is a vector
    T.stack((u, u))         # shape kept as given: TypeError, unhashable list; right is a stack (2,)
    w = T([dB, dG], (3, 4))
    ut3.corewise_allclose(v, w, None)      # coordinates kept as given: TypeError, tuple + list; right is True

The signature says tuples, so a list is something the constructor accepts and not something it promises.

## 2. The reading

`e(v)` is the row of real entries of one element of the stack.

### Frontend

| Test | Its claim in one line | Marks |
|---|---|---|
| `TestTheObjects.test_parts_and_sizes` | the object holds the arrays given; `d`, stack and `shape` are read from them; the repr shows them | several claims (1); reads padding (4) |
| `.test_refuses_parts_that_do_not_fit` | `(dB, dG, shape)` with one size wrong is refused, in every mode, on making it and by `validate` | |
| `.test_parts_are_not_replaced` | the fields cannot be assigned | |
| `.test_equality_is_refused` | `u == v` is an error unless `u is v`; no hash | |
| `.test_copy` | `e(copy)` is `e(v)`, also after `v` is overwritten | |
| `.test_zeros` | `e(zeros(x, K)) = 0`, of the shapes `K + C` and the widths of `x` | |
| `.test_to_jax_and_to_numpy` | `e` is kept there and back; the arrays are of the library asked for; zeros at a jax point are jax | several claims (2) |
| `.test_contains_jax` | true if and only if `dB` or `dG` is a jax array | |
| `TestUnstackAndStack.test_unstack` | leaf `s` of the nested tuple is element `s` | |
| `.test_stack` | element `k + c` of the stack is element `c` of the one at `k` | input (7) |
| `.test_stack_refuses_what_does_not_fit` | elements of two classes or layouts, a ragged tree and an empty one are refused | |
| `TestArithmetic.test_definition` | `e(u op v) = e(u) op e(v)` for `+ - * /` and the negative | |
| `.test_kinds_of_numbers` | an int, a numpy number and an array without axes are the same factor, on either side | |
| `.test_refuses_other_classes` | `+` and `-` take two of one class only | claim twice (9) |
| `.test_refuses_another_layout` | `+` and `-` take two of one layout only | |
| `.test_refuses_multiples_by_what_is_not_a_number` | `*` and `/` take one number only | input (8) |
| `TestCorewiseApplyMasks.test_definition` | the result is `v` at the real slots and 0 elsewhere; `v` is not changed | |
| `TestCoordinateDot.test_definition` | `e(u) . e(v)` for each element | |
| `TestCoordinateNorm.test_definition` | `\|e(v)\|` for each element | |
| `.test_zero` | `\|0\| = 0`, with junk in the padding | equal bits (5) |
| `.test_very_large_and_very_small` (expected failure) | `\|s v\| = \|s\| \|v\|` for `s = 1e200, 1e-200` | |
| `TestPair.test_definition` | `e(g) . e(v)` for each element | |
| `TestCorewiseAllclose.test_definition` | the answer is `\|u-v\| <= rtol max(\|u\|,\|v\|)`, tried on both sides of where it turns | |
| `.test_atol` | the bound is `atol + rtol max(\|u\|,\|v\|)` | |
| `.test_default_rtol` | the default is 1e-9, or what `safety.safe` sets; `rtol=0.0` is not the default | several claims (3) |
| `.test_zero_and_another` | 0 is close to 0, and to nothing else | |
| `.test_very_large_and_very_small` (expected failure) | `v` is not close to `2v`, for `v` scaled by `1e200, 1e-200` | |
| `TestWhatTheFunctionsRefuse.test_masks_that_do_not_fit` | masks of another size or stack, bare masks and none are refused, in every mode | |
| `.test_the_wrong_kind` | dot: two vectors; pair: covector, vector; allclose: two of one kind | |
| `.test_two_that_do_not_fit` | two operands of two layouts are refused | |

### Backend

| Test | Its claim in one line | Marks |
|---|---|---|
| `TestUtvCorewiseInner.test_definition` | the sum of products of the real entries, summed over all but the first `n_stack` axes | input (6) |
| `.test_refuses_what_does_not_fit` | each of the four masks with one size wrong, two stacks, and no masks are refused | |
| `TestUfvCorewiseCoordinateMasks.test_definition` | `down_i = up_i = mn_i`, `left_i = mr_i`, `right_i = mr_{i+1}` | |
| `.test_refuses_masks_that_do_not_fit` | `d` bonds, two stacks and masks of numbers are refused | |

### The marks

**Several claims in one test (3).**

1. `test_parts_and_sizes`: the arrays, the sizes, and the repr. The repr could stand alone.
2. `test_to_jax_and_to_numpy`: two conversions, and that `zeros` follows the library of its point, which belongs to `zeros`.
3. `test_default_rtol`: the value, that unsafe mode keeps it, that `safe` changes it, and that 0.0 is not None. The value is the constant `safety.DEFAULT_RTOL_DOUBLE`, and the test
   leaves a factor of ten on each side of it.

**A correct implementation could fail it (2).** Both are mild.

4. `test_parts_and_sizes` compares the arrays whole. Modes 0 and 1 have sizes 7 and 8 in a width of 9, so some of what it compares is padding. A copy of the library that
   changes the slots past the mode sizes when an object is made fails this test, and otherwise only the one of `corewise_apply_masks`, whose subject is the padding.
   `shape=(9, 9, 9)` would not do, as the sizes should differ; comparing `dB[i, ..., :N_i]` would.
5. `TestCoordinateNorm.test_zero` compares a computed number with `assertEqual(..., 0.0)`. Any sensible norm of zeros gives 0 exactly; `assert_close(..., scale=1.0)` says the same.

**An input that cannot show the mistake (3).**

6. `TestUtvCorewiseInner.test_definition`: `down` and `up` always differ in width (4 and 3), see the first fault above. One case with `nD = nU` closes it; `ref.random_frame` takes both.
7. `test_stack`: the elements always have a stack, see the second fault above.
8. `test_refuses_multiples_by_what_is_not_a_number`, the case "one for each element": with the check of the axes removed, numpy itself refuses to broadcast `(2,)` against the
   last axis, and `ValueError` is accepted. Run on that fault, only "an array of one" fails. So the case holds of the result but does not test the check; "an array of one" does.

**A claim made twice (1).**

9. `test_refuses_other_classes`: `v + x` is in the table, and again below it with the name of the retraction.

**A helper to study (1).**

10. `entries`, with `masks_at`: every number in the frontend file goes through it, so it has to be understood first. It cuts the place `s` in `K + C` down to `C`, wraps the element
    as a T3 and takes its real blocks. It is five lines and right. Its place is the reference module, as the writer's report proposes.

**A claim expected and not found (1).**

11. `stack` undoes `unstack`, which both docstrings say. It would close mark 7 as well. Nor is there a stack of elements at different points, with their masks stacked too.

No bound or identity is proved in the tests: none needs one. No test compares with the ragged layer, and errors are matched by the function or class they name.

Seen and not marked: whether "one mode" has mode padding is left to the draw of `N`, and at the seed of `corewise_apply_masks` it has none. The other inputs always have some.

### Size

| File | Tests | Lines of tests | Lines of helpers |
|---|---|---|---|
| frontend | 30 | 382 | 34 (the table of inputs 9, five functions 25) |
| backend | 4 | 44 | 9 |

`setUp` is not counted (16 and 4). Together the files take about 5 s, of which 1.3 s is `TestCorewiseAllclose.test_definition` and 0.8 s the conversion to jax.
