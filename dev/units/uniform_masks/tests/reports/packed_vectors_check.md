# Tests of `PackedVectors`: check

`tests/uniform/test_packed_vectors.py`: 17 tests, 1.2 s. They pass as written, and at five other sets of seeds.

37 faults were planted before the test file was opened, and the tests see all of them. Three more, planted because reading showed a gap, are not seen.
The family has no backend file, so the tables have no column for one.

## The faults

`pv` is `t3toolbox/uniform/packed_vectors.py`, `pk` is `t3toolbox/backend/sampling/packing.py`. Each was first shown to change a result or a refusal on an input of my own.

| Function | Fault | Where | Seen by |
|---|---|---|---|
| `validate` | no mode is accepted | pv | `test_refuses`, no mode |
| | an array with one axis is accepted | pv | `test_refuses`, no edge |
| | the number of mode sizes is not checked | pv | `test_refuses`, too few, too many |
| | a negative size is accepted | pv | `test_refuses`, a negative size |
| | only mode 0's size is compared with `N` | pv | `test_refuses`, a size above N |
| | a size of 2.7 is accepted and cut to 2 | pv | `test_refuses`, a size not whole |
| made | `mode_sizes` stays the list or array that was given | pv | `test_mode_sizes_are_kept...` |
| `N` | the largest mode size, not the width | pv | `test_d_and_N` and two more |
| `d` | the axis before the last (right without a stack) | pv | `test_d_and_N` |
| `repr` | shows the largest mode size as `N` | pv | `test_names_the_sizes...` |
| `pack` | only the first axis of `order` counts | pv | `test_jets_of_different_sizes` |
| | the zero coefficients come first, not last | pk | the same |
| | missing coefficients repeat the last one | pk | the same |
| | an `N` that is too small is widened without a word | pk | `test_refuses`, N below |
| | stacks that differ are broadcast, as numpy does it | pv | `test_refuses`, a stack on one vector only |
| | one mode and nothing to pad: a view of the input | pv | `test_a_new_array` |
| | a packed array is taken for a list of vectors | pv | `test_refuses`, one array |
| `unpack` | cuts axis 2, not the last (right with one stack axis) | pk | `test_definition`, two stack axes |
| | a mode of size 0 comes back at full width | pk | `test_definition`, a mode of size 0 |
| `allclose` | padding below the largest mode size is compared | pv | `test_definition` and two more |
| | the norms in the bound include the padding | pv | `test_definition` and three more |
| | the bound uses the norm of `self`, not the larger | pv | `test_definition`, `test_atol` |
| | the bound uses the sum of the norms | pv | the same |
| | mode by mode, all to hold | pv | the same |
| | entry by entry | pv | the same |
| | `max(atol, rtol max)`, not their sum | pv | `test_atol` |
| | the tolerance set by `safety.safe` is not read | pv | `test_default_tolerances` |
| | stacks `(1,)` and `(3,)` are broadcast | pv | `test_refuses`, stack |
| | only the number of mode sizes is compared | pv | `test_refuses`, a mode size |
| | a bare array is accepted | pv | `test_refuses`, an array |
| | one answer for each stack element | pv | `test_definition` and three more |
| `corewise_equal` | padding below the largest mode size is compared | pv | `test_numbers` |
| | the mode sizes are not compared | pv | `test_sizes_and_other_types` |
| | the width is not compared | pv | the same |
| | another type raises | pv | the same |
| | stacks are broadcast | pv | the same |
| both | one slot of padding too many is read (`<=` for `<`) | pv | `test_definition` and three more |
| *after reading:* `pack` | stacks `(3,)` and `(1,)` are broadcast; other misfits are refused | pv | **not seen** |
| *after reading:* `pack` | stacks that differ are refused in safe mode only | pv | **not seen** |
| *after reading:* `allclose` | stacks that differ are refused in safe mode only | pv | **not seen** |

Two corrections were made after the first run, so those rows are of a second one:

- The six faults of `validate` share a rewritten check. Run with nothing dropped, as a control, it failed a test, because it refused `mode_sizes` given as an array.
  Corrected, the control passes, and each of the six is seen by its own case.
- The broadcasting fault of `pack` also raised errors of its own on inputs it should have left alone. Corrected, it is seen by one case.

The faults of `allclose` that depend on the numbers drawn, and two others, were also run at three other sets of seeds: seen each time.
With 777 in the padding that `pack` returns, all tests still pass, as they should.

### The three not seen

    a = PackedVectors(np.ones((2, 3, 5)), (4, 5))
    b = PackedVectors(np.ones((2, 1, 5)), (4, 5))

| Input | The faulty copy returns | Right, and what the library does |
|---|---|---|
| `PackedVectors.pack([np.ones((3, 4)), np.ones((1, 5))])` | an object with an array of shape `(2, 3, 5)` | `ValueError` |
| `with safety.unsafe(): PackedVectors.pack([np.ones((3, 4)), np.ones(5)])` | an object with an array of shape `(2, 3, 5)` | `ValueError` |
| `with safety.unsafe(): a.allclose(b)` | `True` | `ValueError` |

## The reading

`v_i` is `array[i, ..., :N_i]`; `‖v‖` is the norm over all modes and the whole stack.

| Test | Its claim in one line | Marks |
|---|---|---|
| `TestValidate.test_mode_sizes_are_kept_as_a_tuple_of_ints` | sizes given as a tuple, a list or an array become the same tuple of Python ints | |
| `TestValidate.test_refuses` | an object exists only for an array `(d, ..., N)`, `d >= 1`, and `d` integers in `[0, N]` | |
| `TestSizes.test_d_and_N` | `d` is the first size of the array, `N` the last | |
| `TestRepr.test_names_the_sizes_and_not_the_values` | the text has the mode sizes, `N` and the shape, and no entry | A |
| `TestPack.test_definition` | `pack(v)_i = v_i`, with width `N` or `max N_i` | |
| `TestPack.test_jets_of_different_sizes` | each polynomial keeps its coefficients, and those it lacked are 0 | |
| `TestPack.test_a_new_array` | the result shares no memory with the input | |
| `TestPack.test_refuses` | vectors that differ in more than jet sizes and the last axis, `N < max N_i`, or a bad `order` is an error | C, D |
| `TestUnpack.test_definition` | `unpack(v)_i = v_i` | |
| `TestAllclose.test_definition` | true exactly when `rtol >= ‖v - w‖ / max(‖v‖, ‖w‖)` | |
| `TestAllclose.test_atol` | `‖v - w‖ <= atol + rtol max(‖v‖, ‖w‖)` | |
| `TestAllclose.test_default_tolerances` | `rtol=None` is the ambient tolerance, and `rtol=0` is zero | B |
| `TestAllclose.test_zero_vectors` | with `atol = 0`, zero is close to zero and not to `v != 0` | B, E |
| `TestAllclose.test_refuses` | other sizes, another stack or another type is an error | D |
| `TestCorewiseEqual.test_numbers` | changing entry `j` of the array changes the answer exactly when `j` is real | |
| `TestCorewiseEqual.test_sizes_and_other_types` | another size, width, stack or type gives False, and no error | |
| `TestEquality.test_equality_is_not_defined` | `v == w` and `hash(v)` are errors | |

### The marks

| | Kind | Where | |
|---|---|---|---|
| A | a correct implementation could fail it | `test_names_the_sizes...` | It asks for the text `N=7`. A `repr` that wrote `N: 7` would be as right. Small: a `repr` has no other definition |
| B | several claims | `test_default_tolerances` | Four: the size of the default, the ambient tolerance, `rtol=0` is not `None`, and unsafe mode uses the default |
| B | several claims | `test_zero_vectors` | Two, `0 ~ 0` and `0 !~ v`. It is also the only test that would notice a small nonzero default of `atol`, which its docstring does not say |
| C | an expected claim not found | `TestPack.test_refuses` | A stack axis of size 1 against one of size 3 is not tried: only 3 against 2, and 3 against none. The docstring of `pack_vectors` names this case. One more row would do |
| D | an expected claim not found | `test_refuses` of `pack` and of `allclose` | A structural misfit raises in every mode. `TestValidate.test_refuses` tries both modes; these two try only safe mode |
| E | the docstring claims more than is true | `test_zero_vectors` | "Not to other vectors however small": the library squares the entries, so `0` against `1e-200` gives `True`. The test uses `1e-30`, where the claim holds |

Nothing to mark of the other kinds:

- **An input that cannot show its mistake:** none found, by the faults above.
- **A bound the test proves for itself:** none. `allclose` is tried a millionth on either side of its threshold; rounding is about 1e-15, so the margin is ample. In `test_atol` the two halves add up to `near * ‖v - w‖`, as the docstring says.
- **A helper that needs study:** none.
- **A claim made twice:** none.

### Lines, without blank ones

| Helpers | Tests |
|---|---|
| 17: `INPUTS` 6, `real_slots` 3, `random_packed` 4, `distance_and_size` 4 | 198 |

## Noticed in the library

- **`allclose` at extreme sizes.** Because the entries are squared, `0` against `1e-200` is `True` (underflow), and so is `1e200` against `2e200` (overflow: `inf <= inf`), with a numpy warning. Far outside ordinary numbers; noted, not tested.
- **The docstring of `corewise_equal` makes a promise about `nan` in the padding** ("leaves an object corewise-equal to itself"). The guidance page says that what a function does with `nan` there is deliberately undefined. One of the two should change.
