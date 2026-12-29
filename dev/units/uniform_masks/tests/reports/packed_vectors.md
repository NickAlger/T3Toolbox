# Tests of `PackedVectors`: report

`tests/uniform/test_packed_vectors.py`: 17 tests, about 1.5 s, most of it imports. They also pass at five other seeds, and the signature test mode has no new finding.

## Findings

No function computes a wrong answer on the inputs tried. What is wrong is wording.

1. **"Bitwise" in the docstring of `corewise_equal`** (and in that of `allclose`, which points to it). The test asks only that clearly different numbers are told apart.
2. **The error of `==` misdescribes `allclose`.** `v == w` says "`a.allclose(b)` compares numerically, per stack element"; `PackedVectors.allclose` gives one answer for the whole object, as its docstring says. The sentence is shared by all classes, in `common.ExplicitEquality.__eq__`; the class attribute `_compare_with` exists for a class that needs its own.
3. **The class docstring describes the old layer.** It links and runs its examples on `UniformTuckerTensorTrain` (also in `allclose` and `corewise_equal`), which is to be removed. "Every uniform method compares `mode_sizes` with its tensor's `shape`" now concerns functions of `(x, masks)`.

One consequence of the one answer for a whole object, which is documented: a stack element with small numbers can be entirely wrong beside one with large numbers and `allclose` is still true.

    a = np.array([[[1e12, 0.0], [1.0, 1.0]]])          # d = 1, a stack of two, N = 2
    b = np.array([[[1e12, 0.0], [5.0, 5.0]]])
    PackedVectors(a, (2,)).allclose(PackedVectors(b, (2,)))        # True

## Results that stand only in the tests

None. Every expected value is the definition: the entries `array[i, ..., :N_i]`, and norms of them.

## What the older tests check and these do not

| Older check | Why it is left out |
|---|---|
| the padding of `pack` is exactly `+0.0`; the packed array equal to one padded by hand | asserts padding. The zero coefficients of a jet are real entries, and are tested |
| the arrays of `unpack` are views | how it is done today; the docstring does say it, as a warning before writing into one |
| exact text of `repr` and of the errors | the tests ask for the parts it names, and for the type of an error and the function named |
| mixed precision in `pack` | precision is not a subject here |
| `True` refused as a size or as `N` | a choice about Python's `bool`, not about the vectors |
| `dataclasses.replace` keeps the mode sizes; pickle | Python's own work on a dataclass |
| jax: `jit` with the mode sizes as the key, `eval_shape`, `vmap`, a checked rebuild | not numbers, so not here. **They need a home before `tests/test_packed_frontend.py` goes**: `test_jax`, `test_vmap_reads_the_structure_and_a_real_rebuild_is_checked`, `test_an_in_axes_that_does_not_match_meets_jax_s_own_error` |
| `TestTheRefusals`, the rest of `test_packing.py` | sampling methods, index packing and the checks of a batch: other families. `pack_vectors` and `unpack_vectors` are public backend functions and have no new tests of their own yet |

Added after reading them: a number for the array, a dictionary for the vectors, and that `==` and `hash` are errors.

## The fault script

| Function | Change | Result | Wanted | |
|---|---|---|---|---|
| `validate` | nudge, junk | green | green | nothing to change |
| `pack` | ignore `N` | red | red | seen |
| | ignore `order` | red | red | seen |
| | nudge | green | green | ok |
| | junk | green | green | nothing to change |
| `unpack` | nudge | green | green | ok |
| | junk | green | green | nothing to change |
| `allclose` | ignore `rtol` | red | red | seen |
| | ignore `atol` | red | red | seen |
| | nudge, junk | green | green | nothing to change |
| `corewise_equal` | nudge, junk | green | green | nothing to change |
| `__repr__` | nudge, junk | green | green | nothing to change |

No line is left to answer.

## The guidance page and the reference module

- The script's `junk` fills the padding of a `UT3Supercores` only, so it changes nothing in what `pack` returns. That the tests of `pack` do not read its padding was checked by reading them.
- The reference module has no generator of packed vectors. This file has a short one, and `test_apply_probe.py` and `test_scaling_and_sums.py` build theirs inline. If more families need it, it could move there.

## After the check

The check (`packed_vectors_check.md`) planted 40 faults, of which three were not seen. All three are now seen: I planted each again, with an unchanged copy as a control.

| Point | Done |
|---|---|
| `pack` broadcasts stacks `(3,)` and `(1,)`; mark C | the two rows of stacks that differ now have 3 against 1, with and without jets. 3 against 2 is gone: numpy refuses it by itself, so it shows less |
| `pack` and `allclose` check stacks in safe mode only; mark D | both `test_refuses` try every row in safe and in unsafe mode, as that of `validate` does |
| mark A, `repr` | asks for `N` and then `7`, whatever stands between them |
| mark B, `test_zero_vectors` | renamed `test_default_atol`, its one claim: the default is zero. A default of 1e-20, planted, is seen by this test only |
| mark E, "however small" | the docstring says "of size 1e-30", what the test uses |
| mark B, `test_default_tolerances` | in part. It is now `test_default_rtol`, and `atol` has left its docstring |

**Not taken:** splitting `test_default_rtol` further. That the default is the ambient tolerance, 1e-9 where none is set, and that `rtol=0.0` is not taken for "not given", is one claim: what `rtol=None` means. The parts share one input.

The fault script, run again on the revised file, gives the same table as above.

Two findings about the library, from the check:

4. **The docstring of `corewise_equal` promises something about `nan` in the padding** ("leaves an object corewise-equal to itself"). The guidance page leaves that undefined. The sentence in the docstring looks like the one to drop.
5. **`allclose` squares the entries**, so at extreme sizes it underflows or overflows: `0` against `1e-200` is `True`, and so is `1e200` against `2e200`. Far outside ordinary numbers, and not tested.
