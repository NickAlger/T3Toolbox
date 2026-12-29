# Tests of the orthogonalizations of a uniform T3

`tests/uniform/test_orthogonalization.py` (16 tests) and `tests/uniform/test_backend_orthogonalization.py` (13 tests).

On ordinary inputs all 13 functions are right: legs of any size, gaps, ranks that vary over a stack, cores of lower rank than their size, ranks of
zero. The findings are about optional arguments and one docstring.

## Findings

**A. A row mask without a column mask gives zero cores, silently.** In `down_orthogonalize_tucker_supercores` and `up_orthogonalize_tt_supercores` the
three masks are each `Optional`. With `row_mask` alone, `pad_safe_svd` gets `col_mask=None`, and `np.asarray(None).astype(bool)` is `False`: no slot
is real, all singular values are set to zero, and so is the core that takes them up.

```python
B, G = rng.standard_normal((2, 3, 5)), rng.standard_normal((2, 3, 3, 2))
_, new_G = down_orthogonalize_tucker_supercores(B, G, row_mask=np.ones((2, 5), dtype=bool))
np.abs(new_G).max()          # 0.0
```

The library always passes both. No text says what one mask without the other means: every slot real on the other side, or a call to refuse. Either
would do, and zero cores without a word do not. There is no test, since what it should assert is that decision.

**B. A column mask or an output mask without a row mask is ignored, silently.** Same two functions: with `row_mask=None` the plain SVD is taken and the
others are not looked at. The result with an all-`False` `col_mask` or `out_mask` is the one without it. No test, for the reason in A.

**C. The module docstring says more than holds.** "SVD-based so the masks stay a deterministic prefix": the boundary legs keep their gaps, and so do the
edges that a function does not touch (the Tucker edges of `left` and `right`, the inner bonds of `down` and `up`). The signatures say it rightly,
`prefix masks if masks`, and the tests follow them.

**D. The residual of single precision cores comes back in double precision** in numpy, since `np.eye(n) * mask` is double. The signature does not state
a precision, and `is_left_orthogonal` is not affected. Not tested.

## Results that stand only in the tests

- The rank formulas are those in the comments of the signatures. Each is the largest number of orthonormal vectors that fits.
- `ut3_orthogonality_residual` of a core that is `s` times an orthonormal one is `|s^2 - 1|`, and with two equal unit slices it is 1: read off the
  Gram matrix.

There is no bound or constant found by running.

## The older tests

Everything they check of these functions is checked, but for:

- *Agreement with the ragged layer*, in values and ranks: the dense tensor and the rank formulas take its place.
- *The exact slots of the result's masks* (a prefix, whatever the input): the tests ask for a prefix where the input has one, as the signatures do.
- *`apply_masks` of a result leaves its tensor alone*: every result is read through its masks already.
- *Minimal ranks stay minimal*: follows from the rank formulas, which are checked exactly.
- *`t3svd` returns left-orthogonal cores; `assume_orthogonal` and `already_left_orthogonal` with a wide leg; gaps in `ut3svd`*: claims about other
  functions. `test_t3svd.py` has the first; the rest belongs to the families of those functions.

## The fault script

Every fault was seen, and no test depends on an allowed change. No line needed a new test. `-` : the script has no such change for the function.

| Function | forget masks | ignore an option | nudge | junk |
|---|---|---|---|---|
| `down_orthogonalize_tucker_cores` | red | - | green | green |
| `up_orthogonalize_tt_cores` | red | - | green | green |
| `left_orthogonalize_tt_cores` | red | - | green | green |
| `right_orthogonalize_tt_cores` | red | - | green | green |
| `is_left_orthogonal` | red | `atol` red | nothing to change | nothing to change |
| `is_right_orthogonal` | red | `atol` red | nothing to change | nothing to change |
| `down_orthogonalize_tucker_supercores` | - | `row_mask`, `col_mask`, `out_mask` red | green | nothing to change |
| `up_orthogonalize_tt_supercores` | - | `row_mask`, `col_mask`, `out_mask` red | green | nothing to change |
| `ut3_down_orthogonalize_tucker_cores` | red | - | green | nothing to change |
| `ut3_up_orthogonalize_tt_cores` | red | - | green | nothing to change |
| `ut3_left_orthogonalize_tt_cores` | red | - | green | nothing to change |
| `ut3_right_orthogonalize_tt_cores` | red | - | green | nothing to change |
| `ut3_orthogonality_residual` | red | - | green | nothing to change |

- *Nothing to change*: a boolean answer has no floats and no padding, and the script puts junk only into a `UT3Supercores` beside its `UT3Masks`, not
  into raw arrays. The backend tests read raw results through `real_blocks`, so junk there would not reach them.
- One fault by hand: with `pad_safe_svd` replaced by numpy's SVD, the test of each of the eight orthogonalizations and one-core steps fails, on the
  cores of rank one.

Also run: both files at six other sets of seeds (all pass), and the check of signatures against what the tests pass (0 findings).

## The guidance and the reference module

- `random_t3(r=2)` fails with numpy's "Cannot take a larger sample than population", since the default legs are `(2, 3)`. A message that names `legs`
  would help.
- The guidance says padding is never asserted. `out_mask` of the two one-core steps has no other purpose than to set slots to zero, so that is tested,
  under the exception for functions whose stated purpose is the padding.

## After the check

`orthogonalization_check.md` planted 43 faults. Each is now seen by every file that can reach it; before, two were seen by neither file and ten more
were missed by the backend file. (I ran the checker's faulty copies against the new files.) The fault script gives the same tables as above.
Frontend: 16 tests and 245 lines before, 16 and 261 after. Backend: 13 and 264 before, 13 and 288 after.

Changed:

- *Not seen by either (L11, C1; G1, G2, C5).* An input with cores of size 1e-12. Tensors are compared at their own size, and at size 1 only where they
  are zero. `atol=0` is tried.
- *Missed by the backend file (D1, D6, U4, L1, L5, L8, L12, O2, O3; C1, C4, G3, G4).* Its inputs are now nearly those of the frontend file: zero cores,
  small numbers, single precision, more Tucker slots than pairs of bond slots, a bond of rank zero, several modes without a stack. The precision of the
  result is compared, and masks that do not fit are refused. In the rank table, now one line of comment for each element (E2), the size of the left leg
  decides `r_1`.
- *R6, R8, R10 in the frontend file (C3, C2).* Cores too small as well as too large, a test of two equal slices, and tolerances on either side of the
  largest entry that the Frobenius norm does not meet.
- *B1.* The two expected failures are gone: they guessed at what one mask without the other means.
- *B2, A4.* The one-core steps are tested with `out_mask` only, which says where the result's real slots are.
- *E1, A3.* The backend's `test_each_core` is now two tests, of a scaled core and of a repeated slice, and `side` has its own.
- *F1.* `test_orthogonal_the_other_way` is removed.
- *G5.* `is_left_orthogonal` and `is_right_orthogonal` at bonds of rank zero, beside the case of one mode.
- *E3, A1.* The docstrings are corrected, and the precision is named in that of `assert_same_tensor`.

Not taken:

- *A1.* The parts of a definition stay in one test, as the checker also advises.
- *A2.* The masks that leave out the spoiled slot stay in `test_no_masks`: they show that this slot decides.
- *B3.* The exact zeros outside `out_mask` stay: they are what the argument is for.
- *D1 to D4.* Nothing to change: the results hold.
- *That the input is left alone* has no test of its own. The tests compute the expected tensor after the call, so an overwritten input is seen (M1).
- *The name in the frontend refusal test* also matches the backend's. What matters is that the misfit is refused, by a name the user can find.
