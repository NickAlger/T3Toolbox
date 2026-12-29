# Tests of `to_dense`, `norm`, `inner`: report

`tests/uniform/test_to_dense_norm_inner.py` has 18 tests (frontend), `tests/uniform/test_backend_to_dense_norm_inner.py` has 16 (backend), two of
them expected failures for finding 1. Both files together run in about 2 seconds, most of it imports.

## Findings about the library

### 1. The default algorithm of `norm` and `inner` fails where partial products of the cores leave the floating-point range

`norm`'s docstring says that orthogonalizing first "is accurate at any scale", and that `use_orthogonalization=False` is the restricted one. Here it is
the other way round. Three modes, all ranks 1, single precision, no masks:

```python
B = np.ones((3, 1, 2), np.float32)
for s in ((1e20, 1e20, 1e-30), (1e-20, 1e-30, 1e30)):
    x = ut3.UT3Supercores(B, np.array(s, np.float32).reshape(3, 1, 1, 1), (2, 2, 2))
    print(ut3.norm(x, None), ut3.norm(x, None, use_orthogonalization=False))
# nan 2.83e+10      true 2.83e+10
# 0.0 2.83e-20      true 2.83e-20: a wrong answer without an error
```

At larger ranks the overflow raises `LinAlgError: SVD did not converge`. Double precision does the same at 1e200, and `inner` does what `norm` does.

The cause: the left-to-right orthogonalization carries the product of the scales of the cores so far. The `False` path first spreads the scale over the
cores (`ut3_even_out`), and the default path does not. Doing so there too looks like the fix; I have not tried it. The tests are
`TestUt3Norm` and `TestUt3Inner`, `test_partial_products_out_of_range` (backend only: the frontend inherits the fault). With `use_orthogonalization=False`
both pass.

### 2. The precision of the result with a boundary array in double precision

For `x` in single precision and `a` in double, `ut3.norm(x, masks, a)` and `ut3.to_dense(x, masks, a)` return double precision, and
`ut3.inner(x, x, masks, masks, np.outer(a, a))` returns single: `ut3_zipper_boundary` casts the matrix to the precision of `x`. No signature or
docstring says which is meant, so I did not test it.

### 3. Texts

- Backend `ut3_inner` refers to `UniformTuckerTensorTrain.inner`, and the example of `ut3_to_dense` uses `t3toolbox.uniform_tucker_tensor_train`. Both
  are to be removed.
- The module docstring of `ut3_conversions.py` states the uniform layer through `to_uniform -> op -> to_ragged == op_ragged`, which is no longer required.
- The frontend `inner` needs the same real slots for `'open'`. Its docstring says so; its signature does not, where the backend's has a comment
  (`# 'open' needs rx = ry`).

## The older tests

Added after reading them: legs whose ranks differ over the stack; open legs with the wider operand first; a real slot past the other operand's width is
refused; the scale test in single precision.

Left out:

| What they check | Why |
|---|---|
| equality with the ragged layer | expected values come from dense tensors |
| the result does not change by a bit when a closing vector changes at slots that are not real | bits. The vectors here are nonzero at those slots, so reading them gives a wrong number |
| the wording of the refusals and the slots they list | wording; that belongs to a test of `ut3_require_same_slots` |
| an `'open'` leg refused beside a matrix at the other end, and by both algorithms | the refusal is tested at each end |
| `inner(x, x)` is `inf` where the square overflows | it says what rounding does, not what the function computes |
| scale carried by the Tucker cores, or evenly by all six cores | the scale tests here put it in the TT cores. Not covered here |
| `norm` of `apply_masks(x, masks)` without masks | the definition with `None` covers it; the rest is a test of `apply_masks` |
| `jit`, and `jax.grad` of `norm` (`tests/backend/test_edge_cases.py::test_jax`) | not numpy. **It needs a home before the old tests go**: `norm` and `inner` have hand-written derivative rules, and both docstrings promise finite gradients |
| `sum`, `squash_tails`, `t3svd`, direct sums, derivatives in the cores, projections | other families |

## The fault script

| Change | `to_dense` | `norm` | `inner` | `ut3_to_dense` | `ut3_norm` | `ut3_inner` |
|---|---|---|---|---|---|---|
| `forget` each masks argument | seen | seen | seen, both | none | none | none |
| `ignore:left_boundary` | seen | seen | seen | seen | seen | seen |
| `ignore:right_boundary` | seen | seen | seen | seen | seen | seen |
| `ignore:use_orthogonalization` | none | **not seen** | **not seen** | none | **not seen** | **not seen** |
| `nudge` | ok | ok | ok | ok | ok | ok |
| `junk` | nothing to change | nothing to change | nothing to change | nothing to change | nothing to change | nothing to change |

`ignore:use_orthogonalization` not seen, four times: the fault runs the default, more accurate algorithm where the other was asked for. Both compute the
same number, and `False` promises only speed, so no test of the value should notice. The opposite fault, always the plain contraction, I planted by
hand: `test_accurate_under_cancellation` fails for all four functions. It takes a tensor of norm 1e-10 stored as the difference of two of norm 1, where
the plain contraction has no correct digit.

`junk`: these functions return no uniform T3.

## The guidance page and the reference module

- The reference module has no dense tensor with an open leg as the library returns it, an axis over all `r` slots and zero where a slot is not real.
  `dense` refers to `dense_element`, whose axis has the real slots only and which does one element at a time. Both files here carry the same six lines
  (`dense`, with `is_open`). Every function with boundary legs will need them, so they may belong in the module.
- `random_t3` gives all elements of a stack the same leg ranks unless `tt_ranks` is given in full. Its docstring says that ranks vary over the stack, so
  this is easily missed. `legs` could take one rank per element.
- `dense` returns the precision of `x`, so for an input in single precision the expected value is itself rounded to single. That is fine at the default
  tolerance, and misled me once when I measured errors.
- The backend's inputs, with every slot real, are `random_t3(junk=1.0)` with the masks dropped. A line in the module could say so.
- The script plants only the default in place of an argument. For an option whose default is the better algorithm, the opposite fault is the
  informative one.

## After the check

The tests were revised by another writer after `dev/units/uniform_masks/test_reports/to_dense_norm_inner_check.md`; its fault names and mark numbers are used here. What the
sections above say of the tests describes them before that.

| | Tests | Lines |
|---|---|---|
| frontend | 20 before, 19 after | 263 before, 235 after |
| backend | 16 before, 18 after; expected failures 2 before, 3 after | 230 before, 241 after |

Both files together take about 2 seconds, and pass at ten other seeds.

### What changed

| Fault or mark | Change |
|---|---|
| `none_masks_from_other`, G1 | frontend `inner` is given `None` for `x`, for `y` and for both |
| `same_slots_first_element`, G2 | the refusal of open legs has a stack whose second element alone does not fit |
| `matrix_square_transposed`, G3 | backend: a square matrix for each element, at both ends |
| `matrices_one_mode`, G4 | backend: one mode between two matrices |
| `modes_first_only`, G5 | both files: an input whose first mode fills the stored width |
| `vector_stack_order`, G6 | both files: the tests of boundary legs have the stack `(2, 3)` |
| A2 | the exchange of `x` and `y` is a test of its own, `test_symmetric` |
| A3 | the frontend's and `ut3_to_dense`'s refusals are split, one claim each. `ut3_inner`'s is one claim, a boundary that does not fit the widths, and got that name |
| B2 | the docstring claims only what the input shows. The overflow of the first two cores is a new expected failure of `ut3_norm` (findings, row 6) |
| C1 | the vectors, and the matrices, at the two ends are independent draws |
| C2 | both operands have the cores `1e200, 1e-200`, so the plain contraction overflows unless the scales are evened out |
| C3 | the real slots of the open legs are written out, with gaps |
| E1 | `dense` and `is_open` are gone. The expected value is computed for each element from `ref.dense_element`; a two-line helper, `at`, picks the element's own vector |
| E2 | the nearly cancelling tensor has one entry, `(1 + 1e-10) * 1 - 1 * 1` |
| E3 | `ref.with_legs_of` in place of masks built by hand |
| F1 | the frontend keeps one test of accuracy for each function, which shows that its default is the accurate algorithm: any scale for `norm`, cancellation for `inner`. The others are in the backend file only |

### What was not taken

| Mark | Why |
|---|---|
| A1, the dtype beside the value | one line, and it is what sees `ones_double` |
| B1, a plain contraction is a correct `inner` | the signatures give `use_orthogonalization=True` "for numerical stability", and these tests are what shows a default that lost it. The docstring of `inner` could state the accuracy; that is a change to the library |
| D1, the error bound under cancellation is only stated | it is the backward stability of an orthogonal sweep. The test needs far less: the tolerance is about 100 times `eps |A| / |x|`, and the plain path misses by far more |
| C3, the other random inputs assert nothing of what they are there for | their options fix it (ranks, widths, stack, legs), not the draw |
| G3 and G4 in the frontend file | both faults are in the backend's algorithm, and the backend file sees them |
| G7, an open leg of rank 0, and `None` with an open leg | the library is right on both, and no likely mistake was found that only they would show |
| G8, masks that do not fit `x`, an unknown word | `match_types` refuses these from the signature, for every function alike: a row of a shared table |
| the overflow, as an expected failure of `ut3_inner` and in the frontend | the same cause as in `ut3_norm`, which has it |
| `squash_in_place` is seen only by accident | that no function writes to its arguments is a law of all of them: a shared table too |

### The faults

The reader's faulty copies were run against the revised files: each of the 32 is seen by at least one file, and so are the three planted for C1 and C2 (`x_vectors_swapped`,
`x_matrices_swapped`, `x_inner_not_evened`). The frontend file does not see `matrix_square_transposed`, `matrices_one_mode`, and, since F1, `zipper_not_evened`; the backend file does.

`tools/planted_faults.py`, the frontend functions against the frontend file and the backend ones against the backend file:

| Change | `to_dense` | `norm` | `inner` | `ut3_to_dense` | `ut3_norm` | `ut3_inner` |
|---|---|---|---|---|---|---|
| `forget` each masks argument | seen | seen | seen, both | none | none | none |
| `ignore:left_boundary` | seen | seen | seen | seen | seen | seen |
| `ignore:right_boundary` | seen | seen | seen | seen | seen | seen |
| `ignore:use_orthogonalization` | none | **not seen** | **not seen** | none | **not seen** | **not seen** |
| `force:use_orthogonalization=False` | none | seen | seen | none | seen | seen |
| `nudge` | ok | ok | ok | ok | ok | ok |
| `junk` | nothing to change | nothing to change | nothing to change | nothing to change | nothing to change | nothing to change |

`ignore:use_orthogonalization` runs the more accurate default where the faster algorithm was asked for. That is no fault of the value; `force` is the one that tells.
