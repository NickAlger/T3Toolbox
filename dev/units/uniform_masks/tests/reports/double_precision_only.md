# The new tests are in double precision only

Eleven files of `tests/uniform/` were brought in line with "Precision" in `docs/contributor/test_guidelines.md`: every array is in double precision, and
no test asserts the dtype of numbers.

| File | Tests removed as a whole | Input rows and cases removed | dtype assertions removed | Tests before | after |
|---|---|---|---|---|---|
| `test_backend_cut_join_reverse.py` | | `'single precision'` of `INPUTS` | 3 | 15 | 15 |
| `test_cut_join_reverse.py` | | `'single precision'` of `INPUTS` | 3 | 15 | 15 |
| `test_backend_orthogonalization.py` | | `'single precision'` of `inputs` | 1 | 15 | 15 |
| `test_orthogonalization.py` | | `'single precision'` of `inputs`; two `float32` cases of `test_tolerance` | 1 | 16 | 16 |
| `test_backend_scaling_and_sums.py` | | `'single precision'` of `INPUTS` | 5 | 20 | 20 |
| `test_scaling_and_sums.py` | | `'single precision'` of `INPUTS` | 8 | 24 | 24 |
| `test_backend_to_dense_norm_inner.py` | | `'single precision'` of `INPUTS`; the `float32` case of `TestUt3Norm.test_accurate_at_any_scale` | 3 | 18 | 18 |
| `test_to_dense_norm_inner.py` | | `'single precision'` of `INPUTS` | 3 | 19 | 19 |
| `test_minimal_ranks.py` | | | 1 | 21 | 21 |
| `test_project_ambient_transport.py` | `TestProjectAmbient.test_single_precision`, `TestTransport.test_single_precision` | | 2, in those tests | 21 | 19 |
| `test_t3svd.py` | | two `float32` cases of `test_at_any_size` | 1 | 19 | 19 |

All of `tests/uniform`: 466 tests before (439 passed, 27 expected failures), 464 after (437 passed, the same 27 expected failures).

Helpers lost a `dtype` parameter in both `cut_join_reverse` files (`fitting_pieces`), `test_orthogonalization.py` (`orthogonal_input`) and
`test_backend_scaling_and_sums.py` (`random_cores`). The helper `single` of `test_t3svd.py` is gone. Docstrings no longer speak of precision.

## By judgement

- **Kept, now in double precision**, because they make another claim too: `test_one_number` (three of them, in the two `scaling_and_sums` files),
  `test_widths_and_precision` (in `test_minimal_ranks.py` and `test_t3svd.py`: the widths stay, and in the first the tensor too), and the first call of
  `test_assume_orthogonal_is_checked` in `test_t3svd.py` (right-orthogonal cores are accepted in safe mode).
- **Two names are now out of date**: both `test_widths_and_precision` claim nothing about precision any more. The names were to stay, so they do;
  `test_widths` would fit.
- **The two tests removed** also checked the definition of the projection. `test_definition` of each class checks it without a stack in double
  precision, on harder inputs, so no claim is lost.
- **`'numpy number'`** in `test_scaling_and_sums.py` was `np.float32(0.5)` and is `np.float64(0.5)`. That type is a subclass of Python's `float` and
  the other is not, so a function that asked `isinstance(s, float)` would no longer fail on this row. The rows `'int'` and `'array without axes'` still
  catch it.
- **`rtol`** in `test_at_any_size` of `test_t3svd.py` is no longer given: in double precision it was 1e-9, which is the default.
- **Random inputs shift**: where a removed row stood before others, the later rows draw other numbers from the same seed.
