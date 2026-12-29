# Tests of scaling and sums of uniform T3s

`tests/uniform/test_scaling_and_sums.py` (frontend, 21 tests) and `tests/uniform/test_backend_scaling_and_sums.py` (backend, 18 tests). Together they run in
about 3 seconds. No function gave a wrong tensor on an ordinary input, and there is no expected failure.

The signature check (`T3TOOLBOX_TYPE_TEST_MODE`, then `check-findings`) reports no finding on these files. The tests also passed at eight other sets of seeds.

## Findings

`x, masks = ref.random_t3(rng, ...)` below. No test asserts what A to D describe. For A, the tests accept
either error.

**A. An array of the wrong shape raises `TypeError` in `x * s` and `ValueError` in `x / s`.** The signatures are the same.

    x, _ = ref.random_t3(rng, stack=(2, 3))
    x * np.ones(3)      # TypeError
    x / np.ones(3)      # ValueError

`__mul__` has a check of its own, whose message is about the product of two tensors; `__truediv__` uses `match_types`. A wrong shape is a `ValueError` elsewhere
in the library, `ut3_scale` included.

**B. `x / s` is computed as `x * (1 / s)`, which overflows for a tiny `s` although the quotient is an ordinary number.** The docstring says "times `1 / s`", so
this is as documented. It happens below about 6e-309 in double precision and 3e-39 in single.

    x, masks = ref.random_t3(rng)
    small = x * 1e-200
    ref.dense(small, masks) / 1e-310       # finite, of the order 1e111
    ref.dense(small / 1e-310, masks)       # nan

**C. Precision follows two rules, and no signature or docstring says which is meant.** A single-precision T3 times an array of integers, or times an array in
double, comes back with its two supercores in different precisions. A Python number does not do this. `unscale_modes` with scales in double keeps both in single.

    x, _ = ref.random_t3(rng, stack=(2,), dtype=np.float32)
    [A.dtype for A in (x * np.array([1, 2])).supercores]      # [float32, float64]; the same for x / np.array([1, 2])

numpy makes float64 of an int64 array times a float32 one, and only the last TT core is multiplied. It is close to the mixed precision that is not a subject here,
so there is no test.

**D. `axis=` of the two `direct_sum_stack` functions takes what its type does not state.** `axis=1.5` is read as 1, and `axis=(0, 0)` as 0, where numpy's `sum`
refuses both. The cause is `stacking._stack_axes`, so every function that uses it does the same.

**E. That tied Tucker factors stay tied under `x * s`, `x / s` and `-x` is said only in the docstring of the backend's `ut3_scale`.** The frontend tests check it,
because functions of shared factors would not notice that they are no longer tied. If it is meant, the frontend's docstrings could say so.

## What stands only in the tests

- **Closing the legs with random vectors shows the claim for open legs.** Both sides of each identity are linear in the vector `a` on the left leg and in `b` on
  the right one: `sum_ab a_a D_ab b_b = 0`, with `D` the difference of the two sides. If some `D_ab` is not zero this is a nonzero polynomial in `(a, b)`, which
  vanishes with probability zero at a normal draw. For the direct sum it also shows that the blocks between `x` and `y` are zero. Stated in the module docstring.
- **Reading a direct sum through random masks shows the order of its slots.** The backend functions take no masks, so their dense tensor cannot see a
  permutation of a bond inside the chain, which would no longer fit the masks of the sum. The backend tests therefore repeat the definition with the
  operands read through random masks and the sum through the joined ones.

## The older tests: what was left out

Two things came from working through the checks beyond the first draft: the masks' dtype (from the older tests) and the order of the slots (from a review of
the first draft). The rest is covered, or left out for these reasons:

| Older check | Why not here |
|---|---|
| `x.direct_sum(-y)` is the difference | follows from the tests of `direct_sum` and of `-x` |
| followed by `squash_tails`, `t3svd`, `to_t3` (`TestDirectSum`, `TestExactOutputMasks`) | tests of those functions; the masks are compared exactly instead of by their ranks after them |
| equal to the ragged `x + y`, `sum_stack`, `unscale_modes` | expected values come from dense tensors |
| the direct sums of the pieces of a cut chain, joined, are that of the wholes | follows from the block-diagonal definition and the order of the slots; it also needs `segment` and `concatenate` |
| `x + y`, `x - y` and `sum([x, y])` are refused | `__add__` and `__sub__` are not in this family. **No new test covers them yet** |
| `corewise_equal` with a fold of `direct_sum` | compares bits, and the function with its neighbour |
| `x.direct_sum(-2 * x)` at norms from 1e-170 to 1e160 (`TestNormsWhoseSquareIsNotRepresentable`) | neither function takes a product of two cores, so there is no intermediate that could overflow. The rest of the class is about norms and `ut3_even_out` |
| under jax and `jit` | belongs to the table of dispatch tests |
| masking before `ut3_unscale_modes` | the method is tested with junk in the padding of `x` and of the scales, without masking first |
| the method equals the backend function | shows only that a wrapper wraps |

## The fault script

`nudge` and `junk` are allowed changes and should be green, the others red. "Nothing to change" for `junk` is because these functions return supercores or masks alone,
and the script fills only a pair of both; for `nudge`, because masks hold no floating numbers.

| Function | Faults | nudge | junk |
|---|---|---|---|
| `UT3Supercores.__mul__`, `.__truediv__`, `.__neg__`, `.unscale_modes`, `.direct_sum` | none to plant | green, ok | nothing to change |
| `UT3Supercores.direct_sum_stack` | `ignore:axis` seen | green, ok | nothing to change |
| `UT3Masks.direct_sum` | none to plant | nothing to change | nothing to change |
| `UT3Masks.direct_sum_stack` | `ignore:axis` seen | nothing to change | nothing to change |
| `ut3_scale`, `ut3_direct_sum`, `ut3_unscale_modes` | none to plant | green, ok | nothing to change |
| `ut3_direct_sum_stack` | `ignore:axis` seen | green, ok | nothing to change |
| `ut3_direct_sum_masks` | none to plant | nothing to change | nothing to change |
| `ut3_direct_sum_stack_masks` | `ignore:axis` seen, `forget:masks` seen | nothing to change | nothing to change |

The table is from the run after the revision, each function against its whole test file. Every line is as wanted, so none needs an answer. For most of these
functions the script has little to plant, so five faults were also planted by hand in the backend functions; each turned both files red: a bond inside the direct sum with its slots reversed, a cross term between the legs of `x` and `y`, the scale put on the first TT core,
the scale put on a Tucker core, and the elements of a stack joined in reverse order. In the first run of these five the replaced function had lost its
name and annotations, so its type check failed whatever the fault was, and that run showed nothing. This result is from a new run without that mistake.

## The guidance page and the reference module

- The script does not put junk in the padding of a `UT3Supercores` returned without masks, which is what every method here returns. That no test here depends
  on such padding rests on reading them: each result goes through `ref.dense` or `ref.real_blocks` with masks.
- `masks.direct_sum` has the parameter `other`, and `ut3_direct_sum_masks` has `masks_x` and `masks_y`. The script looks for `masks` and `*_masks`, so it plants no
  `forget` for either.
- `ref.random_t3` always gives mode sizes with it. For backend functions that take neither masks nor mode sizes every entry is real, so the backend file draws plain arrays.
- Joining vectors end to end over stack axes (`joined`, three lines) is written in both files. If other families need it, it could move to the reference module.

## After the check (`scaling_and_sums_check.md`)

Changed, by the check's faults and marks:

| Item | Change |
|---|---|
| `f_neg_all_cores`; C, G1 | one of the shared inputs now has two modes, so `*`, `/` and `-` are tried on an even number |
| `f_div_float32`; `ut3_scale` making a number an array; C, G2 | the tests with one number are in single precision and check that it is kept, in both files |
| `s_zero`; G4 | zero is one of the numbers in the backend file |
| `d_rank_zero`; G5 | the backend test of the joined masks has a Tucker edge and a bond of rank 0 |
| `k_axis_zero`; G6 | `axis=0` is among the axes of the backend file |
| A, E: the three `test_keeps_...` | now two tests in `TestWhatScalingKeeps`, one for orthogonality and one for tied factors, each over `x * s`, `x / s` and `-x`. The claim "only the last TT core changes", which they did not check, is gone, and so are the two helpers |
| C: `TestMasksDirectSum` | the inputs that differ only in the mode axis, the number of modes or the precision are left out |
| D | the backend tests of the slots say that the masks are random ones, and not "any masks" |
| E: `joined` | its docstring has an example, and says how the axes of a mask are counted |

The faults of the first five rows were planted again: `-x` with a sign in every TT core, `1.0 / np.asarray(s)`, zero read as "no scale", a number made an array, an
edge of rank 0 given rank 1, `axis=0` read as `None`. Each is seen by every file that can reach it. So is a sign on one Tucker core in `-x`, which only the test of
tied factors sees. The tests pass at eight other sets of seeds, and the signature check has no finding.

Not taken:

| Item | Why |
|---|---|
| `u_float32`; C, G3: `unscale_modes` with scales in another precision than `x` | the brief leaves calls that mix precisions open, and the library has two rules for them (finding C). A test would settle which is meant. **This fault is still not seen** |
| G7: a repeated axis | nothing says what is meant (finding D) |
| A: the width `N` and the precision beside the tensor; the TT cores in the test of `ut3_unscale_modes` | each is one line about the same call; a test of its own would repeat the set-up |
| B: tied factors, the other cores of `ut3_scale`, the TT cores of `ut3_unscale_modes` | kept: the library states them, the frontend's tied factors in the backend only (finding E) |
| D: the argument with random closing vectors | the check agrees with it |
| F: the definition repeated through masks | kept: the only tests in the backend file that see the order of the inner slots, as the check says |
