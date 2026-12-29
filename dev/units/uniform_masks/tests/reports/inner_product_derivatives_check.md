# A check of the tests of the derivatives of the inner product in the cores

27 faults were planted, before the test file was opened. The tests saw 19. Three of the eight they missed are closed by three more rows in `INPUTS`, the others
by a line or two each.
No wrong value of the library was found, also in the places no test looks. On the unchanged tree the 9 tests pass, at five other sets of seeds too, and with the
tolerance tightened from 1e-9 to 1e-13.

The planter, the demonstrations and the logs are in the scratch folder `k94_check` (`plant.py`, `battery.py` with `demo.sh`,
`unseen.py`, `legs.py`). The faulty copies are deleted; `plant.py` makes them again.

## 1. The faults

Each was first shown to change a result, or a refusal, on a valid input, and the copy was checked to be the package imported. One fault first planted changed
nothing, and was replaced before the tests were opened. There is no frontend file: nothing in `t3toolbox/uniform/` calls these functions. "Seen" gives the
tests that failed: T, S, F, H are the classes of the transpose, the sweep, the Hessian from the sweep and the Hessian.

| Fault | Where | Seen by the backend file |
|---|---|---|
| a matrix for each T3: the first used for all | `ut3_zipper_boundary` | seen (T, S, F, H) |
| a matrix for each T3, stack of two axes: the axes confused | `ut3_zipper_boundary` | seen (T, S, F) |
| the left matrix transposed where `rZ = r` | transpose | seen (T legs) |
| the right matrix made symmetric where `rZ = r` | sweep | seen (H legs) |
| the two legs exchanged | transpose | seen (T legs) |
| the two legs exchanged | Hessian, one call | seen (H legs, refusals) |
| `'open'` between two widths accepted | `ut3_zipper_boundary` | seen (refusals) |
| a matrix ignored where the other leg is `'open'` | `_leg_matrices` | seen (T legs, H legs) |
| **matrices ignored where both legs are 1 slot wide** | `_leg_matrices` | **not seen** |
| **a matrix whose stack only broadcasts to `C` accepted** | the argument checks | **not seen** |
| **the caller's right matrix scaled in place, and the gradient with it** | transpose | **not seen** |
| what lies past the mode sizes is read | transpose | seen (T, refusals) |
| what lies past the mode sizes is read | Hessian from the sweep | seen (F, H, refusals) |
| not cut to the mode sizes where the first mode fills the store | `_read_through_shape` | seen (T, F, H) |
| two axes of `K` confused | Hessian from the sweep | seen (F, H) |
| one term uses the first direction for all of `K` | Hessian from the sweep, kernel | seen (F, H) |
| **an empty stack of directions refused** | Hessian from the sweep | **not seen** |
| one mode: the Hessian zero | Hessian from the sweep | seen (F, H) |
| one mode: the boundary arguments ignored | transpose | seen (T legs) |
| **two modes treated as one: the environments do not move** | Hessian from the sweep, kernel | **not seen** |
| four modes: the first core's motion does not reach the last core | Hessian from the sweep, kernel | seen (F, H) |
| the right environments closed with ones, whatever the sweep was told | Hessian from the sweep, kernel | seen (F, H legs) |
| **an environment divided by its largest entry: nan where a core is zero** | transpose, kernel | **not seen** |
| **the Tucker width of `z` cut to that of `theta`** | sweep | **not seen** |
| the TT width of `z` cut to that of `theta` | transpose | seen (T definition) |
| **a sweep is changed by its use** | Hessian from the sweep, kernel | **not seen** |
| `env` kept with its two bonds exchanged, and exchanged back in the Hessian | sweep, Hessian from the sweep | seen (S) |

### The eight that no test saw

`z` and `theta` are pairs of supercores of standard normal numbers. "Right" was computed with the tests' own `assert_is_gradient`; the unchanged library agrees.

**Two modes.** `INPUTS` has one, three and four modes. The end of the chain is a case of its own in the kernel (`if d == 1`), and `d <= 2` there passes.

    shape = (4, 5); n = 3 and 4, r = 5 and 5, no stack
    ut3_inner_product_corewise_hessian(z, theta, v, shape)          # <h, w> = 4752, right is 6472

**`z` with the wider Tucker edge.** `random_pair` gives `z` `n=3` and `theta` `n=4` (7 in one input), so `nZ < n` always; and `rZ >= r` always (6 or 5, against 5).

    shape = (4, 5, 6); nZ = 5, n = 4; rZ = 6, r = 5
    ut3_inner_product_corewise_hessian(z, theta, v, shape)          # <h, w> = 2.04e6, right is 1.63e6

**Legs of one slot.** The commonest leg, and no input has it. A 1 x 1 matrix is a scale factor.

    nZ = 3, n = 4, rZ = r = 1
    ut3_inner_product_corewise_transpose(z, theta, shape, np.array([[2.]]), np.array([[3.]]))      # <g, w> = -100, right is -602 (6 times as much)

**A core of zeros.** This is an edge of rank 0, in the way these functions meet one: the caller masks, and all its slots hold zero.

    z[1][1] = 0
    ut3_inner_product_corewise_transpose(z, theta, shape)           # nan, right is 0

The fault gives nan as well for `z` and `theta` masked at `tt_ranks=(2, 0, 3, 2)` and `(0, 2, 3, 2)`, where the library's result is finite.

**A sweep used twice.** That a sweep serves many directions is what it is for. The tests make a new one for each call.

    sweep = ut3_precompute_inner_product_sweep(z, theta, shape)
    h1 = ut3_inner_product_corewise_hessian_from_sweep(z, theta, v, sweep, shape)
    h2 = ut3_inner_product_corewise_hessian_from_sweep(z, theta, v, sweep, shape)     # differs from h1 by 1.5e6, where h1 is up to 9.7e5; right is h1

**The caller's matrix changed.** The copy doubles `R` in place and returns the gradient for `2 R`. `test_boundary_legs` computes the expected value from the same
array after the call, so both sides double.

    R0 = R.copy(); g = ut3_inner_product_corewise_transpose(z, theta, shape, 'ones', R)
    # <g, w> = 7.85e6, right is 3.92e6 for R0; and R is no longer R0

**A matrix of another stack.** `C = (2, 3)`, a matrix of shape `(3, 6, 5)` or `(2, 1, 6, 5)`.

    ut3_inner_product_corewise_transpose(z, theta, shape, np.ones((3, 6, 5)))     # returns; right is a ValueError, since the signature has (rZ, r) or C+(rZ, r)

**No directions.** `K = (0,)`.

    ut3_inner_product_corewise_hessian(z, theta, v0, shape)         # ValueError; right is two empty blocks, (3, 0, 4, 6) and (3, 0, 5, 4, 5)

The least important of the eight.

## 2. The reading

`phi(theta) = sum L_ap R_bq <z_ab, T(theta)_pq>`; `v` a direction, `w` a random vector of the core space.

| Test | Its claim | Marks |
|---|---|---|
| `TestUt3InnerProductCorewiseTranspose.test_definition` | `<g, w> = D phi(theta)[w]`, legs closed with ones, for each `theta` in `C` | input, proves |
| `...Transpose.test_boundary_legs` | the same for each form of `L` and `R` | input, proves |
| `TestUt3PrecomputeInnerProductSweep.test_definition` | `zB_i = Bz_i B_i^T`; `G2_i = Gz_i x_2 zB_i`; `ZL_i`, `ZR_i` the parts of `phi` left and right of mode `i`; `env_i = ZL_i^T Gz_i ZR_i` | several, could fail |
| `TestUt3InnerProductCorewiseHessianFromSweep.test_definition` | `<h, w> = D^2 phi(theta)[v, w]` for each `v` in `K`, `theta` in `C`, with the sweep's `L` and `R` | input, proves |
| `TestUt3InnerProductCorewiseHessian.test_definition` | the same in one call, legs closed with ones | input, proves, twice |
| `...Hessian.test_boundary_legs` | the same for each form of `L` and `R` | input, proves |
| `TestRefusals.test_a_boundary_that_does_not_fit_the_widths` | a matrix not `(rZ, r)`, and `'open'` with `rZ != r`, are refused, at either end | |
| `...test_a_mode_size_above_the_padded_width` | `N_i > N` is refused | wording |
| `...test_directions_and_a_sweep_of_other_widths` | `v` not of `theta`'s widths, and a sweep not of `z`'s, are refused | several, input |

### The marks

**Several claims (2).** The sweep test makes five, one for each array; the docstring gives a line to each and a failure names the array, so I would leave it. The last
refusal test holds a claim about directions and one about sweeps, over two functions and with no `subTest`, so the first failure hides the others.

**A correct implementation could fail (1).** The sweep test pins the five intermediates. A sweep that stores something else, with a Hessian that reads it back, is as right to
a caller (the last fault of the table is one). It is defensible, because the signature names the five and the ragged docstring defines them. But the uniform docstring does not define
them. Either it says what they are, or the test goes: the Hessian tests see a wrong sweep, though they do not say where.

**An input that cannot show the mistake (6).**
- The three `test_definition` over `INPUTS`, and the two `test_boundary_legs`: `nZ < n` and `rZ >= r` in every case; and no two modes, no leg of one slot, no core of zeros. The two
  `test_boundary_legs` also read the expected value from the matrix they passed, after the call.
- `test_directions_and_a_sweep_of_other_widths`: the wrong direction is `z`, whose `n` and `r` are both wrong, and the wrong sweep has both `nZ` and `rZ` wrong. A check that
  looks at one block would pass (reasoned, not planted). The library refuses `(dB, dG)` with either block alone wrong, and a sweep with only `env` wrong.

**A bound or identity that the test proves for itself (5; the argument holds).** The five tests that use `assert_is_gradient`.
- `T` is linear in each of its `2d` cores. So `D T[w]` is the sum over the cores, and `D^2 T[v, w]` the sum over ordered pairs of different cores. The terms with both vectors at one core
  are zero. That is `itertools.permutations(range(2d), k)`.
- One random `w` for each element shows equality with probability one, since `<g - g', w>` is a nonzero linear function of `w` if `g != g'`. The seed fixes `w`, and `w` is drawn apart
  from the inputs, so this is sound. In the test it holds up to 1e-9 of the largest value over the stack.
- Both are said in the head of the file.

**A helper to study (1).** `assert_is_gradient` (16 lines) with `derivative_of_tensor` (9), `cores_at`, `between` and `modes_as_one`: 37 lines that serve five tests. It holds the whole
of the mathematics, for both orders and both stacks. The head of the file prepares for it, and the einsum is `phi` letter for letter. I would leave it.

**A claim made twice (1).** `Hessian.test_definition` and `HessianFromSweep.test_definition` run the same eight inputs with legs of ones, and the one-call form is the sweep followed
by the other. Each function has its class, as the guidelines ask, and it costs 0.15 s.

**Wording (1).** `assertRaisesRegex(ValueError, 'shape')` in the mode size test: numpy's own broadcasting error also says "shapes", so an accidental one would pass. The library's message
does name the axis and `shape`; it is headed `_read_through_shape:`, not the function called.

**Expected and not found (6).** The library was right in each where I tried it.
- Two modes; `nZ > n` and `rZ < r`; legs of one slot; a core of zeros (or: `z`, `theta`, `v` masked at a rank 0).
- One sweep for two directions.
- Both legs `'open'`, and a matrix on the left with an open right leg. Tried with one, two and three modes.
- A matrix for each element at one end with something else at the other, in the transpose and the one-call Hessian.
- Refusals: a matrix, `z`, or a sweep of another stack; `z` with another number of modes or another `N`; `dB` with a stack `K` and `dG` without. All are refused today, by name.
- An empty stack `K`.

What the writer left out, that masking `z`, `theta` and `v` gives the derivative for the real blocks, does follow from the definition: a slot that holds zero adds nothing. The one thing it does
not cover is what a zero can break, the nan above.

**The shortest way to close the gaps.** Three rows in `INPUTS`: `(4, 5)`; widths with `nZ > n` and `rZ < r`; one slot for each leg, with matrices. A core of zeros in one element of a stack that
has an ordinary second element. The second use of a sweep in `HessianFromSweep.test_definition`. A copy of the matrices before the call. One row in the refusals: a matrix of stack `(3,)`
on `C = (2, 3)`.

### Helpers against tests

Lines that are not blank, docstrings included; `setUp` counts as a helper.

| File | Helpers | Table of inputs | Tests |
|---|---|---|---|
| `test_backend_inner_product_derivatives.py` | 59 | 10 | 97 |
