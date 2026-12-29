# The derivatives of the inner product in the cores: the new tests

`tests/uniform/test_backend_inner_product_derivatives.py`, 13 tests, about 3 seconds. They pass at six sets of seeds, and the signature check
(`T3TOOLBOX_TYPE_TEST_MODE`) has no new finding.

No wrong value was found. With `phi(theta) = <z, T(theta)>`, the legs closed by the boundary arguments, the gradient `g` is held to
`<g, w> = D phi [w]` and the Hessian `h` along `v` to `<h, w> = D^2 phi [v, w]`, for a random `w` at every element of the stack.

## Findings

**A. The errors about a boundary argument speak of other names.** The arguments are `z` and `theta`; the message for `'open'` says "the left legs of x and
y". From `ut3_inner_product_corewise_hessian` it begins with `ut3_precompute_inner_product_sweep:`, which the caller did not call. The message for a matrix of
the wrong shape names no function. With `z` 6 slots wide and `theta` 5:

    ut3_inner_product_corewise_hessian(z, theta, v, shape, 'open')
    ValueError: ut3_precompute_inner_product_sweep: left_boundary is 'open' and joins the left legs of x and y slot by slot, ...
    ut3_inner_product_corewise_hessian(z, theta, v, shape, np.ones((5, 6)))
    ValueError: left_boundary has shape (5, 6), where the legs are 6 and 5 slots wide: ...

The tests ask for a `ValueError` that names the side. A mode size above `N` is refused in the name of `_read_through_shape`, also not the function called.

**B. The docstrings need the ragged layer to be read.** All four begin "the uniform twin of", and use `Phi`, `K_z theta_hat`, "two-hole" and "once per frame"
without saying what they are. What the five arrays of the sweep are is said only at `t3_precompute_inner_product_sweep`,
though the test of the sweep holds the function to it. The uniform docstring should say it.

**C. The example of `ut3_inner_product_corewise_hessian_from_sweep`** checks against the ragged function and builds its input with
`t3toolbox.uniform_tucker_tensor_train`, which is to be removed.

## What stands only in the tests

`T(theta)` is linear in each of its `2d` cores. So `D T [w]` is the sum over the cores of the tensor with that core replaced by `w`'s, and `D^2 T [v, w]` the sum
over ordered pairs of different cores, one replaced by `v`'s and the other by `w`'s. The expected values are these sums, with no difference quotient.

The five arrays of the sweep are compared with their definitions, taken from the docstring of the ragged function and the shapes in the signature. This ties
the test to those intermediates. Without it a wrong sweep still fails the tests of the Hessian, but they do not say where the fault is.

## The older tests

| Older check | Here |
|---|---|
| `TestUniformInnerProductTwoHole`, `TestSweepCarriesItsBoundary`, `TestCorewiseTransposeAndHessian`: equal to the ragged layer | left out: the expected values are dense. The stacks and the forms of the legs are covered |
| the same: a caller who masks `z`, `theta` and the direction, and the result, gets the derivative for the real blocks | left out: it follows from the definition, where a masked slot is a slot that holds zero. What zeros could break is tested: a core of zeros. Tried once by hand, on a stack of two with gaps: it holds |
| `TestUniformInnerProductTwoHole`: a direction that is not masked changes the real blocks | left out: a statement about a misuse. Tried by hand: it does |
| `TestUniformInnerProductTwoHole`: equal bits with and without junk | left out: bits |
| `TestSweepCarriesItsBoundary`: the parameters of the uniform and the ragged function correspond | left out: the other layer |
| `TestUniformNormGradients` | is about `jax.grad` through `ut3_norm` and `ut3_inner`, and none of these functions. It belongs to another family |
| `TestTheShape`: junk past the mode sizes | covered: `z`, `theta` and the directions hold numbers there as large as the rest, and the result is read within the mode sizes |
| `TestTheShape`: a direction of another width is refused; a mode size above `N` is refused | covered; the second was added after reading it |
| `TestTheShape`: the result is a tuple of two numpy arrays | the shapes are compared; the types are left out |

Symmetry of the Hessian and linearity in `z` are not tested: they follow from the definition.

## The fault script

| Change | transpose | sweep | Hessian from sweep | Hessian |
|---|---|---|---|---|
| `ignore:left_boundary`, `ignore:right_boundary` | red | red | no such argument | red |
| `nudge` | green | green | green | green |
| `junk` | nothing to change | nothing to change | nothing to change | nothing to change |

`junk` finds no masks in what these return. Every line is as wanted.

## The guidance and the reference module

- `real_blocks(UT3Supercores(*cores, shape), None, s)` reads a direction or a gradient within the mode sizes as well as it reads a T3. That served here in
  place of a helper.
- The brief names `random_corewise_vector`, `real_slots` and `tied`. They need masks, and these functions have none, so they are not used.

## After the check

The file went from 9 tests and 236 lines to 13 tests and 292 lines. The eight faults that were not seen were planted again, one at a time, and each now fails
a test. The fault script was run again on the four functions, and its table is the one above.

| Fault not seen, or mark | What changed |
|---|---|
| two modes; `z` with the wider Tucker edge; no directions | a row each in `INPUTS`; the second also has `rZ < r` |
| legs of one slot | a row in `LEGS`, a new table of the pairs that the tests of the boundary arguments use |
| a core of zeros | `test_a_core_of_zeros` for the transpose and for the Hessian: one element of a stack of two, the other ordinary |
| a sweep changed by its use; the caller's matrix scaled in place | one new test: no function writes into its arguments |
| a matrix whose stack only broadcasts to `C` | a row in the refusals |
| the test of directions and sweeps held two claims, with inputs wrong in more than one place | two tests: `dB` or `dG` alone wrong, and each of the five arrays of the sweep alone wrong |
| the word `shape` in the test of a mode size, which numpy's own error also has | the error must name the axis, `N[2]` |
| both legs `'open'`, expected and not found | a case in `boundaries` |

Not taken:

- **The sweep test pins the five arrays.** Kept: the signature names them, and the test says where a fault is. The docstring is what lacks them (finding B).
- **The five claims of the sweep test, the helper `assert_is_gradient`, the two Hessian tests over the same inputs.** Left, as the check itself advises.
- **More places where two options meet:** a matrix on the left with an open right leg, and a matrix for each element at one end with something else at the other.
  The two ends are given to one function in turn. The mirrored case and the test of the sweep have these.
- **More refusals:** `z` or a sweep of another stack, `z` of another number of modes or another `N`, `dB` with a stack `K` and `dG` without. They are one check of the
  signature, which the rows that are there show to be made for the boundaries, the directions and the sweep.
