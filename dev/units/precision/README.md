# U29. Precision: single, double, and what the library promises

Noted 2026-12-29, not started. It came up while the tests of the uniform layer were being written anew (U25), and was set aside there: it needs thought from first principles, and it reaches every function. Until this unit is done, tests are written in double precision and say nothing about precision (`docs/contributor/test_guidelines.md`).

## Why

Agents writing and checking tests kept reporting what happens to single precision as findings: a single-precision T3 closed with a double vector, `x * np.float64(2)` returning one supercore in single precision and the other in double, a residual that comes back double. Each looks like a small bug, and each pulls toward a convention that would then have to hold in every function. The maintainer's view when it was set aside:

- The library cannot fight the conventions of its backend, numpy or jax. Doing otherwise means guards and conversions in every function, or a `dtype=` argument threaded through all of them, and the same again for every function added later.
- A mix of precisions in one call is outside normal use and is don't-care: it is the caller's part to give every array in the precision wanted, any of the precisions given may come out, and nothing is promised about which. The arrays of one result may differ among themselves.
- What is not settled is single precision by itself: what a caller who gives everything in single precision can count on.

## What happens today

What the backends do with a single-precision array and another operand, run on 2026-12-29 in both environments:

| Operand beside a single-precision array | numpy 1.22 | numpy 2.4 | jax, x64 off | jax, x64 on |
|---|---|---|---|---|
| `2.0` or `2`, a plain Python number | single | single | single | single |
| `np.float64(2.0)`, a numpy scalar; also `np.sqrt(2.0)` | single | double | single | double |
| `np.asarray(2.0)`, a 0-d double array | single | double | single | double |
| a double array | double | double | single | double |
| an `int64` array | double | double | single | single |

So the backends agree on one thing only: arrays of one precision and plain Python numbers stay in that precision. Everything else differs between them, and between the two numpy versions the library supports.

In the library:

- **Under jax with x64 off, everything is single**, whatever the library does: the backend cannot make a double. With x64 on, everything is double if the caller gives doubles. A jax user chooses the precision with jax's own setting.
- **Under numpy, an array the library makes itself is double unless it is told otherwise**: a closing vector of ones, an identity, zeros to fill, a constant such as `np.sqrt(2.0)`. Where the new array is not made from an existing one, there is a real choice and nothing to lean on. A rough count by `grep` over `t3toolbox/`: about 140 lines that make such an array pass a `dtype`, and about 80 do not. So much of the threading that the maintainer wants to avoid is already there, unevenly. The sampling engine's boundary messages pass one (`sampling_variables.py`, `xnp.ones(..., dtype=dtype)`).
- **Some numbers depend on the precision, apart from any dtype**: default tolerances that follow it (`safety.comparison_rtol`: 1e-9, or 1e-5 in single), the safe-mode checks, which must not refuse a good single-precision frame, rank decisions against a threshold, and norms whose square leaves the range, which in single precision happens near 1e19.
- **The first eight families of the new tests** (`tests/uniform/`, written before this was set aside) have single-precision cases and assert that the precision is kept: about 35 lines with `float32` and about 100 with `dtype`, in twelve of fourteen files. They pass. They were left as they are; whether they stay is part of this unit.
- In `dev/units/uniform_masks/tests/findings.md`, rows 7, 23, 26 and 31 are observations of this kind.

## Things to think with

- **Single precision is jax's default**, so it is the precision most fits on a GPU run in. Its numbers matter more than its rarity in numpy suggests.
- **Where to test single precision.** Under jax with x64 off it is the backend's guarantee, and no convention of the library is involved. In numpy a single-precision test can run partly in double, wherever the library made an array of its own, and then tests less than it appears to. That speaks for testing single-precision numbers under jax, with the jax tests that are to be looked at again after U25.
- **Going to double by surprise is safe for accuracy.** What it costs is memory and time, for a numpy user who meant single.
- **A question to start from:** for a numpy caller who gives every array in single precision, is "the numbers are right" enough, or should the result also be in single precision? The first costs nothing. The second is the `dtype` at every array the library makes, kept up in every new function, and a test of it for each.

## The solution the maintainer has in mind

Stated on 2026-12-29 and put aside the same day; not built, and to be worked out here.

- **A function whose purpose is to make an object from nothing** (a random T3, zeros, a random frame) takes a `dtype=` argument, as it takes `use_jax=`: there is no input array to go by.
- **A function that makes arrays on the way and takes arrays as arguments** goes by its arguments. One precision absorbs the others, by a convention to be chosen. The precision is found from the input arguments in the same way as numpy-or-jax is found today (an analog of `tree_contains_jax`), and is built into the `xnp` that `get_backend` returns, so that the arrays the function makes come out in it without the function saying so.

With that, a mix has a defined result, single precision can be tested without a guard in each function, and the limitation goes. Until then the documents state it as a limitation: the library's numbers are tested in numpy in double precision only.

To look at when it is taken up:

- Which precision absorbs. The lower one never allocates more than the caller meant; the higher one is what numpy does with two arrays.
- What is not made through `xnp`: a numpy scalar from `np.sqrt(2.0)` or a constant array from `np`, which numpy 2 lets raise the precision.
- About 80 places make an array without a `dtype` and about 140 pass one (a rough count by `grep`); a default built into `xnp` would cover the first without edits, and could let the second be simplified.

## What would come out of it

A statement of what the library promises about precision, in the docs for users; whatever that statement needs in the code; where single precision is tested; and what happens to the single-precision cases of the eight families above.
