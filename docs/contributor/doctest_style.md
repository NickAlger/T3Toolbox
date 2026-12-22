# Doctests

How to write the examples in docstrings, and the `>>>` examples on docs pages. The how-do-I pages
have their own format: [`howdoi_pages.md`](howdoi_pages.md). What the rest of a docstring aims for:
[`docstring_guidelines.md`](docstring_guidelines.md).

## The reader

A user learning a function. They look at the example to see how to call it and what comes back,
and they may copy it.

## The goal

**An example teaches one thing about the function, and what it shows is true.** CI runs every
example (the module docstrings, the quickstart and every docs page, on both numpy generations), so
an example that stops being true fails the build. That is what the examples guard: the
documentation. Testing the code, with its branches and edge cases, is the job of `tests/`.

## Aims

Most important first.

- **Teaches one thing.** One idea per block, and short. Two focused blocks teach more than one
  combined block.
- **Shows what running it prints.** Outputs are pasted from a run. A value written by hand is how
  a docstring came to claim TT ranks `(1, 6, 6, 1)` where the code gives `(3, 6, 6, 2)`.
- **The same on every machine.** Seeded or fixed inputs, and printed shapes, ranks and booleans in
  place of raw floats and arrays, whose digits and formatting vary.
- **Says what the operation means.** `np.allclose(result, dense_reference)` printing `True` is
  both a check and a definition.
- **Can be copied.** In a docstring each block has its own imports, seed and setup, so a reader
  can paste that block alone. Sharing setup between blocks is for when a block would otherwise
  be very long.
- **Within reason.** The spirit matters more than the letter.

## An example

From `TuckerTensorTrain.__mul__`:

```python
>>> import numpy as np
>>> import t3toolbox.tucker_tensor_train as t3
>>> np.random.seed(0)
>>> x = t3.TuckerTensorTrain.randn((14, 15, 16), (4, 5, 6), (1, 3, 2, 1), stack_shape=(2, 3))
>>> y = np.random.randn(*(x.stack_shape + x.shape))
>>> xy = x * y                                    # T3 * ndarray -> dense ndarray (elementwise product)
>>> print(xy.shape)
(2, 3, 14, 15, 16)
>>> print(np.allclose(x.to_dense() * y, xy))
True
```

## What to print

| To show | Print | Why |
|---|---|---|
| two values agree | `np.allclose(result, reference)` | It is relative as well as absolute. An absolute bound of `1e-6` on a quantity of size `3e5` looks tight and is loose. |
| what comes back | shapes, ranks, lengths | They reproduce, and they teach the return, most of all for stacked results. |
| something defined up to sign or gauge (singular vectors, cores, frames) | the relation that defines it, and counts | The values differ between machines. |
| an error is below a bound | `bool(err <= bound)` | The claim is the bound, not equality. |
| a zero that is exact by arithmetic, such as `(2v - v) - v` | `0.0` | It is guaranteed. |
| a size worth knowing | a comment beside the output: `True   # residual ~1e-13` | The reader learns the magnitude and the output stays stable. |

## Judgement calls

- **Approximate operations.** After a truncation the result is meant to differ from the input, so
  `np.allclose` against the input is the wrong check. Show what was controlled (the ranks before
  and after) and the documented error bound
  ([`t3svd_verification.md`](t3svd_verification.md) has the two for T3-SVD). For a tolerance to
  truncate anything, the input needs a decaying spectrum, such as the sampled function
  `1/(i+j+k)`; a random tensor truncates nothing or everything.
- **Failures.** A short example of a function failing teaches its contract well, usually in a
  block of its own. If the call raises, show the traceback and match the type only:

  ```python
  >>> result = x.t3svd(rtol=1e-2) # Error!   # doctest: +IGNORE_EXCEPTION_DETAIL
  Traceback (most recent call last):
      ...
  ValueError
  ```

  If the call returns a number that means something else, show the wrong value beside the right
  one and label it, as `TuckerTensorTrain.rank_adjustment_sweep` does with `# WRONG direction`.
- **Which options to show.** Each behaviour a user can observe, once, changing one option at a
  time against the defaults. The other options are documented under `Parameters`.

  | An option is worth an example when it | For example |
  |---|---|
  | is the default path | every function |
  | changes the shape, type or meaning of the result | `entrywise`, `sum_over_samples` |
  | has a precondition or caveat a user can trip over | `rtol` on a stacked T3 |
  | does something the signature would not predict | |
  | **and probably not when it** | |
  | leaves the numbers unchanged | `use_jax` |
  | chooses among ways to get the same result | `t3m(method=...)`: one example, and a sentence on when to pick which |

  Two options are shown together when they interact: `oversample` matters only for
  `method='swap'`.
- **How many.** Two to five blocks covers most functions. A foundational function such as `t3svd`
  can carry more, and can show a mathematical property on one representative case; checking it
  on every mode is for `tests/`.
- **Size.** Small dimensions run fast and read easily. A large one is right when the size is the
  lesson.

## Examples on docs pages

CI also runs the `>>>` examples on every page in `docs/` and `docs/contributor/`. Four things
differ from a docstring:

- **A `>>>` session inside the python fence is run; bare code is not.** The page renders the same
  either way.
- **A blank line goes before the closing fence.** doctest reads expected output up to a blank
  line, so a fence directly under an output line is read as part of the output, and the diff it
  reports is baffling.
- **A page shares one namespace across its blocks.** Imports and setup go in the first block.
- **Schematic blocks stay plain**: pseudo-code, a signature, a multi-device recipe. An
  illustration that teaches is worth more than a contorted one that runs.

This page is left out of the CI step, because its fragments are illustrations.

## Running them

```text
PYTHONPATH=$PWD python -m pytest --doctest-modules t3toolbox/<module>.py -q
PYTHONPATH=$PWD python -m doctest docs/<page>.md
```
