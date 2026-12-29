# Tests of the constructors: `zeros`, `ones`, `randn`

Files: `tests/uniform/test_constructors.py` (`zeros`, `ones`, `randn`) and `tests/uniform/test_backend_constructors.py` (`ut3_zeros`, `ut3_ones`,
`ut3_corewise_randn`). Fifteen tests each, three of them expected failures with one cause (A).

What they claim: the tensor (zero with both boundary legs open; ones), or the distribution of the real entries (standard normal); the shape, the stack, the
widths and the exact masks, with the ranks in each form they can be given; what is refused.

## Findings about the library

**A. A stack of no elements is refused, by accident.** `stack_shape=(0,)` fails in all six functions. The ragged constructors, `UT3Supercores` and
`ut3.to_dense` all take such a stack. The cause is `np.max(tucker_ranks)` over no elements in `_ut3_constant`. `ut3.from_t3` fails with the same message on a ragged
T3 with that stack. The test is kept as an expected failure, `test_empty_stack` of each function. If an empty stack is not meant to be supported, the refusal should say so.

    >>> t3t.TuckerTensorTrain.zeros((4, 5), (2, 2), (1, 2, 1), stack_shape=(0,))        # works
    >>> ut3.zeros((4, 5), 2, 2, (0,))
    ValueError: zero-size array to reduction operation maximum which has no identity

**B. Some refusals do not name the function or the argument.** All of them raise, as they should.

    >>> ut3.randn((4, 5), 2, -1)
    ValueError: ranks are at least 0; got -1                                            # Tucker or TT ranks?
    >>> ut3.randn((4, 5), 2, np.ones((3, 3), int), (2,))
    ValueError: rank spec has shape (3, 3), expected a scalar, (3,), or (3, 2)          # "rank spec" is not an argument
    >>> ut3.ones(())
    ValueError: max() arg is an empty sequence                                          # a T3 without modes; the ragged class says so

Ranks that are not integers are a `ValueError` as one number (`2.0`) and a `TypeError` as a sequence (`(2.0, 2.0)`). The tests accept either.

**C. Small inaccuracies in the texts.**

- `randn`'s docstring says "The padded widths are the largest ranks". If every rank is 0 the width is 1: `ut3.randn((4, 5), 0, 0)[0]` has `n=1, r=1`. The docstring of
  the private `_ut3_constant` says this; the public ones do not. For `zeros` and `ones` the widths, and for
  all three that `N` is `max(shape)`, are also said only there. The tests ask for these widths, so the public docstrings should state them.
- A comment at the end of `_ut3_constant` says that the masking makes the tensor "exactly the fill value". That is so for ones and zeros, and not for `randn`.

## Could not determine

Whether `zeros` promises cores of zeros or only the zero tensor. The frontend says "the zero tensor at the given ranks", the backend "Uniform Tucker tensor train of
zeros". The tests ask for the zero tensor with both legs open, so they would accept a zero TT core over any Tucker cores. Today all cores are zero.

## Results that stand only in the tests

None proved here. The test of the normal distribution uses the inequality of Dvoretzky, Kiefer and Wolfowitz with Massart's constant (Ann. Probab. 18, 1990),
quoted from memory: `P(sup |F_m - F| > e) <= 2 exp(-2 m e^2)`. With `m > 10000`
entries in each core and `e = 0.03` the chance of a false alarm is below 1e-7 for a core. It notices a scale that is wrong by about 20 percent in one core. The
tests of the random constructors were also run at twelve other seeds, and passed.

## The older tests

Every case they check for these functions is covered, except:

- `TestUniformTuckerTensorTrain.test_randn_structure_and_matches_ragged_roundtrip`: the round trip through `to_t3`. That is a test of `to_t3`.
- `TestUniformTuckerTensorTrain.test_constructors_backend_only`: that masks have dtype `bool`. `UT3Masks` checks it when it is made, and the tests make one.
- `TestPropertiesKept.test_minimal_ranks`: that `has_minimal_ranks` holds of `ones`. The ranks are compared with 1, and rank 1 is minimal for a tensor that is not zero.
- `TestDispatch.test_jax_out_uniform_ctors`: covered by `TestUseJax`. The other methods of `TestDispatch`, and those of `TestJax`, do not test the constructors.

The save and load tests in the same class belong to another family. One case was added from the older tests: a `stack_shape` that is a number and not a sequence.

## Planted faults

Every fault is seen and no allowed change turns a test red. "nothing to change" for `junk` in the backend: the script fills the padding of a uniform T3 object, and
these functions return bare tuples. The frontend lines cover the same comparison, which reads real slots only.

```
target: t3toolbox.uniform.tucker_tensor_train.zeros
tests:  tests/uniform/test_constructors.py
  unchanged                            green    3.3 s
  ignore:tucker_ranks                  red      3.7 s   wanted red    seen
  ignore:tt_ranks                      red      3.8 s   wanted red    seen
  ignore:stack_shape                   red      3.9 s   wanted red    seen
  ignore:use_jax                       red      3.4 s   wanted red    seen
  force:use_jax=True                   red     28.0 s   wanted red    seen
  nudge                                green    3.1 s   wanted green  ok
  junk                                 green    3.0 s   wanted green  ok
target: t3toolbox.uniform.tucker_tensor_train.ones
tests:  tests/uniform/test_constructors.py
  unchanged                            green    2.7 s
  ignore:stack_shape                   red      3.1 s   wanted red    seen
  ignore:use_jax                       red      2.6 s   wanted red    seen
  force:use_jax=True                   red      5.5 s   wanted red    seen
  nudge                                green    3.0 s   wanted green  ok
  junk                                 green    3.1 s   wanted green  ok
target: t3toolbox.uniform.tucker_tensor_train.randn
tests:  tests/uniform/test_constructors.py
  unchanged                            green    2.6 s
  ignore:stack_shape                   red      3.6 s   wanted red    seen
  ignore:use_jax                       red      3.2 s   wanted red    seen
  force:use_jax=True                   red     20.4 s   wanted red    seen
  nudge                                green    3.0 s   wanted green  ok
  junk                                 green    2.9 s   wanted green  ok
target: t3toolbox.backend.algebra.ut3_constructors.ut3_zeros
tests:  tests/uniform/test_backend_constructors.py
  unchanged                            green    2.7 s
  ignore:tucker_ranks                  red      3.2 s   wanted red    seen
  ignore:tt_ranks                      red      3.3 s   wanted red    seen
  ignore:stack_shape                   red      3.2 s   wanted red    seen
  ignore:use_jax                       red      2.9 s   wanted red    seen
  force:use_jax=True                   red     26.2 s   wanted red    seen
  nudge                                green    3.0 s   wanted green  ok
  junk                                 green    3.0 s   wanted green  nothing to change
target: t3toolbox.backend.algebra.ut3_constructors.ut3_ones
tests:  tests/uniform/test_backend_constructors.py
  unchanged                            green    2.5 s
  ignore:stack_shape                   red      2.9 s   wanted red    seen
  ignore:use_jax                       red      2.6 s   wanted red    seen
  force:use_jax=True                   red      5.3 s   wanted red    seen
  nudge                                green    3.0 s   wanted green  ok
  junk                                 green    2.9 s   wanted green  nothing to change
target: t3toolbox.backend.algebra.ut3_constructors.ut3_corewise_randn
tests:  tests/uniform/test_backend_constructors.py
  unchanged                            green    2.4 s
  ignore:stack_shape                   red      3.1 s   wanted red    seen
  ignore:use_jax                       red      2.9 s   wanted red    seen
  force:use_jax=True                   red     18.9 s   wanted red    seen
  nudge                                green    2.8 s   wanted green  ok
  junk                                 green    2.9 s   wanted green  nothing to change
```

Also run: the mode that checks signatures against what the tests pass. No findings.

## The guidance page and the reference module

- The page does not say whether a stack of size 0 is an ordinary input. "A block can have no axes, one, or several" leaves it open; see A.
- Nothing was in the way. The two files repeat their tables of ranks and refusals and four short helpers, so that each stands on its own.

## After the check (`constructors_check.md`)

The checker's 35 faults were run again on the revised files. Every fault that a file can reach is now seen by it: 32 in the frontend and backend files alike, and the
three in the frontend functions by the frontend file. The four allowed changes still pass. With the empty stack mended everywhere, all three expected failures turn red, as they should.

| Item | Change |
|---|---|
| the 3 unseen faults (stack axes) | stacks `(3, 1, 2)` and `(3, 2)` beside `(2, 3)`, in the table of ranks and in the test of `ones` |
| C, one scale for each core | the normal test looks at each core by itself, with more than 10000 entries in each |
| D, independence | new: any two cores, of one stack element or of two, have a correlation below 0.1 |
| E, one expected failure for three functions | one for each function |
| F, a negative rank in one stack element | added, for the Tucker and for the TT ranks |
| G, refused sizes | a negative mode size, one that is no integer, and a stack that is a number, for all three functions; `ones` had no test of refusals |
| H, two claims in `test_sizes` | the distinct draws have a test of their own, on two of the cases |
| J, `x.shape` in the backend file | the line that could not fail is gone |
| B, words in an error | the docstring no longer claims more than is checked. An error about ranks has to say "rank", one about sizes "shape" |

Not taken:

- **A, the widths.** The tests still ask for the exact widths. They are the shapes of the arrays a user gets, and `_ut3_constant` states them. The gap is in the public docstrings, as finding C says.
- **B, telling the two rank arguments apart.** Three of the messages do not say which one is meant (finding B), so a test cannot ask for it yet.
- **I, rank zero.** Those two cases are there for the masks and the widths, as the checker says.
