# Tests of the conversions between uniform and ragged: report

`tests/uniform/test_ragged_conversions.py` has 25 tests (frontend) and `tests/uniform/test_backend_ragged_conversions.py` has 9 (backend). Together they take under 2 seconds. They also pass
at five other sets of seeds, and the type test mode reports 0 findings on them.

The claim everywhere is one: the real blocks of the uniform object are the arrays of the ragged one, in the order of the slots. It is checked array by array against `real_blocks` of the
reference module, or numpy indexing of the same kind. That the tensors agree, that a round trip gives the object back, and that `pair` agrees on the two layers all follow from it, so they
have no tests of their own. No bound or identity stands only in these tests.

## Findings about the library

No function gives a wrong result on an ordinary input.

### 1. `from_t3` and `t3_to_ut3` accept a width of 0, which other functions then fail on

If every rank is 0 the default width is 1, since "an axis of size 0 has no maximum, and no SVD" (comment in `t3_to_ut3`). `narrowed` refuses widths below 1. A width given to `from_t3` is
only compared with the ranks, so 0 passes when they are 0:

```python
z = t3t.TuckerTensorTrain([np.zeros((0, 4)), np.zeros((0, 5))], [np.zeros((0, 0, 0)), np.zeros((0, 0, 0))])
ut3.norm(*ut3.from_t3(z))         # 0.0
ut3.norm(*ut3.from_t3(z, n=0))    # ValueError: all the input array dimensions except for the concatenation axis must match exactly ...
ut3.norm(*ut3.from_t3(z, r=0))    # IndexError: index 0 is out of bounds for axis 0 with size 0
```

`t3svd` fails too; `to_dense` works. Either `from_t3` refuses the width, or the others take it. I could not tell which is meant, so it is not tested. The signature comment of the frontend also
leaves out the "at least 1" that the backend's has.

### 2. Refusals that name another function

- A width that is too small: `padded size n=2 is too small: this object needs n >= 3`. No function is named.
- `to_t3corewisetangent(v, masks)` where the stack of the masks does not end that of `v` is refused by `ut3_to_t3`, in terms of `cores`, and with a stack the caller never gave: for `v` of
  stack `(3, 2)` and masks of stack `(3,)` it reports masks with `C = (3, 3)`. The same for the covector.
- `from_t3corewisetangent` with ranks that do not fit names `ut3_corewise_from_t3`.
- If a point other than the first has too few real slots, `ut3_corewise_from_t3` prints the ranks of the first, which agree with the directions (found by the checker, and seen here too).

The tests of these ask for the type of the error only.

### 3. Texts

- `to_t3corewisetangent` calls `from_t3corewisetangent` its inverse, and `ut3_corewise_from_t3` says the like of `ut3_to_t3`. With a stack one returns nested tuples and the other takes one
  stacked object, so `T3CorewiseTangent.stack` has to go between, and that works only if all points have the same ranks. `to_t3` says this of itself; these do not.
- The module docstring of `ut3_conversions.py` still defines the uniform layer by the ragged one, and the example of `ut3_corewise_from_t3` uses the old bundled class. The first is finding 8 of `findings.md`.

## The older tests

Reading them added nothing. What they check that these leave out:

| What they check | Why it is left out |
|---|---|
| the dense tensor after `from_t3`, and after a round trip; the tensor of a converted vector (`pushforward`); `pair` on the two layers | they follow from equal arrays, and would bring other functions in |
| exact equality of the numbers | bits |
| two T3s of different ranks converted at common widths, then stacked | the widths are tested here; the stack belongs to `stack` |
| a ragged T3 given as the point of `from_t3corewisetangent` | the class check that every argument has; tried here on the vector, where the mistake is a likely one (a vector for a covector) |
| orthogonality, closed legs and minimal ranks carried over by `t3_to_ut3`, as its signature states | they follow from equal arrays and equal ranks |
| `COREWISE.retract` names the converter in its error | a test of `retract` |
| `ut3_to_dense` and the other functions in the same classes | other families |

## The fault script

| Function | Faults | `nudge` | `junk` |
|---|---|---|---|
| `from_t3` | `ignore:N`, `ignore:n`, `ignore:r`: all seen | ok | ok |
| `to_t3` | `forget:masks`: seen | ok | nothing to change |
| `from_t3corewisetangent` | `forget:masks`: seen | ok | nothing to change |
| `from_t3corewisecotangent` | `forget:masks`: seen | ok | nothing to change |
| `to_t3corewisetangent` | `forget:masks`: seen | ok | nothing to change |
| `to_t3corewisecotangent` | `forget:masks`: seen | ok | nothing to change |
| `t3_to_ut3` | `ignore:N`, `ignore:n`, `ignore:r`: all seen | ok | nothing to change |
| `ut3_to_t3` | `forget:masks`: seen | ok | nothing to change |
| `ut3_corewise_from_t3` | `forget:masks`: seen | ok | nothing to change |

"Nothing to change" is correct for the three `to_` functions and `ut3_to_t3`, whose results have no padding. The other four return padding in a form the script does not recognize: a vector without
its masks, or raw arrays. I filled the padding of `t3_to_ut3` and `ut3_corewise_from_t3`, which the frontend functions call, with junk by hand, and all tests stay green.

## The tests, the guidance page and the reference module

- The vector and the covector functions share their tests through a small base class, `_FromRagged` and `_ToRagged`, with one test class for each function. The alternative is the same sixty lines
  written twice.
- `real_blocks` reads a vector only if it has no stack `K`. `vector_blocks` in the frontend file does it with one, in four lines, much like `coordinate_blocks` for tangents. Other families on
  corewise vectors will want it, so it may belong in the module.
- `assert_same_cores` and `elements` (the leaves of nested tuples) stand in both files.

## After the check

`ragged_conversions_check.md` planted 32 faults, and four were not seen. All four were gaps in the inputs. I planted them again on the revised tests: each now turns both files red. The fault script
gives the same table as above.

What changed, in both files unless said:

- **The TT ranks at one point of a stack** (c02, e01; marks I and M1). The bond case gave the second point more real slots than the vector, which the signature check refuses by itself. It now has
  fewer, and there is a case with fewer for each boundary leg.
- **One mode for vectors and covectors** (e02, M2), with two legs of different ranks. The functions `to_t3corewise...` have the case too.
- **A width given together with a stack** (e03, M3): the T3 of `test_widths` has one.
- **The refusal of a small width** (W) asks for the name of the argument and no longer for `N=5`.
- **Smaller things.** `assert_same_cores` asserts that there are two families of cores. The function under test is called inside `subTest`, so one case that raises does not hide the next; there is now
  one subtest for each case and not for each element. The docstrings of the vectors' definitions mention the widths. `vector_blocks` (H, frontend) is written in plainer lines.

What I did not take:

| Item | Why |
|---|---|
| S: several claims in one test | the blocks, masks and widths are one result, and a failure says which part is wrong; the checker does not ask for a change |
| H: the base classes `_FromRagged` and `_ToRagged` | the alternative is the same tests written twice; the checker agrees |
| the helpers that stand in both files | sharing them means a change to the reference module, which is not mine to make |
| gaps asserted for the masks as a whole and not for each edge | an edge can be a prefix by chance, and the stack gives each edge several draws; the faults at single edges (b02, c08) were seen |
