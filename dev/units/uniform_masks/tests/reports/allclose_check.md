# A check of the tests of `allclose` and `corewise_equal`

Of `tests/uniform/test_allclose.py`, 17 tests, one of them an expected failure. The faults were written down before the test file was opened, except the
two marked *after*. The file passes on the library as it is, also with its seeds shifted by 100, 200, ..., 1000.

## The faults

42 faults: 40 planted before the reading, 2 after it. 38 are seen and 4 are not: `a25`, `c11`, `p1`, `p2`. Each was first shown to change an answer or a
refusal on a valid input. The family has no backend file, so that column is left out. *Where*: F is `uniform/tucker_tensor_train.py`; L, M and W are
`ut3_linalg.py`, `ut3_masking.py` and `corewise.py` of the backend.

| | What is wrong | Where | Seen by the frontend file |
|---|---|---|---|
| | **`allclose`** | | |
| a01 | the smaller of the two norms sets the tolerance | F | yes |
| a02 | the norm of `x` alone does | F | yes |
| a03 | the norm of `y` alone does | F | yes |
| a04 | `rtol` and `atol` swapped | F | yes |
| a05 | `max(atol, rtol size)` in place of the sum | F | yes, by `test_atol` alone |
| a06 | `<` in place of `<=` | F | yes, by `test_a_zero_tensor_and_another` alone |
| a07 | a ratio compared with `rtol`: 0/0 where both tensors are zero | F | yes, by the same one alone |
| a09 | the largest norm over the stack sets every element's tolerance | F | yes |
| a10 | the same along the last axis only, for a stack with two axes | F | yes |
| a11 | left and right boundary swapped | F | yes |
| a12 | the right boundary vector not used for `y` | F | yes, by `test_boundary_legs` alone |
| a13 | of a stack of vectors, the first used for every element | F | yes, by the same one alone |
| a14 | legs closed before masking, so that their padding is summed | F | yes |
| a15 | the masks of `x` used for `y` where the widths agree | F | yes |
| a16 | open legs with different real slots not refused | L | yes, by the refusal test alone |
| a17 | only left open legs compared | L | yes, the same |
| a18 | open legs compared by rank | M | yes, the same |
| a19 | open legs compared in the first element of the stack only | M | yes, the same |
| a20 | open legs compared up to the narrower width | M | yes, the same |
| a21 | the difference from `<x,x> - 2<x,y> + <y,y>` | F | yes, by `test_default_tolerances` (and it turns the expected failure green) |
| a22 | the norm of the difference as the root of a square | L | yes, the same |
| a23 | `atol` 1e-8 by default | F | yes |
| a24 | the default `rtol` ignores `safety.safe` | F | yes, by its own test alone |
| **a25** | **`rtol=0.0` taken as not given** | F | **no** |
| a26 | the two ends of the difference joined one after the other from the original cores: wrong for one mode | L | yes |
| a27 | the narrower TT width padded in front | L | yes |
| a28 | two shapes not refused | F | yes, by the refusal test alone |
| a29 | the masks of `y` ignored at interior bonds | F | yes |
| **p1** | **open legs not compared where the masks of one T3 are `None`** (*after*) | F | **no** |
| | **`corewise_equal`** | | |
| c01 | masks not compared | F | yes |
| c02 | the mask of the right leg not compared | F | yes |
| c03 | padding compared | F | yes |
| c04 | entries past the mode sizes compared | F | yes |
| c05 | numbers within 1e-12 count as equal | W | yes |
| c06 | `shape` not compared | F | yes, by `test_sizes` alone |
| c07 | numbers compared only at slots real in every element of the stack | F | yes |
| c08 | `None` and masks that are all true count as different | F | yes |
| c09 | another stack is an error, not `False` | F | yes |
| c10 | two padded mode widths count as alike | F | yes, by `test_sizes` alone |
| **c11** | **a nan is equal to a nan** | W | **no** (what is right is not settled, below) |
| c12 | the Tucker cores compared in the last mode only | F | yes |
| **p2** | **of a stack with two axes, the numbers compared in its first column only** (*after*) | F | **no** |

One more, `not (difference > tolerance)`, was dropped: it differs only for nan, and with a nan at a real slot `allclose` raises `LinAlgError` either way.

### The four that no test saw

In all of them `ref` is the reference module and `rng = np.random.default_rng(0)`.

**a25, `rtol=0.0` taken as not given** (`if not rtol`, a common slip).

```python
x, m = ref.random_t3(rng)
ut3.allclose(x, x * (1 + 1e-11), m, m, rtol=0.0)       # faulty: True.  Right: False, |X - Y| = 1e-11 |X| > 0
```

`test_atol` does pass `rtol = 0.0`, but beside an `atol` within 1e-6 of the distance, where an extra `1e-9 |X|` changes nothing. One line like the one above
would do.

**p1, open legs not compared where one of the masks is `None`.**

```python
x, m = ref.random_t3(rng)                               # the left leg has 2 real slots of 5
ut3.allclose(x, x, None, m, left_boundary='open')       # faulty: an answer.  Right: ValueError, all 5 slots are real in the first
```

No test puts `None` and an open leg together.

**p2, a stack with two axes in `corewise_equal`.**

```python
x, m = ref.random_t3(rng, stack=(2, 3), junk=1.0)
B = x.tucker_supercore.copy();  B[0, 0, 1] += 1.0                   # element (0, 1), where at least one slot is real
ut3.corewise_equal(x, ut3.UT3Supercores(B, x.tt_supercore, x.shape), m, m)          # faulty: True.  Right: False
```

Every `corewise_equal` test has the stack `(2,)`.

**c11, a nan equal to a nan.**

```python
B = x.tucker_supercore.copy();  B[...] = np.nan;  y = ut3.UT3Supercores(B, x.tt_supercore, x.shape)
ut3.corewise_equal(y, y, m, m)                          # library: False.  Faulty: True
```

The frontend docstring says "the same numbers ... bit by bit", which reads as `True`. The backend's docstring says that a nan is unequal to itself, which is what
happens. So this is a question for the maintainer first, and a gap in the tests only after that. (`0.0` and `-0.0`, equal here though their bits differ, are the
other half of it, and are in the writer's report.)

## The reading

`D = |X - Y|` and `S = max(|X|, |Y|)`, per element of the stack.

| Test | Its claim in one line | Marks |
|---|---|---|
| **`TestAllclose`** | | |
| `test_definition` | the answer is `D <= rtol S`, tried a millionth on either side of `rtol = D/S` | helper (A) |
| `test_atol` | the answer is `D <= atol + rtol S`, for `rtol = 0` and for the two halves of the bound | input (B) |
| `test_default_tolerances` | by default the answer is `D <= 1e-9 S`, whatever the cores and the size of the tensor | several (C), helper (A), twice (D) |
| `test_default_rtol_follows_the_safety_mode` | the default `rtol` is that of `safety.safe`, and 1e-9 in unsafe mode | |
| `test_a_zero_tensor_and_another` | `0 ~ 0`, and `0 !~ Y` for `Y != 0` | twice (D) |
| `test_two_forms_of_the_zero_tensor` (expected failure) | `X = Y = 0` gives `True`, whatever the cores | could fail (E) |
| `test_boundary_legs` | `D <= rtol S` for the tensors with their legs closed by the vectors given, or open | |
| `test_open_legs_of_different_widths` | the same where the open legs have two widths and the same real slots | several (C) |
| `test_without_masks_every_slot_is_real` | `masks=None` means masks that are true everywhere | |
| `test_refuses_open_legs_with_different_real_slots` | `mr_x != mr_y` at an open leg, in any element: `ValueError` | |
| `test_refuses_another_shape_or_stack` | another `shape` or `C`: `ValueError` | |
| `test_refuses_a_vector_of_another_width` | a closing vector of length other than `r`: `ValueError` | |
| **`TestCorewiseEqual`** | | |
| `test_numbers` | changing one stored entry changes the answer if and only if the entry is real | |
| `test_masks` | changing one entry of a mask gives `False` | |
| `test_sizes` | another `shape`, `d`, `N`, `n`, `r` or `C` gives `False` | |
| `test_without_masks_every_slot_is_real` | `masks=None` means masks that are true everywhere | |
| `test_refuses_masks_that_do_not_fit` | masks of another stack than their T3's: `ValueError` | |

**A. Helpers that had to be studied (2).**
- `assert_turns_at`: its docstring needs a second reading, and four tests rest on it. The idea is good, and it is why these tests catch so much. "For each element, rtol a
  millionth below and above its own D/S" says it more directly.
- `same_tensor`: two permutations, three pads and a rescaling in seven lines. The test does check that the result is the same tensor before using it.

**B. An input that cannot show the mistake it is there for (1).** `test_atol` with `rtol = 0.0`: an `rtol` of 0 and one of 1e-9 give the same answers at every seed, since
`1e-9 S` is far below the margin `1e-6 D`. This is fault a25.

**C. Several claims in one test (2).**
- `test_default_tolerances`: the value of the default `rtol`, the value of the default `atol`, that other cores do not matter, and that the elements are separate.
- `test_open_legs_of_different_widths`: that widths may differ, and that a closed leg need not fit. The second is worth a name of its own.

**D. A claim made twice (1).** That `atol` is 0 by default: the size 1e-30 in `test_default_tolerances`, and `small` in `test_a_zero_tensor_and_another`. Fault a23 turns
both red.

**E. A claim that a correct implementation could fail (1).** `test_two_forms_of_the_zero_tensor` asks for `D <= 0` with `D` computed in floating point from two sets of cores
that are not zero. The other tests of the definition stay a millionth away from where the answer turns; this one stands on it. As mathematics the claim is right, and an
implementation can meet it (the writer's report has a way). An implementation with the usual rounding does not, so whether it is a bug or a limitation is the maintainer's
to say, as that report has it. As an expected failure it is stable: of 360 elements at 60 seeds 269 came out wrong, and at no seed were all six right.

**F. Claims expected and not found (5).**
- `rtol = 0.0` is taken as zero (a25).
- `None` for one of the masks, with an open leg (p1).
- `corewise_equal` on a stack with two axes (p2), and with no stack, the commonest input.
- `allclose` refuses masks that do not fit their T3. It does today, for each of the two; only `corewise_equal` has a test of it.
- A nan at a real slot, once it is settled what is meant (c11).

A boundary vector for two T3s of different widths is not tested either. The writer reports it as undetermined, and it is so here too: a vector as wide as one is refused for
the other.

**Bounds or identities that the tests prove for themselves:** none.

**Inputs checked by running, at 60 seeds:** the rolled leg always differs from the leg; in `test_open_legs_of_different_widths` the closed ends never fit; the bond of rank 0
gives a zero tensor in element 0; `same_tensor` keeps the tensor; the boundary vector changes `D/S`. In a stack of six the larger norm is on both sides at 57 of 60 seeds, and
`test_definition` calls with the two exchanged as well, so it does not depend on that.

**Lines:** helpers 28 (with the two `setUp`s), constants 7, tests 161, in a file of 249. `UNEVEN_LEGS` and `at` are copies from `test_to_dense_norm_inner.py`, as the writer says.
