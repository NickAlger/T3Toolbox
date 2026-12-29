# Tests of `allclose` and `corewise_equal`: report

`tests/uniform/test_allclose.py` has 20 tests, 15 of `allclose` and 5 of `corewise_equal`; one is an expected failure, for finding 1. The file runs in
about 4 seconds, imports included. It also passes at eight other seeds, and the type test mode has no finding on it.

## Findings about the library

### 1. `allclose` says that two zero tensors differ, if their cores do

```python
rng = np.random.default_rng(0)
x, x_masks = ref.random_t3(rng, tt_ranks=(2, 0, 3, 3))        # a bond of rank 0:         X = 0
y, y_masks = ref.random_t3(rng, tucker_ranks=(2, 3, 0))       # a Tucker edge of rank 0:  Y = 0
ut3.norm(x, x_masks), ut3.norm(y, y_masks)                    # 0.0 0.0
ut3.allclose(x, y, x_masks, y_masks)                          # False
ut3.allclose(x, y, x_masks, y_masks, atol=1e-9)               # True
```

`|X - Y| <= 0` holds, so the answer should be `True`. This pair is `False` at 149 of 200 seeds. Zeros stored with zero cores in place of edges of rank 0
can do it too. The norm of the difference is computed from the direct sum of the two chains, and comes out as about 1e-15 times the size of the cores,
while `|X|` and `|Y|` are exactly 0 (at all 200 seeds), and the default `atol` is 0.

A possible repair is to take `min(|X - Y|, |X| + |Y|)` for the difference, which the triangle inequality allows. With that planted by hand, all the tests
pass, the expected failure included. It helps only where the two norms come out as exactly 0. Tensors that are small by cancellation between large cores
keep a rounding error of the size of the cores, and need an `atol`; the docstring could say so. Whether this is a bug or a limitation to state is for the
maintainer. The test is `test_two_forms_of_the_zero_tensor`.

### 2. `allclose(x, x)` is `False` where `norm` leaves the floating-point range

```python
x = ut3.UT3Supercores(np.ones((3, 1, 2)), np.array([1e200, 1e200, 1e-300]).reshape(3, 1, 1, 1), (2, 2, 2))     # |X| = 2.83e100
ut3.norm(x, None), ut3.allclose(x, x, None, None)                                                                    # nan False
```

This is the known fault of `norm` (finding 6 of `tests/findings.md`), which here gives a wrong answer with no error but a `RuntimeWarning`. It has its
tests with `norm`, so none here.

### 3. One boundary vector for two tensors of different widths

The signature lets `y` have another width `ry`, and gives a boundary vector the shape `(r,)`, that of `x`. With `ry != r` every vector is refused, by the
one or the other:

```python
x, x_masks = ref.random_t3(rng, r=5);  y, y_masks = ref.random_t3(rng, r=6)
ut3.allclose(x, y, x_masks, y_masks, left_boundary=np.ones(5))      # ValueError: the left boundary vector has shape (5,); the leg is 6 slots wide ...
ut3.allclose(x, y, x_masks, y_masks, left_boundary=np.ones(6))      # ValueError: ... has shape (6,); the leg is 5 slots wide ...
```

Neither signature nor docstring says that a vector needs `r = ry`. The error names neither the function nor which of the two it is about, and the two
together read as a contradiction. The remedy for a user is `widened(r=)`. Not tested, since I cannot tell which is meant.

### 4. Texts

- `corewise_equal`'s docstring says "the same numbers ... bit by bit". The comparison is numpy's `==`: `0.0` and `-0.0` are equal, and a nan at a real slot is
  unequal to itself, so `corewise_equal(x, x)` is then `False`. The backend's docstring says so of the nan. No test tries either: what is meant is a question
  for the maintainer.

## Results that stand only in the tests

None. The definition is tested where its answer turns: at `rtol = |X - Y| / max(|X|, |Y|)` of each stack element, a millionth below and above.

## The older tests

Added after reading them: an open leg at one end while the closed legs at the other do not fit; the refusal of legs with the wider operand on either
side; masks that do not fit their T3.

Left out:

| What they check | Why |
|---|---|
| a T3 against its `t3svd`, `squash_tails` or `widened` form | the other form of a tensor is built in plain numpy here |
| `_ut3_difference_norm` against the dense difference | private. `allclose` turning at the right `rtol` shows the same number |
| the slots and the wording in a refusal | wording |
| `corewise_equal` of a ragged T3 is a `TypeError` | it is the type check that every function here has: a row of a table, not a definition. **Check that such a table exists** |
| `ut3_require_same_slots` called directly; `inner`, projections, transport | other families |
| `allclose` and `corewise_equal` of frames, tangents, weights, packed vectors; the backend's `corewise_equal` on trees | other functions |

## The fault script

Run on the class of each function.

| Change | `allclose` | `corewise_equal` |
|---|---|---|
| `forget:x_masks`, `forget:y_masks` | seen, both | seen, both |
| `ignore:rtol`, `ignore:atol` | seen, both | none |
| `ignore:left_boundary`, `ignore:right_boundary` | seen, both | none |
| `nudge`, `junk` | green; nothing to change, the return is a boolean | the same |

No line is left to answer. Planted by hand, in memory, after the tests were written:

| Fault | Seen |
|---|---|
| `allclose`: the difference from `<x,x> - 2<x,y> + <y,y>`, which keeps half the digits | by `test_default_tolerances` |
| `allclose`: `\|X\|` or `\|X\| + \|Y\|` for the maximum; one difference for the whole stack; a default `atol` of 1e-8; open legs not compared | yes, each |
| `corewise_equal`: padding compared; numbers compared to a tolerance; `shape` not compared; masks not compared | yes, each |
| `corewise_equal`: `uniform_structure` not compared | no, and it is no fault: the comparison of the arrays and masks compares their shapes |

## The guidance page and the reference module

- The brief and the guidance page were enough. `with_legs_of(ends=)` and `real_slots` were what these tests needed.
- `UNEVEN_LEGS` and `at` are copies from `test_to_dense_norm_inner.py`. `ref.dense_element` with a boundary for each element would make `at` unnecessary.
- An expected failure that depends on rounding could pass on another machine by luck. This one has a stack of six elements, each of which must come out right.

## After the check (`allclose_check.md`)

The file has 20 tests in 268 lines, before 17 in 249. The fault script's tables are as above. The three unseen faults with a settled answer, planted again by
hand, are now each seen.

Changed:

| Item | What |
|---|---|
| a25, B: `rtol=0.0` taken as not given | one line in `test_default_rtol_follows_the_safety_mode`, where the default is 1e-7 and the two differ by 1e-8 |
| p1: an open leg where one of the masks is `None` | new: `test_refuses_an_open_leg_without_masks_that_does_not_fit`, each side and each operand |
| p2: `corewise_equal` on a stack with two axes, and without a stack | the class now uses the stack `(2, 3)`, and `test_numbers` also runs without one |
| `allclose` with masks that do not fit | new: `test_refuses_masks_that_do_not_fit` |
| A: `same_tensor`, `assert_turns_at` | the first lost its three pads, since other tests have other widths; the second has a new docstring |
| C: `test_open_legs_of_different_widths` | split: `test_a_closed_leg_need_not_fit` is a test of its own |
| C, D: `test_default_tolerances` | no longer repeated at the size 1e-30: that `atol` is 0 is left to `test_a_zero_tensor_and_another` |

Not taken:

| Item | Why |
|---|---|
| c11: a nan equal to a nan | not settled what is right; now in finding 4 |
| C: `test_default_tolerances` has several claims | what is left is one, `D <= 1e-9 S`. That the cores differ and that one element is off are its input |
| E: `test_two_forms_of_the_zero_tensor` stands where the answer turns | it stays an expected failure until the maintainer says whether it is a bug or a limitation |
| `UNEVEN_LEGS` and `at` are copies | the alternative is a change of the reference module, which is not mine to make |
