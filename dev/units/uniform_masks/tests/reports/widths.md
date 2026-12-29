# `widened`, `narrowed`, `resize`: report

`tests/uniform/test_widths.py` (16 tests) and `tests/uniform/test_backend_widths.py` (12 tests), about 2 s together. They also pass at six other
seeds. The run that matches arguments and returns against the signatures has no finding on them.

All nine functions compute what they should on every ordinary input tried. No test is an expected failure.

## Found in the library

**1. `resize` takes a rank that is not an integer and rounds it up.** The signature says integers. `ut3_resized` compares slot numbers with the rank,
so 2.5 keeps three slots:

```python
x, masks = ut3.randn((4, 5, 6), 3, (1, 3, 3, 1))
ut3.resize(x, masks, (2.5, 2, 2), (1, 2, 2, 1))[1].tucker_ranks      # [3 2 2]
```

`x.widened(n=3.5)` and `x.narrowed(n=2.5)` raise `TypeError`. Not tested, since what is wanted is a decision.

**2. The two layers disagree on narrowing to width 0, and no signature says so.** Where every rank is 0, `ut3_narrowed(cores, masks, n=0, r=0)` returns
arrays of width 0, and `UT3Supercores` and `UT3Masks` accept them (`to_dense` gives zeros). `UT3Supercores.narrowed` and `UT3Masks.narrowed` refuse:
"must be at least 1". Their signatures say only "at most self.n". Either the bound is a limitation to state there, or it can go. The backend's width 0
is tested, since its error message states it ("between 0 and the present ones"). The frontend's refusal is not: its tests of what is refused use -1.

**3. The docstring of `UT3Supercores.narrowed` can be read wrongly.** "It raises `ValueError` if a real slot would be dropped" follows a sentence about
the masks' method and means that one. The arrays' method never raises for it, as the next sentence implies: `x.narrowed(n=2)` of a T3 with Tucker
ranks 3 returns. "The masks' method raises ..." would settle it.

## Results that stand only in the tests

None. The tests compare real blocks and masks, and use no bound.

## Decided on the way

- `ut3_widened` takes no masks, so every slot of its result is real, and its docstring says that the new ones are zero. The backend test compares the
  whole arrays. For the frontend's `widened` the result is read through masks, and nothing is asserted about the new slots.
- When an edge grows, the docstring of `ut3_resized` says that the first slots of the padding become real; the frontend's says nothing. The tests ask
  that the old real slots stay, that the count is right, and that prefix masks stay prefix masks (the signature). They do not say which slot is taken
  between gaps.

## The older tests

| Older test | Here |
|---|---|
| `TestWidths` (`t3svd`, `rank_adjustment_sweep`, `uniform_minimal`, `retract` keep the widths) | left out: tests of those functions, not of these |
| `TestWidenedAndNarrowed::test_round_trip` | covered: each direction is tested by its definition. Its bitwise equality is left out |
| `::test_narrowed_to_the_ranks_after_a_t3svd` | left out: a composition with `t3svd`. Narrowing exactly to the slots in use is covered |
| `::test_narrowed_keeps_every_real_slot` | covered, at every edge and stack element. The number of lost slots in the message is not asserted |
| `::test_wrong_way` | covered |
| `TestResize`, four tests | covered. The comparison with the ragged `resize` is replaced by the definition |
| `TestResize::test_traced_ranks` | left out: jax. **It also shows that new ranks do not compile again.** `tests/test_dispatch.py` has no row for the new `ut3.resize`, so that needs a home before this test is removed |
| `test_two_paddings.py` | left out: tests of functions of two objects (`direct_sum`, `inner`, `allclose`, `project_ambient`, `retract`, packed vectors) padded differently. The new tests of `inner` and `direct_sum` have operands of different widths; I did not check the others |
| `TestPaddedSizesBelowRanks` | left out: tests of `from_t3` |
| docstring examples of the old `widened`, `narrowed` | covered |

## The fault script

Every planted fault is seen, and no test depends on an allowed change.

| Function | Faults, all red | `nudge` | `junk` |
|---|---|---|---|
| `UT3Supercores.widened` | `ignore:n`, `ignore:r` | green | nothing to change |
| `UT3Supercores.narrowed` | `ignore:n`, `ignore:r` | green | nothing to change |
| `resize` | `forget:masks`, `ignore:sharing` | green | green |
| `UT3Masks.widened` | `ignore:n`, `ignore:r` | nothing to change | nothing to change |
| `UT3Masks.narrowed` | `ignore:n`, `ignore:r` | nothing to change | nothing to change |
| `ut3_widened` | `ignore:n`, `ignore:r` | green | nothing to change |
| `ut3_narrowed` | `forget:masks`, `ignore:n`, `ignore:r` | green | nothing to change |
| `ut3_resized` | `forget:masks` | green | nothing to change |
| `ut3_widened_masks` | `forget:masks`, `ignore:n`, `ignore:r` | nothing to change | nothing to change |

"Nothing to change" for `junk`: the script fills the padding only of a `UT3Supercores` returned next to its `UT3Masks`. The arrays' methods return no
masks and the backend returns tuples. For the narrowed and resized results and the frontend's widened one, the tests read real slots only.
`forget:masks` on the backend functions is red because `None` is refused there, so it shows little.

## The guidance page and the reference module

- The page was clear. One case it does not mention: a function without masks whose result has new slots (`ut3_widened`). With every slot
  real, the zeros there are part of the result, but the test of them looks at first like an assertion about padding.
- The reference module has nothing that puts a T3 into wider arrays with junk in the new slots, or masks at another width. Each file here has its own
  (`with_room`, `masks_at`), nearly the same twice. If a third family needs them, they could move there.

## After the check (`widths_check.md`)

The files went from 272 to 275 lines (16 tests, as before) and from 224 to 238 (11 tests, now 12). Of the checker's 36 planted faults, all but `fnar_float`
are now seen by the file that can see them. The three allowed changes pass. The fault script gives the same table as above.

Changed:

| Item | What |
|---|---|
| `nar_first_axis`, C2 | the test that no real slot is dropped has a stack with two axes, in both files |
| `res_never_grows_zero`, C3 | the rank 0 case of `resize` starts with edges of rank 0 that grow, and shrinks a leg to 0 |
| `nar_zero_is_none`, G1 | a test of `ut3_narrowed` at width 0. The disagreement between the layers stays finding 2 |
| `wid_tucker_copies`, A, D | my argument that the tensor forces zeros was wrong. The backend test of `ut3_widened` compares the arrays, one claim in place of two |
| B1 | the wording of the error is no longer asserted |
| E | the check of `resize` is a little shorter, in both files |
| F2 | the assertion that followed from the others is gone |
| G2 | masks of another width than the arrays are refused: `resize`, `ut3_resized`, `ut3_narrowed`, each of the two masks in turn |
| G3 | in unsafe mode, with factors that are not tied, the result of `resize` is compared with the definition |
| G5 | the sharing group has three modes |

Not taken:

| Item | Why |
|---|---|
| `fnar_float`, G6 | a width that is not an integer is outside the signature. The rank of 2.5 that `resize` accepts is finding 1 |
| B2 | the kind and the number of the edge are what the error names, and that they are the right ones is worth a test |
| C1 | no change needed, as the checker says: that the width is refused is the claim, whoever refuses it |
| E, further | the rule "the first k real slots" has to be written somewhere. The helper stays in the frontend file, where three tests use it |
| F1 | `test_growing_keeps_the_tensor` follows from the definition, and is what a user of `resize` relies on, in one line of mathematics |
| A, `test_tied_factors_are_checked` | the refusal and its absence in unsafe mode are one statement |
| G4 | which slot an edge grows into between gaps is stated in the backend's docstring only, and nothing depends on it |
