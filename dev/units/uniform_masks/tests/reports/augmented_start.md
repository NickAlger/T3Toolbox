# Tests of the augmented start of a fit: `augmented_start` from a uniform point

`tests/uniform/test_augmented_start.py` (19 tests) and `tests/uniform/test_backend_augmented_start.py` (7 tests), 26 in all, none an expected failure. The inputs of a fit and its
dense objective come from `test_local_model.py`, the definition of a pass from `test_alignment.py`, and the tied tangent space from `test_shared_retract_project_transport.py`.

**The function came out right everywhere I looked.** Each pass, with and without sharing, with entries, applies and probes, and with jets, is the dense step with the gradient of the
misfit projected onto the (tied) tangent space at the frame reached so far.

## Findings

No fault in what is computed. Three about the text:

1. **`docs/contributor/augmented_frame_internals.md`, "The augmented start", describes an older class.** It says that the uniform projection takes its geometry by `from_frame`; the code
   makes `UT3ManifoldGeometryOps(shape).with_sharing(sharing)`. It says that `require_frame_structure` compares held coordinate masks; that of `UT3ManifoldGeometryOps` compares
   the mode sizes, `N`, the stack and the slots of the two legs.
2. **The return of the frontend `augmented_start` does not state the pair.** For `(x, masks)` it returns `((p, frame_masks), movements, seconds)`; the annotation has
   `UT3BasePointSupercores`, and a comment says "a pair". It also does not say that the frame is orthonormal, as it does for the other two classes.
3. **The return of the backend `augmented_start` is `Tuple[Tuple, Tuple]`**, with the shapes and the orthonormal frame in no `Spec`.

One difference between the layers is as documented, and easy to miss: the frontend reduces `x` to minimal ranks first, and the backend takes it as it is and keeps all of its old frame.
Each has a case with ranks that are not minimal.

## The zero tensor

These tests build a point at the zero tensor. None says which frame it gets.

| Test | Points | Claims |
|---|---|---|
| frontend `test_from_the_zero_tensor` | rank zero; rank zero, shared; one Tucker rank zero; one TT rank zero; ranks one with zero cores | zero centers, orthonormal frame, ranks, widths, legs |
| frontend `test_passes`, "from the zero tensor" | rank zero | a pass is the dense step, from the start without passes |
| frontend `test_observation_at_the_zero_tensor` | rank zero | no less of the gradient than without passes |
| frontend `test_a_fit_of_growing_rank` | rank zero, the first level | the fit finds the tensor |
| backend `test_result` | rank zero; one Tucker rank zero | as the first row |

"Zero cores" at ranks one is the one that goes through `base_point` of a zero tensor, where the new convention acts.

## Results that stand only in the tests

No bound or identity of my own. Two observations, on one seeded instance each, both named as such in their docstrings:

- **The aligned frame holds more of the gradient** (`test_observation_more_of_the_gradient`: a (7, 8, 9) tensor, 400 entries of a random T3 of the target ranks). The norm of the
  projection is 2.2 times that without passes; the test asks for 1.5. The instance has data of low rank. Over 12 seeds of that setting the ratio was 1.17 to 2.68. With random data at
  the small sizes of the other tests it was 1.02 to 1.36 over 36 instances. So the margin holds for this instance and not for any other: at two of six other seeds the test would fail.
- **From the zero tensor it holds no less** (`test_observation_at_the_zero_tensor`). Over 12 seeds the ratio was 1.66 to 3.09. The test asks only for 1.

That every center gives the tensor of `x` implies that each basis of the frame contains the column space of that tensor at its cut, which is the old basis when the ranks are minimal.
So the first is not asserted a second time. Where the ranks are not minimal, the backend pass keeps the old vectors by `assert_step`.

## The checklist

| Row | Where |
|---|---|
| legs, tensor, orthonormal frame, from gaps and from zero | `test_result`, `test_from_the_zero_tensor`, `test_no_passes` |
| seconds and movements are floats, at most ten | `test_result` |
| `max_passes=0`, and the seed | `test_no_passes`, `test_seed` |
| the zero tensor: centers, gradient captured, rank 0 at some edges | see above |
| derivative data to a small tolerance, one more step | `test_fixed_point`. Three modes and shared factors, where the row has four modes |
| all centers, with 0, 1 and the default passes | `assert_start`, in both files |
| a frame of other modes, stored mode axis, stack or legs is refused | `TestAGivenStart` through `newton_cg`; the backend member is held by `test_backend_geometries.py::test_require_frame_structure` |
| a fit from it; what is refused | `test_a_fit_of_growing_rank`; `TestRefusals` |

Left out:

| Row | Why |
|---|---|
| the zero tensor "given in either way: one start" | which frame the zero tensor gets is being decided; only the claims above are held |
| captures as much of the gradient as the ragged layer | agreement of the layers, and a path |
| `ranks.oversampled_ranks` refuses arrays of different stacks | not this function; the row leaves it where it is |
| masks on jax: the same start, nothing compiled for new ranks | jax and `jit` have their own table |

## Planted faults

Run with one thread. The two changes to `use_jit` were left out: they would compile with jax, which the brief excludes.

| Change | wanted | frontend | backend |
|---|---|---|---|
| ignore `sharing` | red | (no such argument) | red |
| ignore `oversampling`, `oversampled_passes`, `max_passes`, `tol`, `alternate`, `seed` | red | red, all six | red, all six |
| force `alternate=False` | red | red | red |
| ignore `plan` | red | green at first, then red | green at first, then red |
| nudge | green | green | green |
| junk | green | green, nothing to change: it returns no T3 | the same |

A plan changes no number, so no test of numbers can see it ignored. The tests now also give one that the engine refuses. After the last edits I ran again `ignore:plan`,
`ignore:max_passes` and `nudge`, not the whole table.

At six other seeds of every generator all tests pass but the first observation, at two of them (run before the last edits: the test without masks,
the refused plan and lower caps on the passes in two tests).
The run that matches arguments and returns to signatures (`T3TOOLBOX_TYPE_TEST_MODE`) finds nothing that is not on the list.

## Timings

The machine was busy with other runs (load about 13 on 4 cores).

| | total | slowest |
|---|---|---|
| one thread for numpy | 23.8 s | see below |
| as run | 39.6 s | `test_passes` 8.9 s, backend `test_passes` 6.1 s, the first observation 3.1 s |

```
2.54s call     test_augmented_start.py::TestWhatThePassesBuy::test_a_fit_of_growing_rank
2.24s call     test_augmented_start.py::TestAugmentedStart::test_result
1.93s call     test_augmented_start.py::TestAugmentedStart::test_passes
1.78s call     test_backend_augmented_start.py::TestAugmentedStart::test_result
1.55s call     test_augmented_start.py::TestAugmentedStart::test_schedule
1.50s call     test_augmented_start.py::TestAugmentedStart::test_fixed_point
1.42s call     test_backend_augmented_start.py::TestAugmentedStart::test_passes
1.28s call     test_augmented_start.py::TestAugmentedStart::test_plan
1.16s call     test_augmented_start.py::TestAugmentedStart::test_from_the_zero_tensor
1.03s call     test_backend_augmented_start.py::TestAugmentedStart::test_schedule
0.76s call     test_augmented_start.py::TestWhatThePassesBuy::test_observation_more_of_the_gradient
0.67s call     test_backend_augmented_start.py::TestAugmentedStart::test_plan
0.66s call     test_augmented_start.py::TestAugmentedStart::test_no_passes
0.60s call     test_augmented_start.py::TestAugmentedStart::test_oversampling
0.50s call     test_augmented_start.py::TestWhatThePassesBuy::test_observation_at_the_zero_tensor
```

As run:

```
8.93s call     test_augmented_start.py::TestAugmentedStart::test_passes
6.09s call     test_backend_augmented_start.py::TestAugmentedStart::test_passes
3.13s call     test_augmented_start.py::TestWhatThePassesBuy::test_observation_more_of_the_gradient
2.87s call     test_augmented_start.py::TestWhatThePassesBuy::test_a_fit_of_growing_rank
2.71s call     test_augmented_start.py::TestWhatThePassesBuy::test_observation_at_the_zero_tensor
2.28s call     test_augmented_start.py::TestAugmentedStart::test_fixed_point
1.72s call     test_augmented_start.py::TestAugmentedStart::test_result
1.42s call     test_augmented_start.py::TestAugmentedStart::test_plan
1.20s call     test_backend_augmented_start.py::TestAugmentedStart::test_result
1.00s call     test_augmented_start.py::TestAugmentedStart::test_schedule
0.93s call     test_augmented_start.py::TestAugmentedStart::test_from_the_zero_tensor
0.82s call     test_backend_augmented_start.py::TestAugmentedStart::test_plan
0.55s call     test_augmented_start.py::TestAugmentedStart::test_no_passes
0.51s call     test_augmented_start.py::TestAugmentedStart::test_seed
0.44s call     test_augmented_start.py::TestAGivenStart::test_refuses_the_start_of_another_point
```

Nothing dominates with one thread. `test_passes` buys the most: the definition of the function, pass by pass. The fit is 2.5 s, for a level of rank one and one of the target's. With
several threads the tests with large dense products slow down, waiting for cores.

## The guidance and the reference module

Nothing in the way. `random_t3` with ranks given and legs of size 1 makes the points of a fit, gaps in the legs included.
