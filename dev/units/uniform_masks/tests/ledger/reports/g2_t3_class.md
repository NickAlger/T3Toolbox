# Group g2_t3_class: the uniform Tucker tensor train

## In short

- Almost everything these files claim about the uniform T3 is held by the new tests, mostly in a stronger form.
- 28 rows are worth carrying over and 11 need their inputs built from the new objects. Most are small: refusals, printing, jax.
- No row needs the maintainer to say what is meant (`ask`: none).
- Three gaps are about numbers: capped T3-SVDs in three situations (N1 to N3 below).
- Two claims about the **ragged** layer are tested in `tests/test_uniform_tucker_tensor_train.py` and need a home before it goes (R1, R2).

## Counts

The ten files have 298 tests. I read 210 in full. The other 88 are in `tests/test_tucker_tensor_train.py`, and I did not read them: a search of that file for uniform names and imports finds one test that uses the layer, and that one I read. In all, 199 tests touch the uniform layer. They gave 309 rows.

| kind | rows | held: yes | partly | no |
|---|---|---|---|---|
| `uniform` | 263 | 238 | 10 | 15 |
| `vehicle` | 41 | 27 | 4 | 10 |
| `old-class` | 5 | 0 | 0 | 5 |
| all | 309 | 265 | 14 | 30 |

Proposals: 260 `none`, 28 `carry`, 11 `convert`, 10 `drop`, 0 `ask`. 24 rows are marked `likely`, the rest `sure`. For 26 of the 27 `vehicle` rows held, the holder is outside `tests/uniform` (often the test itself, which stays); the notes say so.

I read the bodies of most of the new tests named as holders. For the corewise Hessian and transpose, the transposes at a frame and the shared geometries I read the shared definitions and some tests, and relied on names and docstrings for the rest.

## Rows to carry, convert or ask

"Here" is the older test's file. "The refusal table" is a new shared file, `tests/uniform/test_refusals.py`; "the jax table" is `tests/test_dispatch.py`.

### Numbers

| | Claim | From | Proposal |
|---|---|---|---|
| N1 | `t3svd_orthogonal_representations` with caps on many edges at once gives the point of a T3-SVD at those caps. The new test caps one edge or none | `test_ut3.py`, `test_the_point_of_a_truncation` | carry to `test_base_point.py`: orthonormal frame, all 2d centers give one tensor, ranks within the caps, error within the bound of `test_t3svd.py` |
| N2 | `t3svd(c x) = c t3svd(x)` where `c**2` cannot be represented, **with caps**, and with caps and sharing. The new test scales without caps | `test_uniform_tucker_tensor_train.py`, `test_t3svd_at_any_norm` | carry to `test_t3svd.py`, `test_at_any_size` |
| N3 | `t3svd(assume_orthogonal=True)` on a right-orthogonal T3 is as good **with caps**. The new tests of the option cut nothing | same file, `test_t3svd_assume_orthogonal` | carry to `test_t3svd.py`, `test_assume_orthogonal` |
| N4 | The private `_ut3svd_supercores` reports zero singular values where its truncation masks keep more slots than the tensor has rank | same file, `TestUt3svdSupercores::test_direct_call_matches_ragged` | carry to `test_backend_t3svd.py`, or drop, since the function is private |

### Refusals and printing

| | Claim | From | Proposal |
|---|---|---|---|
| F1 | No public function gives its masks a default. Held for some functions, one by one | `test_ut3.py`, `test_masks_left_out` | carry to the refusal table, by the signatures over `ut3.__all__` |
| F2 | Masks of another width, stack or number of modes are refused. In no new file for `to_dense`, `norm`, `inner`, `sum`, `entries`, `squash_tails`, `minimal_ranks`, `has_minimal_ranks`, `oversampled_ranks`, `continuation_ranks` | `test_ut3.py`, `test_masks_of_something_else` (`norm`) | carry to the refusal table, for every function that takes masks |
| F3 | `apply` refuses a ragged T3, by name | `test_ut3.py`, `test_a_refusal_names_the_function_and_the_way_out` | carry to the refusal table, for every function that takes a T3 |
| F4 | `norm` refuses a ragged T3 | `test_ut3.py`, `test_operands_that_do_not_go_together` | with F3 |
| F5 | `corewise_equal` refuses a ragged T3 with a `TypeError`, and does not answer False | `test_ut3.py`, `test_corewise_equal_of_what_does_not_fit` | with F3 |
| F6 | `x == y` is refused for each class, and every function that the message names exists. The new tests look for one or two names each | `test_ut3.py`, `test_what_a_message_names_exists` | carry to the refusal table |
| F7 | `stack` and `concatenate` refuse pieces that are **all** of the wrong class. The new tests put one wrong piece beside a good one, except `stack` of points and vectors. Two old T3s once stacked this way and lost their masks | `test_ut3.py`, `test_joins_and_stacks_take_one_class_and_layout` | carry: one more case in the four files on stacks and joins |
| F8 | `stack_tangents` refuses the masks of a T3, of the reversed frame and of fewer modes. The new test gives those of another stack only | `test_ut3.py`, `test_stack_tangents_looks_at_the_masks` | carry to `test_frame_stacks.py` |
| F9 | `direct_sum` of masks refuses the arrays of a T3 | `test_ut3.py`, `test_a_refusal_names_the_function_and_the_way_out` | carry to `test_scaling_and_sums.py`, for the masks and for the arrays |
| F10 | `narrowed` refuses a width that is not an integer | `test_ut3.py`, `test_numbers_that_are_not_what_is_asked_for` | carry to `test_widths.py`, with `widened` |
| F11 | A constructor refuses `None` for the stack | same test | carry to `test_constructors.py`, one line |
| F12 | The printed form of `UT3Masks` gives ranks, widths and stack. The new test prints traced masks only | `test_ut3.py`, `test_printed_masks` | carry to `test_t3_objects.py`; add `UT3Supercores`, whose printed form no test in these files checks |
| F13 | `_ut3svd_supercores` refuses truncation masks of width 1, which numpy would broadcast | `backend/test_svd_and_conversion_returns.py`, `test_they_have_the_widths_of_the_cores` | carry to `test_backend_t3svd.py`, or leave it here: it names no old class |

I ran F2 to F5 on 20 functions, and F9 and F10: the library refuses all of them today.

### Saving

| | Claim | From | Proposal |
|---|---|---|---|
| S1 | `t3toolbox.save` and `t3toolbox.load` work for uniform objects with their masks, and `ut3.load` reads what `t3toolbox.save` wrote | `test_saving.py`, `test_uniform_objects` | carry to `test_save_load.py`, or leave it here: it is on the new package |
| S2 | `t3toolbox.save` refuses a uniform object without masks, masks beside a ragged object, and a plain array | `test_saving.py`, `test_refusals` | with S1 |
| S3 | `TuckerTensorTrain.load` refuses the file of a uniform T3 and says what it holds | `test_tucker_tensor_train.py`, `test_load_takes_the_name_given_to_save_and_names_the_class_saved` | carry: stay here, with the file written by `ut3.save` |

### jax

| | Claim | From | Proposal |
|---|---|---|---|
| J1 | `norm`, `to_dense` and `t3svd` run under `jit` with the masks closed over, for a stack, and give the numpy numbers. `test_ut3_traced_masks.py` traces the masks, has no stack, and compares jax with jax | `test_ut3.py`, `test_jit` | carry to the jax table |
| J2 | `reverse`, `direct_sum` and multiples of the arrays run under `jit` and return a `UT3Supercores` | `test_ut3.py`, `test_jit` | carry to the jax table, a row for each method of the arrays |
| J3 | `tangent_to_dense` runs under `jit` for vectors `K` at frames `C` | `test_ut3.py`, `test_jit_of_a_tangent` | carry to the jax table, with stacks |
| J4 | `resize` with traced new ranks compiles once for two sets of them | `test_ut3_rank_continuation.py`, `test_traced_ranks` | carry to the jax table |
| J5 | `minimal_ranks` of a T3 on jax gives numpy arrays where the masks are on the host | `test_uniform_tucker_tensor_train.py`, `test_minimal_ranks_are_host_numpy` | carry to the jax table |
| J6 | An object whose arrays and masks are on jax can be saved | `test_saving.py`, `test_to_jax` | carry to the jax table or to `test_save_load.py` |

### The ragged layer

| | Claim | From | Proposal |
|---|---|---|---|
| R1 | The ragged `t3svd(assume_orthogonal=True)` refuses a T3 that is not right-orthogonal, in safe mode only. The one other test is in `test_boundary_arguments_ut3.py`, which uses the old class too | `test_uniform_tucker_tensor_train.py`, `test_t3svd_assume_orthogonal_is_checked_in_safe_mode` | carry the ragged half to `test_tucker_tensor_train.py` |
| R2 | The ragged `t3_orthogonal_representations(already_left_orthogonal=True)` refuses a T3 that is not left-orthogonal, in safe mode only. I found no other test | same file, `test_already_left_orthogonal_is_checked_in_safe_mode` | carry the ragged half to `test_tangent_vectors.py` |

### To convert

| | Claim | From | Proposal |
|---|---|---|---|
| C1 (4 rows) | The experimental `UT3Weights` and `UT3FrameWeights`: `allclose` and `corewise_equal` with themselves; `==` and `hash` refused; `corewise_equal` ignores the padding; `allclose` ignores the padding | `test_equality_semantics.py` | convert: the weights stay in experimental; `UT3Weights.from_ut3svd` already takes a `UT3Supercores` with its masks |
| C2 (4 rows) | The properties that signatures state of what they return are so, for the uniform T3-SVD and sweep, the orthogonalizations, the frame and T3 conversions, and the constructors | `backend/test_svd_and_conversion_returns.py` | convert the helper `tests/_properties.py` only: it wraps raw data in the old classes |
| C3 (2 rows) | The same for `ut3_absorb_weights`, and for six functions on masks | `backend/test_t3_functions_returns.py` | convert: build the raw data with the backend's `t3_to_ut3`; and the helper of C2 |
| C4 (1 row) | The same for `ut3_segment` and `ut3_scale` | same file | convert the helper of C2 only |

## What is dropped, and why

| Rows | Reason |
|---|---|
| 5 | About the old classes: `sum(axis=)`; the refusal of a bundled object among the new ones; the methods had again from the backend on `.data`; the very random numbers of the old geometry; files shared with the old classes |
| 2 | An open leg is zero at the slots that are not real: a promise about padding |
| 1 | A result holds the very frame object it was given: memory |
| 1 | The uniform `t3svd` has no `rtol` or `atol`: the absence of an argument |
| 1 | The default tolerance of `allclose` in single precision: not tested for now, by the guidelines |

## The notes in `findings.md`

| Row | What I found |
|---|---|
| 1 | Confirmed. The open-leg zeros are still asserted twice in `test_ut3.py`, in sampling. Proposed: drop |
| 2 | Answered: `test_t3svd.py` has truncations that do cut. I did not rerun the older test |
| 3 | Confirmed in part: the comparison of bits is still there, and caps on several edges are in no new test (N1) |
| 4 | Answered: `test_minimal_ranks.py` tests `rank_adjustment_sweep(sharing=)` |
| 34 | The refusal of `x + y`, `x - y` and `sum([x, y])` is answered in `test_t3_objects.py`. The rest is about another group's files |
| 44 | Confirmed, all three parts: F12, F5, J4 |
| 51 | Confirmed: F1 |
| 61 | Confirmed: no new test gives a bundled object. It goes with the class, but F7 is the same mistake without it |
| 77 | Confirmed for the frame object that a result shares: left out on purpose |
| 82 | Confirmed: no new test would see that `already_left_orthogonal` was ignored. Nor does an older one here: the point would be as good |
| 100 | Confirmed: the ragged half of `test_saving.py` has no successor, so the file has to stay for it. Saving an object on jax: J6 |

## Older tests that look wrong in themselves

- `test_ut3.py::test_truncation_as_the_ragged_one` truncates nothing at its seed (findings 2).
- `test_ut3.py::test_the_point_of_a_truncation`, `test_equality_semantics.py::test_tangent_reductions_ignore_the_padding` and `test_frame_equality_is_the_same_tangent_space_question` compare computed numbers bit by bit.
- `test_uniform_tucker_tensor_train.py` and `test_equality_semantics.py` call `unittest.main()` in the middle. Run as scripts, they skip the classes after it; pytest runs them all.
- `test_uniform_tucker_tensor_train.py::test_validate_raises_on_nonbool_mask`: the masks raise first, so its last line, which builds the T3, never runs.
- `test_ut3_rank_continuation.py::test_refusals_and_sharing` accepts any `Exception` whose text has the word "tied".
- `test_uniform_tucker_tensor_train.py::test_sizes_below_raise`, and several refusals in `test_ut3.py`, pin the sentence of an error.
- Many tests of `test_uniform_tucker_tensor_train.py` and `test_ut3_rank_continuation.py` take the ragged layer's answer as the expected value.

## Files

All ten files are done, but for the 88 tests of `tests/test_tucker_tensor_train.py` named above. `tests/test_uniform_reference.py` tests the reference module under the new tests; it names no old class and stays as it is.

The ledger is `ledger.tsv`, beside this file. The scripts that wrote it and that ran the refusals are in `scratch/`.
