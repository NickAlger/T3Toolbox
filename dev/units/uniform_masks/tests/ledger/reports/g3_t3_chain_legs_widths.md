# Ledger, group g3: the uniform T3 as a chain, wide legs, joins, widths, sequences

Read: all five files, 170 tests. 159 of them touch the uniform layer; the other 11, all in `test_ragged_sequences.py`, are ragged and have no row. `ledger.tsv` has 213 rows, one for each claim. No file is left unread.

| | rows | held | partly | not held |
|---|---|---|---|---|
| `uniform`: a claim about the new package or the uniform backend | 178 | 147 | 17 | 14 |
| `vehicle`: an old class, or none, is only what the claim is tried on | 31 | 3 | 6 | 22 |
| `old-class` | 4 | | | 4 |
| all | 213 | 150 | 23 | 40 |

Proposals: 150 `none`, 33 `carry`, 21 `convert`, 9 `drop`, no `ask`. 166 rows are `sure`, 47 `likely`, where a claim is held by two tests together or by a test one level up. I ran no test file. I ran one script of my own, `scratch/probe_new.py`, for the claims about fits and a few refusals; what it showed is marked "tried".

**In short.** The operations on the chain itself are held by the new tests. What is not held, by weight:

1. The gradient of the norm and of the inner product under jax, which has a hand-written rule in the library.
2. Fits, base points and augmented starts whose boundary legs have their real slot anywhere but in slot 0.
3. `uniform_minimal`, the reduction of the start of a fit, which the new fitting code still calls.
4. The tests of the sampling engine in `test_ragged_sequences.py::TestTheUniformBackend`. They need only a new `setUp`.

The rest are single missing cases.

## What to carry, convert or decide

File names without a folder are in `tests/uniform/`. "legs", "widths", "sums", "chain" and "sequences" stand for the older files `test_uniform_legs`, `test_uniform_widths`, `test_uniform_direct_sum`, `test_uniform_chain_functions` and `test_ragged_sequences`.

### Carry: claims that no new test holds

| # | The claim | From | Proposal |
|---|---|---|---|
| 1 | `jax.grad` of `ut3_norm` and `ut3_inner` on a masked chain, whose blocks are rank deficient, is the derivative of the dense formula, eagerly and under `jit` | chain, `TestNormAndInnerOfAMaskedChain::test_gradients` | a class that needs jax in `test_backend_to_dense_norm_inner.py`, against `jax.grad` of the dense einsum |
| 2 | A fit from a start whose legs have their one real slot anywhere, with gaps inside, lowers the objective and leaves the legs in those slots, for every optimizer | legs, `TestAFitLeavesTheSlotOfALeg::test_every_optimizer` | `tests/test_ut3_fitting.py`: the descent and the leg masks, not the comparison with the fit from slot 0, which compares two paths. Tried: the legs stay with `newton_cg` (manifold and corewise), gradient descent and Adam; the objective falls with all but Adam, which was run too briefly to say. `mc_sgd` was not tried |
| 3 | `local_model` takes a base point on the legs of its point at any stored width, and refuses one of the same tensor with a leg in another slot, also in unsafe mode | legs, `test_a_given_base_point_is_on_the_legs_of_its_point` | two cases in `tests/test_ut3_fitting.py::TestLocalModel::test_a_given_base_point`. Tried in safe mode: true |
| 4 | `augmented_start` keeps the slots of the legs of `x_old`, from a point with gaps and from the zero tensor, and a fit from it keeps them too (two rows) | legs, `test_an_augmented_start` | `tests/test_ut3_fitting.py::TestAugmentedStart`: the leg masks, the tensor, an orthonormal frame; then `newton_cg` from there. Tried for the leg masks from a point: true |
| 5 | `uniform_minimal` gives the same tensor at minimal ranks, leaves the legs in their slots and keeps the widths, with stacks and with sharing (two rows) | legs, `TestLegsStay::test_uniform_minimal`; widths, `TestWidths::test_uniform_minimal` | a class for the backend function in `tests/test_ut3_fitting.py` |
| 6 | In `inner` with one leg open and the other closed, the real slots at the closed leg may differ between the operands (two rows) | legs, `TestWhereTwoLegsMeet::test_a_closed_leg_meets_nothing` and `test_inner` | one test in `test_to_dense_norm_inner.py`, like `TestAllclose.test_a_closed_leg_need_not_fit` |
| 7 | `ut3_inner` refuses two operands stored at different mode widths `N` | chain, `TestTheSupercores::test_inner` | one case in `test_backend_to_dense_norm_inner.py`. Tried: it raises |
| 8 | A backend sampling function given a `PackedVectors` for the array `ww` or `c` raises `TypeError` | sequences, `test_E1_E5_a_PackedVectors_through_the_twins` | one case each in the tables of misfits of `test_backend_apply_probe.py` and `test_backend_corewise_transpose.py` |

### Carry: a case or two missing from a new test

| # | The claim, and what is missing | From | Proposal |
|---|---|---|---|
| 9 | The chain of a tangent vector, or of a pushforward, attached by `(I, 0)` and `(0, I)`, is projected onto the vector itself. The parts are held one by one; no new test uses them together, although the refusal of `project_ambient` names this as the way out (two rows) | legs, `test_projected_onto_the_points_frame` and `test_the_t3_of_a_tangent` | `test_project_ambient_transport.py` |
| 10 | `allclose` resolves relative differences below the root of rounding: at `rtol=1e-11` a factor `1 + 1e-10` is not close and `1 + 1e-12` is. The new tests stop at 1e-8 | sums, `TestAllclose::test_two_forms_of_one_tensor` | `test_allclose.py`. A difference computed from inner products would fail it |
| 11 | The norm and the inner product of a tensor with all cores zero, also with open legs. Held for one zero core and closed legs | chain, `test_a_zero_tensor` | `test_backend_to_dense_norm_inner.py` |
| 12 | `ut3_to_dense` refuses a shape with another number of modes than the cores | chain, `test_to_dense_refuses` | the same file. Tried: it raises |
| 13 | The Hessian of the inner product refuses a direction stored at another `N` | chain, `test_a_direction_whose_arrays_do_not_fit_is_refused` | one case in `test_backend_inner_product_derivatives.py` |
| 14 | `t3svd` keeps the widths where the Tucker width `n` is above `N` | widths, `TestWidths::test_t3svd` | one input in `test_t3svd.py::test_widths`; the rank adjustment sweep has it |
| 15 | A fit from a start with `n` above `N`, where the frame is narrower than the point, returns that `n` | widths, `test_retract_in_an_optimizer` | `tests/test_ut3_fitting.py::TestOptimizers` |
| 16 | All passes of the alignment loop see frames of one set of widths, so one compiled step serves them | widths, `test_the_loop_runs_at_one_width` | one line in `test_backend_alignment.py::test_passes`: that the widths are one, not which |
| 17 | The augmented start of a fit has the widths that follow from `x_old`, whatever the ranks asked for, also from the zero tensor | widths, `test_augmented_start` | `tests/test_ut3_fitting.py::TestAugmentedStart` |
| 18 | `ut3.entries` refuses a list of lists, an empty tuple and a 0-d array as the index | sequences, `test_the_frontend_takes_one_array` | three cases in `test_entries_sum.py` |
| 19 | The uniform sampling functions refuse ragged input in every argument. Missing: ragged cores for `ut3_entries` and `ut3_full_sum`; a tuple as the index of the entries Hessian; `c` and the directions of the three Hessians; `c` as a tuple in the apply and entries transposes (three rows) | sequences, `test_T1_...`, `test_E1_E2_...`, `test_each_twin_refuses_each_of_its_per_mode_arguments` | cases in the tables of misfits of the backend sampling files |
| 20 | Given the arrays together with their shape and masks, a uniform sampling function names the function that masks them. Held for the engine only | sequences, `test_T1_...` | one case in the same tables |
| 21 | `ut3_unscale_modes` refuses scales that are a `PackedVectors` or for too few modes, and names which supercore is wrong when one is (two rows) | sequences, `test_S1_S2_S3_...`, `test_S4_S5_...` | cases in `test_backend_scaling_and_sums.py` |

### Stays as it is: five rows of `test_ragged_sequences.py`

They use no old class, so they need no change when the old modules go: the list of the 18 ragged sampling functions with a uniform twin, their `See Also`, their equal arguments, and the two tests of how a batch draws from a packed index.

### Convert: the same test on the new objects

| # | The claim | From | Proposal |
|---|---|---|---|
| 22 | On uniform cores the sampling engine refuses each argument in the wrong form (sample, index, data, weight, held variables, directions, centers, one store of a frame), names it, and is right on the packed form (12 rows) | sequences, `TestTheUniformBackend`, most of it | change `setUp` alone: `ut3.from_t3` and `ut3.MANIFOLD.base_point` for the old classes |
| 23 | The oracle of a fit refuses a ragged batch at a uniform point, and its own sums are right on a packed one | sequences, `test_O1_O2_W1_...` | the same `setUp` |
| 24 | Each ragged sampling function refuses a uniform point or frame | sequences, `test_each_refuses_a_uniform_object` | in place, with the arrays of the new objects |
| 25 | A packed index of bools or floats is refused when a batch is made, and by `ut3_entries` under `jit` (two rows) | sequences, `test_a_dtype_that_is_not_an_integer_one_is_refused` | in place |
| 26 | An entries index given as a list of arrays, or as `d` integers, fits as the tuple of arrays does | sequences, `TestAnEntriesFitInEveryFormOfIndex` | in place, with `(x, masks)`. Comparing the packed batches says the same without a fit |
| 27 | `inner`, `allclose`, `direct_sum` and `stack` refuse two mode shapes under `jit` too | chain, `test_two_shapes_are_refused` | `tests/test_ut3_traced_masks.py` |
| 28 | `to_dense`, `norm`, `inner` and `apply` run under `jit` with closing vectors, a matrix or an open leg | legs, `TestALegIsAsWideAsThePadding::test_compiled` | the table `CALLS` of `tests/test_ut3_traced_masks.py`, where no call has a boundary argument |
| 29 | With open legs the objective of the engine sums over the axes of the legs too, on uniform cores | legs, `test_the_data_of_an_open_leg` | beside `tests/test_sampling_boundary.py::TestTransposes::test_f_and_the_blocks_have_their_usual_shapes`, which has it for ragged cores |
| 30 | The fits of row 2 with `use_jit=True` | legs, `TestAFitLeavesTheSlotOfALeg::test_compiled` | with row 2. Tried for `newton_cg`: true |

### To drop, with the reason

| What | Reason |
|---|---|
| The old `concatenate` takes a generator, and widens the narrower piece itself (three rows) | decided otherwise. The refusals, and the join after widening, are tested in `test_cut_join_reverse.py` |
| The retraction of `UniformManifoldGeometryOps` | the class goes with the old ones; what a user sees of it is row 15 |
| Every core of the chain of a tangent, entry by entry | one representation of many; left out on purpose (`findings.md`, row 87) |
| Singular values are zero at slots that are not real | a claim about padding |
| Five names of release 2026.5.0 stay deleted | says nothing about what a function computes |
| A private helper refuses two TT widths | inside `allclose`, which widens first |
| Ragged sums of pieces, joined, are not the sum of the wholes | ragged only, for contrast. It uses no old class, and can move to the ragged tests if it is wanted |

## Notes "for the ledger" in `findings.md`

| Row | What it says | What I found |
|---|---|---|
| 34, first half | the refusal of `x + y`, `x - y` and `sum([x, y])` is checked only in `test_uniform_direct_sum.py` | answered since: `test_t3_objects.py::TestUT3Supercores::test_sums_are_refused` and `test_sums_with_numbers_are_refused` |
| 34, second half | `TestCutting` checks operations done on the pieces of a cut chain | true that no new test does it in one step, for a T3. Each claim follows from two that are held: the operation keeps the open tensor and the slots of any wide leg with gaps, and `concatenate` contracts slot with slot. For the chain of a tangent there is a direct test, `test_tangent_tensor.py::TestTangentToUt3::test_pieces`. I marked these rows held, `likely`. If a direct test is wanted, one loop over the operations in `test_cut_join_reverse.py` would do |
| 87 | the core-by-core test of a tangent's chain is left out on purpose | confirmed; proposed `drop` |
| 100 | the gradients of the norm and the inner product under jax | not about these files by name, but the same gap: confirmed, row 1 above |

The other notes marked for the ledger are not about these files.

## Where the two designs differ (all decided, nothing to ask)

- A join refuses pieces stored at different widths; the old one widened them.
- The arrays alone join and narrow without a look at the masks. The masks alone refuse a seam or a real slot that would be dropped.
- An open leg of `ut3.to_dense` is an axis over the real slots, and a stack with one is refused. The old method gave all `r` slots, for a stack too.

## What looks wrong in the older tests themselves

- `test_ragged_sequences.py`: the class `TestASampleMemberThatIsNotAnArray` stands after `unittest.main()`, so it does not run when the file is run as a script. Under pytest it does.
- `test_uniform_legs.py::TestAFitLeavesTheSlotOfALeg` and `test_ragged_sequences.py::TestAnEntriesFitInEveryFormOfIndex` compare two optimization paths after a few steps.
- Several tests assert equal bits: `TestTheTwoHalves` and the junk tests of the chain file, `check` in the legs file, some rows of `test_F1_to_F4_...`.
- I found no test that cannot fail, and none that holds something false of its own design. I read for what they claim, and did not plant faults.

## Before the files go

- 50 of the 54 tests of `test_uniform_chain_functions.py` use raw arrays and no old class. All but the cases in rows 1, 7, 11 to 13 and 27 are held by new tests, so the file can go once those have a home; or it can stay without the four tests that use the old class.
- `test_uniform_direct_sum.py` imports its helpers from `test_uniform_legs.py`: the two go together.
