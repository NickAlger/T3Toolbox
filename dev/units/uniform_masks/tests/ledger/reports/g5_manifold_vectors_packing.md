# Ledger, group g5: the geometries, vectors of the core space, packed vectors

**The result in short.** Almost everything these files say about the numbers (metric, projections, gauge, retraction, transport, wide legs, vectors of the core space) is held by `tests/uniform/`, on harder inputs. What would be lost is at the edges: `PackedVectors` under jax, what is refused when an object of the wrong layer or container is given, the backend geometries that replace the old ones, and fits through the new pairs.

Eight of the ten files were read in full. In `tests/test_packing.py` and `tests/test_boundary_arguments_t3.py` I read the parts that a search for uniform names and helpers pointed to, and nearly all of the first; the rest of both is about the ragged layer. Of the new tests named in the ledger I read the bodies, except that for some of the sampling functions and the frame checks I read the inputs, the docstrings and the comparison helpers. No test file was run; two short scripts (`scratch/probe_new_api.py`, `probe_new_api_2.py`) tried the new package where the table below says "run".

| | |
|---|---|
| Tests in the ten files | 330 |
| Tests that touch the uniform layer | 253, giving 325 rows |
| Rows by kind | `uniform` 262, `vehicle` 50, `old-class` 13 |
| Rows by `held` | `yes` 237, `partly` 26, `no` 62 |
| Rows by proposal | `none` 236, `convert` 33, `drop` 28, `carry` 27, `ask` 1 |

"None" does not always mean that the older test can go:

- **20 rows are tests that hold themselves and stay**, since they name no old class: the backend packers in `tests/test_packing.py` (19) and `test_minimal` in `tests/backend/test_geometry_properties.py`.
- **12 rows are held only outside `tests/uniform/`**, by earlier tests of the new package: `tests/test_ut3_traced_masks.py` (nearly every "runs under jit"), `tests/test_ut3.py::TestJax` and `tests/test_ut3_fitting.py`. If those files go, these claims go with them.

## What needs a decision

Test names are short; the full ones are in `ledger.tsv`. "Run" means that I tried the claim on the new package and it is true today; the others I read and did not try.

### Carry: true of the new package, and in no new test

| # | Claim | From | Proposal |
|---|---|---|---|
| 1 | Under `jit` a `PackedVectors` is keyed by its mode sizes: the same sizes compile once, other sizes again. `allclose` runs under `jit`, and `probe` gives a `PackedVectors` with the mode sizes | `test_packed_frontend`, `test_jax` | with the jax tests, as it stands, with `ut3.probe(x, ww, masks)` |
| 2 | `vmap` runs on a `PackedVectors` and on a packed batch, held or mapped; a real rebuild of a wrong shape or kind is refused; an `in_axes` that does not match gives jax's own error | the same file, `test_jax`, `test_vmap_reads_...`, `test_an_in_axes_...` | with the jax tests, as they stand |
| 3 | A pickled `PackedVectors` comes back with its sizes and vectors (run) | the same, `test_pickle` | `test_packed_vectors.py`, without the comparison of bytes |
| 4 | A geometry can be an argument of a jitted function, and geometries that group the modes alike share one compiled program | `test_ut3_manifold`, `test_a_geometry_passes_through_jit` | with the jax tests, as it stands |
| 5 | A trust-region Newton-CG that a user writes from the public members finds the tensor on all four geometries, and its Gauss-Newton product compiles | the same file, `test_newton_cg`, `test_a_newton_product_compiles` | a file of `tests/uniform/` for a loop written by a user. It is the one test where riesz, inner, retract, transposes and masks work together, and the one convergence test here on shared geometries |
| 6 | An operand of the ragged layer, or a dense array, raises `TypeError`: in `COREWISE.inner` and `retract`, `pair`, `pushforward`, `+`, `zeros`, `from_t3corewisetangent`, `MANIFOLD.retract` and `project_ambient` (run for most) | `test_corewise_vectors` (3 tests), `test_uniform_manifold`, `test_ut3_manifold` | one shared table of wrong kinds. A vector at a frame given where one of the core space is due, and the reverse, belongs in it too (run): the older test of that is on the ragged layer |
| 7 | The wrong container raises `TypeError` in the sampling functions: a bare packed array for the vectors, a `PackedVectors` for `c` in `apply` and `entries`, a `PackedVectors` for the index (run) | `test_packed_frontend`, `test_U1_to_U3`, `test_U7`, `test_I1_to_I3_...` | one shared table over the sampling functions |
| 8 | In unsafe mode the shared corewise retraction of a point and vector that are not tied gives the group means of `x + v` (run). The new test takes factors that differ by 1e-6 and compares to 1e-4, so using the first factor in place of the mean would pass | `test_corewise_vectors`, `test_the_tied_precondition` | `test_corewise_geometry.py`: operands far from tied |
| 9 | At a T3 whose ranks are all 0: `base_point` works, the tangent space has dimension 0, a random vector is zero, the retraction gives zero (run). The new tests have one edge of rank 0 | `test_uniform_manifold`, `test_the_zero_tensor` | inputs in `test_base_point.py`, `test_frame_ranks.py`, `test_random_draws.py` |
| 10 | `project_ambient` and `transport` over a stack whose legs differ in size between elements (run for the first). In the new tests the slots differ and the sizes do not | `test_boundary_arguments_ut3`, `test_legs_of_different_sizes_...` | one input in `test_project_ambient_transport.py` |
| 11 | `x * v`, with `v` a vector of the core space, raises `TypeError` (run). The older error named `COREWISE.retract`; the new one speaks of the product of two tensors | `test_corewise_vectors`, `test_both_layers_both_orders` | one case in `test_core_space_vectors.py`; whether the message should name the retraction is yours |
| 12 | Single cases for tables that exist (run): two open legs that do not fit are refused beside a matrix at the other leg; a word that is neither `'ones'` nor `'open'` is refused by `to_dense`; `False` by position is refused by `norm` and `inner`; `True` is no mode size; the dimension of one tangent space is a Python `int`; `dataclasses.replace` keeps the mode sizes | `test_boundary_arguments_ut3` (3), `test_packed_frontend` (2), `test_uniform_manifold` (1) | one line each in the files the ledger names |

### Convert: the same test with the new objects

| # | Claim | From | Proposal |
|---|---|---|---|
| 13 | The backend geometries. `UniformManifoldGeometryOps` and `UniformCorewiseGeometryOps` go with the old classes; `UT3ManifoldGeometryOps` and `UT3CorewiseGeometryOps` take their place, and no file of `tests/uniform/` is about them. To hold: equal parameters give one key, sharing included; `stack_shape`; `base_point` gives frame and centers, or the point itself; `point_tangent` has the tensor of the point; `riesz` and `retract`; a frame of another form is refused, which once gave a wrong number silently | `backend/test_geometry` (10 rows), `backend/test_geometry_properties` (1) | a new file, `tests/uniform/test_backend_geometries.py` |
| 14 | Two tests beside them need a small edit: the list of geometry classes loses two names; the guard on cached properties needs another object to try | `backend/test_geometry` | edit in place |
| 15 | A local model at a uniform point: `residual` and `jacobian(v)` have the values of the dense samples, as `PackedVectors` for `probe` and as arrays otherwise. `test_ut3_fitting.py` checks the classes and the quadratic model | `test_packed_frontend`, `TestTheLocalModel` (2) | tests of the fits |
| 16 | Where a batch enters (model, optimizers, validation batch, a draw): a ragged or a backend batch, other mode sizes and another width are refused. Only a ragged batch given to `local_model` is tried on the new package | the same, `test_the_rows`, `test_where_it_enters_packed` | tests of the fits |
| 17 | `adam` on the manifold warns, runs and decreases the loss; a fit works where the start is stored at a mode width above every mode size; a model is built in a traced function from a traced batch | the same file (3) | tests of the fits. The width test should ask for convergence, not that three paths agree |
| 18 | A shared corewise fit from a start that is not tied begins at the tied point, and its result is tied | `test_corewise_vectors`, `TestTheSharedStart` | tests of the fits |
| 19 | A loss of the user's own: probe, a computation on the packed values, `dataclasses.replace`, and the transpose give the gradient | `test_packed_frontend`, `test_the_walk` | with number 5 |
| 20 | Stacking vectors on jax gives jax arrays, while their masks on the host stay there | `test_uniform_manifold`, `test_stack_frame_jax_...` | with the jax tests |
| 21 | `UT3Weights.from_ut3svd` with sharing, on a T3 with one leg closed and one open | `test_boundary_arguments_ut3`, `test_shared_factors_...` | with the tests of the weights |
| 22 | `frame_stack_shape` of a uniform frame and point | `test_packing`, `test_the_four_forms` | in place; the one test of that file that needs an old class |
| 23 | Tests that stay, about batches and about ragged functions: only an import or a `setUp` names the old modules | `test_packed_frontend`, `TestTheFrontendBatch` (7), `TestARaggedMethod...` (1) | edit in place |

### Ask

| # | Question | From |
|---|---|---|
| 24 | A uniform fit written with the names of `import t3toolbox` alone. What that import offers for the uniform layer is still open, so I cannot say whether this test is to be converted or dropped. That such a fit decreases the loss is held in any case | `test_packed_frontend`, `TestAUniformFitNamesNoBackendModule` |

### Drop: 28 rows, for your yes

- **13 `old-class`**: `.data`; the masks an object carries, compares or keeps through `jit`; vectors refused because their own masks differ; `load` for each class; `has_numerically_minimal_ranks` of a frame; the geometries that hold masks.
- **15 others**:
  - zeros or unchanged numbers in the padding (3)
  - the draw equal bit by bit to numpy's (2)
  - the unstacked vectors holding the very frame object (1)
  - the order of the width arguments by position (1)
  - the uniform signature as long as the ragged one (1)
  - which of two faults is reported first (2)
  - the balance of the two blocks of a tangent's chain (1)
  - single precision (1)
  - three that a stronger test beside them covers: a cache key, a second point for the same norm, gradient descent beside Newton-CG

## Where the two designs differ, already settled

- **Joins:** the older test joins pieces stored at different widths; the new `concatenate` refuses them, by the decision of 2026-12-30, and both sides of that are tested.
- **An open leg over a stack** is refused by the new `to_dense`, and the older tests use it.
- **Vectors at a point of other masks** and the same widths are no longer noticed.

## The notes in `findings.md`

| Row | What I found |
|---|---|
| 21, transport to more frames | Answered: refused as a limitation, and tested (`test_refuses_a_new_frame_with_more_stack_axes`, frontend and backend). No older test here has that case |
| 58, `x + v` | Answered for sums (`TestArithmetic.test_refuses_a_point`). Not for products: number 11 |
| 60, wording of `PackedVectors` | No older test depends on it, but for `test_pickle`, which compares the bytes of the padding |
| 61, jax tests of `PackedVectors` | Confirmed: no new test holds them. Numbers 1 and 2 |
| 61, no file for `pack_vectors` and `unpack_vectors` | Confirmed, and no loss while `tests/test_packing.py` stays: it tests them against loops and names an old class in one test only |
| 71, frames as jax pytrees | Answered outside `tests/uniform/`, by `test_ut3.py::TestJax` and `test_ut3_traced_masks.py` |
| 71, `TestCorewiseTransposeAndHessian` tests `inner_product_derivative` only | Confirmed; held by `test_backend_inner_product_derivatives.py` |
| 77, one frame object after unstacking | Confirmed: in `test_unstack_stack_tangents_roundtrip`, proposed to drop |
| 77, stacking on jax with masks on the host | Confirmed: number 20 |
| 82, `already_left_orthogonal` | The older test asks that the point is right, which the new one holds. Neither would notice that the option is ignored |
| 87, the cores of a tangent's chain | Nothing in my files but the balance of its blocks, proposed to drop |
| 93, what the scale of the chain is for | Confirmed: the exact retraction at 1e-17 and 1e17 is held, tied and not. `test_retraction_scale.py` also has a retraction that truncates at these sizes. It names no old class and can stay |

## Older tests that look wrong in themselves

- `backend/test_geometry.py`, `test_aux_masks_are_defensive_readonly_copies`: one line asserts `... is False or True`, which cannot fail.
- `test_uniform_manifold.py`, `test_gauge_preserves_masks`, `test_project_masks_are_gauge_masks`: they compare shapes and no masks.
- The same file, `test_minimal_rank_checkers_delegate` and `test_is_orthogonal_matches_frame`: they compare a frame's answer with that of the same frame object.
- The same file, `test_unit_is_nonzero_single_entry`: it asks only that the norm is above zero, not that there is one entry.
- The same file, `test_scale_none_is_the_pre_s7b_residual`: the expected value is a copy of an earlier version of the code.
- `backend/test_geometry_properties.py`, `test_minimal`: that the tensor is kept is asserted for the ragged layer alone.

No file of my list is unfinished, with the one reservation above: the ragged tests of `test_packing.py` (in part) and of `test_boundary_arguments_t3.py` were sorted out by search and by name, not read line by line.
