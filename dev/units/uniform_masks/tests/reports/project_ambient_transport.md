# `project_ambient` and `transport`: report

Tests: `tests/uniform/test_project_ambient_transport.py` (frontend, 21) and `tests/uniform/test_backend_project_ambient_transport.py` (backend, 9). Together
about 5 seconds. They were also run at 12 other seeds, all with the same outcome. Two of the 30 are expected failures, for finding 1.

Both functions are the orthogonal projection `P` onto the tangent space at an orthonormal frame. The tests state that as its definition: the result is a
tangent vector at the frame, and `<Z - P Z, V> = 0` for a random tangent vector `V`, with all tensors dense and their legs open. Apart from that they check
the gauge, what is refused, and (backend) the tied projection.

## Findings about the library

**1. `transport` fails if the new frame has more stack axes than the old one.** The signature allows it: `K+C = K_G+C_G`, for example two vectors at one frame,
`K_G = (2,)`, sent to two frames, `C = (2,)`.

```python
old, old_masks = frame_with_legs(rng, legs)                   # C_G = ()
v = ref.random_tangent(rng, old, old_masks, (2,))             # K_G = (2,)
frame, masks = frame_with_legs(rng, legs, (2,))               # C = (2,)
ut3.MANIFOLD.transport(v, frame, old_masks, masks)
# ValueError: mask_y has shape (2, 4): the wrong number of axes for its pattern [bool, shape=C+(ry,)]
#     The call fits with mask_x and mask_y exchanged. Were they given in the other order?
```

The cause is the first comparison of the legs in `utv_transport`: `ut3_require_same_slots(old leg, new leg)` wants the stack of the first to end with that of
the second. With that comparison disabled, the result is right for `C = (2,)` and for `K_G, C_G, C = (2,), (3,), (2, 3)`. Tests:
`test_new_frame_with_more_stack_axes` in both files. If the case is not wanted, it is the signature that should say so.

**2. The errors of `transport` for stacks that do not fit name internal variables.** With `C_G = (2,)`, `C = (3,)` it speaks of `mask_x` and `mask_y`, and with
`C_G = (1,)`, `C = (3,)` of a `left_boundary`, which `transport` does not have. `K+C = K_G+C_G` stands only in a comment, so nothing checks it first.

**3. A hint names methods of the old classes.** If no real slot of the right leg of `z` lies within the frame's width, as for the T3 of a tangent
vector with prefix masks, `utv_project_ut3_onto_tangent_space` advises `v.to_ut3_boundaries('open', 'open')` or `x.pushforward_boundaries(...)`. The new layer
has `ut3.tangent_to_ut3_boundaries(v, 'open', 'open')`. Read in the code; no test looks at it.

**4. The precision of a boundary matrix is not stated.** A matrix in double beside a frame and a `z` in single precision gives a result in single precision: the code casts
the matrix to the precision of the cores. No signature or docstring says so. It looks intended, and a line in the docstring would settle it.

**5. The backend docstrings lean on the ragged layer** ("the uniform mirror of", "exactly as the ragged twin does"), which no longer defines the uniform one.

Not a fault: `utv_transport` masks the frame and the coordinates before it builds their T3, and the projection masks that T3 again. Without the first the
tests stay green. Finite junk then only changes a scale that is divided out.

## Results that stand only in these tests

- **One random `V` is enough.** If `Z - W` has a part in the tangent space, the vectors orthogonal to it are a proper subspace, which a normal draw meets with
  probability zero.
- **The tied space** is `{V_i = S_i^T E for the modes of a group, H any}`, where the center of the point is `Hc_i = U_i S_i^T`. This is the definition in the
  docstring of `UT3SharedManifoldGeometry`. `E` need not be orthogonal to `D`: the part of `E` along `D` gives a change of `H`, and `H` is free. That the result
  is in the space is checked by a least squares fit of `E`, a real condition here: at least three rows of `S^T` against at most two columns.
  The space is also that of the derivatives along the shared factor, `sum_i L..L (Hc_i, E) R..R` with `H` free. I compared the library with a dense projection
  onto that one, at the input of the test and three seeds: they agree to 1e-14.

## The older tests

After reading them I added: a vector in place of a boundary matrix is refused, and a covector is refused by `transport`. Left out:

| What they check | Why not here |
|---|---|
| agreement with the ragged layer | the expected values are dense |
| the T3 of a tangent vector projects to that vector (`test_the_t3_of_a_tangent`, `TestManifold`) | follows from the definition with any boundary matrices; it also tests `tangent_to_ut3` |
| the same answer at two paddings | each padding is checked against the definition |
| four modes, prefix masks, `C` and `K` one at a time | the cases here contain them |
| `jit` | a table kept elsewhere |
| a ragged or a dense `z`, and options of the ragged layer, are refused | the types in the signature, a law of all functions; one case is kept, the covector |
| the shared geometry: untied points, a companion of the other layer | not one of these functions; the backend's `shared_data` is tested here |
| pushforwards projected and transported (`TestWhereTwoLegsMeet`) | a T3 like any other, with boundary matrices |
| transport after `squash_tails` | belongs to `tangent_squash_tails` |
| the wording of the leg errors | type and function name only |

## The fault script

No line needs an answer: every fault is seen. `junk` finds nothing to change, since these functions return no masks beside their result.

| Change | `project_ambient` | `transport` | `utv_project_ut3_onto_tangent_space` | `utv_transport` |
|---|---|---|---|---|
| forget the frame's masks | `masks` red | `masks` red | `frame_masks` red | `new_masks` red |
| forget the other masks | `z_masks` red | `v_masks` red | `x_masks` red | `old_masks` red |
| ignore `left_boundary` | red | | red | |
| ignore `right_boundary` | red | | red | |
| ignore `shared_data` | | | red | red |
| ignore `who` | | | red | red |
| nudge (wanted green) | green | green | green | green |
| junk (wanted green) | nothing to change | nothing to change | nothing to change | nothing to change |

By hand, in a copy of the library: gauging the last TT coordinate, not gauging the others, a wrong start of either sweep, no widening of a narrow mode axis,
no comparison of a leg in `utv_transport`, and no masking of `z` were all seen.

## The reference module and the guidance page

- **`orthonormal_frame` fails on an edge of rank zero**: `_orthonormal` reshapes an empty array with `-1` (`ValueError: cannot reshape array of size 0`). An up core with
  no real slot is ordinary. The test clears the up mask after the frame is made.
- **`random_frame` takes no legs and no ranks.** Any test where a frame meets another object needs legs that fit. `with_legs_of` does this for two T3s, but not
  with a frame. So `two_legs`, `with_leg`, `t3_with_legs` and `frame_with_legs`, about 30 lines, stand in both files. `random_frame(..., legs=(left, right))` with given masks, and the
  same in `random_t3`, would remove most of them.
- The guidance page was clear. "Few imports" and "simple" pull against each other here: without a shared place, two files of one family repeat their helpers.

## After the check

The check is `project_ambient_transport_check.md`; its marks are named below. The tables above still hold: the fault script was run again on the four functions, with the same outcome
in every line. The tests also pass at 12 other seeds, and I read the message of each frontend refusal: each row is refused by the check it is there for.

**Changed**

| Item | What changed |
|---|---|
| B1, E1, D2 | A mistake of mine: the centers were random, so the input was not a point. Now `Hc_i = U_i S_i^T`. `tied_point` is 8 lines and no longer has a loop of its own |
| `slots_common_width`, C1 | a refusal of a slot that the frame does not store (frontend) |
| `one_matrix_no_check` | a refusal of an open leg that does not fit, beside a matrix at the other end (both files) |
| `transport_one_K_axis`, C4 | `K_G = (2, 3)` in transport's `test_definition` (both files) |
| `swap_equal_matrices` | `test_boundary_matrices` has a frame with `rL = rR`, so that the two matrices have one shape (both files) |
| `one_mode_ignores_matrix`, C3 | matrices at `d = 1` (both files) |
| E3 | the tensor closed by matrices is now `dense_element` with a vector for each row, 3 lines and no index arithmetic; `'open'` is the identity matrix |
| A1 | `test_rank_zero` is two tests |
| A2 | the docstring names both claims; the `rtol` parameter is gone |
| A4, A5 | the docstrings name the gauge |
| B2 | the refusals ask that the message contains the name, not that it begins with it |
| C5 | the vector beside the zero vector is compared with its projection |
| not found: stacks | stacks that do not fit are refused, for `z`, for a matrix and in `transport` |
| not found: size 1 and matrices | `test_one_tensor_for_many_frames` has a matrix for each stack element |

I planted the four unseen faults and these two again. The frontend file sees all but `matrix_keeps_dtype`. The backend file sees all but that one and `slots_common_width`.

**Not taken**

| Item | Why not |
|---|---|
| `matrix_keeps_dtype`, C2 | nothing states which precision wins, so a test would fix what the code does today. Raised as finding 4 |
| A3 | one table of refusals, one row for each |
| B3 | the caller's frame is an input, and the result is a vector at that frame. Safe mode skips the comparison of two frames if they are one object, so handing back the same one has a use |
| D1, D3 | the arguments hold, says the check |
| E2 | membership in the tied space needs such a fit; I found nothing shorter |
| F | both layers are tested, by design |
| backend alone: `slots_common_width`, `slots_first_element`, `slots_safe_mode_only` | they are faults of `ut3_require_same_slots`, whose own tests should see them; the frontend file does |
| backend alone: `zero_tensor_nan`, `zero_tangent_nan`, `open_start_double` | the frontend file sees them, and three more tests in the backend file would catch nothing else |
| not found: the backend does not refuse a frame that is not orthonormal | `tests/test_import_graph.py` holds this for the whole backend: no module of it imports `safety` |
| the expected failures accept any error | true, and `expectedFailure` cannot be narrower. They go when finding 1 is settled |
