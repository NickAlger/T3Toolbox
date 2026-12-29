# Check of the tests of `tangent_entries`, `tangent_apply`, `tangent_probe` and `utv_entries`, `utv_apply`, `utv_probe`

Test files: `tests/uniform/test_tangent_sampling.py` (frontend, 28 tests) and `tests/uniform/test_backend_tangent_sampling.py` (backend, 18 tests).

## 1. The faults

24 faults were written down and planted before the test files were opened, and each was confirmed to change a result or a refusal on a valid input. **All 24 are seen**, by at least one of the two files. A fault in the frontend or its masks cannot reach the backend file, so "-" there is as it should be.

Three more (`g01` to `g03`) were planted after reading the tests, aimed at what the reading suggested was missing. **None of these three is seen.** They are listed apart because they were not chosen blind.

`seen` gives the tests that fail (E, A, P: the class for entries, apply, probe).

| Fault | What | Where | Seen by the frontend file | Seen by the backend file |
|---|---|---|---|---|
| f01 | `tangent_entries` masks the frame and not the coordinates | `tangent_sampling.py` | yes, E: definition, ranks, legs, messages, negative | - |
| f02 | a negative index counts from the stored width `N`, not `N_i` | `tangent_entries` | yes, E: negative, refusals "too large" and "too small" | - |
| f03 | an index in `[N_i, max N_i)` is not refused, and reads a zero | `uniform_index` | yes, E: refusal "too large" | no: there `N_i = N` |
| f04 | `tangent_apply` takes a `ww` of other mode sizes at the same `N` | `tangent_apply` | yes, A: refusals "another first mode", "another last mode" | - |
| f05 | `masks=None` skips the mode sizes too | `_masked` | yes, A and P: without masks (no effect on E: an index in range reads no such slot) | - |
| f06 | the masks of the first frame are used for the whole stack `C` | `_masked` | yes, nearly all with a stack | - |
| f07 | an edge with no real slot is taken as all real | `_masked` | yes, E A P: ranks, the three cases of rank 0 | - |
| f08 | masks are read as ranks: the same number of slots, first ones first | `_masked` | yes, nearly all | - |
| f09 | the masks over a stack `K` of two axes | `ufv_coordinate_masks_over_stack` | yes, E A P: "two axes of each" | - |
| f10 | `tangent_apply` gauges the coordinates first | `tangent_apply` | yes, A: nearly all | - |
| f11 | `tangent_probe` accepts an open right leg | the signature of `tangent_probe` | yes, P: refuses an open right leg | - |
| f12 | two jet axes come back in reverse order | `tangent_apply` | yes, A: jets, messages (two variables) | - |
| f13 | no samples, `W = (0,)`, raises | `uniform_index` | yes, E: "no samples" | yes, same |
| e01 | both legs open: left and right exchanged | `_legs_out` | yes, E A: open legs | yes, E A: boundary legs |
| e02 | a vector for each sample and frame stands with `K` after `C` | `_placed` | yes, E A: boundary vectors, open legs, messages | yes, same |
| e03 | `probe` does not read the `dot` part from the right | `_parts_read` | yes, P: messages, no plain part, 2 refusals | yes, same |
| e04 | of a message's plain part only jet slot 0 | `_message_part` | yes, A P: messages with jets | yes, same |
| e05 | one mode: the plain sweep starts from ones, whatever comes in | `_run` | yes, E A P: boundary vectors "one mode", messages with one mode between | yes, same |
| e06 | the left `dot` part: the first vector's for all of `K` | `_message_part` | yes, E A P: messages, no plain part | yes, same |
| e07 | the direction's leaf reads at most two jet coefficients | `xi_dot_step` | yes, but only in A P: messages with jets | yes, but only there |
| e08 | the entries leaf with two sample axes: `W` reversed | `xi_gather_step` | yes, E: "two axes of each"; open legs, which the engine runs as sample axes | yes, same |
| e09 | the right leg has the width of the left ranks | `_leg_sizes` | yes, nearly all (a blunt fault: it changes most calls) | yes, nearly all |
| e10 | a vector for each at one end, the other end open: the leg's axis on the wrong side of `C` | `_boundary_vector` | yes, E A P: open legs | yes, boundary legs |
| e11 | a boundary vector of another width is cut or padded, not refused | `utv_*` and the engine | yes, E A P: refusal "as wide as the other leg" | yes, same |
| *g01* | *only the first mode's coordinates are checked for range* | `uniform_index` | **no** | **no** |
| *g02* | *`ww` with only the first and last mode size compared* | `tangent_apply` | **no** | - |
| *g03* | *an index with some coordinates negative and some not* | `uniform_index` | **no** | **no** |

The refusal of an open right leg (f11) is asserted as a `TypeError`. That matters: with the check gone, the call returned a wrong `PackedVectors` without raising.

### What no test saw

With `rng = np.random.default_rng(0)`, `frame, masks = ref.random_frame(rng)`, `v = ref.random_tangent(rng, frame, masks)` (shape `(4, 5, 6)`, `N = 7`):

**g01, only the first mode checked for range.**

    ut3.tangent_entries(v, np.array([0, 5, 0]), masks)
    # returns 0.0;  right: IndexError, mode 1 has size 5

Both refusal tests put the bad coordinate in mode 0 only. `test_entries_sum.py`, on the same helper `uniform_index`, tries every mode and does see this fault, so the library is covered through that function and not through these. One line here (the bad coordinate in the last mode, or a loop over the modes) would close it.

**g02, the middle mode size of `ww` not compared.**

    ww = ref.random_vectors(rng, (4, 4, 6), frame.N)                 # the frame has shape (4, 5, 6)
    ut3.tangent_apply(v, ww, masks)
    # returns a number, about 6e5, made of the junk in ww;  right: ValueError, the mode sizes disagree at mode 1

The cases have a wrong first size and a wrong last size. One with a wrong middle size would close it.

**g03, a mixed index.** The fault returns `array + sizes` for the whole index as soon as one coordinate is negative.

    ut3.tangent_entries(v, np.array([[0, -1], [2, 3], [5, -6]]), masks)
    # raises IndexError;  right: [-78.594..., 20.731...], the entries (0, 2, 5) and (3, 3, 0)

In both tests of negative coordinates *every* coordinate is negative, which is the one case where the fault is right. `test_entries_sum.py`, `test_corewise_tangent.py` and `test_backend_entries_sum.py` do not see it either, so nothing among the entries tests I ran does. This is the one gap I would close: make some coordinates negative and leave the others.

## 2. The reading

`S` is entries, apply or probe; `T(v)` the tensor of `v`. Tests of the same name in several classes make the same claim for that `S`.

### Frontend

| Test | Its claim in one line | Marks |
|---|---|---|
| E A P `test_definition` | `J v = S(T(v))` at each place of `W + K + C`, and the shape | |
| E A P `test_ranks` | the same with an edge of rank 0, and with Tucker ranks above `N_i` | a, c1 |
| A P `test_jets` | the same for each Taylor coefficient of `S` at polynomial vectors | |
| E A P `test_without_masks_every_slot_is_real` | `masks=None` is masks that are all true, with mode sizes kept | |
| E `test_negative_coordinates_...` | `index - N_i` gives the entry of `index` | c2 |
| E A P `test_boundary_vectors` | the same with each leg closed by `a`, or `a[w, c]` | |
| E A `test_open_legs` | the same with a leg left as an axis, left before right | |
| P `test_open_left_leg` | the same for the left leg, the axis before the mode | |
| P `test_refuses_an_open_right_leg` | `incoming_right='open'` raises | |
| E A P `test_messages` | `S` of the middle, given `(X_L, X')` and `(Y_R, Y')`, is `S` of the whole | d, e |
| E A P `test_a_message_without_a_plain_part` | with only `dot` coming in from one end, `J v = S` of the chain on the other side of the coordinate | d |
| E A P `test_refuses_what_does_not_fit` | an argument that does not fit raises, and is named | a; c3 |

### Backend

| Test | Its claim in one line | Marks |
|---|---|---|
| E A P `test_definition` | `J v = S(T(v))` at each place of `W + K + C`, and the shape | |
| A P `test_jets` | the same for each Taylor coefficient | |
| E `test_negative_coordinates_count_from_the_width` | `index - N` gives the entry of `index` | c2 |
| E A P `test_boundary_legs` | the same with each leg closed by a vector or open, in every combination | |
| E A P `test_messages` | as in the frontend | d, e |
| E A P `test_a_message_without_a_plain_part` | as in the frontend | d |
| E A P `test_refuses_what_does_not_fit` | as in the frontend | a; E also c3 |

### The marks

**a. Several claims in one test (9 tests).**
- `test_refuses_what_does_not_fit` (6 tests): about 25 to 30 refusals in each. They are one kind of claim and each has a subtest name, so a failure says which. The docstrings name the vector, masks, legs and `dot`, but not the index, `ww` and `order` cases.
- `test_ranks` (3 tests): rank 0, and Tucker ranks above the mode sizes, are two claims. Harmless, as the check is one line.

**b. A claim that a correct implementation could fail: none.** No bits, no padding (open legs and stacks are read through the masks), no comparison with the ragged layer. The refusals ask for the error type and the argument's name, not the sentence. `scale=1.0` in `test_ranks` is an absolute tolerance of 1e-9 on numbers up to about 1e4, still far above rounding.

**c. An input that cannot show the mistake it is there for (9 tests).**
- c1, `test_ranks`, case "a leg of rank 0" (3 tests): one frame has left leg 0 and the other right leg 0, so the expected value is zero *everywhere* (checked at seeds 0, 1, 2). It shows junk being read (f07 fails it). It cannot tell a right function from one that returns zero for the whole stack. Making one frame's legs both positive would show that too.
- c2, the two tests of negative coordinates: every coordinate is negative (g03 above).
- c3, the refusals of an index out of range in E, frontend and backend: only mode 0 is tried (g01 above). In A and P of the frontend, the mode sizes of `ww` are tried at the first and last mode and not at the middle one (g02 above).

Both files also pass at four other sets of seeds (11x, 12x, 13x, 14x in place of 0, 1, 2).

**d. An identity the test proves for itself (12 tests, 2 arguments). Both hold.**
- *The cut in three.* `T(v)` is a sum over the mode `j` of the coordinate, with `L` cores before `j` and `R` cores after. For `j` in `X`, the pieces `M` and `Y` are all `R`: `X' M_R Y_R`. For `j` in `M`: `X_L M' Y_R`. For `j` in `Y`: `X_L M_L Y'`. `X'` ends in the right leg of an `H` or `U` core, a bond of the right chain, so `dot` from the left is `rR` wide and is masked with `frame_right_mask`; from the right it is the mirror image. `S` contracts the modes one by one, so it factors over the cuts, and Taylor coefficients multiply as truncated polynomials. All terms matter in the numbers: dropping the left or the right `dot` changes the largest value by 60% and 25% (apply), 45% and 44% (probe).
- *No plain part.* With `X_L = 0` only `X' M_R Y_R` is left, `S` of the right chain; with `Y_R = 0` only `X_L M_L Y'`, the left chain. The reference's `z` at the frame `(D, G, G, G)` with centers `(D, G)` is indeed the T3 `(D, G)`: its point is `(G[0], ..., G[d-2], Hc[d-1])` with `Hc = G`.

**e. A helper that had to be studied (6 tests, 1 helper in each file).** `cut_in_three` (about 27 lines, two functions inside it, a flag `still`, messages that depend on the kind). The module docstring's formula is what makes it readable. The rest of the helpers (`derivative`, `at`, `of_chain`, the tables) read at first sight.

**f. A claim made twice: none** within a file. The two files repeat each other's claims, as they should for two public layers.

**g. Claims expected and not found (4).**
- An index with some coordinates negative and some not (g03).
- An index out of range in a mode other than the first (g01), and `ww` whose *middle* mode size is wrong (g02).
- A message without its jet axes, `W + C + (r,)` at `order=(1,)`. The library refuses it, naming the shape it needs; no test asks. It is an easy slip, since a *vector* `W + C + (r,)` is right there.
- The parts not read (`tilde`) pass without effect, as the signatures' comments say ("reads of a message: plain, dot"). It is so today.

`JETS` has no case with three input coefficients *and* order 2 or more in one variable on the first jet axis; only the messages have, which is why e07 is seen there alone. Not a gap, but a thin spot.

### Noticed in the library

A boundary vector or message of a wrong width is refused by the frontend under the engine's name: `sampling_variables: incoming_left has shape (6,), where the leg is 5 wide ...`, not `tangent_apply: ...`. The argument is named correctly. A user has not called `sampling_variables`.

### Lines of helpers against lines of tests

Non-blank lines, without the module docstring and imports.

| File | Tables of cases | Helpers | Tests | Time |
|---|---|---|---|---|
| frontend | 34 | 109 | 276 | 6 s |
| backend | 29 | 90 | 172 | 8 s |

The marks c2 and c3 are the gaps that `g01` to `g03` show. The times are within those of the corewise sampling families (6 to 11 s).
