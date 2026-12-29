# Shared factors: `retract`, `project_ambient`, `transport`: check

Checked: `tests/uniform/test_shared_retract_project_transport.py` (21 tests, green, 14 s; also green with every seed shifted by 100, 200, 300, 400 and 500).

29 faults were chosen and written down before the test file was opened, and each was seen to change a result or a refusal on a valid input. **24 were seen, 5 were not.**
There is no backend test file for this family.

## The faults

`manifold.py` is `t3toolbox/uniform/manifold.py`; the other files are `t3toolbox/safety.py` and, in `t3toolbox/backend/algebra/`, `sharing.py`, `utv_operations.py`, `ut3_svd.py`.

| | What | Where | Seen by the frontend file | Backend file |
|---|---|---|---|---|
| a01 | `retract` hands on the coordinates as given, not gauged | `manifold.py` `retract` | yes, `test_a_vector_that_is_not_tied` only | none exists |
| **a02** | `retract` checks that `v` is tied before it gauges it | `manifold.py` `retract` | **no** | |
| a03 | `retract` does not refuse an untied `v` | `manifold.py` `retract` | yes | |
| a04 | that check looks at the first stack element | `manifold.py` `_require_tied_vector` | yes | |
| a05 | `retract` does not refuse an untied point | `manifold.py`, signature | yes | |
| a06 | `transport` does not refuse an untied point | `manifold.py`, signature | yes | |
| a07 | `project_ambient` does not refuse a frame that is not orthonormal | `manifold.py`, signature | yes | |
| a08 | the check that the point is tied looks at the first stack element | `safety.py` `_require_tied` | yes | |
| a09 | a companion made at another point is taken | `manifold.py` `_companion` | yes | |
| a10 | that check looks at the first stack element | `manifold.py` `_companion` | yes | |
| a11 | a companion of other groups is taken in unsafe mode | `manifold.py` `_companion` | yes | |
| a12 | the masks of a group are compared by their number of real slots | `sharing.py` `_validate_group_tucker_rank_masks` | yes | |
| **a13** | the masks of a group are compared at its first two modes only | the same | **no** | |
| a14 | the projection leaves the third mode of a group untied | `sharing.py` `fv_share_tucker_coordinates` | yes | |
| a15 | the projection ties the first group only | the same | yes | |
| a16 | with two axes in `C`, the projection uses the companion of the first element of the second axis | the same | yes, through `retract` only | |
| a17 | `project_ambient` without `shared_data` does not tie | `manifold.py` `project_ambient` | yes | |
| **a18** | the two boundary matrices are swapped where they have one shape | `manifold.py` `project_ambient` | **no** | |
| a19 | of a boundary matrix for each element, the first is used for all | `manifold.py` `project_ambient` | yes | |
| **a20** | `transport` reads `v` through the masks of the new frame where they fit | `manifold.py` `transport` | **no** | |
| a21 | `transport` to the point where `v` is returns `v` gauged, not tied | `manifold.py` `transport` | yes, by accident (below) | |
| a22 | `transport` to a tied point takes right legs that do not fit | `utv_operations.py` `utv_transport` | yes | |
| a23 | `transport` fails with `masks=None` | `manifold.py` `transport` | yes | |
| a24 | `retract` truncates each element to the largest ranks of the stack | `utv_operations.py` `utv_retract` | yes | |
| a25 | `retract` gives a stack `K` the factor motion of its first vector | `utv_operations.py` `utv_to_ut3` | yes | |
| a26 | the grouped T3-SVD gives a mode that stands between those of a group the group's factor | `ut3_svd.py` `_ut3svd_shared_supercores` | yes | |
| a27 | `retract` reads the common motion off the first mode of the group | `sharing.py` `fv_tied_ambient_directions` | yes, `test_a_vector_that_is_not_tied` only | |
| **a28** | the tied solve drops singular values below 1e-6 of the largest | `sharing.py` `_tied_filter` | **no** | |
| a29 | `retract` cuts `D_g` to the up width where the down width is larger | `utv_operations.py` `utv_to_ut3` | yes | |

a13 and a28 are in functions that `test_shared_tied.py` and `test_backend_shared_tied.py` test, and those files do turn red on them. a02, a18 and a20 are in the methods of
this family, so no other file can be expected to see them.

a21 is seen because the shortcut came before the look at the companion, so three refusals were lost. The same shortcut placed after it (`late_a21`, planted after
reading the tests and not counted above) is **not seen**.

### The five that no test saw

`|W - PZ| / |Z|` is the distance of the result's tensor from the projection by the tests' own `tangent_space`.

**a02.** Input: a tied vector `v` with coordinates `V[i] = S[i] D_g`, and the same vector written as `w`: `V[i] + X[i] D[i]`, `H[i] - U[i] X[i]`, with another `X[i]` at each mode. The two
tensors differ by 3e-14.

    faulty    retract(p, w, masks)   ValueError: ... requires a tied vector
    right     retract(p, w, masks)   accepted; the same tensor as retract(p, v, masks), to 2e-13

**a13.** Input: `sharing = (0, 0, 0)`, shape `(5, 5, 5)`, `down_mask` real at slots `{0, 1}`, `{0, 1}`, `{0, 2}`; unsafe mode.

    faulty    retract, transport     compute
    right     retract, transport     ValueError in every mode: modes 0 and 2 cannot share

**a18.** Input: the point as `base_point` gives it, `rL = rR = 5`; `z` with `r = 7` and legs of ranks 4 and 1; two random matrices of shape `(5, 7)`.

    faulty    project_ambient(p, z, masks, z_masks, A, B)    |W - PZ| / |Z| = 1.0
    right                                                    5e-16

**a20.** Input: `v` at a random frame that has the four widths of the point and other real slots.

    faulty    transport(v, p, v_masks, masks)    |W - PZ| / |Z| = 0.23
    right                                        6e-16

**a28.** Input: a point whose group has the singular values `21.9, 2.3e-7`; any vector at its frame.

    faulty    transport(v, p, masks, masks)    |W - PZ| / |Z| = 0.16
    right                                      3e-9 (rounding / 1e-8)

**`late_a21`**, not counted. Input: any vector at the frame of `p`.

    faulty    transport(v, p, masks, masks)    |W - PZ| / |Z| = 0.28
    right                                      2e-15

## The reading

`T` is the tied tangent space, `P` the orthogonal projection onto it, `X`, `V`, `Z` tensors with open legs. Marks are explained below the table.

| Test | Its claim in one line | Marks |
|---|---|---|
| **TestRetract** | | |
| `test_truncation` | tied factors, ranks at most the point's, `‖Y - (X+V)‖ ≤ g + b` | input (1), own bound (A) |
| `test_exact_where_the_ranks_suffice` | if `v` changes one core, `Y = X + V`, at sizes 1e-17 to 1e17 | own bound (B) |
| `test_second_order` | `Y(tV) - (X+tV) = O(t²)`, and `P` of it is `O(t³)` | input (2), own bound (C) |
| `test_masks_and_gauge` | the legs' slots are the point's; inner masks are prefixes; the widths are `nD`, `max(rL, rR)`; left-orthogonal | several claims |
| `test_every_slot_real` | the claim of `test_truncation` with `masks=None` | |
| `test_a_vector_that_is_not_tied` | refused if one element is untied; in unsafe mode, `retract(P v)` | several claims |
| **TestProjectAmbient** | | |
| `test_definition` | `W = P Z` and `w` is gauged | own bound (D) |
| `test_boundary_matrices` | the same, with `Z[k, ..., l]` closed by row `k` of `A` and row `l` of `B` | input (3) |
| `test_every_slot_real` | the same with `masks=None`, and with `z_masks=None` | |
| **TestTransport** | | |
| `test_definition` | `W = P V` for `v` at another frame, and `w` is gauged | input (4), own bound (D) |
| `test_every_slot_real` | the same with `masks=None`, and with `v_masks=None` | |
| **TestWhatTheyRefuse** | | |
| `test_accept_what_is_good` | the calls that the other tests spoil do not raise | twice |
| `test_a_frame_that_is_not_orthonormal` | refused in safe mode, for each of `D U L R` in one element | |
| `test_down_cores_that_are_not_tied` | refused in safe mode | |
| `test_the_companion_of_another_point` | refused in safe mode | |
| `test_the_companion_of_another_geometry` | refused in every mode: other groups, the other layer | |
| `test_groups_that_cannot_share` | refused in every mode: other slots, other sizes, a label too few | input (5) |
| `test_masks_left_out` | `masks` has no default | |
| `test_a_vector_at_another_frame` | `retract` refuses it in safe mode | |
| `test_covectors` | `retract` and `transport` refuse them | |
| `test_legs_that_do_not_fit` | refused in every mode, for each leg | |

### An input that cannot show its mistake: 5

1. **`test_truncation`, "tied and not gauged".** `random_tied` writes `V[i] = S[i] D_g` with one `D_g` for the group. These coordinates are tied as they stand, so whether `retract` gauges
   before it checks and solves makes no difference: a02 is not seen, and a01 is seen by the unsafe test only. The input that shows it has another multiple of `D[i]` added at each mode, as in
   a02 above.
2. **`test_second_order`, "redundant ranks".** No rank is redundant. `base_point` lowers the bond from 4 to 3: the frame has left and right ranks `[1, 3, 4, 2]`, and `X` needs
   `[1, 3, 4, 2]`; the same at seeds 0, 1 and 2. The case is a second one of minimal ranks. `tt_ranks=[2, 4, 4, 1]` keeps a redundant rank: left `[2, 4, 4, 1]`, where `X` needs
   `[2, 4, 3, 1]`. Run there, the claim holds: the error falls by 100, its part in `T` by 1000. The ranks come from `test_retract.py::test_second_order`, where they
   do what they are for: its points are not made by `base_point`, and the frame there keeps left and right ranks `[1, 4, 4, 2]`.
3. **`test_boundary_matrices`.** `random_point` always gives `rR > rL`, so the two matrices never have one shape, which `base_point`'s own points allow (a18). Also `A` is only ever one for all
   and `B` one for each element.
4. **`TestTransport.test_definition`.** The widths of `v`'s frame always differ from the point's, so the masks of the wrong frame do not even fit. At equal widths, the common case in
   a loop, they fit and give a wrong number (a20), and no test has that. The refusals do have equal widths, but there `v` is at the point's own frame with the same masks.
5. **`test_groups_that_cannot_share`.** The group has two modes, so a check that stops after the second is not seen (a13).

Otherwise the inputs do what they are for: at the points with a group of the definition tests and of `test_truncation`, `T` is smaller than the tangent space without sharing (by 4 to 12 dimensions), and in `test_truncation` the
ranks force tails at the groups and at the bonds in every case with a group (at least 5 % of the norm; four seeds). There the error is 0.35 to 0.80 of the bound.

### A bound or an identity that the test proves for itself: 4, and all hold

- **A, `g + b`.** Cited from `test_t3svd.py`, which has one group; here there are several, and lone modes. The step this needs (projecting the modes of all groups makes an error whose square is at
  most the sum of the squares for each mode, which is `g²`) is right, and stands only in the writer's report. One sentence in the docstring would do.
- **B, exactness.** `X + V` with one core changed is a chain of the ranks of `x`, with the same tied factors. It holds.
- **C, second order with shared factors.** It holds. I went through each step: `(1-P)A_i = O(t²)` since `P` is best for the `A_i` side by side; `Y_i = D A_i + O(t)`; and
  `(1-P) (Σ A_i A_iᵀ) P = 0`. The docstring leaves out two things. The condition: the group's singular values at `X` are nonzero up to the rank kept, which the test's points
  satisfy. And that the modes are projected one after another, which the report covers. As the only proof of the claim, it would be better placed in `docs/retraction_order.md`.
- **D, "gauged coordinates are determined by their tensor, so they are then tied".** It holds: at an orthonormal frame the dot of gauged coordinates is the inner product of the tensors,
  and an element of `T` has gauged coordinates that are tied, `V[i] = S[i] D_g (1 - DᵀD)`.

### Several claims in one test: 2

- `test_masks_and_gauge`: four, of three kinds (masks, widths, orthogonality).
- `test_a_vector_that_is_not_tied`: the refusal, and what unsafe mode computes. The second is also the only test that sees a01 and a27, which its name does not say.

### A helper I had to study: 2

- `random_point` (16 lines): permutes and widens the slots of a point from `base_point`, with index arrays, `np.ix_` and `map` over parallel lists. The definition tests stand on it, and it is the
  densest code in the file. It also puts the library's `base_point` under every input, which the guidance asks to avoid; the writer says so.
- `calls` with `assert_refused` and `with_core` (27 lines together): a generator of named lambdas, with the regular expression and the mode as options. To know what one refusal test passes I had
  to read all three.

### A claim made twice: 1

- `test_accept_what_is_good`: that calls with the right companion are accepted is in the definition tests, and that these very inputs compute is in `assert_refused`, whose unsafe calls run them.

### Claims I expected and did not find: 4

- **`transport` to the point where `v` is** gives `P V`, the tied part of `v`. The writer left it out as following from the definition. It is where an implementation would take a
  shortcut, and `late_a21` shows that nothing notices.
- **A stack `C` with two axes for `project_ambient` and `transport`.** Only `retract` has one. The library is right there.
- **One mode, and an edge of rank zero.** The families without sharing have both. The library is right: with one mode, and with a group, a lone mode or a bond of rank zero, also in one element
  of a stack only. A test of rank zero needs a change in `tangent_space`, whose `reshape((-1,) + shape)` fails when a block is empty.
- **A group whose factor is badly determined** (a28). `test_shared_tied.py` has it for `project_tied`, which uses the same solve, so this may be enough.

### A claim that a correct implementation could fail: 0

Masks are compared exactly where the signature states them, ranks as "at most", nothing is read from padding, and messages are matched on the function's or the argument's name (once also on the
word "tied", which is the name of the property).

### Lines

| File | Helpers | Tests |
|---|---|---|
| `test_shared_retract_project_transport.py` | 157 (with the four `setUp` and the table `POINTS`) | 207 |

The faulty copies, `make.py` that makes them, and `show.py` with the inputs above are in the scratch folder `h47_check`.
