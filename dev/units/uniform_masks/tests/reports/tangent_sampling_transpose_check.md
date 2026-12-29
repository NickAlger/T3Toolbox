# A check of the tests of `tangent_entries_transpose`, `tangent_apply_transpose`, `tangent_probe_transpose`

Tests: `tests/uniform/test_tangent_sampling_transpose.py` (frontend, 29) and `tests/uniform/test_backend_tangent_sampling_transpose.py` (backend, 21).

28 faults were written before the test files were opened. The two files together saw all 28. Two of them change what a backend function does, and were seen by the frontend file only (`b17`, `f09`). Reading the tests then led to two further faults, and no test sees either (`g01`, `g02`).

The tests pass on the library at the seeds they have and at four other sets of seeds. All 28 faults were run at two of those sets, and the same files saw them each time.

## 1. The faults

Each was planted in a copy of the package of its own, and was checked to change a result or a refusal on a valid input, against the unchanged package. That the copy is what gets imported was checked. "Cannot": the fault is in frontend code, which the backend file does not call.

| Fault | What | Where | Frontend file | Backend file |
|---|---|---|---|---|
| `f01` | the up core is not masked | `tangent_entries_transpose` | yes | cannot |
| `f02` | the right boundary leg is not masked | `ufv_apply_frame_masks` | yes | cannot (called by the frontend only) |
| `f03` | a negative index is counted from the stored width, not from the mode size | `tangent_entries_transpose` | yes | cannot |
| `f04` | with `masks=None`, the mode sizes are not masked either | `tangent_apply_transpose` | yes | cannot |
| `f05` | the down mask of the first stack element is used for all | `tangent_probe_transpose` | yes | cannot |
| `f06` | the mode sizes of `c` are not compared with the frame's | `tangent_probe_transpose` | yes | cannot |
| `f07` | `sum_over_samples=False` gives the stack `K + W + C` | `tangent_apply_transpose` | yes | cannot |
| `f08` | of the `plain` part of a message only the first Taylor coefficient is read | `tangent_apply_transpose` | yes | cannot |
| `f09` | an index out of range, on either side, is not refused | `uniform_index` | yes | **no** |
| `f10` | a frame with an edge of rank 0 is refused | `tangent_apply_transpose` | yes | cannot |
| `f11` | the two closing vectors exchanged | `tangent_probe_transpose` | yes | cannot |
| `b01` | only the first jet axis of `c` is flipped | `jets._flipped` | yes | yes |
| `b02` | of samples that share a coordinate, one is kept instead of the sum | `V_scatter_step` | yes | yes |
| `b03` | closing vectors given for each sample: the first sample's is used for all | `_boundary_vector` | yes | yes |
| `b04` | with `sum_over_samples=False`, an open leg is read at slot 0 and not summed | `_legs_out` | yes | yes |
| `b05` | the `tilde` part of a message from the right is not read | `utv_probe_transpose` | yes | yes |
| `b06` | one of the three terms of `H` is lost with `sum_over_samples=False` (probe) | `H_tilde_step` | yes | yes |
| `b07` | with one mode, `c` is ignored | `_run` | yes | yes |
| `b08` | wrong Taylor coefficients where the vectors store fewer than are returned (probe) | `eta_tilde_top_step` | yes | yes |
| `b09` | the elements of `K` are permuted when `K` has two axes | `utv_entries_transpose` | yes | yes |
| `b10` | the samples are permuted when `W` has two axes and is kept (entries) | `V_scatter_step` | yes | yes |
| `b11` | the term of `V` with `c` at its own mode is lost when `C` has two axes (probe) | `V_tilde_step` | yes | yes |
| `b12` | closing vectors given for each element of `C`: the first is used for all | `_boundary_vector` | yes | yes |
| `b13` | an index of booleans is read as 0 and 1 | both `..._entries_transpose` | yes | yes |
| `b14` | an open left leg of a `c` is taken from a wrong axis when there is a stack `C` (probe) | `_legs_in` | yes | yes |
| `b15` | a `tilde` part with a stack `K`: its first element is used for all | `_message_part` | yes | yes |
| `b16` | the last instead of the first coefficients are read where the vectors store more than are returned | `xi_step` | yes | yes |
| `b17` | a closing vector on the left is ignored with `sum_over_samples=False` | `utv_apply_transpose` | yes, one case | **no** |
| `g01` | a message at one end, the other leg open: the message is dropped but for slot 0 of the open leg | `_message_part` | **no** | **no** |
| `g02` | with one mode, the `tilde` part of a message is not read | `_message_part` | **no** | **no** |

### Not seen by any test

Below, `<g, v>` is the pairing with a random `v` for the first three samples (`sum_over_samples=False`), and "right" is `c * J v` from the dense definitions, which the unchanged library reproduces. All frames are plain supercores with `rL = 2`, `rR = 5`, `nD = 2`, `nU = 3`, `N = 4`.

**`g01`, a message at one end and an open leg at the other.**

```python
f, ww = frame(3), r((3, 6, 4))                          # three modes, 6 samples; r draws standard normal numbers
a, c = r((6, 2)), r((6, 5))
g = utv_apply_transpose(f, ww, c, sum_over_samples=False, incoming_left=BoundaryMessage(a), incoming_right='open')
# <g, v>, faulty: [-7.44, 272.96, 24.84]      right: [-55.30, 257.55, 63.36]
```

**`g02`, a message to a piece of one mode.** A chain of two modes, cut in two; `v` moves the second mode only.

```python
f, ww, c = frame(2), r((2, 6, 4)), r((2, 6, 4))
args = ('probe', tuple(list(S) for S in f), list(ww))
m = BoundaryMessage(sampling_definitions.mu(*args, 1), tilde=sampling_definitions.mu_tilde(*args, 1, w_tilde=list(c)))
g = utv_probe_transpose(tuple(S[1:] for S in f), ww[1:], c[1:], sum_over_samples=False, incoming_left=m)
# <g, v>, faulty: [-5.38, 7.11, 15.89]        right: [-12.28, -7.07, 15.08]
```

### Seen by the frontend file only

`f02` is in a backend function too, but not in one that these backend functions call.

**`f09`, an index below `-N`.** The backend file tries `index + N`, where numpy itself raises once the check is gone. Below `-N` the index is wrapped once and then read from the end of the array.

```python
index = np.zeros((3, 3), int); index[1, 2] = -5         # N = 4
utv_entries_transpose(f, index, np.ones(3))
# faulty: the covector of index -1, with no error.   Right, and what the library does: IndexError
```

**`b17`, a closing vector with the samples kept.** The backend file gives `sum_over_samples=False` with `'ones'`, with both legs open, and with messages, and never with a vector. The frontend file sees it through one case, the left vectors beside an open right leg in `test_open_legs`.

```python
f, ww, c, a = frame(3), r((3, 6, 4)), r(6), r(2)
g = utv_apply_transpose(f, ww, c, sum_over_samples=False, incoming_left=a)
# <g, v>, faulty: [66.42, -457.52, -1.70]     right: [31.87, -741.03, -5.64]
```

## 2. The reading

`E`, `A`, `P`: entries, apply, probe. A row stands for one test in each class named. `S` is the sampling function, `J v = S(tensor of v)`, and `<J^T c, v> = <c, J v>` is claimed for one random `v` at each element of `C`.

| Test | Claim, in one line | Marks |
|---|---|---|
| **Frontend** | | |
| `test_definition` (E, A, P) | `<J^T c, v> = <c, J v>` for each element of `K + C`; stacks of none, one and two axes, no samples, one mode, rank 0 | F1, H1 |
| `test_jets` (A, P) | the same with `F + W + K + C`, in one and two variables, with fewer and more stored coefficients | F1, H1 |
| `test_each_sample` (E, A, P) | the same without the sum over `W` | F1, H1 |
| `test_negative_coordinates_...` (E) | index `i - N_i` gives the covector of index `i` | F1, H1 |
| `test_boundary_vectors` (E, A, P) | `J` is of the tensor with each leg closed with a vector, `(r,)` or `W + C + (r,)` | F1, H1 |
| `test_open_legs` (E, A), `test_open_left_leg` (P) | `c` has an axis for each open leg, summed over its real slots, with and without the sum over `W` | F1, H1 |
| `test_messages` (E, A, P) | `J^T c` of the middle piece, given the messages, is that of the whole chain at those modes | F1, H1, H2, P2 |
| `test_empty_message` (E, A) | a message with no `plain` part closes the leg with zero | F1, H1 |
| `test_message_without_some_parts` (P) | a part that is absent is zero | F1, H1 |
| `test_without_masks_every_slot_is_real` (E, A, P) | `masks=None` is the masks with every slot real, within the mode sizes | F1, H1 |
| `test_refuses_an_open_right_leg` (P) | `incoming_right='open'` is a `TypeError`: a limitation, called one | |
| `test_refuses_a_coordinate_out_of_range` (E) | `IndexError` unless `-N_i <= i < N_i`, in each mode | |
| `test_refuses_what_does_not_fit` (E, A, P) | 21, 23 and 26 misfits each raise, and name the argument | S1, I1 |
| **Backend** | | |
| `test_definition` (E, A, P) | as the frontend's, on arrays without padding | H3 |
| `test_jets` (A, P) | as the frontend's | H3 |
| `test_each_sample` (E, A, P) | as the frontend's, once with both legs open | H3 |
| `test_negative_coordinates_...` (E) | index `i - N` gives the covector of index `i` | H3 |
| `test_boundary_legs` (E, A, P) | each leg closed with a vector, in both forms, or open: left, right, both | H3 |
| `test_messages` (E, A, P) | as the frontend's | H3, H4, P2 |
| `test_empty_message` (E, A) | as the frontend's | H3 |
| `test_message_without_some_parts` (P) | as the frontend's | H3 |
| `test_refuses_what_does_not_fit` (E, A, P) | 28, 29 and 32 misfits each raise, and name the argument | S1, I1 |

P1 applies to every test that pairs with `v`, in both files.

### The marks

**Several claims (1 mark, 6 tests)**

- **S1.** Each refusal test checks `c`, the sample, the options, the masks or the frame, and the closing vectors in one method, 21 to 32 rows. A line can say it, and the `subTest` names say which row fails.

**A claim that a correct implementation could fail (1 mark)**

- **F1.** `assert_pairs` of the frontend file has `assert g.frame is frame`. A covector that comes back at an equal frame whose padding was cleaned is the same covector, and it fails: 117 failures on such a variant. This asserts identity of an object, and through it something about padding. The real slots of the four supercores compared would say what is meant. On the other allowed variant tried (junk of size 7e3 in the padding of the result, and every number moved by about 1e-14 of itself) the file passes.

**An input that cannot show its mistake (1 mark, a row in 6 tests)**

- **I1.** `'c with a leg that is closed'` cannot fail on its own. The last axis of that `c` is 5, and it stands where `C = (2,)` is expected, so it is refused as `'c of another stack'` is. Where the leg is as wide as `C`, the same `c` is accepted, and the axis is read as `K`: with `C = (5,)` and `rL = 5`, a `c` of shape `(3, 5, 5)` gives a covector of stack `(5, 5)`. That is right, since nothing tells the two apart. So the row claims a refusal that holds only for these sizes.

**An identity that the tests prove for themselves (2 marks, both hold)**

- **P1. One random `v` is enough.** `<g, v> - <c, J v>` is linear in `v`, so if it is not zero it vanishes on a hyperplane only. `v` has no stack `K`, and each element of `K` and `W` is paired with it alone, so the argument holds for each. In floating point an error is seen when it is above 1e-9 of the largest value in the whole stack, not of its own element's.
- **P2. The chain cut in three.** With `v` zero at the outer modes, every term has `D` and `L` cores to the left of the piece and `D` and `R` cores to its right, so the outer sides enter as fixed vectors in those bases. For `probe`, `c` stands at one mode at a time, so a term has a `tilde` on one side at most, with the `plain` part on the other. It holds, and the messages come from the dense definitions.

The remark in `random_index` holds too: 8 samples in a mode of size 6 or less must share a coordinate.

**A helper to study (4 marks)**

- **H1, H3.** `pair_with_derivative` with `dense_arguments`, one pair in each file. Nearly every test stands on them. The frontend's has the removal of padding, the compression of open legs, and a reshape to `f, w, k, e` in one loop. It took several readings to see that `K` is on `c` and not on `J v`.
- **H2, H4.** `cut_in_three` with `assert_middle_of_the_whole`, one pair in each file. The docstring gives the argument, and is needed.

**A claim made twice (0 marks).** The two files repeat each other's cases, as the guidance asks.

**A claim expected and not found (5 marks)**

- **N1.** A message at one end with the other leg open, or closed with a vector (`g01`). In every test with messages, both ends have one. The mixed call is what the end piece of a cut chain makes.
- **N2.** A message to a piece of one mode (`g02`). The piece always has two.
- **N3.** At the backend, a closing vector with `sum_over_samples=False` (`b17`).
- **N4.** At the backend, an index below `-N` is refused (`f09`).
- **N5.** At the frontend, something else in place of the frame: the point `p` for `p.frame`, a tangent, a T3, or the masks of a T3 for the frame's. The docstring warns of the last. The library refuses all four with a `TypeError` that names the argument.

### Lines

Not counting blank lines, the header and the imports; tables of inputs are counted with the helpers.

| File | Helpers and tables | Tests |
|---|---|---|
| frontend | 160 | 300 |
| backend | 141 | 220 |
