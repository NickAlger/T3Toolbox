# Check of the tests of `entries_`, `apply_`, `probe_corewise_transpose`

The tests: `tests/uniform/test_corewise_transpose.py` ("frontend file", 28 tests) and `tests/uniform/test_backend_corewise_transpose.py` ("backend file", 21 tests).

- 34 faults were chosen before the test files were opened. The tests see 32. The two not seen are one gap, in two layers: a `c` given without the stack of `x`.
- Four more were planted after the reading, to try gaps that the reading suggested. None is seen. They are kept apart below, since they were aimed.
- No claim was found that a correct implementation could fail. Both files pass on the clean tree and at three other seeds (every seed shifted by 100, 200, 300).

## 1. The faults

Each was made in its own copy of the package and changes a result or a refusal on a valid call. "Seen by" names the test methods that fail. `E`, `A`, `P` are the
classes for entries, apply, probe. The frontend file reaches the backend and the engine; the backend file cannot reach a fault in the frontend, marked "not reached".

| Fault | Where | Seen by the frontend file | Seen by the backend file |
|---|---|---|---|
| a01 the masks of stack element 0 are used for all | `entries_corewise_transpose` | E: 5 methods | not reached |
| a02 a negative index counts from the width `N`, not from `N_i` | `entries_` | E `negative_coordinates` | not reached |
| a03 an index past the mode, within the width, is accepted | `entries_` | E `refuses` | not reached |
| a04 a vector is returned in place of a covector | `apply_` | A: 6 methods | not reached |
| a05 the mode sizes of `c` are not compared with those of `x` | `probe_` | P `refuses` | not reached |
| a06 `incoming_left` and `incoming_right` are exchanged | `apply_` | A: 4 methods | not reached |
| a07 the left leg is not masked | `probe_` | P: 7 methods | not reached |
| a08 `masks=None` reads past the mode sizes | `apply_` | A `without_masks` | not reached |
| a09 an edge of rank 0 is read as all real | `apply_` | A `definition` | not reached |
| a10 an open left leg is refused | `probe_` | P `open_left_leg`, `refuses` | not reached |
| a11 of input jets longer than the order, the last are kept | `apply_` | A `jets` | not reached |
| **a12 a `c` without the stack `C` is broadcast over it** | `entries_` | **no** | not reached |
| a13 the masks ignore the second axis of the stack | `apply_` | A: 3 methods | not reached |
| a14 the right leg is not masked | `entries_` | E: 6 methods | not reached |
| a15 the mode sizes of `ww` are not compared with those of `x` | `apply_` | A `refuses` | not reached |
| b01 `sum_over_samples=False` is ignored with jets | `ut3_probe_corewise_transpose` | P `each_sample`, `open_left_leg` | P `each_sample` |
| b02 only the first jet axis of `c` is flipped | `jets._flipped_held` | A, P: `each_sample`, `jets`, `messages` | A, P: the same three |
| b03 `c` is flipped in place: right result, the caller's `c` is changed | `jets._flipped_held` | A, P: 5 methods each | A, P: 4 methods each |
| **b04 a `c` without the stack `C` is broadcast over it** | `ut3_apply_corewise_transpose` | **no**: the frontend refuses such a `c` itself | **no** |
| e01 the two open legs of `c` are exchanged | `_legs_in` | E, A `open_legs` | E, A `boundary_legs`, `each_sample` |
| e02 `K` with a boundary vector per sample | `_placed` | E, A: 3 methods each | E, A: 3 methods each |
| e03 the tilde part of a message is dropped | `_message_part` | P `messages`, `refuses` | P `messages`, `refuses` |
| e04 the higher jets of a message are dropped | `_message_part` | A, P `messages` | A, P `messages` |
| e05 per sample, an open leg is read at slot 0 and not summed | `_legs_out` | E, A `open_legs`; P `open_left_leg` | E, A, P `each_sample` |
| e06 `K` with an open leg | `_legs_in` | E, A `open_legs`; P `open_left_leg` | E, A, P `boundary_legs`, `each_sample` |
| e07 a repeated index counts once | `V_scatter_step` | E: 6 methods | E: 4 methods |
| e08 per sample, two sample axes are taken in the wrong order | `V_top_step` | A `each_sample`, `open_legs` | A `each_sample` |
| e09 per sample, one of the three terms of `dG` is lost | `H_tilde_step` | P `each_sample`, `open_left_leg` | P `each_sample` |
| e10 with one mode, `c` is lost | `_run` | E, A `definition`, `boundary_vectors` | E, A `definition`, `boundary_legs` |
| e11 input jets shorter than the order | `eta_tilde_top_step` | P `jets` | P `jets` |
| e12 vectors per sample, two sample axes: the second is ignored | `_boundary_vector` | E, A, P `boundary_vectors` | E, A, P `boundary_legs` |
| e13 vectors per element: those of stack element 0 are used | `_boundary_vector` | E, A, P: 2 methods each | E, A, P `boundary_legs` |
| e14 two axes of `K` are taken in the wrong order | `H_readout_step` | E, A `definition` | E, A `definition` |
| e15 no samples | `V_scatter_step` | E `definition` | E `definition` |
| *After the reading* | | | |
| **x1 the range of an index is checked in mode 0 only** | `uniform_index` | **no** | no; there numpy itself raises, so nothing is wrong |
| **x2 an index below `-N_i` is accepted** | `uniform_index` | **no** | no; as x1 |
| **x3 the `dot` part of a message is read as its `tilde`** | `_parts_read` | **no** | **no** |
| **x4 per sample, the message of sample 0 is used for all** | `_message_part` | **no** | **no** |

b04 was run twice. My first version compared an array with a string, and then called `.ndim` on a list, so the tests failed on my slips and not on the fault. The
row is for the corrected edit.

### The faults that no test saw

**a12, b04.** `x` has the stack `(2,)`, there are 3 samples, and `c` has shape `(3,)`. The signature asks for `W + K + C = (3, 2)`.

    x, masks = ref.random_t3(rng, stack=(2,))
    ut3.entries_corewise_transpose(x, np.zeros((3, 3), int), np.ones(3), masks)
    # faulty: a covector of stack (2,)      right: ValueError naming c
    ut3_apply_corewise_transpose(x.supercores, np.ones((3, 3, x.N)), np.ones(3))
    # faulty: a pair of arrays              right: ValueError naming c

The refusal tests give `c` without samples (`(2,)`), with fewer samples (`(2, 2)`) and with a stack axis of 1 (`(3, 1)`), and not with the stack axis missing. One more
row in each of the six refusal tests, `np.ones(3)` (for probe a vector per mode, `W + (N,)`), would show it.

**x1, x2.** The modes have sizes `(4, 5, 6)`, stored at the width 8.

    index = np.zeros((3, 3), int); index[1, 0] = 7       # x1, faulty: a covector      right: IndexError, mode 1 has size 5
    index = np.zeros((3, 3), int); index[0, 0] = -5      # x2, faulty: a covector      right: IndexError, mode 0 has size 4

The row "beyond the mode, within the width" gives `index + 7`, which is too large in every mode at once, so a check of one mode refuses it.

**x3.** One sample axis `W = (4,)`, a message with `plain`, `dot` and `tilde` of independent random numbers.

    ut3.probe_corewise_transpose(x, ww, c, masks, incoming_right=BoundaryMessage(plain, dot=dot, tilde=tilde))
    # first real entry of dB[0]:  faulty 3.239981      right 2.776144, the value without the dot part, which the function does not read

`cut_in_three` passes `dot=tilde[i]`. For probe that is the true tilde part, so a function that reads the wrong one gets the right numbers.

**x4.** `W = (4,)`, a message with a `plain` part alone.

    ut3.apply_corewise_transpose(x, ww, c, masks, sum_over_samples=False, incoming_right=BoundaryMessage(plain))
    # sample 3, first real entry of dB[0]:  faulty 0.097411      right -1.702657, by the dense definition with plain as the closing vector

No test gives a message together with `sum_over_samples=False`.

## 2. The reading

In the table, `J` is the derivative of `S` (entries, apply or probe) in the cores, and `<c, z>` the sum of products over all axes. The letters are the marks below.

| Test | Its claim | Marks |
|---|---|---|
| **Frontend file** | | |
| E, A, P `definition` | `(J^T c)[e] = <c, J e>` for each unit motion `e` of a real entry of a core, at each place of `K + C` | |
| A, P `jets` | the same, with `<., .>` over the Taylor coefficients too, for input jets shorter than, as long as and longer than the order | |
| E, A, P `each_sample` | with `sum_over_samples=False`, part `w` is `J^T c_w`, where `c_w` is `c` at sample `w` and zero elsewhere | D |
| E `negative_coordinates...` | `J^T c` at `index - N_i` is `J^T c` at `index` | |
| E, A, P `boundary_vectors` | the definition for `S` closed with `a`, `b`: one vector for all, or one for each place of `W + C` | |
| E, A `open_legs` | the definition where `c` has the open legs as axes, over their real slots; the same for each sample | A |
| P `open_left_leg` | the same with the left leg open | A |
| E, A, P `messages` | for a chain cut in three, `J^T c` of the middle piece with the messages of the outer two is `J^T c` of the whole at the middle cores | C (P only), D |
| E, A `empty_message` | a message with no part closes the leg with 0, so `J^T c = 0` | D |
| P `message_without_some_parts` | a `plain` part alone is a closing vector; a message with no part closes the leg with 0 | A, D |
| E, A, P `without_masks...` | `masks=None`: the definition at the whole supercores, within the mode sizes | |
| P `refuses_an_open_right_leg` | a limitation: `incoming_right='open'` raises `TypeError` | |
| E, A, P `refuses...` | each argument that does not fit raises, and the error names it (19 to 23 rows, each wrong in one respect) | C (E only), G |
| **Backend file** | | |
| E, A, P `definition` | the definition where every slot is real and every mode has the size `N` | |
| A, P `jets` | as in the frontend file | |
| E, A, P `each_sample` | as in the frontend file; one row has both legs open | D |
| E `negative_coordinates...` | `J^T c` at `index - N` is `J^T c` at `index` | |
| E, A, P `boundary_legs` | the definition for each way to treat the two legs: one vector, a vector for each place of `W + C`, open, both open | |
| E, A, P `messages` | as in the frontend file | C (P only), D |
| E, A `empty_message` | as in the frontend file | D |
| P `message_without_some_parts` | as in the frontend file | A, D |
| E, A, P `refuses...` | as in the frontend file, with cores in place of masks | G |

### The marks

**A. Several claims in one test: 5.**
- Frontend `open_legs` (E, A) and `open_left_leg` (P): the summed covector and the covector of each sample.
- `message_without_some_parts` in both files: a message without `tilde`, and one without any part. The docstring joins the two in one sentence, and they read easily.
- The refusal tests have many rows and one claim, and are not counted.

**B. A claim that a correct implementation could fail: 0.** Results are read at the real slots only, numbers to a tolerance, and errors by type and by the argument named.

**C. An input that cannot show the mistake it is there for: 3.**
- P `messages`, in both files (2): `dot=tilde[i]`, see x3. The docstring of `cut_in_three` says that the parts not read hold junk; for probe `dot` holds the true tilde
  part. Junk of its own for `dot` repairs it. For entries and apply the claim is true.
- Frontend E `refuses...` (1): the index is out of range in every mode at once, see x1.

**D. An identity that the test argues for itself: 3, and all hold.**
- *Each sample.* `J^T` is linear in `c`, and what sample `w` contributes reads `c` at `w` only. So `J^T c_w` is the part of sample `w`.
- *The chain cut in three.* Entries and apply: the value is left side, middle, right side, so the middle cores see the outer ones through the two `plain` sides. Probe:
  the values at an outer mode also depend on the middle cores, through that side with `c` in place of a vector, which is `tilde`. No term has a `tilde` on both sides,
  since the pairing is linear in `c`. The expected value is that of the whole chain and uses no message.
- *The empty message.* `S` is linear in what arrives at a leg, so with 0 there both `S` and `J` are 0.

The expected value everywhere is the reference module's `g`, given the flipped `c`. I compared the tests' `definition` with `<c, J e>` for every real entry of every
core, by a central difference of the dense tensor in plain numpy. `S` is linear in each single core entry, so the difference is exact. One T3 for each kind, with
closing vectors, and with jets of order 3 for apply and probe: the largest differences are 1e-15 of 6, 1e-12 of 188 and 5e-14 of 104.

**E. A helper that had to be studied: 4.** `dense_arguments` and `cut_in_three`, in both files.
- `dense_arguments` strips stacks and padding and flips `c`. In the frontend file it has two inner functions, and two conditional expressions, one inside the other, in one line.
- `cut_in_three` needs the argument above. Its docstring gives most of it, but not why no term has a `tilde` on both sides.

**F. A claim made twice: 0** within a file. The two files make the same claims of two functions, as the guidelines ask.

**G. A claim expected and not found: 3.**
- A `c` without the stack axes of `x` is refused (a12, b04): all six refusal tests.
- An index below `-N_i` is refused (x2): the frontend.
- A message together with `sum_over_samples=False` (x4): all three functions, both files.

Smaller, and not counted: masks of a T3 with another number of modes (the library does refuse them), and a message at a chain of one mode. The frontend file imports
`BoundaryMessage` from the backend, since the frontend does not offer it.

### Size and time

| File | Lines of helpers | Lines of tests | Tables of cases | Tests | Time |
|---|---|---|---|---|---|
| frontend | 108 | 280 | 25 | 28 | 15 s |
| backend | 89 | 211 | 23 | 21 | 14 s |

Lines that are not blank, docstrings included; module docstrings and imports are in neither column. No test takes much more than 2 s.

The faults, as edits, are in `/media/nick/Expansion/t3toolbox_work/scratch/m64_check/_tools/plant.py`; the logs are in `_logs` beside it.
