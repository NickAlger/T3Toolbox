# A check of the tests of `entries_`, `apply_` and `probe_corewise_hessian`

30 faults were planted, before the tests were opened. The tests saw 27. The three no test saw are small gaps, listed below. On the unchanged tree both files pass,
also at two other sets of seeds, and with the tolerance tightened from 1e-9 to 1e-12. No wrong value of the library was found, also in the places no test looks.

The planter, the demonstrations and the logs are in `/media/nick/Expansion/t3toolbox_work/scratch/h93_check/_tools` (`plant.py`, `demo.py`, `unseen.py`, `gaps.py`).

## 1. The faults

Each was first shown to change a result, or a refusal, on a valid input, and the copy was checked to be the package imported. "Seen" gives the tests that failed.
"Frontend only": the fault is in frontend code, which the backend file does not run.

| Fault | Where | Frontend file | Backend file |
|---|---|---|---|
| `dG` of `v` not masked, `dB` masked | `probe_corewise_hessian` | seen (6 tests) | frontend only |
| `v` masked with the masks of the first T3 of the stack | `entries_corewise_hessian` | seen (5) | frontend only |
| the right leg of `x` not masked | `apply_corewise_hessian` | seen (6) | frontend only |
| `masks=None`: `v` not cut to the mode sizes | `probe_corewise_hessian` | seen (without_masks) | frontend only |
| a negative index counts from the width `N`, not from `N_i` | `entries_corewise_hessian` | seen (7) | frontend only |
| the result is a vector, not a covector | `apply_corewise_hessian` | seen (definition) | frontend only |
| the argument check dropped: `ww` of other mode sizes accepted | `apply_corewise_hessian` | seen (refuses) | frontend only |
| the argument check dropped: `v` of other mode sizes accepted | `entries_corewise_hessian` | seen (refuses) | frontend only |
| an edge of rank 0 refused | `probe_corewise_hessian` | seen (definition) | frontend only |
| `sum_over_samples=False`: `W` behind `K` | `entries_corewise_hessian` | seen (one_for_each_sample) | frontend only |
| **the range of an index checked in the first mode only** | `uniform_index` | **not seen** | **not seen** |
| the two boundary vectors exchanged | `ut3_apply_corewise_hessian` | seen (2) | seen (2) |
| two axes of `K` exchanged | `ut3_probe_corewise_hessian` | seen (definition) | seen (definition) |
| two axes of `W` exchanged where `W` is kept | `ut3_apply_corewise_hessian` | seen (one_for_each_sample) | seen (one_for_each_sample) |
| a boundary vector for each T3: the first used for all | `ut3_entries_corewise_hessian` | seen (3) | seen (2) |
| a boundary vector for each sample: the first used for all | `ut3_probe_corewise_hessian` | seen (3) | seen (2) |
| `c` of the first T3 used for all | `ut3_probe_corewise_hessian` | seen (6) | seen (5) |
| the `dot` part of a right message dropped | `ut3_apply_corewise_hessian` | seen (messages, refuses) | seen (messages, refuses) |
| the `tilde_dot` part of a left message dropped | `ut3_probe_corewise_hessian` | seen (messages, refuses) | seen (messages, refuses) |
| both legs open: their axes of `c` exchanged | `ut3_entries_corewise_hessian` | seen (2) | seen (2) |
| `c` turned round in place: the caller's array changes | `ut3_apply_corewise_hessian` | seen (5) | seen (4) |
| one mode taken as linear, result zero | `ut3_apply_corewise_hessian` | seen (2) | seen (2) |
| no samples refused | `ut3_apply_corewise_hessian` | seen (definition) | seen (definition) |
| **one sample, `sum_over_samples=False`: an axis of size 1 too many** | `ut3_probe_corewise_hessian` | **not seen** | **not seen** |
| **four modes: the first core's motion does not reach the last core** | `ut3_entries_corewise_hessian` | **not seen** | **not seen** |
| one of nine terms lost, only where `W` is kept | `H_tilde_dot_step` | seen (one_for_each_sample) | seen (one_for_each_sample) |
| a repeated index counted once | `V_scatter_step` | seen (5) | seen (3) |
| two jet variables: `c` turned round in the first only | `_flipped_held` | seen (jets, messages) | seen (jets, messages) |
| fewer input jets than the order: the wrong slots read | `eta_tilde_dot_top_step` | seen (jets) | seen (jets) |
| an open leg read at its first slot where `W` is kept | `_legs_out` | seen (one_for_each_sample) | seen (one_for_each_sample) |

### The three that no test saw

**Four modes.** A `T3` of shape `(4, 3, 5, 2)`, three entries, no stack.

    x, m = ref.random_t3(rng, shape=(4, 3, 5, 2)); v = ref.random_corewise_vector(rng, x, m)
    index, c = random_index(rng, x, (3,)), rng.standard_normal(3)
    ut3.entries_corewise_hessian(x, index, c, v, m)      # the last TT block is off by 35, where its largest entry is 63; the others are right

Every whole chain in the tests has one or three modes. The chains cut in three have four, but the function is given the two in the middle. One input of four modes in
`INPUTS` closes it; the definition of one such T3 takes 0.05 s.

**The range of an index.** Shape `(4, 5, 6)`.

    ut3.entries_corewise_hessian(x, np.array([[4], [0], [0]]), np.ones(1), v, m)      # IndexError, as it should be
    ut3.entries_corewise_hessian(x, np.array([[0], [5], [0]]), np.ones(1), v, m)      # returns, reading a column of zeros; right is an IndexError

The one bad index in `misfits` is in mode 0. An index too large in a later mode, and one below `-N_i`, are not tried.

**One sample with `sum_over_samples=False`.** `ww` and `c` with no sample axis.

    ut3.probe_corewise_hessian(x, ww, c, v, m, sum_over_samples=False).stack_shape    # (1,); right is ()

`test_one_for_each_sample` has `W = (2,)` and `(2, 3)`.

### One more, thought of while reading, so not counted

`ut3_apply_corewise_hessian` takes a left message without a `plain` part as zero, though it has a `dot` part (cores beyond the leg that close it with zero, and move). The
message tests of both files pass. `incoming_left=BoundaryMessage(None, dot)` should equal `BoundaryMessage(zeros, dot)`, whose largest entry was 25; the copy returned 0.

## 2. The reading

`z` is what is sampled, `phi = <c, z>`, `H v` the derivative of the gradient of `phi` along `v`. E, A, P: the classes of entries, apply, probe. The marks are explained below.

### `test_corewise_hessian.py` (26 tests)

| Test | In | Its claim | Marks |
|---|---|---|---|
| `test_definition` | E A P | `H v = D^2 phi(x) v` at the real slots, for each `v` in `K` and `x` in `C`; a covector of stack `K + C` | input: rank 0 |
| `test_jets` | A P | the same, `z` the Taylor coefficients to the order given | |
| `test_boundary_vectors` | E A P | the same, a leg closed with a fixed vector, one for all or one for each `W + C` | |
| `test_open_legs` | E A | the same, `<c, z>` summed over the real slots of an open leg too | |
| `test_open_left_leg` | P | the same, the left leg open | wording |
| `test_one_for_each_sample` | E A P | with `W` kept, `(H v)_w` is the `H v` of `c` cut to sample `w` | proves |
| `test_messages` | E A P | `H v` of a middle piece, given its neighbours' messages, is the middle part of `H v` of the whole | proves, helper |
| `test_empty_message` | E A P | a message of zero gives `H v = 0` | proves, expected value |
| `test_without_masks_every_slot_is_real` | E A P | `masks=None`: the definition, on every slot within the mode sizes | wording |
| `test_refuses_what_does_not_fit` | E A P | each of 20 to 27 misfits raises its error and names its argument | several, helper; E: input |

### `test_backend_corewise_hessian.py` (20 tests)

| Test | In | Its claim | Marks |
|---|---|---|---|
| `test_definition` | E A P | the blocks are `D^2 phi v`, for each direction in `K` and T3 in `C` | |
| `test_jets` | A P | the same, with Taylor coefficients | |
| `test_boundary_legs` | E A P | the same, each leg closed with a vector, one or one for each, or open | |
| `test_one_for_each_sample` | E A P | as in the frontend | proves |
| `test_messages` | E A P | as in the frontend | proves, helper |
| `test_empty_message` | E A P | as in the frontend | proves |
| `test_refuses_what_does_not_fit` | E A P | each of 19 to 24 misfits raises its error and names its argument | several, helper, could fail |

### The marks

**Several claims (6).** The six `test_refuses_what_does_not_fit`. Each is a table with one row for each misfit, and a failure names its row. I would leave them.

**A correct implementation could fail (3).** The three backend refusal tests. `cores=(B, G[:2])` must be refused naming `tt_supercore`; the two supercores disagree, and
naming the other would be as right. The same holds of `cores of another stack`. Asking for `cores` would do. In entries, an index of real numbers must be a `ValueError`; a
`TypeError` would be as good, but which error is raised is part of what the guidelines let a test fix.

**An input that cannot show the mistake (4).**
- Frontend entries refusals: the index out of range is in mode 0 only (the unseen fault above). That row also names nothing (`''`), so any `IndexError` passes.
- The three frontend `test_definition`, input `a bond and a leg of rank 0`: the tensor is zero in both elements of the stack, and so is every expected number (checked at 5
  seeds, all three functions). It can show an exception or junk that leaks in, which is worth having, but not a wrong value. The input `a Tucker edge of rank 0` has an
  ordinary second element (expected values up to 1e4). Giving one element of the first ordinary ranks would do the same for it.

**A bound or identity that the test proves for itself (18; every argument holds).**
- `test_one_for_each_sample` (6): `phi` is linear in `c`, so the sum over the samples with `c` zero but at `w` is the term of `w`. Said in the docstring of `zero_but_at`.
- `test_messages` (6): the middle cores meet the outer ones only through the bond, so the derivative depends on the outer modes only through the four parts. The parts left out
  under `at_rest` and `no_c` are zero, since each is linear in what was set to zero. The helper says what the parts are, and not why this suffices. A line would help.
- `test_empty_message` (6): `z` is linear in what arrives at a leg.
- Related: the reference `Kp` is a difference quotient, exact for polynomials. Both files pass at 1e-12, so the default 1e-9 has room.

**A helper to study (6, three in each file).** `cut_in_three` (39 and 31 lines) is the hardest: four parts, two bonds, two switches, junk in what is not read. It serves
nine cases over the three tests, and with the refusals it is what saw the two dropped parts. `arguments` (19 and 12) needs the reference's conventions: the T3 as a frame `(B, G, G, G)`, `c`
turned round. Its docstring says so. `misfits` (57 and 37) is a long table, read row by row.

**A claim made twice (1).** None within a file. Between the files, `cut_in_three`, `zero_but_at` and the message, sample and refusal tests are nearly the same text. Every fault
in the backend that one file saw, the other saw too. The guidelines ask for a test of each layer, so this is a remark on the cost: about 25 s a file.

**Wording and the expected value (7).**
- `test_open_left_leg`: the docstring says that the right leg may not be open, which is tested in the refusals and not here.
- `test_without_masks_every_slot_is_real` (3): `junk=1.0` differs from the default 1e3, and nothing says why. The writer's report has the reason (finding A: `Kp` loses digits
  when the direction is much larger than the cores). It belongs beside the number.
- Frontend `test_empty_message` (3): the expected zero is `0.0 * v`, the library's own product. Harmless, but the backend's `np.zeros` is plainer.

**Expected and not found (5).** The library was right in each where I tried it.
- A whole chain of more than three modes.
- An index out of range in a later mode, and below `-N_i`.
- `sum_over_samples=False` with one sample, `W = ()`.
- A message without a `plain` part that has others.
- Two options together: a message with `sum_over_samples=False`, and a message at one leg with a vector at the other.

**Noticed, not of the tests.** `BoundaryMessage` is not in `t3toolbox.uniform`, though the signatures there take one, so the frontend file imports it from the backend.

### Helpers against tests

Lines that are not blank, docstrings included; `setUp` and `draw` count as helpers.

| File | Helpers | Tables of inputs | Tests |
|---|---|---|---|
| `test_corewise_hessian.py` | 170 | 24 | 219 |
| `test_backend_corewise_hessian.py` | 129 | 22 | 186 |
