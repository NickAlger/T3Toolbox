# `entries` and `sum` of a T3

`tests/uniform/test_entries_sum.py` (13 tests) and `tests/uniform/test_backend_entries_sum.py` (11 tests); about 1.6 s together, most of it imports. All pass, also at six other seeds. The mode that checks signatures against what tests pass has no finding.

The expected value is the dense tensor of `_uniform_reference`, indexed or summed by numpy.

## Findings

No function computed a wrong value. Four points of documentation or wording:

1. **An open leg at slots that are not real: two pages disagree.** `docs/boundary_legs.md` ("The uniform layer") says that sampling with an open leg "keeps the axis of length `r`, zero at a slot that is not real". `docs/contributor/test_guidelines.md` says that nothing is promised about returned padding. The tests read the real slots only. Which one holds is for the maintainer. The `Spec` of the return, `[(r,) if left_open]`, does not say which slots of that axis are real.
2. **A message takes no single vector for all samples.** The table in `docs/boundary_legs.md` gives one shape for "a closing vector; a part of a message": `(r,)` or `stack_shape + (r,)`, "in sampling also one per sample". For a part of a message `(r,)` is refused, as the comment on `BoundaryMessage.plain` (`F+W+C+(r,)`) implies:

   ```python
   ut3.entries(x, index, masks, np.ones(x.r))                      # works
   ut3.entries(x, index, masks, BoundaryMessage(np.ones(x.r)))     # ValueError: incoming_left.plain has shape (5,), where this call needs (4, 2, 3, 5)
   ```

   And a closing vector of shape `C + (r,)`, which `to_dense` takes, is refused by sampling when there are sample axes. The signature says so; the table reads as if it were allowed.
3. **The module docstring of `ut3_sampling`** says that every function there that calls the engine takes `incoming_left=` and `incoming_right=`. `ut3_full_sum` calls it and takes neither.
4. **Some refusals name the engine, not the function called.** A coordinate out of range, and a closing vector of another width, raise from `ut3.entries` with a message that begins `sampling_variables:`. The other refusals begin `entries:`.

## Results that stand only in the tests

None.

## What the older tests check and these do not

| Older test | Left out | Why |
|---|---|---|
| `TestTheIndex` | the engine's variable `xi`, the ragged layer | not these functions. Its wrong numbers of rows (1 and `d + 1`) were added here |
| `TestAgainstTheDenseReference` | all of it | `f`, `g` and norms of the probe kind |
| `TestTheSamplingFunctions` | `d = 2`, `uniform_index` alone, derivatives | `d` is 1 and 3 here; the wrapping by real mode sizes is tested through `ut3.entries`; the rest is other families |
| `TestValues` | outgoing messages, tangents | other functions |
| `TestALegIsAsWideAsThePadding` | equal bits after a change of junk; the ragged function on the T3 cut out | bits are not asserted; the junk is in the padding of the cores, a closing vector has ordinary numbers in every slot, and the value is compared with the dense tensor |
| `TestSamplingOnGappyLegs` | a sum of T3s as the input | every input here has gaps in its legs |
| `TestSampling` (`test_ut3.py`) | that an open leg is exactly zero where not real | padding; see finding 1 |

## Planted faults

`ut3.entries`:

| Change | Tests | Answer |
|---|---|---|
| `forget:masks`, `ignore:incoming_left`, `ignore:incoming_right` | red | seen |
| `ignore:compiled` | green, 0 calls changed | left at its default, as asked |
| `force:compiled=False` | green, 60 calls changed | it changes nothing on numpy arrays, by its definition |
| `nudge` | green | as wanted |
| `junk` | green | nothing to change |

`ut3.sum`: `forget:masks` red; `nudge` green; `junk` nothing to change.

`ut3_entries`: `ignore:incoming_left` and `ignore:incoming_right` red; `ignore:compiled` (0 calls) and `force:compiled=False` (57 calls) green, as above; `nudge` green; `junk` nothing to change.

`ut3_full_sum`: nothing to plant; `nudge` green; `junk` nothing to change.

## The guidance page and the reference module

- The script's `junk` does not reach these functions: they return an array, and the padding of an open leg is in it without masks.
- `sampling_definitions` was not needed. It takes ragged cores without a stack, and for these two functions the definition is an index into the dense tensor.
- A test of open legs over a stack needs a loop over elements, since `dense` has no open legs. Here it is in one small helper, `at_slots`; if other sampling families write the same one, it belongs in the reference module.

## After the check

The check is `entries_sum_check.md`. 31 faults, 6 of them seen by neither file. I planted those six again after the revision: all six are seen.

| Item | What was done |
|---|---|
| Faults 4, 5; G1: a vector or a message for each sample while the other leg is open | `test_open_legs` closes the other leg with one vector, with one for each, and with a message |
| Fault 6; G3: one mode with a closing vector or an open leg | the tests of vectors and of open legs run over three cases, one of them with one mode |
| G6: `C + (r,)` for an index `(d,)`, `W + (r,)` without a stack | the other two of these cases |
| Fault 3; D, G2: all modes of one size below the width | the input `'one mode'` has `N=6`, so it no longer depends on the draw |
| Fault 2; G4: no samples | a test in each file |
| Fault 1; G5: the caller's index overwritten | one line in each test of negative coordinates, where alone it can happen |
| G8: a message without a plain part | one line in each test of messages: the entries are zero |
| A: the backend's test of three claims; the frontend's test of open legs | split in three; both files now take `T_ab[i]` once and write each case as an `einsum` |
| B: the words `mode 0` in the message | the tests ask for `IndexError` only |
| E: negative coordinates in the tests of the legs | those draw `0 <= i < N_i` |
| F: messages compared with `entries` itself | compared with the dense tensor |

Not taken:

- **C**, the input `'a mode as wide as the store'`, which can show nothing in `entries`. It is needed for `sum`, and the two share one table; a table for each would be longer.
- **G7**, refusals of masks that do not fit and of ragged cores. Every function with these arguments has the same refusal from the same check, so it is one table for all of them and not a test in each family.
- **H**, the imports. The frontend's signature uses `BoundaryMessage`, and only the backend has it; `UT3Supercores` is what the reference module takes.
- **`modes_first` in both files.** Two lines, and the only place for a shared one is the reference module, which is not mine to change.
