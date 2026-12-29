# Tests of a uniform T3 and its masks as objects

Files: `tests/uniform/test_t3_objects.py` (20 tests) and `tests/uniform/test_backend_t3_objects.py` (16 tests, one an expected failure). About 2 s together.
They were also run at six other seeds, and once in the mode that checks signatures (no findings).

## Findings about the library

**1. `ut3_require_same_slots` fails on two legs of width 0** (a small bug; expected failure `test_legs_that_store_no_slot`). No slot is real in either, so they
fit. The function calls `reshape(-1, r)` with `r = 0`, and numpy cannot infer the `-1`:

    empty = np.zeros((2, 0), dtype=bool)
    ut3_require_same_slots(empty, empty, 'a', 'b', 'who')    # ValueError: cannot reshape array of size 0 into shape (0)

`UT3Masks` and `UT3Supercores` accept a width of 0. `ut3.zeros` stores at least one slot even for rank 0, so only
objects made by hand get here. For those `ut3.to_dense` works, and `ut3.inner(x, x, m, m, left_boundary='open')` fails with the same numpy error.

**2. `ut3_make_masks` takes a negative rank and makes it rank 0.** No test asserts either behaviour. `ut3.randn` refuses a negative rank ("at least 0").

    ut3_make_masks([2, -1, 3], [1, 2, 3, 1], n=3, r=4)       # no error; the second Tucker edge has no real slot

**3. The module docstring of `ut3_masking.py` is stale.** It says that masks are "ALWAYS host numpy (`np`, never `xnp`)" and "do not 'fix' that". The
docstrings of `ut3_make_masks`, `ut3_apply_masks` and `UT3Masks`, and the code, allow masks on jax, traced ones too. The docstring of `ut3_make_masks` also
calls `shape` "part of the T3, in `.data` slot 2", which is the old bundled class. The project guide agrees
with the code: masks on the host or on jax.

**4. Two errors do not name their function.** A padded width that is too small in `ut3_make_masks` ("padded size n=2 is too small: this object needs n >= 3.")
and a boundary vector of the wrong width in `ut3_boundary_vector` ("the left boundary vector has shape ..."). The tests ask for the width's name and for the
side, which are there.

**5. `ut3_boundary_vector` does not check `side`.** With `side='middle'` it computes as usual; the word is used only in an error. The function is internal.

**6. `ut3_boundary_vector('ones', ...)` does not follow `like` to jax** (noticed by the checker). With `like` on jax it returns a numpy array, and with a vector
as the boundary a jax one. The docstring says that numpy or jax is inferred from `like` and the array. No test covers it.

Not determined: whether a T3 of no modes is meant to be allowed. `UT3Supercores` with `d = 0` and `shape = ()` is accepted. No test asserts it.

## Results that stand only in the tests

None. Every expected value is the definition, entry by entry or by counting.

## What the older tests check that these do not

| Older test | Why not here |
|---|---|
| `TestRefusals.test_printed_masks` | The printed form of `UT3Masks` is not in this family's list, so nothing here replaces that test. **The new tests have no test of either `repr` from this family.** |
| `TestRefusals.test_masks_left_out` | A law over all functions, better as one table. Here only `apply_masks` and `data_size`, each by a call without masks |
| `TestRefusals.test_what_a_message_names_exists` | That `==` names `ut3.allclose` and `ut3.corewise_equal` is tested. That the names exist is seen by the tests of those functions |
| `test_apply_masks_preserves_tensor` | Follows from the stronger claim tested here: every real entry stays |
| `TestPropertiesKept`, `apply_masks` keeps orthogonality | Follows from the same claim, since orthogonality is read from the real entries |
| `test_padding_is_dont_care` (of `to_dense`), `TestTheMethodsMask` (sampling, `sum`, `unscale_modes`), the rest of `TestRefusals`, `TestPropertiesKept`, `TestParts` and `TestStructuralGuards` | About functions of other families |
| `test_to_numpy_and_copy`, by `np.shares_memory` | Tested by what it is for: writing to one object leaves the other |
| `TestDirectSum`, that the refusal of `x + y` mentions `squash_tails` | Wording. The tests ask for `direct_sum` |

Added after reading them: `x != x` is `False`, and `None` in place of an array.

Also left out: that `ut3_boundary_vector` follows `like` to jax, and masks on jax in `ut3_apply_masks` and `ut3_make_masks`. These belong to the table of
functions under jax.

## The fault script

| Function | Fault | Result |
|---|---|---|
| `apply_masks` | `forget:masks` | red, seen |
| `data_size` | `forget:masks` | red, seen |
| `ut3_make_masks` | none that the script can plant | |
| `ut3_apply_masks` | `forget:masks` | red, seen |
| `ut3_boundary_vector` | none that the script can plant | |
| `ut3_require_same_slots` | `ignore:hint` | red, seen |

The allowed changes `nudge` and `junk` stay green for all six, or have nothing to change. In particular `junk` never applied, `apply_masks` included: it
returns no masks beside its arrays. No line needed a new test.

The table says little here: for two of the six functions no fault was planted, and a dropped check is not one the script can plant.

The script was run again after the revision below, with the same results.

## After the check (`t3_objects_check.md`)

All six faults that no test saw, or that one saw by accident, are now seen. Each was planted again: h12, h07 and e16 in the test process, a06, d07 and a08 in a
copy of the library.

| Fault or mark | Change |
|---|---|
| a06, the largest mode as wide as the axis | One more input in both `test_definition`s, `N=6` for modes `(4, 5, 6)` |
| h12, `r` as the largest rank | In `test_sizes_and_ranks` no rank reaches its width |
| h07, equality by ranks | `test_unequal_masks` moves the real slots of one edge and keeps the rank, where it flipped one entry |
| d07, a leg without a real slot | One more pair in `test_refuses_other_slots`, whose pairs are now all tried in both orders |
| e16, `0 + x` | `sum([x])` beside `sum([x, y])` |
| a08, `K` and `C` of equal sizes | One more pair, `(2,)` and `(2,)`. It is contrived, but costs a few characters |
| free: the order of the names in two messages | The names are asked for one by one |
| free: `direct_sum` in the refusal of `x + 1` | A test of its own, which asks for a `TypeError` only |
| free: `shape` as Python integers | That test is gone. What the integers are for is tested: `size` is exact for a huge tensor whose mode sizes are given as numpy's integers |
| several: `contains_jax` | A test of its own |
| twice: `refuses_masks_that_do_not_fit` | One table with a row for each function; the helper `misfits` is gone |
| `jax_available` from the backend | The skip asks Python whether jax is installed |

Not taken:

- The definition of the masking is tested in both files, on nearly the same inputs. The guidance page asks for a test in each layer.
- `test_equality_is_refused` keeps its three parts (the refusal, `x == x`, no hash): together they are what the class says about equality.
- `test_refuses_other_slots` keeps the message beside the refusal, and both `test_definition`s of the masking keep the line that the input is not changed.
  Each is read off the same call.
- `('no TT mask', (mn, None))` still allows either error: `None` is refused, and which of the two errors it is says nothing.

## The guidance page and the reference module

- `RTOL` and the `dtype` argument in `tests/_uniform_reference.py` still speak of single precision, which the page now excludes from tests.
- `to_jax` gives single precision unless jax is set otherwise, so the small jax tests compare at the reference module's looser tolerance for that.
  They assert no dtype.
- The page gives no place for a claim about Python objects (frozen, hash, copies). They are tested here as what the class promises.
