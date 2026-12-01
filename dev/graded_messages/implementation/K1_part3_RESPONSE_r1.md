# K1 part 3, response to review r1

The sixth implementer, 2026-12-01, for part 3's implementer (gone), on the orchestrator's instructions (the two
extensions of finding 1 from the eighth reviewer's first look, and the ruling on the class). Working tree, `k1-wip`
at `e4845f98`; uncommitted.

## Finding 1 (should fix): the block weight at `order = ()` was the caller's own table, integer kept — **accepted, fixed**

- **Code** (`t3toolbox/backend/jets.py`): a private `_taylor_block_weight(block_weight, order, lead, xnp)`, after
  `_taylor_weight`: the table copied in its floating precision (`_lowest_precision_dtype`, the default float for an
  integer table: `xnp.result_type(float)`, so on jax with x64 off float32), by `xnp.array(..., dtype=...)` (a copy on
  numpy and on jax), then `_taylor_weight` on that copy when there are jets. Called by `derivative_block_weight_to_taylor`
  and `_prepare_derivative_data`'s block-weight branch only. `_taylor_weight` and the conversion of `y`
  (`_scale_slots`) are untouched, as ruled. With jets the values and dtypes are those of before (the copy is cast to
  the dtype the factorials were cast to; an integer table times float64 factorials gave float64 before too).
- **Text:** `derivative_block_weight_to_taylor`: "The result is a new array, also with no jets, in the table's floating
  precision (...)". The `prepare_*` texts already said "a new array"; now true.
- **Tests:**
  - `tests/test_jets.py::TestTheDerivativeBlockWeight::test_the_block_weight_returned_is_a_new_floating_array_also_with_no_jets`:
    orders `()` and `(2,)`, tables int64 / float32 / float64, through the converter (probe and apply tables) and both
    `prepare_*`: not the caller's object, no shared memory, the dtype (int64 to float64, the others kept), the values
    (`table * k!`, written out), and the caller's table unchanged after the result is zeroed. 24 subtests.
  - `tests/test_dispatch.py::TestDispatch::test_the_block_weight_at_no_jets_is_a_new_floating_jax_array`: a jax int32
    table at `()` through the three: a jax array, not the caller's object, a floating dtype, the values.
  - The mutant "part 3 as built" (`_taylor_block_weight` replaced by `_taylor_weight`) fails the numpy test (12
    subtests), checked in process.

**The class, as instructed.** Every public function part 3 added, asked what it returns when a weight is `None`, with
no jets, with an input already in the result's dtype, on numpy and jax (`order = ()`, integer and 0-d input, `d = 1`,
`W = ()` read from the code and run where it mattered):

| function | returns its input or a view? | text before | now |
|---|---|---|---|
| `derivative_block_weight_to_taylor` | the table itself at `()` | "in the table's floating precision" | fixed: always a new floating array |
| `prepare_*`, the block weight given | the table itself at `()` | "a new array" | fixed |
| `prepare_*`, no block weight | never (a fresh `k!` table, P3-4) | "a new array" | unchanged |
| `prepare_*`, `y` and `validation` | themselves at `()` (an integer `y` stays integer) | nothing | documented (ruling) |
| `probe_/apply_/entries_data_metric` | `r` itself with no weight, no scale and a floating `r`; an integer `r` is cast (new) | nothing | documented (ruling) |
| the four converters | a view of the jet (the flip) with no weight and a floating jet | nothing | documented (ruling) |

On jax `jnp.asarray` returns the same object for a jax array of the dtype asked, so the aliases are the same; jax
arrays are immutable, so only the block weight's dtype mattered there (fixed). `d = 1` and `W = ()` take no other path.

**The documented aliases** (the orchestrator's ruling: the behaviour stays; the texts say so, in the same words): each
of the seven functions has one sentence, "With nothing to apply (<when>), the result is the input itself or a view of
it; copy before writing into it" (for `prepare_*`: "the data and the validation data returned are the input itself or
a view of it; copy before writing into them"). Tests:
- `tests/test_jets.py::TestDualJet::test_with_nothing_to_apply_the_result_is_a_view_of_the_jet` (the four converters:
  shared memory with no weight, none with a block weight);
- `tests/test_jets.py::TestTheDerivativeBlockWeight::test_with_no_jets_the_data_come_back_as_given` (`y` and the
  validation data themselves at `()`, an integer `y` too; new arrays with jets);
- `tests/test_data_metric.py::TestTheThreeMetrics::test_with_nothing_to_apply_the_result_is_r_itself` (`r` itself
  for probe tuple and packed, apply, entries; new arrays with a scale, a block weight, a full weight, or integer data).

## Finding 2 (minor): the entries kind's messages named jets — **accepted, fixed**

`_read_block_weight` says "at the jet shape ..." only for probe and apply: "the block weight of the entries kind has
exactly the block shape () (a block is all of the data)". `_read_full_weight` for an array with no exact axes (entries,
apply at `()`): "it has their rank, and each axis 1 or their size"; probe one mode: "the jet axes and the edge exact";
probe packed: "the mode axis, the jet axes and the edge exact"; apply with jets: "the jet axes exact". (No test matches
these words; the refusal tests match the exception type and "has shape".)

## Finding 3 (minor): five lines over 120 — **accepted, fixed**

`jets.py:1784` (the `TypeError`'s string re-split). `tests/test_dispatch.py`: the three dict entries of the mixed-input
test wrapped, and the `assertLess` made two statements (`expected = ...`). The other new over-120 lines of
`test_dispatch.py` are rows of its case table, whose layout is the table's (the handover's note). Every other line
over 120 in `jets.py` is in the old one-weight functions, unchanged by part 3.

## Finding 4 (minor): stale test docstrings — **accepted for `test_jets.py`; `test_data_metric.py:244` left**

`tests/test_jets.py`'s module docstring: item 1 describes the four converters; a new item 3 names
`TestTheDerivativeBlockWeight`; the items after it renumbered. `test_data_metric.py:244` ("M2 part 3 routed
``jet_to_dual_jet`` through ``data_metric``") reads as history of why the reference is written out there: left, as
offered.

## Finding 5 (minor): two B-NOREASON — **accepted: reason line added; the sites are right**

The two sites (`tests/test_engine_data_space.py:597`, `:599`) are the "packed `y` alone" case (ruling 50), whose
`block_weight=block` is the same random table as the case beside it. `k1/full_weight_reasons_part3.tsv` (new) gives its
reason; `k1/diff_audit.py a6167bdb --part 3 --reasons k1/full_weight_reasons_part3.tsv` now reports `B-REASON 2`, and
`FAIL (4)` only for the four BTW-UNPAIRED the review read as paired in substance (`k1/part3_audit.txt`).

## Observation 6 — not part 3's (K3 or K7), no change.

## What I ran

- `tests/test_jets.py`, `tests/test_data_metric.py` (`-n 2`): 62 passed, 782 subtests.
- `tests/test_dispatch.py -k` the new test and the mixed-input test (with two others): 3 passed, 25 subtests.
- `tests/test_type_laws.py`: 10 passed (it calls the converters).
- `jets.py`'s module doctests: 22 passed.
- The mutant above, in process (no file changed).

Nothing left running.
