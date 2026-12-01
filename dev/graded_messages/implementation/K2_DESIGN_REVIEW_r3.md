SIGN OFF

# K2 design review, round 3

Reviewer (Claude), 2026-12-01, on `graded-messages` at `6229d101`. I read `K2_DESIGN_RESPONSE_r2.md`, the note's
banner (revision 2), `k2/packing_draft.py` (the changed functions: `_form`, `_given`, `_is_member`, `_read_shape`,
`_read_sizes`, `_require_input_jets` with `name` and `shape=None`, `_require_ragged_sample`, `_check_data`, the
unpackers), `k2/prose_edits.md` (revision 2), and `k2/core_compare.py`.

I rebuilt the prototype from `git archive 6229d101` (`t3toolbox/`, `tests/`) and `k2/proto_edit.py`. The draft in it
is byte for byte the file. I deleted the prototype at the end; nothing is left running.

## What I checked, and the results

| check | current env | floor (`tttt`) |
|---|---|---|
| `k2_packers_dense.py` | 4,916 checks, 0 failed | the same |
| `k2_under_jit.py` | PASS | PASS |
| `k2_rule_table.py --full-checker 'check_{kind}_full_weight'` | 376, PASS | PASS |
| `k2_old_vs_new.py` | 131 same, 8 form, 3 reversed, 3 n/a: PASS (round 2's two differing rows gone) | PASS |
| `k1/reviewer_tools/r10_rule_table.py` | 1,308, PASS | PASS |
| `k2/core_compare.py k2/packing_draft.py` | the body identical; the header differs only in `value`'s annotation | |
| targeted tests on **this** prototype (the nine files of round 2, `-n 2`) | 3 failed, 141 passed, 4,220 subtests: exactly the three planned edits | |
| module doctests of `packing`, `jets`, `common`, `fitting`, `ut3_operations`, `sampling_variables`, `uniform_fitting` | 44 passed | (packing's: pass) |

**R2-1, fixed.** My rows, on both environments:

- The library's own `z` at `W = ()` passes the data checker of its kind: `x.entries(...)` and `x.apply(ww)`, each a
  `numpy.float64`, and `x.probe(ww)`.
- A Python float and an `np.float32` pass as full weights.
- A number where `W = (7,)` is a `ValueError`, by shape.
- A Python float as an input-jet member is a `ValueError` again ("too few axes"), as in the old table.
- An object with a false `.shape` is a `TypeError` in `check_vectors`, in the data checkers (apply `y`, a probe mode)
  and in `pack_vectors`.
- `pack_vectors` with a number member is a `ValueError` ("too few axes for 0 jet axes and the edge"): clear.
- A numpy string scalar is a `TypeError` (D15).

**R2-2 to R2-4:** fixed as described in the response. `affine_jet` refuses a list mode of a direction with a
`TypeError`, and number modes become 0-d.

**What the revision introduced.** Every row I tried agrees with the exception rule: a container is a `TypeError`; a
count, shape, size or dtype is a `ValueError`. The rows:

- `_form` / `_given`: `None` and a generator are refused by `pack_vectors`, `range` by `check_index`, `None` as an
  index by `check_entries_data`, each with the caller's own words and not `form_of`'s.
- The data checkers read the sample through its own checker: a sample of numbers is a `ValueError`; of objects with a
  false `.shape`, a `TypeError` whose message ends "the data are checked against a good sample".
- Zero modes are refused by the unpackers, and an empty `shape` by the checkers.
- Sizes given as `4.0` are a `TypeError` naming `mode_sizes`; uneven `pack_index` members are a `ValueError`.

Each message reads clearly alone. No verdict of the rule tables changed: the table runs above are unchanged.

**The annotation from the maintainer's ruling** is `typ.Union[typ.Sequence[NDArray], NDArray, numbers.Number]`, on
the core's `value` and on `_check_data.value`. Read as the type of what the function takes in a valid call, it is
exact:

- a sequence of arrays (a probe object; a list included, as `Sequence` says);
- one array (apply or entries; a mode-leading probe array through the old checkers until K3; a jax 0-d array);
- a number (apply or entries `y` or full weight at `W = C = ()`).

A number inside a probe sequence reaches the core, but it can never be valid there (a mode needs its edge), so the
core refuses it; that is not a type the function takes.

One nit, no action required: `_is_member` also admits `np.bool_`, which is not a `numbers.Number`, so a numpy bool
full weight is accepted but sits outside the annotation (Python's `bool` is inside it). Either drop `np.bool_` (a
boolean weight is odd), or let it be.

**The earlier-stage test runs.** These were the builder's `test_dispatch` and the wider targeted runs, made on stages
(1) and (2). They are acceptable for a design. Stage (3) adds one annotation, evaluated at definition time: it imports
and runs (my tools, the doctests and the nine-file targeted run were all on stage 3, the current draft). The build's
gate runs `test_dispatch` again on the built tree in any case.

## Verdict

SIGN OFF. No blocking or should-fix finding remains.

## What remains for the build review

The second reviewer takes it. This is my carry-over section "K2" (`K_REVIEWER_CARRYOVER.md`), updated for this
revision:

1. `packing.py` is `k2/packing_draft.py` pasted (a `diff`); the core is verbatim (`k2/core_compare.py` on the built
   file); its docstring is prose §2.4, not the draft's placeholder.
2. My four tools and `r10_rule_table.py`, both environments.
3. The grep of every `:py:` role ending in `pack_vectors` or `unpack_vectors`, relative roles included (note §7 step 6;
   `ut3_operations.py:207`).
4. The suite `-v` tally: only the new tests and the three planned edits differ.
5. `test_dispatch` on the built tree.
6. Sphinx `-W` with the re-export and `RaggedOrPacked`'s docstring.
7. The mutations of note §6.3, including the member test dropped and numbers refused.
8. The floor runs of `tests/test_packing.py` and the edited test files.
9. The handover's `typ.Any` list (eight private ones, each with its reason) and the P19 list (the released names).
