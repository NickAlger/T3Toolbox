NOT YET

# K3 design review, round 1

Reviewer (Claude), 2026-12-01, on `K3_DESIGN_NOTE.md` revision 0, `k3/prose_edits.md` revision 0, `k3/proto_edit.py`,
`k3/red_proto.txt`, `k3/sites_569baaa6.txt`, the two `k3/doc_*_draft.txt`. The tree is `569baaa6`. My own first look,
written before the note: `k3/REVIEWER_PRENOTES.md`; my tools are in `k3/reviewer_tools/`.

**What I ran.** I applied `proto_edit.py` to my own `git archive 569baaa6` copy (`scratchpad/k3_reviewer/proto/`).
- I also made a second copy, `proto_d2/`, from it, with one change: the engine keeps the ragged index as a tuple
  instead of stacking it. That is the design's D2, which the prototype does not do.
- `v2026.5.0` is in `scratchpad/k3_reviewer/v265/`.
- Single files only. One suite run with my witness plugin on `569baaa6`, detached (§4).

**Verdict: NOT YET.** One blocking finding (B1), five should-fix (S1 to S5), eight minor. The design is sound in its
large lines:
- the form is read from the container;
- the batch's readers dispatch on the form;
- `_is_packed` and `pack_batch` keep a packed index until K4 and K5;
- the uniform frontend is touched minimally;
- the 18 `_require_layout` calls;
- the numbers do not move. `k3_values_witness.py` on the prototype in the new form against `569baaa6` in the old
  form gives 134 records and **0 differences, bitwise**. `k3_dense_index.py --api new --jax` passes on the prototype,
  `jit` included.

The blocking finding comes from D2, where the prototype and the design part.

---

## 1. Findings

### B1 (blocking). Without the stack, nothing in the engine or the dense functions enforces one `W`, or an integer dtype that is not bool

**Place.** D2 and §3.4 ("unchanged: the members' agreement in `W` beyond what the gather needs is the checkers'");
§3.1's table ("not the dtype of an index beyond numpy's own gather"). Also §3.3: `dense_entries` becomes
`T[(Ellipsis,) + tuple(index)]`, and `t3_entries_ambient_transpose` builds its one-hots member by member. And §3.6:
the reference one-hots member by member.

**Evidence.**
- **Today one `W` is enforced only by accident.** The engine converts the index with one `xnp.asarray(tuple)`, which
  refuses members of different shapes (numpy 2's "inhomogeneous" `ValueError`). The prototype keeps that because it
  stacks. D2 removes the stack.
- **On `proto_d2`**, an index with members of shapes `(7,), (1,), (7,)` given to `entries.t3_entries`:
  - is **accepted**, and the size-1 member is **broadcast** (numpy's and jax's `einsum` both broadcast a size-1
    labelled axis; checked);
  - `f` with a `y` of 7 is computed;
  - the corewise transpose of the same index refuses, so the forward and its adjoint disagree on what they accept.
- With the shapes in the other order, `(1,), (7,), (7,)`, `W` is read off `index[0]` as `(1,)`, while `t3_entries`
  **returns `z` of shape `(7,)`**.
- This is the arc's first trap (`K_BRIEF.md` §6: a size-1 axis broadcasting where an exact size was meant). It is the
  very hazard the engine's own `_check_stacks` docstring names, which `_check_stacks` checks for every operand but
  the entries index (`sampling_variables.py:1156`, `if setting.kind != 'entries'`).
- **Bools.** `k3_refusals.py --mode k3` on the prototype: the backend faces, the engine, the reference and
  `index_to_one_hot` given a Python-bool member are ACCEPTED. The prototype stacks, so `True` reads as 1. Given bool
  or float array members they raise numpy's `IndexError`, not the rule's `ValueError`. 24 rows in all.
  - With D2's member-by-member `asarray`, `True` stays a bool: `B[..., True]` adds an axis (`(3, 4) -> (3, 4, 1)`).
    `jet_contract` happens to refuse it on `proto_d2`.
  - `dense_entries` as designed (`T[(Ellipsis,) + tuple(index)]`, numpy's own indexing) reads a bool as a mask and
    broadcasts members, silently. It is the dense truth the tests compare with.
- Decision 95(a) records "K3 makes the engine and the dense reference refuse it [a bool]". The note does not.

**What would resolve it.** One reader of a ragged index, K2's `packing._require_index_members`. It checks an integer
dtype that is not bool and one `W` exactly; it reads `member.shape` and `member.dtype`, so it runs on tracers. Call
it:
- in the engine's ragged entry, before `W` is read (with `len(index)` against `d`);
- in `index_to_one_hot` (already planned);
- in `dense_entries`;
- in `t3_entries_ambient_transpose`;
- in the reference's `_setting`.

§3.1's table then says the backend user meets the full rule. Add rows (two shapes, `(1,)` beside `(7,)` in either
order; a Python bool; a bool array; a float) to `TestTheRaggedEngineTakesSequences`, the `dense_entries` test and the
ambient transpose's test. Add the mutant "the engine's member check removed" to §5.3. This answers my prenotes' second
risk and decision 95(a).

### S1 (should fix). The ambient transposes refuse a packed sample with "shape has no mode", a `ValueError`

**Place.** §3.9, "the ambient transposes: `_sample_shape(ww)` and `shape`, as today".

**Evidence.** `_sample_shape(ww)` returns `()` for anything that is not a sequence (`tucker_tensor_train.py:71-74`).
`packing.check_vectors` reads `shape` before the form (`packing.py:531-532`, `_read_shape` first). On the prototype,
`TuckerTensorTrain.probe_ambient_transpose` and `apply_ambient_transpose` given a packed sample, a `PackedVectors`
stand-in or a generator raise `ValueError: shape has no mode (an empty tuple)` (6 rows of `k3_refusals.py`). The rule
owes a `TypeError` naming `unpack_vectors`. These are released entry points. Also, `_sample_shape` of a 0-d member
leaks an `IndexError`.

**Resolve.** Read the form first: in the frontend before `_sample_shape`, or in `check_vectors` (form, then `shape`,
an edit of K2's function in the module K3 already edits). Add one row per ambient transpose.

### S2 (should fix). "The assert statements are unchanged" cannot show that no test was weakened

**Place.** §5.2, D11.

**Evidence.** A conversion can keep every `assert*` line and still test less. Examples:
- a case dropped from a `for idx in (...)` literal;
- `W` shrunk to `()` where the index is built;
- an index built by slicing an array rebuilt with other values;
- a test whose array index now fails earlier, for the form, inside an `assertRaises((TypeError, ValueError))`.

My `k3_conversion_audit.py`, run on a constructed diff, shows the cases an assert-only comparison misses: a dropped
case, a dropped `assertRaisesRegex` regex, a deleted test.

My witness found **green** tests that hand an array index to the ragged layer and expect a refusal:
`test_sampling_entries.py::TestTheIndex::test_a_zero_name_raises` and
`test_sampling_definitions.py::TestStructure::test_what_cannot_be_run_raises`. Both still test their subject on the
prototype, because the named refusal comes first; I read them. But they are not in the red list, so a conversion
driven by the red list would not look at them. The suite-wide count of such nodes is in §4.

**Resolve.** The audit adds three things:
1. per test function: assertions, `subTest`s, literal loop cases, `assertRaises` types and regexes, before and after
   (any decrease listed);
2. every changed line compared under a container normalization (`tuple(`, `np.array(`, `[`/`(`), the rest listed and
   read by hand;
3. the conversion covers every node that sees an array index on the ragged layer, not only the red ones: the
   witness's list, or an equivalent.

The bite is checked by mutants of code K3 does not touch, run on both trees, with the kill sets compared node by node
(`k3_mutants.py`, 6 shared mutants; I will run it at the build). A test that only tested the array form becomes two
rows: the refusal of the array, and the same assertion on `tuple(array)`.

### S3 (should fix). "The same object" is said of a list and of a stacked tensor, where it is false

**Place.** `prose_edits.md` §1, `x.entries`' `index` parameter: "a tuple or a list of `d` integer arrays ... The same
object indexes the dense tensor: `x.entries(idx)` is `x.to_dense()[idx]`." The same claim is in §0 and in the page
lines of §6.

**Evidence** (`k3_dense_index.py`):
- **A list** is numpy's fancy index on axis 0. `x.entries([9, 4, 7])` is one entry; `x.to_dense()[[9, 4, 7]]` has
  shape `(3, 15, 16)`. A list of arrays raises `IndexError` in numpy. And the floor's numpy 1.22 still reads a list
  of sequences as a tuple, with a `FutureWarning`.
- **A stacked tensor:** `x.entries(idx)` is `W + C`, while `x.to_dense()[(Ellipsis,) + idx]` is `C + W`.

**Resolve.** Say it of a tuple and an unstacked tensor: "for a tuple, the same object indexes the dense tensor of an
unstacked `x`". Keep the doctest, which uses `np.nonzero`'s tuple. Word `dense_entries`, `index_to_one_hot` and the
two page lines the same way.

### S4 (should fix; for the orchestrator, O3). A held `c` given as one array on a ragged frame keeps a `ValueError` that names no fix

**Place.** O3 and D8: "the engine's other container refusals (`_check_form` of a held variable ...) keep their
`ValueError` until K5".

**Evidence.** On the prototype, `x.probe_corewise_transpose(ww, packed_c)` and `T3Tangent.probe_transpose(frame, ww,
packed_c)` raise `ValueError: sampling_variables: the held Jp must be a tuple of 3; got ndarray`. A frontend user
reaches it: the frontend has no checker of `c`. In K3 every other form refusal on the ragged path becomes a
`TypeError` naming `unpack_vectors`: the sample, the index, `y`, the full weight, `_check_against_z`. This one would be
the ragged layer's single exception for one more slice, on a path K3 already rewrites.

**Resolve (my recommendation).** K3 takes `_check_form`'s ragged branch (one array where `d` arrays are due:
`TypeError` naming `unpack_vectors`). The uniform branch stays K5's. `frame_form` is not a per-mode container; leave
it. Add a row per transpose.

### S5 (should fix). §3.12's historical claim is wrong, and the table misses three released rows

**Place.** §3.12, "any `t3_*` on a uniform point | ... (2026.5.0 ran it and mirrored)"; also §3.2's "Today".

**Evidence** (`git archive v2026.5.0`, `scratchpad/k3_reviewer/v265/`): `probing.t3_probe(ux.data, ww)`,
`apply.t3_apply(ux.data, ww)` and `entries.t3_entries(ux.data, index)` all raise `ValueError: too many values to unpack
(expected 2)`. The mirroring is this branch's (the engine since P12), not the release's. The carry-over's lesson
applies: check a historical claim at its source.

**Missing rows:**
- `x.probe(packed)`: in 2026.5.0 numpy's broadcast `ValueError`; in K3 a `TypeError`.
- The old call form with a **tuple** entries index: in 2026.5.0 `AttributeError: 'tuple' object has no attribute
  'shape'`; on today's branch a `ValueError`; in K3 it runs.
- The released backend names by name: `tv_entries`, `tv_entries_transpose`, `t3_entries_corewise_*`,
  `t3_entries_ambient_transpose` (which never reaches the engine, so B1's reader is what refuses there).

**Resolve.** Correct the claim. Add the rows; P19's upgrade note draws on this table.

### Minor

- **M1.** §3.1 says "The checkers stay checkers: no backend function calls them (`packing`'s module docstring and
  `test_no_backend_module_calls_a_checker` hold)". D12 says the opposite, and D12 is right. Fix §3.1.
- **M2. The packed-sample messages do not name the fix.** The frontend's refusal of a packed sample is `check_vectors`'
  message ("check before packing, since a packed array has lost the widths"), and the batch's is `check_probe_data`'s.
  Neither names `packing.unpack_vectors` (8 rows of my table). The plan says a refusal names what converts it (§1.1,
  §3.2). Either add the clause to K2's two messages (one line each), or record why not. This is distinct from O1,
  where I agree with "keep".
- **M3 (decision 95(c)).** K3 rewrites `_setting`'s entries branch (`sampling_definitions.py:280-281`). Make it read
  `N_i` as `shape[-1]`, and refuse a frame with a stack (`np.ndim(D[0]) != 2`: a `ValueError` "the reference has no
  `C`: apply it element by element", its documented limit). It is one line and a test row, and it ends `sdef.f`
  returning a wrong shape silently.
- **M4.** The reference's probe and apply sample, `ww = list(sample)` (`:283`), takes a packed array when the widths
  fit. On the prototype a packed sample is refused only by width, with a `ValueError` from `dense_probe`. The plan's K3
  has the reference take the sample as `d` arrays: refuse the array with a `TypeError` there too (§3.6 covers the
  index only).
- **M5. Mutants to add to §5.3:**
  - `take` / `n_measurements` / `_W` reading a packed index the ragged way, the branch swapped. Test it with
    `d >= b` and `len(W) == 1`, where the wrong reading does not crash.
  - `_require_layout` naming the wrong twin: the face test should derive the twin's name as `'u' + face` from
    `__all__`.
  - B1's member check removed.
- **M6.** D3: `take` returns a tuple for an entries index, while a probe sample's list stays a list. Say so in `take`'s
  docstring (canonical out for the index only, and why).
- **M7.** The prose of §5 (to be written before part A is built) should include the exact words of every new refusal:
  - the engine's ragged entry;
  - `_require_layout`;
  - `_check_against_z`'s new `TypeError`;
  - the ambient transposes and the dense functions;
  - B1's reader;
  - S4.

  The tests will pin them. Decision 28's rule (the public texts reviewed before the build) is then met, and the design
  itself need not wait for them.
- **M8.** §2.1's scan counts 214 index calls in the tests; mine counts 484 calls in all, by another method. They agree
  where they overlap: 10 library docstrings plus `dense_entries`' (11 with it, as the note says); the quickstart; the
  example. The run is the list that matters. My witness on four files (`test_sampling_entries`, `test_manifold`,
  `test_least_squares_oracle`, `test_sampling_definitions`) agrees with `red_proto.txt` on every red node there. It
  adds the two green nodes of S2.

## 2. My prenotes against the note

**The six ranked risks.**

| risk | answered |
|---|---|
| 1. the batch's readers on two forms | **Yes, by construction.** §3.8 reads the form from the container in `_w_axes`, `_W` and `take`, so a packed index cannot take the ragged reading. My table's rows on the prototype pass: `take` on a tuple keeps the form, `take` on a packed batch keeps one array, `n_measurements` on ints, lists and arrays. §5.1's test compares the two forms. Only the mutant M5 is missing |
| 2. the engine as a backend user's only check | **No**: B1 |
| 3. the uniform frontend touched | yes, D6, minimal (`check_index(tuple(index), shape)`); K4 replaces it |
| 4. a packed entries batch between K3 and K4 | yes, D4 and D5: kept and not re-checked, as I recommended; K4 deletes `_is_packed` as planned (no work done twice: one line) |
| 5. the tests' conversion | partly: S2 |
| 6. `check_vectors` reads `shape` first | **No**: S1, measured on the prototype |

**The eleven questions.**
1. The engine's checks: B1.
2. Where a uniform object is refused: D1.
3. The batch: D3 and §3.8, with M6.
4. `pack_batch` and `_is_packed`: D4 and D5, agreed.
5. The uniform frontend: D6, agreed.
6. `dense_entries`, the ambient transpose and `index_to_one_hot`: O2 and D7, agreed, with B1's reader.
7. The messages: O1 "keep" agreed; M2 is a separate point.
8. The count: 215 / 11 / 1 / 1 by a run. Accepted; the plan's numbers predate K0 to K2.
9. `TestCheckers`: §5.2, a row-by-row map to `test_packing.py`. Agreed; K2's `k2_old_vs_new.py` is a ready
   cross-check.
10. Bools: B1.
11. A slice member: K2's `ValueError`, through `_require_index_members`; the prototype gives it. Agreed.

**The refusal table on the prototype** (`k3_refusals.py --mode k3`, 294 rows without jax): 250 pass, 43 fail, 1 open.
The 43:
- 3: the old checkers still present (the prototype does not delete them; the design does);
- 24: the engine, faces, `index_to_one_hot` and reference with bool or float members (B1);
- 6: the ambient transposes (S1);
- 8: packed-sample messages without `unpack_vectors` (M2);
- 2: the held `c` (S4).

The one open row, `pack_batch` of a packed index: the design keeps it, and I agree. My twelve open rows from the
prenotes are answered: the slice member gives a `ValueError`, as K2's reader does; `dense_entries` takes the tuple
(O2); a packed index in `pack_batch` is kept (D4); the old form runs.

## 3. On the points for the orchestrator

- **D1, the 18 `_require_layout` calls.** The smallest sound design.
  - The engine cannot know which layer its caller fixes without a new public argument.
  - `frame_form` already exists.
  - **Nothing in the library calls a ragged face on a uniform object**: every library call of a `t3_*`/`tv_*` face is
    in the two ragged frontends (grep), and the suite has one test relying on it (`test_uniform_supercores`, the
    note's fifth red node).
  - 2026.5.0 never ran it (S5).

  Agree.
- **O1:** agree, keep (with M2). **O2:** agree. **O3:** recommend taking the ragged branch now (S4); the rest of O3
  (the uniform side, `frame_form`) to K5. **O4:** agree: two definitional lines that would otherwise be false on K3's
  tree. **O6:** agree.
- **O5:** the design carries out the plan's ruling as meant. One array is refused with a `TypeError` whose message
  names `tuple(index)`. `tuple(np.array([9, 4, 7]))` is `(9, 4, 7)` of numpy integers, which runs; checked through my
  table. The translation keeps the optimizers' old form. The doctest shows the conversion. Nothing guesses by shape.
- **D12:** agree (M1 aside).
- **Decision 95(c):** yes, in K3 (M3): K3 rewrites that line anyway.
- **Parts.** Part A ending red by a list per subtest is checkable: my witness and `red.py` class it by cause. Part A
  is reviewable alone. The evidence of §7.2 is right. I would add `k3_values_witness.py` (0 differences: the bar) and
  `k3_refusals.py --mode k3 --jax` to the reviewer's side, not the build's.

## 4. The suite-wide witness run

Run: `k3_witness.py` over `tests/` on `569baaa6`, at `-n 2`, 34 minutes. Record in
`scratchpad/k3_reviewer/witfull/` (`summary.txt`, `break.txt`).

- **Outcome:** 1,939 passed and 2 failed. The 2 failures are the plugin's own doing: it wraps
  `jets.index_to_one_hot`, so `TestFrontendReach`'s identity check of the re-export fails. Not the tree's.
- **Coverage was partial.** Under xdist the wrappers were lost partway, so the plugin saw only **100 of the 215** red
  nodes. Most likely a module is rebound or reloaded during the run; I did not chase it. So the suite-wide count is
  not better than the implementer's run, and **`red_proto.txt` (215) stands as the list.**
- **Within what it saw, the witness found no ragged-layer break outside the red list.** It flagged 7 nodes beyond it,
  and none is a K3 break:
  - `test_dispatch` `test_jit_uniform*`, `test_optimizers::TestOracleSeam::test_point_data_reads_garbage_padding_as_nothing`
    and `test_block_sums::TestSharedData::test_shared_by_the_stack_and_by_the_samples`: arrays on the uniform layer,
    which are legitimate. My classifier counts every batch array, since the batch has no layer.
  - Two `test_jets.TestCheckers` nodes: the deleted checkers' own tests, which the note's §5.2 deletes and maps.
- **The class of S2** (green nodes that pass an array index to the ragged layer inside an expected refusal): the two
  found on single files, both still testing their subject. The design's conversion should sweep for that class by its
  own run, not by the red list.

## 5. Scratch

`scratchpad/k3_reviewer/`:
- `proto/`: the prototype applied to `git archive 569baaa6`;
- `proto_d2/`: that prototype, keeping the ragged index as a tuple (B1's evidence);
- `v265/`: `v2026.5.0`;
- `refusals_proto.txt`, `wit_proto.json`, `witfull/`: the records of these runs.
