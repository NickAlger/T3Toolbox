SIGN OFF

# K3 part A: review of the texts, round 2

Third K3 reviewer (Claude), 2026-12-01, on `k3-wip` at `d8071d5f`. Read: `K3_partA_TEXTS_RESPONSE_r1.md`,
`k3/prose_edits.md`, `K3_DESIGN_NOTE.md` and `K3_partA_PLAN.md` (all revision 3), `k3/partA_sigs.py`, and decisions
103 and 104.

**The prototype.** I rebuilt it from `git archive HEAD` with `proto_edit.py`, `proto_edit_r1.py` and the revised
`protoA.py`, in `scratchpad/k3_reviewer3/proto3/`.

No blocking or should-fix finding is left. Two minors are to be folded into the build; the first must be settled
before step 3's run is read.

## 1. Round 1's findings against the revision

- **S1, done.** `README.md:74` is in prose §6, and the build's index scan covers `README.md`.
- **S2, done (D23).** The reader runs first and returns the members as arrays.
  - An uneven nested-list member now gets R3's words through `t3_entries`, `tv_entries` and `dense_entries`, and
    D2b's through `sdef.z` (`r3_attack.py`, diffed against round 1's output: those four lines are the only member
    rows that changed).
  - `r2_partA.py --jax`: A-R3 no longer fails. The failures that remain:
    - the prototype's placeholders: A2, A3, K1, and C1's `<d>` (`protoA` still prints "d" where prose C1 says
      `len(shape)`, a build item);
    - the tool's stale regexes for the words M1, M2 and M10 changed: E1, E2, E5, A4;
    - its K2-through-the-batch expectation;
    - the batch's count rows, which are the design.

    The total is 14 because of the stale regexes. The tool needs those four regexes updated before the build
    review.
  - **K2's pins.** Part T's `tests/test_packing.py` on the base library: 40 passed. On `proto3`: 1 failed, the D12
    scan test (`module='fitting.py'`), which is planned. No K2 behaviour or message that `test_packing` pins is
    changed by the reader returning arrays.
  - **Under `jit`, with members that are lists of tracers.** Each of these runs and equals `T[idx]` (or `np.stack`):
    - `x.entries` and `t3_entries` (with a list of lists, and with a tuple of traced arrays);
    - `dense_entries`, `pack_index` (P3), `index_to_one_hot` and the ambient transpose;
    - the batch's `take` (round 2's minor 1 of the design).
- **S3 and S5, done.**
  - The 20 public signatures in prose §3 are exactly what `partA_sigs.py` prints from the tree: 20 of 20 blocks occur
    verbatim in the prose.
  - Compared line by line with the tree, every line but the index lines is byte for byte the same, except the three
    signatures whose comment column moves one place right (`t3_entries_ambient_transpose`, `dense_entries`,
    `index_to_one_hot`), where only spacing differs.
  - One place is the least that lets the bracket line `typ.Sequence[typ.Union[` keep a comment on it. The other way,
    starting the comment one line lower, reads worse.
  - Every line is within 120 columns (asserted by the generator).
  - The comments say what the type cannot: `len=d`, `elm_shape=W`, an integer dtype (not bool), one `W` exactly.
  - I read `t3_entries`, `check_entries_data` and `T3Tangent.entries_transpose` as a user would. One name per line
    under the bracket, with the comment beside it, reads as a table. It is long, and it is exact.
  - The frontend lines write `typ.Sequence`, where most of `tucker_tensor_train.py`'s arguments write `Sequence`; the
    module uses `typ.` 17 times, and `numbers` is to be imported (it evaluates its annotations: no `__future__`). Fine.
- **S4, done (row R1u).** On `proto3`, `_uniform_index` refuses each of these with R1u's words:
  - my case (a bool `(d,)+W` index through `prepare_batch` and the oracle);
  - `ut3_entries` with a bool index, and with a float index.

  `ux.entries((1, 0, 1))` and an integer packed index still give `T[idx]`.

  **Is a scan enough to sign the texts?** Yes. The risk R1u carries is a test that builds a uniform entries index
  of float or bool dtype, and the response's scan found none. An index made by arithmetic stays integer unless it
  passes through a float, and a float index already fails loudly in numpy's gather on the tree before K3. So a red
  node is unlikely, and if one appears it is loud, not silent. The build's run is the measurement, with the plan's
  stop. I ask that the builder run the uniform entries files (`test_sampling_uniform`, `test_uniform_probing`,
  `test_uniform_fitting`, `test_uniform_curvature`) right after R1u lands in step 4, and record the result.
- **S6, done.** The 18 `See Also` entries are listed (prose §5.6 (a')), with one description for all. The faces test
  parses the section and compares it with the twin derived from `__all__`. That test is the guard: see M-1.
- **S7, done.** No `text` block names a row, a finding or a decision (my scan of the blocks).
- **The 13 minors.** Each one I could check on `proto3` or in the prose holds:
  - M1, M2 and M10 by the words the prototype prints;
  - M3 to M9 and M13 in the prose;
  - M11 and M12 in the plan.

## 2. Minor (fold into the build)

**M-1. Prose §5.6 (a') says "Sphinx `-W` resolves each name (a wrong one warns)". It does not.** `docs/conf.py` does
not set `nitpicky`. napoleon turns a `See Also` entry into an `:obj:` reference, and an unresolved one renders as
plain text with no warning. This is the carryover's lesson from K2: a broken role is silent under `-W`. *Resolve:*
drop the sentence. The faces test is the check, and the build review reads the built HTML for the 18 links.

**M-2. Step 3's expected state (plan §1) is not exact. Settle it before step 3's run is read.**
- **A missing node.** The run will turn `test_packing.py::TestTheModule::test_no_backend_module_but_packing_names_its_checkers`
  red, as soon as `fitting.py`'s `check` calls `packing`'s checkers (measured on `proto3`: `module='fitting.py'`).
  Step 3's list names `TestCheckers` (`test_jets`' scan test) but not this one.
- **An unexplained entry.** "The refusal rows whose exception changes in step 4" are listed as red *after step 3*.
  They are converted only in step 4, and step 3 changes no refuser they reach. In the form part T leaves them (the
  old exception), they pass after step 3.

A reviewer comparing the run with the list could not tell a planned green from a missed conversion. *Resolve:*
- state the form in which part T leaves each class of its nodes;
- write step 3's expected red as the node list from part T's handover: the `jit` rows that are still in the array
  form, which the frontend's `check_index` now refuses; C3's and C2's acceptance rows; the two D12 scan tests;
- compare the run with that list node by node.

Steps 4 and 5 are exact as written. Each is the list of what it converts and §0's rows.

## 3. What the builder must not get wrong, in order of risk

1. **The reader's return is the index from then on** (D23). Every path keeps what `_require_index_members` returns:
   the engine, `index_to_one_hot`, `dense_entries`, the ambient transpose and `take`. A path that keeps the input
   instead reads a list member with numpy again, and fails under `jit` with lists of tracers. Test each path under
   `jit` with list members, not only eagerly.
2. **The order on every path: container, count, reader, then use.** The count goes before the reader, so an empty
   index is a `ValueError` and not an `IndexError`. The reader goes before any conversion, so R3's words come out.
   And on the faces, `_require_layout` comes before everything.
3. **R1u reads only the dtype, both eager and traced, and refuses bool.** `np.issubdtype(dtype, np.integer)` is
   already false for bool. A check written with `dtype.kind in 'iu'` is equivalent; one written with `'iub'` reopens
   S4.
4. **The step-3 state of M-2**, and the eleven `test_dispatch` `jit` nodes. They can only turn green in step 4, once
   the engine and `index_to_one_hot` read through the reader and the frontend no longer calls `_as_index`.
5. **The 20 signatures pasted from prose §3, byte for byte**, with `import numbers` in `entries`, `jets`,
   `tucker_tensor_train` and `manifold` (`tucker_tensor_train` evaluates its annotations, so a missing import fails
   at import). Then the 18 `See Also` names, checked by the test and in the HTML, since `-W` cannot check them.
6. **P1's five reference subtests are EXPECT rows** (`ValueError` to `TypeError`), and the two "a mode axis of 1"
   rows become container rows. None of them may be dropped.
