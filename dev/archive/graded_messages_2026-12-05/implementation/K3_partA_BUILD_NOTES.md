# K3 part A: the builder's notes (orientation)

Part A's builder, 2026-12-01 night, on `d8071d5f` (library, examples, docs and `README.md` identical to `569baaa6`:
`git diff --stat 569baaa6 HEAD` on them is empty, so the prose's `file:line` hold until the first edit). Nothing built,
nothing run but greps and reads. Builds from `K3_partA_PLAN.md` r3, `k3/prose_edits.md` r3, `K3_DESIGN_NOTE.md` r3.

## 1. Can each step be built as written?

Yes, every step, with the points below (none needs a design change; each is a builder's choice, recorded here).

- **B1. Import edges the plan's §4 does not list.** Plan §4 names `sampling_steps -> packing` and `entries ->
  packing` only. The build also adds `sampling_variables -> packing` (`_form`, `_given`, `_require_index_members` for
  E1 to E3 and `_require_layout`'s neighbours; today `sampling_variables.py:332-336` imports no `packing`), and the
  three frontends `tucker_tensor_train`, `manifold`, `uniform_tucker_tensor_train` (they call `packing.check_vectors` /
  `check_index`; none imports `packing` today). `probing` and `apply` gain it only if A2's refusal is written with
  `packing._form` / `_given` (the prose gives the message, not the code): I will, so the words of `<given>` are one
  statement. All are ragged/shared modules importing a shared one; `tests/test_import_graph.py` pins `jets`,
  `packing`, `data_preparation`, `optimizers` only (`:126`, `:170-175`), so none turns red; the handover lists them.
- **B2. `import numbers`** is needed by the exact type in `entries.py`, `jets.py`, `fitting.py`,
  `tucker_tensor_train.py`, `manifold.py` (none has it; `packing.py:92` and `contractions.py:28` do). Not in the
  reference: `sampling_definitions` may import only `math`, `typing`, `dataclasses`, `numpy`, `jax`
  (`tests/test_sampling_definitions.py:1490`), and its texts use no `numbers` (checked, prose §5.14).
- **B3. The prose mixes fenced blocks and inline before/after.** Many edits are quoted in a sentence ("In `:294`, X
  becomes Y"; e.g. §5.1 (b), (c), §5.3 (a), §5.8 (b), §5.14 (a)), and several fenced blocks carry `...` elision lines
  (§1's `Parameters` / `Raises`). The script reads every fenced block from the prose by its heading; inline quotes are
  copied into the script verbatim from the prose (copy-paste, not retyped), each replacement still asserted once.
- **B4. Prose §0 holds a superseded row** (A4 of revision 1, `:47`); revision 2's table (`:57-69`) is the one built.
  §7's corrections apply across §1 to §6 (notably "(a bool included)" in every `Raises` `ValueError` line, and D21's
  sentence on `dense_entries`' `T`): the script applies them after the section edits, asserting each count.
- **B5. Plan step 3's "expected red: nothing else" needs the whole suite to check,** not a few files (the callers'
  change reaches every frontend sampling test and every fit). So step 3 ends with a full `-v` run (§3 below), not a
  targeted one; steps 2, 5 and 6 can be targeted.
- **B6. `K3_partT_HANDOVER.md` does not exist yet;** the per-node list part A takes over is `k3/partT_progress.md`
  (column "left for part A") until it does. The tally of step 7 is against part T's committed `-v` log.

## 2. How I apply the texts and keep the tree importable

- One script per step in `k3/steps/` (`stepN_edits.py`, in the form of `k2/records/step3_edits.py`): `fence(marker,
  k)` reads the k-th fenced block after a heading of `k3/prose_edits.md`; `sub(t, old, new)` asserts one occurrence;
  a guard at the top refuses an already-built file. Unchanged lines are left byte for byte (replacements are of
  whole spans located by content and `ast`, never by line number; no re-flow, no formatter). Code changes that carry
  no text (prose §5 preamble: "the note's §3") are written in the same script from the note, in the tree's style.
- After each script: `python -B -c 'import t3toolbox, t3toolbox.backend.packing, ...'` (every touched module), every
  line within 120 columns (asserted by the script), the module doctests of the touched modules, `k3/partA_sigs.py`'s
  blocks compared line for line with the built index signatures (step 4), then the step's run. Scripted comment
  edits are checked for the aligned columns before being called mechanical.
- The tree stays importable between steps because each step's script runs whole or not at all (it writes files only
  after every assertion has passed).

## 3. The first long run, and when

After step 3 (the callers moved; packing changed in step 2 is checked by `tests/test_packing.py` alone first): the
full suite, `-v`, `-n 2`, detached (`run_gate.sh --detach -n 2 -l k3/steps/step3` with the suite only, or the plain
`pytest -v` detached and waited on by PID), about 20 to 35 minutes at 13 GB. Its red list, by node, against plan
§1 step 3's expected state; the `-v` log gzipped into `k3/`. **I ask the orchestrator before starting it,** since
part T's evidence may hold the machine.
