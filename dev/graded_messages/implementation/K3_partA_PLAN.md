# K3 part A: the plan of the build

Part A's implementer, 2026-12-01 night, on `f5ba7b30` (library = `569baaa6`), for the reviewer and the orchestrator.
The design is `K3_DESIGN_NOTE.md` revision 2; the texts `k3/prose_edits.md` revision 2 (§0 the refusals, §1 to §5 the
texts in full, §7 corrections). Part A starts when part T is committed on `k3-wip`; its inputs from part T are
`K3_partT_HANDOVER.md` (the conversions it leaves, its red-on-old list `k3/partT_RED_ON_OLD.txt`) and its `-v` log,
the reference of the tally. Nothing here is built.

## 1. The order: the callers first, the refusers last

The first builder's order (packing, engine, faces, batch, frontend: `K3_BUILD_NOTES.md` §4) turns the frontend red
from its second step, since the frontend still hands the engine `_as_index`'s array. Today's library accepts a tuple
index everywhere but the batch's `check` and `take` (the measurement behind part T), so the callers can move to the new
forms first, on the old refusers, and stay green; the refusals then land last, where every red node is one of §0's
rows or a part-T leftover. Each step leaves the tree importable, and its targeted run says what it turned red.

1. **The texts reviewed** (this plan's companions), and the orchestrator's rulings on P1 to P3 (note §9).
2. **`packing`, the parts that refuse nothing new:** the reader's own guard (R0) and its docstring and annotation
   (§5.4 (c)); `_index_member` reading a non-array member with the array module of its leaves (B3); `check_vectors`
   reading the form first (S1) and the `unpack_vectors` clause of C1 and C2; `pack_index` under `jit` (P3, if ruled);
   the D12 sentences. Run `tests/test_packing.py` (K2's regexes match the words before the clause: expected green).
3. **The callers onto the new forms** (nothing is refused yet that today's library accepts): the ragged frontend
   (`packing.check_vectors` / `check_index`, no `_as_index`, the signatures and `Raises`: §1, §3, §5.9, §5.10); the
   uniform `_check_sample` (D6, §5.11); the batch (`check` three-way, `_w_axes`, `_W` through the reader, `take` member
   by member with `xnp` off the leaves, the fields and `__init__` of D9, `import numbers`: §4, §5.7); `pack_batch` and
   `pack_sample` (`pack_index`, §5.8); `_is_packed` (§5.12); the translation (`tuple(index)`, §5.13); the example, the
   quickstart line, the two page lines (§6). Run: the frontend, batch, oracle, optimizer and data-metric test files,
   the touched modules' doctests, `getting_started.rst`, the two pages, the example. Expected: green but the nodes of
   part T's list that need the refusers (recorded by the run, not predicted).
4. **The refusers:** the engine (`_require_layout`; the ragged entry E1, E2, E4, then the count E3, the conversion and
   the reader; `_read_setting` off `sample[0]`; the index kept a tuple through `_INTEGER_ARGUMENTS`' line, D2;
   `_data_space_arrays` E4b; `_check_form` E5; §5.1); `w_one_hot_step` (D22, §5.2, `sampling_steps` imports
   `packing`); `index_to_one_hot` (A1, A4, §2, §5.3 (e)); `_check_against_z` (K1, K2, §5.4 (d)); the 18 faces calling
   `_require_layout` with their twins written out; the ambient transposes and the dense functions (A1, A2, A3, A5, A6,
   §5.5, §5.6); the reference (A1, A2, D1, D2, D3, and A7, A8 if P1 is ruled yes; §5.14); the batch's B0 (if P2).
5. **The old checkers deleted** (`jets.check_sample`, `check_data`, `_check_of_type_of_z`, `_require_input_jets`,
   `__all__`, the section, §5.3); then the scan `k3/k3_sites.py` (family OLD: no site outside `packing` and the
   uniform frontend's `_as_index` / `_check_sample`) and §5.15's grep (no prose naming a deleted function).
6. **The tests** (§2, §3 below), then a targeted run of every touched test file.
7. **The gate and the evidence** (§4).

## 2. The new tests, and what each is checked against (never the engine against itself)

The note's §5.1 table stands; revision 2 adds rows. Oracles: index loops written in the test; `x.to_dense()[idx]`
and numpy's own indexing; the dense reference (its own statement of the rule, independent of `packing`); the apply
kind at one-hot vectors built in the test by `np.eye(N_i)[idx[i]]`; written-out tables of (input, exception, words).

| test | establishes | against |
|---|---|---|
| the note's §5.1 rows | as there | as there |
| the count, every path (decision 100) | `()`, `[]`, `d - 1`, `d + 1` members through `t3_entries`, a corewise transpose, `tv_entries_transpose`, `dense_entries` (only `0` and `T.ndim + 1`: `d - 1` is a stack, D21), the ambient transpose, `index_to_one_hot`, the reference, `check_index` and `x.entries`: `ValueError` with the row's words (E3, A4, A5, A6, D3, R0); the batch's `n_measurements` of `()` (R0) | a written-out table, `k3/attackA.py`'s cases |
| F2 | the ambient transpose with `d + 1` members refused (was silently dropped) and with `d - 1` refused (was `IndexError`) | the table |
| `take` under `jit` (round 2, minor 1) | a ragged entries batch with list members: `jax.jit(lambda b, i: b.take(i).sample)` equals the eager `take`, member by member; `n_measurements` under `jit` | the eager draw, written as `np.ravel` and fancy indexing in the test |
| the uniform frontend until K4 | `ux.entries` given a tuple, a list of lists, a `(d,)+W` array, `()` and a 0-d array: the first three equal `x.to_dense()[idx]`, the last two a `ValueError` and a `TypeError` (D6) | `x.to_dense()`; the table |
| `(True, 0, 1)` at the frontend and the backend | refused (R1); recorded for P19 (§3.12) | the table |
| P1 (if ruled) | the reference refuses a probe `y`, full weight and `w_tilde` given as one array (A7) and an apply or entries `y` given as a tuple (A8) | the table |
| P2 (if ruled) | `n_measurements` and `take` of a batch whose sample is `None` or a generator: `TypeError` (B0) | the table |
| P3 (if ruled) | `jax.jit(pack_index)` on list members equals `np.stack` of them | `np.stack` in the test |
| the old call form | an entries and an entries_derivatives sample given as an array, a nested list, a list of `d` ints and a tuple, ragged and uniform `x0`: the numbers of the array form | the records of `k3/released_rows_A.py` (bitwise, the array form on the tree before K3) |

## 3. The conversions part T leaves (by class; the list is part T's handover)

- **Batch paths** (an index reaching the batch's `check` or `take`, which refuse a tuple today): the index made a tuple
  where it is made, as part T does elsewhere; MADE or CALL pairs in `k3/convert_tests.py`, audited by
  `k3/conversion_audit.py` like part T's.
- **Rows whose exception type changes** (EXPECT): an array index refused (`TypeError`, C3, E1, A1); `ValueError` to
  `TypeError` for E4b, E5, K1, K2 (and A8 if P1); `test_engine_data_space.TestTheCheck.test_other_forms_raise`'s rows
  split by exception; `test_oracle_data_space.TestTheOraclesOwnSums`' mode-leading probe `y` (accepted, then refused);
  `test_sampling_graph`'s held variable (E5). Each listed in the handover as a change of behaviour, not a weakening.
- **Tests of deleted functions:** `test_jets.TestCheckers` deleted, each row beside its `test_packing` twin (K2's
  `k2_old_vs_new.py` mapping, rerun on the built tree; a row with no twin is moved, not dropped); the two scan tests
  of who calls a checker move their allowance from `jets`' names to `packing`'s (D12).
- **Tests of the array form** (a test whose subject was the `(d,)+W` array): two rows, the refusal and the same
  assertion on `tuple(array)`.
- **The one test of a ragged face on a uniform point** (`test_curvature.TestPlainKindsTwoHole.test_uniform_supercores`):
  the twin, or the refusal row of `TestRaggedFacesRefuseAUniformObject`.
- **The mixed-form batch of the exact-Hessian sweep** (a packed full weight beside a ragged sample): the weight given
  ragged.
- **The library's own arrays** (the translation's `index_to_one_hot(main, shape)`: three nodes of the shim's green
  list): fixed by step 3, no test change; checked by the node list.
- **The reference's probe objects given as one array** (P1, if ruled yes): measured by a run of
  `tests/test_sampling_definitions.py` after step 4, before converting; each is `pack_vectors`' inverse,
  `tuple(one_array)` of an unpadded mode-leading array, a CALL pair.

## 4. The evidence at the end

- **The gate** (`run_gate.sh --detach -n 2`, waited on): the suite `-v` gzipped into `k3/`, the module doctests, the
  quickstart, every page one by one, the 14 examples (each's printed numbers diffed against the tree before K3's, the
  wall times excepted), Sphinx with `-W`; then, **serially and alone, the slow tier** (K3 reaches the translation and
  the entries fits). Memory read at each step.
- **The tally** against part T's `-v` log (`k1/tally.py --part=k3`, a renames table for the moved and deleted
  tests): every node that appears, disappears or changes its subtest count named, with its class of §3.
- **The refusal table run row by row:** `k3/partA_refusals.py` (to write) calls each row of prose §0 on the built
  tree, numpy and jax, and asserts the exception type and the message's words before its first `;`; then the
  reviewer's `k3_refusals.py --mode k3 --jax` (every row PASS).
- **What K3 claims not to change, shown not to:** `k3/partA_battery.py` extended (jax; the frontend methods; the
  ragged faces' probe and apply outputs at every public name, both call types, `K`, `C`, both values of
  `sum_over_samples`; the old-form fits) on the tree before K3 and the build, **bitwise**; the messages of the
  refusals that stay (the engine's other refusals, the checkers' non-container rows) word for word, by K2's
  `k2/message_witness.py` run on both trees.
- **The public surface** (`k2/surface.py` on `569baaa6` and the build, `--diff`): exactly the annotations of the
  index arguments, `index_to_one_hot`'s, the engine's `sample`, the deletions of `jets.check_sample` and `check_data`,
  the changed docstring first lines (`dense_entries`, the modules).
- **The import graph:** the new edges `sampling_steps -> packing`, `entries -> packing`, `index_to_one_hot`'s import
  of `packing` at module level in `jets` (exists since K2); no ragged module importing a uniform one; the reference
  importing nothing new (its pin, `test_sampling_definitions.TestStructure`).
- **The floor** (`tttt`: Python 3.9, numpy 1.22, jax 0.4.30) on the new and changed test files and the touched
  modules' doctests.
- **Mutations** in a scratch copy (`python -B`), each killed by a named test: the note's §5.3 table, and: the count
  check removed in the engine, in `index_to_one_hot`, `dense_entries`, the ambient transpose (F2) and the reference
  (each killed by its row of §2); R0's guard removed (the batch's `()` row); `take` reading members with numpy only
  (the `jit` row); B0 removed (if ruled); A7 removed (if ruled); `w_one_hot_step` stacking the ragged tuple with
  `np.stack` (the `jit` row with `'w'` wanted).
- **The scans:** `k3/k3_sites.py` on the built tree (no ARRAY index site on the ragged layer in the library, the
  tests, the doctests, the pages or the examples; no OLD site outside `packing` and the uniform frontend), §5.15's grep.
- **The `typ.Any`s** on the signatures part A touched (`k1/any_table.py --base 569baaa6`): removed and left, each with
  its reason (note §10).

## 5. Where I stop and tell the orchestrator

Anything red after a step that is not one of §0's rows or part T's list; a battery record that is not bitwise; a
test that can pass only weakened; a released behaviour beyond the note's §3.12; a conversion of a reference test
under P1 that is not a container change; a `jit` failure in the slow tier; a text of prose §5 that does not fit the
code as built (the texts are reviewed before the code; a change after the review goes back to the reviewer).
