# K3, second reviewer: my preparation, before the build

Reviewer 2 of K3 (Claude), 2026-12-01, on `graded-messages` at `4912f6da` (library and tests identical to `8771fe33`,
K2; checked with `git diff --stat 8771fe33 HEAD -- t3toolbox tests docs examples`, empty). Read against
`K3_DESIGN_NOTE.md` revision 1 and `k3/prose_edits.md` revision 1. The design's second round is still running: I read
the note again when the handover comes. Nothing in the repository changed but this file and `k3/reviewer_tools/r2_*`.
No suite run. Scratch: `scratchpad/k3_reviewer2/` (`base/` = `git archive HEAD`, `proto/` = base + `proto_edit.py` +
`proto_edit_r1.py`, `v265/` = `v2026.5.0`, `rec/` the records).

**Read.** `K_BRIEF.md`, `BRIEF.md`, `CLAUDE.md`, the plan (closely §1, §3.1 to §3.3, §4.2 to §4.4, §7 K3 to K5, §8), the
notes §4 and §7 to §9, the carryover (twice), decisions 53, 64, 78, 84 to 98, the note, the prose, the design review
and response, the build notes, the first reviewer's prenotes and tools. The docs pages: the parts K3 touches.

**Traced.** `TuckerTensorTrain.entries` -> `_as_index` -> `jets.check_sample` -> `entries.t3_entries` -> the engine
(`sampling_variables`: the entries count check `:1969`, `_read_setting` `:1077`, `_check_stacks` `:1100` and its
`kind != 'entries'` gap, the integer cast `:2023`, `_run` / `_at_sites`) -> `w_one_hot_step` -> `index_to_one_hot`.
`probe` and `probe_ambient_transpose` (`_sample_shape`) -> `check_sample`. `t3_entries_ambient_transpose`,
`dense_entries`, the reference's `_setting` and `_z` (which calls `dense_entries` with the sample as given). The
batch (`check`, `_w_axes`, `_W`, `take`, `_flat_gather`, the pytree registration), `pack_batch`, `_is_packed` /
`prepare_batch`, the translation `_old_fit` / `_old_draw` / `_translate` (validation goes through `_old_fit` too).
`packing.py`: `_form`, `_given`, `_index_member`, `_require_index_members`, `pack_index`, `check_vectors`,
`check_index`, `_check_data`. The uniform frontend's `_check_sample`. `__add__` at the level of its call.

## 1. The first reviewer's tools, run again (base and the prototype)

| tool | base (`569baaa6` = HEAD) | prototype (r0 + r1) | what it does not cover |
|---|---|---|---|
| `k3_refusals.py` | `--mode today`: 294 rows, 149 OWED, 133 CHANGE, 12 OPEN (the record's 300 is with `--jax`) | `--mode k3 --jax`: 300 rows, 295 PASS, 4 FAIL (the old checkers not deleted by the prototype; C2's message without `unpack_vectors`), 1 OPEN | words only, not the exact message; no empty index, no `d+1`, no `take` under `jit` |
| `k3_dense_index.py` | `--api old --jax`: FAIL (1), the Python bool read as 1 (known) | `--api new --jax`: PASS (15 SAME, 4 CAVEAT, 4 SUBSET, 4 BOTH-REFUSE) | |
| `k3_values_witness.py` | `--form old`: 134 keys, equal to the record in `records_569baaa6/` | `--form new` against base `old`: **0 of 134 differ** | the suite's own computations |
| `k3_scan.py` | A 483 calls (77 array), B 169 code / 248 text | B 137 / 219 (the prototype keeps the old checkers) | static only |
| `k3_witness.py` | lost its records partway (below) | | replaced by `r2_witness.py` |
| `k3_conversion_audit.py` | two of my three mechanical one-line edits came out OTHER: it tokenizes line by line and cannot read a continuation line | | statements over several lines; normalizes `TypeError`/`ValueError` to one token, which part T must not do |
| `k3_mutants.py` | its M1 to M6 apply once each on base (reused in `r2_mutants.py`) | | the sample-order mutants that a degenerate index survives |

**Why the first witness saw 100 of 215 nodes.** Not reloads (no test reloads a library module). It kept its records
in memory and wrote them at `pytest_unconfigure` with `json.dumps`; the batch's own constructor tests pass an array as
the kind (`LeastSquaresBatch(ww, y)`), and `json.dumps` raised on that record, so each worker lost every record after
it. Reproduced on `tests/test_least_squares_oracle.py` alone (`TypeError: Object of type ndarray is not JSON
serializable`); in the suite run the two workers' last records are in exactly such tests. Also: its wrappers missed
every from-import and re-export (`t3toolbox.index_to_one_hot`), and made `TestFrontendReach` fail (identity).

## 2. My tools (`k3/reviewer_tools/r2_*.py`)

| tool | what it shows | validated |
|---|---|---|
| `r2_witness.py` (pytest plugin) | per node: the form and layer of every index and sample at 14 chokepoints, with the test line of the call; with `K3W_VALUES=1` a hash of every value computed there (the index read as one int64 `(d,)+W` array whatever its container; every output) | values coerced to text, records appended per test, aliases rebound (identity checks pass). 3 files at `-n 2`: 68 of 68 nodes recorded, 0 hook errors, `test_jets` green. Values deterministic serial against `-n 2`. A mechanical conversion: PASS; a conversion that still passes but reads other samples: DIFFER |
| `r2_tally.py` | two `-v` logs by node **and by subtest label** (SAME, RELABELLED, CASES-DIFFER, FEWER, OUTCOME, GONE, NEW); `--trees` limits to the test files that differ | on `k2_suite_v` against the prototype's log: the 220 red, and one CASES-DIFFER (a label the prototype changed in `test_packing`) |
| `r2_astdiff.py` | every unit of a test file (function, method, module or class statement) compared on the AST, containers normalized and nothing else (exception types kept); helpers and fixtures that changed, with the tests that use them | sees continuation lines; a mechanical edit MECHANICAL, the two weakened ones OTHER |
| `r2_mutants.py` | 6 sample-order mutants of the entries path (engine, `dense_entries`, the reference, the ambient transpose, `index_to_one_hot`, the reference reading the next mode) and the first reviewer's M1 to M6; run on node lists (`nodes` from the witness), kill sets compared node by node | a conversion to a constant index (`np.zeros_like`) still passes and loses the kills of T1 and T5 (LOST shown); a reversed index on both sides loses none (only the value witness sees it) |
| `r2_partA.py` | A: the §0 table, exception type and exact words, plus the empty index; B: the member rule, a matrix of 16 paths x 27 cases (forward and adjoints must agree; accepted cases equal the dense value), `jit` with lists of tracers; C: the batch's readers on both forms, `take` against a manual gather, `flat_draw` on the packed batch; D: the 18 faces given a uniform object with every other argument `None` (so the layer is read first), the twin named and present | prototype: B and C as designed, apart from the findings below; C fails on a mutant that gathers modes (10 checks) |
| `r2_released.py` | §3.12 row by row, with value hashes, on any tree; `--diff` | `v265`, `base`, `proto` recorded |
| `r2_surface.py` | the public surface of K3's 19 modules plus 9 private names, per tree; `--diff` | base = prototype (no public change in it) |

Records in `scratchpad/k3_reviewer2/rec/` (the example's output on base, `example_entries_base.txt`, among them).

## 3. Part T: how I show that no test was weakened

The conversion runs on the unchanged library, so **every number a converted test computes must be bitwise the
same**, and every assertion must have the same bite. Six readings, independent of the implementer's audit:

1. **Values, node by node** (`r2_witness.py compare R0 R1`): R0 the suite on base with the plugin, R1 part T's suite.
   Every node of a changed file: the same multiset of hashes at every site (engine in and out, the reference's
   index, `dense_entries`, `index_to_one_hot`, the ambient transpose). Unchanged files calibrate determinism.
2. **The tally by node and label** (`r2_tally.py k2_suite_v R1.log --trees base partT`): no FEWER, CASES-DIFFER,
   GONE or OUTCOME; RELABELLED read one by one; part T green.
3. **Coverage of the conversion** (`r2_witness.py summarize R1 --part-a k3/partT_RED_ON_OLD.txt`): every node still
   handing the ragged layer an array index is in the part-A list or is a refusal test on purpose; any UNLISTED is a
   missed conversion. No SEAM node (a tuple handed to the uniform layer: idiom 1 says the uniform side keeps its array).
4. **The AST, unit by unit** (`r2_astdiff.py base partT`): EQUAL or MECHANICAL, OTHER read by hand (the IDIOM and
   STRING pairs), no GONE, **no exception type changed** (part T is on the unchanged library); every changed helper
   or fixture listed with the tests that use it.
5. **Mutants** (`r2_mutants.py run` on base and on part T over the entries population of the changed files, then
   `compare`): no LOST kill.
6. **By hand:** the strings of `test_jax_absent` (no witness reaches a subprocess); every converted line that indexes a
   dense array with the index (`T[idx]`: a list there is numpy's fancy index on axis 0); a test that only tested the
   array form becomes two rows (the refusal in part A, the assertion on the tuple).

Then the implementer's audit is reproduced and its OTHER list compared with mine; the floor (`tttt`, serial) on the
converted files.

## 4. Part A: what I check

The prose round first (§5's texts and the 21 `Raises`), against F4 below. Then, long runs first, detached, one at a
time: my suite `-v` with the plugin (R2), the gate (`run_gate.sh --detach -n 2`: doctests, quickstart, pages one by one,
examples, Sphinx `-W`), the slow tier serially (the design's §7.2 adds it, though the plan's §8 does not list K3).
While they run:
- `r2_partA.py --jax` (the bar: every §0 row with its words; the matrix with no disagreement; C; D);
  `k3_refusals.py --mode k3 --jax`; `k3_dense_index.py --api new --jax`; `k3_values_witness.py --form new` against base
  `--form old`: 0 differences;
- `r2_tally.py` part T's log against R2; `r2_witness.py compare R1 R2` on every node whose test is unchanged
  between T and A (nothing K3 claims not to change changes, probe and apply included); `summarize R2`: no array index
  on the ragged layer but the refusal tests;
- `r2_released.py` on the build against `base` and `v265` (§3.12 row by row); `r2_surface.py --diff` (the two public
  checkers gone, the annotations, `_require_layout` added, `_as_index` **kept**: the plan's §4.2 deletes it in K4, not
  K3, though my brief said "gone"); `k2_import_graph.py`; the reference's imports (pinned by its own test); the scans
  (`k3_sites.py`, `k3_scan.py`: no OLD site outside `packing` and the uniform frontend);
- the docs as built: the quickstart line, `entries_apply_probe.md:61`, `glossary.md:419`, `x.entries`' docstring with
  its doctest beside `to_dense()[idx]`, the blank line before every doctest after an edited paragraph, the signature
  comment columns (`k0/reviewer2_tools/unitdiff.py`);
- the example's printed numbers against `rec/example_entries_base.txt` (wall times masked);
- the floor (`tttt`) on the new and changed test files and the touched modules' doctests;
- mutations of the built text: §5.3's list, plus `r2_mutants.py`'s part-A slot (the empty index, the ambient count,
  `take` under `jit`, the packed index read the ragged way, `_require_layout` after a read, `check_vectors` reading
  `shape` first, the reference admitting a bool).

## 5. What I would question in the design (evidence in `rec/`; for the second round or the build)

`K3_DESIGN_REVIEW_r2.md` (SIGN OFF, five minor findings, read after this section was drafted) has F5 as its minor 1 and
the second half of F6 as its minor 3, and its §3 lists the same first checks as my §3 and §4. **F1 to F4 and the first
half of F6 are not in it.**

- **F1 (should fix). An empty index leaks an `IndexError` on twelve backend paths.** §3.4 reads the members before
  the count (E3), and `packing._require_index_members(())` indexes `shapes[0]`. On the prototype, `()` and `[]` give
  `IndexError: list index out of range` from `t3_entries`, `tv_entries`, the corewise three, `tv_entries_transpose`, the
  engine, `dense_entries`, the reference, `index_to_one_hot`, the ambient transpose and the batch's `_W`. Today the
  engine gives a `ValueError` and `dense_entries(T, ())` returns `T` itself, silently. Resolve: the count before the
  reader (E3, A4), and a `ValueError` for no member in the reader or in each caller that knows no `d`; rows for `()` and
  `[]` on every path.
- **F2 (should fix). `t3_entries_ambient_transpose` ignores an extra member.** With `d + 1` members it returns `d`
  factors, the last member dropped (base and prototype, tuple or array); with `d - 1` it leaks an `IndexError`. A
  backend user has no other check (the frontend's `check_index` catches it). K3 rewrites this function's reading of
  the index: a count against `len(shape)`, a row like A4.
- **F3 (minor). §3.12, two rows.** The old call form with a **nested-list** entries sample did not run in 2026.5.0
  (`AttributeError: 'list' object has no attribute 'shape'`, as the tuple); only the array ran. And a row is missing:
  `x.entries((True, 0, 1))` ran in 2026.5.0 (read as `T[1, 0, 1]`) and is refused after K3 (decision 95(a)), a change
  of released behaviour for P19's note. (`rec/released_v265.txt`.)
- **F4 (minor). Two stale texts not in prose §5:** `sampling_variables.py:1118` (`_check_stacks`: "the jet sizes by the
  checkers of :py:mod:`t3toolbox.backend.jets`") and `:1816` ("the checkers of :py:mod:`t3toolbox.backend.jets`").
  After K3 `jets` has no checker; the role still resolves, so `-W` is silent.
- **F5 (minor). `take` under `jit` with list members.** §3.8 writes `xnp.asarray(member)` without saying where `xnp`
  comes from; the prototype uses `np.asarray`, and `jax.jit(lambda b: b.take(jnp.arange(2)).sample)` on a batch whose
  index holds lists raises `TracerArrayConversionError` (B3's `_W` is fixed, `take` not). The module must come from the
  members' leaves; one row in §5.1's B3 tests.
- **F6 (editorial).** The note's §0 and §3.12 each end in a dangling half-table (`:100-106`, `:474-483`); prose §6's
  glossary sentence ends in a stray fragment ("; a tuple, which ... the same way").
- **Notes, not findings.** `dense_entries` with `d - 1` members is numpy's partial indexing (a slice, the missing mode
  read as a stack axis), as before: it has no `d` to check. On the local floor (numpy 1.22) an uneven nested list is an
  object array, so R3's case reads with R1's words; CI's floor (numpy 1.26) raises and gives R3: a test pinning R3's
  words fails on `tttt` only.

Agreed after checking: the batch's readers dispatch on the container (C passes on the prototype; a mode-gathering
mutant fails 10 checks); W = (0,) runs on every path; on the prototype the old call form with a nested list or a tuple
gives the hash base gives for the array (base refuses those two), ragged and uniform; the uniform rows do not move; the import graph is unchanged.

**Rulings (the orchestrator, after my report):** F1 and F2 accepted for part A, the count checked before the members,
an empty index a `ValueError` on every path, the ambient transpose's count against `len(shape)`, with rows in the
table and the tests. F4 and F6 passed on. F3: §3.12's two rows corrected in part A's revision, and
`x.entries((True, 0, 1))` goes on P19's list of released changes. `_as_index` stays until K4. I check that it is kept
and that the ragged frontend's `entries` methods no longer call it. R0 waits for part T's handover. Then it runs on
the base first and part T's run after it, detached, one after the other.

## 6. Order and cost of each review

- **Before part T's handover, when the machine is free (ask the orchestrator): R0**, the suite on base with
  `K3W=rec/R0 K3W_VALUES=1 -p r2_witness`, `-n 2`, about 35 to 40 minutes, detached. It is the anchor of §3.1 and §3.3.
- **Part T:** R1 (part T's suite `-v` with the plugin) detached first; meanwhile §3.4 and §3.6 and the implementer's
  audit; then §3.1 to §3.3; then the mutants on the entries population of the changed files (base tests, then part T
  tests: the node lists bound the cost; detached, one tree at a time); the floor last.
- **Part A:** the prose round; then R2 detached, the gate, the slow tier, one after another; §4's static checks while
  they run; mutations last.
