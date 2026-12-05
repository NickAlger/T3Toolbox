# K3, fourth reviewer: the plan of part A's build review

Fourth reviewer of K3 (Claude), 2026-12-01, on `k3-wip` at `1ba39ffa` (part T's test changes uncommitted in the
working tree; not mine). Replaces the third reviewer for part A's build. Oriented on `K_BRIEF.md`, `BRIEF.md` (rules,
the reviewer's job), `CLAUDE.md`, `signature_style.md`, `testing_strategy.md`, `batching_and_stacking.md` ("Start
here"), `PACKING_PLAN.md` §1, §3.1, §4.2 to §4.4, §7 K3, §8, the K3 sections of `K_REVIEWER_CARRYOVER.md`,
`REVIEWER3_PLAN.md`, both texts reviews, `K3_partA_PLAN.md`, `prose_edits.md` §0 and the shape of §1 to §6,
`K3_DESIGN_NOTE.md` §1, §3, §5, §7, §8 to §10, decisions 95 to 105, the builder's notes, part T's progress table.

**Traced on the tree:** `TuckerTensorTrain.entries` (through `_as_index` and `jets.check_sample`), `apply`, `probe`,
`entries_ambient_transpose`, `apply_corewise_transpose`, `entries_corewise_transpose`, `__add__` (to `t3_add`);
`backend/entries.py` (`t3_entries`, the ambient transpose's one-hots, `tv_entries`); the engine's entry
(`sampling_variables`: `_closure_facts`, the entries count `np.shape(sample)[0]`, `_uniform_index`, the cast of the
integer index, `frame_form`); the one-hot steps of `sampling_steps.py` (`xi_gather_step`, `w_one_hot_step` through
`index_to_one_hot`); `packing.py` (the form, `_index_member`, `_require_index_members`, `pack_index`, `unpack_index`,
`check_index`, `_check_data`, the module docstring); the backend batch (`check` on the old checkers, `_w_axes`, `_W`,
`take`'s head) and the oracle's `_y_metric_y_terms` / `_check_data_space`. Not traced line by line: `manifold.py`'s
methods, `uniform_fitting`, `t3toolbox/fitting.py`, `optimizers._old_fit`, `sampling_definitions` (read through
the tools' rows instead).

## 0. Scratch, and what I wait for

`scratchpad/k3_reviewer4/`: `base/` (`git archive 1ba39ffa`: t3toolbox, tests (before part T), examples, docs,
README.md), `proto/` (base + `proto_edit.py`, `proto_edit_r1.py`, `protoA.py`: identical in behaviour to the third
reviewer's `proto3`, `r3_attack.py`'s output diffs empty), `v265/`, `out/` (every tool's record on base and proto).
At the build: `build/` = `git archive` of the commit the orchestrator names, plus the uncommitted part A diff if it
is reviewed before a commit (`git diff HEAD | git apply` into a copy; never in the working tree).

Needed from the builder and part T: `K3_partA_HANDOVER.md` (step by step: each step's recorded red against its
expected state, decision 105), the build scripts `k3/build/step*_edits.py`, part T's committed `-v` log and
`K3_partT_HANDOVER.md` (the reference of the tally), part T's commit id (the base of the conversion audit).

## 1. The long runs: one at a time, detached, waited on by PID or `run_gate.sh wait` (never `pgrep -f`)

Only when the orchestrator says it is my turn for the machine. Memory read at each step; nothing left running.

1. **The suite `-v` at `-n 2`** on the build, with reviewer 2's witness (`-p r2_witness`, `K3W_VALUES=1`), about 40
   min. Gzipped into `k3/`. Feeds: the tally against part T's log (`r2_tally.py`, by node AND subtest label), the
   node-by-node values of every test unchanged between T and A (if part T's reviewer recorded a witness with the same
   plugin; else the tally alone), and the step-4 list of `test_dispatch` `jit` nodes now green.
2. **The gate without its suite** (`run_gate.sh --detach -n 2 -l LOG doctest-modules doctest-quickstart doctest-pages
   examples sphinx`): module doctests, the quickstart, every page, the 14 examples, Sphinx `-W`. Then `r4_docs.py`
   on `LOG/sphinx_html` (§3 (e)), then delete `sphinx_html` and `sphinx_doctrees`.
   The examples: `fit_hilbert_from_entries_lbfgs.py`'s output diffed against the same example run on `base/` (wall
   times excepted); the 13 others against base by their printed numbers.
3. **The mutants** (`r4_mutants.py run`, §3 (c)), one detached batch, each mutant on its killer test files only
   (narrowed at the build to the files of the named tests), `-n 2`.
4. **The slow tier, serially and alone** (`run_gate.sh --detach -l LOG slow`): K3 reaches the translation and the
   entries fits.
5. **The floor (`tttt`), serially:** the new and changed test files and the touched modules' doctests. numpy 1.22
   reads an uneven nested list as an object array, so R3's rows give R1's words there (CI's floor, numpy 1.26, gives
   R3's); a difference of that class only is expected, anything else is a finding.

## 2. The six risks of the texts review (`K3_partA_TEXTS_REVIEW_r2.md` §3), and what catches each

| risk | the check | tool |
|---|---|---|
| 1. the reader's return is the index from then on, on every path (engine, `index_to_one_hot`, `dense_entries`, ambient transpose, `take`, and `check_index` / `_check_data` / `pack_index`) | the `IGNORE@<site>` mutants (return dropped, original members used): each must be killed, by a `jit` row with lists of tracers or an eager list-member row; plus `r4_partA.py --jax` B's three `jit` rows and `r3_attack.py` | `r4_mutants.py` (new), `r4_partA.py` |
| 2. the order on every path: container, count, reader, use; `_require_layout` first on the faces | `r4_partA.py` A (the empty index, `d - 1`, `d + 1` on every path, with the row's own words: E3, A4, A5, A6, D3, R0), B (the 25 x 16 matrix), D (a uniform object with every other argument `None` meets L1 first); the `LATE@<func>` mutants (the count moved after the reader) | `r4_partA.py`, `r4_mutants.py` |
| 3. R1u reads only the dtype, eager and traced, refuses bool (`'iu'`, never `'iub'`) | `r4_partA.py` A's R1u rows (`ut3_entries` bool and float, `utv_entries` bool, a uniform fit's oracle with a bool packed index); the `R1U-BOOL` mutant must be killed; the four uniform entries test files run as soon as R1u landed (decision 105: the builder's record, read) | `r4_partA.py`, `r4_mutants.py` |
| 4. step 3's expected red (M-2) and the eleven `test_dispatch` `jit` nodes | the handover's step-3 red list compared with its expected list node by node; in my suite `-v` the eleven nodes green and converted (the audit's pairs) | the handover, `r2_tally.py` |
| 5. the 20 signatures byte for byte, `import numbers` where needed; the 18 `See Also` names | `partA_sigs.py`'s blocks vs the built files; `r4_scope.py`'s alignment check of every changed signature (validated: it passes 21 of prose §3's 22 signatures and catches a one-column slip, see F2); the import of every touched module; `r4_docs.py` on the built HTML (the 18 links resolved, with their targets) | `r4_scope.py`, `r4_docs.py` |
| 6. P1's five reference subtests are EXPECT rows; the two "a mode axis of 1" rows become container rows | `r2_tally.py` on `test_sampling_definitions.py` (no subtest lost; the five named with their new type); `r4_testscan.py` (their `assertRaises` types) | `r2_tally.py`, `r4_testscan.py` |

## 3. What the inherited tools do not cover, and my tools for it (`k3/reviewer_tools/r4_*`)

**(a) The diff itself.**
- `r4_scope.py BASE BUILD`: every changed line of `t3toolbox/`, by unit (function, method, module docstring,
  imports, `__all__`, other), classed NAMED / MAYBE / UNNAMED against an allowlist written now from note §1 and prose
  §3, §5; units the design names that did not change (MISSING); every changed line over 120 columns, with a tab or
  trailing whitespace; the house alignment of every changed signature. Unchanged lines are byte for byte by
  construction (difflib on raw lines). Validated on the prototype (its appended guards are UNNAMED, as they should be).
  **Bar:** no UNNAMED unit unexplained; every MAYBE read; MISSING only where the design's item is elsewhere; no form
  finding.
- `r3_texts.py` (fenced blocks) and **`r4_inline.py`** (new: the prose's inline pairs, `"before" becomes "after"`,
  35 of them, which `r3_texts.py` does not read). Base record `out/inline_base.txt`: 26 TODO, 3 BEFORE-STAYS, 6
  NEITHER (quotes with placeholders or table cells: read by hand). **Bar:** every pair DONE or read.
- The code against note §3, by reading the diff function by function, with the build scripts beside it (a script's
  replacement that is not a prose text or a note §3 line is a finding).

**(b) The new tests read as tests.**
- `r4_testscan.py PARTT_ROOT BUILD_ROOT`: per new or changed test function, its bare `assertRaises` (a refusal row must
  match type and words), its oracle side against its under-test side, `CIRCULAR?` when one library function is on
  both sides, library helpers used as oracles (`index_to_one_hot`, the packers: the plan's oracle is `np.eye(N_i)[idx[i]]`
  written in the test), subTest and literal-loop counts. A reading aid; each flag read.
- Part A's conversions of part T's leftovers: `k3/conversion_audit.py` with part T's commit as base, held to part T's
  standard (counts per test function; every unnormalized line read); `r2_tally.py` against part T's `-v` log, every
  node that appears, disappears or changes its subtest labels named, EXPECT rows listed by the handover.
- Each new test's mutation (§(c)): a test that kills nothing it should is decorative.

**(c) Mutations of the built library** (`r4_mutants.py list|run`): found in the built text by pattern, the rest
written by hand into its `HAND` list from the built text. Validated on the prototype (it finds the reader at seven
sites, the count checks at four, R1u, the engine's form check, the reference's dtype rule; restores each file by
hash). Families: `DROP@<site>` (the reader dropped), `IGNORE@<site>` (its return ignored), `LATE@<func>` (the count
after the reader), `R1U-BOOL`, `TWIN@<face>`, `LAYOUT@<face>`, `TAKE-PACKED` (a packed index read the ragged way in
`take`), `ENGINE-FORM`, `REF-MEMBERS`; by hand at the build: the note's §5.3 table (`check_index` removed from
`x.entries`, `pack_batch` keeping a ragged index, `_is_packed` without entries, the translation without
`tuple(index)`, `dense_entries` reading `index[::-1]`, `_check_against_z` accepting a mode-leading array, `_W`
reading `len(index)`, `check_vectors` reading `shape` first, `_check_form` keeping the `ValueError`, the reference
accepting a stacked frame) and the plan's §4 (B0 and A7 removed, `w_one_hot_step` stacking with `np.stack`).
**Bar:** every mutant KILLED, each by a named test of the design.

**(d) Nothing K3 claims not to change changing.**
- `r4_unchanged.py` (new): the probe and apply kinds at every public name (frontend, `T3Tangent`, faces, ambient
  transposes, `dense_*`, the engine with weights and a held `r`, the reference, the batch, the oracle ragged and
  through `pack_batch`, the uniform frontend; order `()` and `(1,)`, `C`, `K`, `W` of one and two axes), bitwise;
  numpy (268 rows) and eager jax (244). Base vs prototype: 0 differ. **Bar:** 0 differ on the build.
- `k3_values_witness.py --form new` against `records_569baaa6/values_witness_old_form.json` (entries, bitwise:
  prototype 0 of 134 differ).
- The messages of what stays: K2's `r2_message_witness.py` on base and the build; base vs prototype: 202 of 1,159
  differ, all of the classes the prototype changes. **At the build each difference must be a §0 row** (C1, C2's clause;
  K1, K2, E4b's type) and nothing else.
- `r2_surface.py --diff` (base vs build): exactly note §7.2. (On the prototype the diff is empty: it changes no
  signature, so the tool's diff mode is checked at the build against the list, not before.)
- The import graph: `k2_import_graph.py` on both trees (the builder's notes B1 add `sampling_variables`, `entries`,
  `sampling_steps`, the three frontends, maybe `probing` and `apply` -> `packing`: each listed, no ragged -> uniform
  edge), `tests/test_import_graph.py`, and the reference's own pin (`test_sampling_definitions.py`'s structure test:
  `math`, `typing`, `dataclasses`, `numpy`, `jax` only).
- §3.12 row by row: `r2_released.py` on the build against `out/rel_base.txt` and `out/rel_v265.txt` (the prototype's
  diff: 17 rows marked, each a §3.12 row).

**(e) The docs as built** (`r4_docs.py HTML --base BASE_HTML`): the 18 faces' `See Also` resolve to the twin's page
(an `<a>` with the twin's full name and an existing target; an unresolved name renders as bare code with no warning);
the unresolved cross-references of every autoapi page, base vs build (the old HTML shows the library already has some:
only new ones count); the rendered signatures of the 20 index arguments, printed for reading; the quickstart page
and the two definitional lines. The base HTML: a Sphinx build of `base/` in scratch, run alone when the machine is
free (or the last gate's, if kept). The README line by grep. Validated on the August build in `docs/_build/html`.

## 4. The order of the review

1. Read the handover, then the diff (`git diff` of the library, tests, docs, examples), then the build scripts.
2. Quick tools first (none beside a long run that uses more than a few GB): `r4_scope.py`, `r3_texts.py`,
   `r4_inline.py`, `partA_sigs.py`'s comparison, `k3/k3_sites.py` and §5.15's grep with the third reviewer's wider grep
   (`\(d,\) ?\+ ?W|entries\(np\.|one row per mode` over `t3toolbox/`, `docs/`, `examples/`, `README.md`).
3. The behaviour tools on `build/` (numpy, then `--jax`): `r4_partA.py` (the bar: 0 failed), `k3_refusals.py --mode
   k3 --jax` (300 rows: the 3 deletions now PASS; the one OPEN row as agreed), `k3_dense_index.py --api new --jax`,
   `r3_attack.py` diffed against `out/attack_proto.txt` (each difference a placeholder replaced by §0's words),
   `k3_values_witness.py`, `r4_unchanged.py` (numpy and jax), `r2_message_witness.py`, `r2_released.py`,
   `r2_surface.py`, `k2_import_graph.py`.
4. The long runs of §1, in order, each read before the next.
5. The tests: `r4_testscan.py`, the conversion audit, the tally; then the mutants.
6. The review file, `K3_partA_REVIEW_r1.md`, verdict on its first line.

## 5. Found in my reading (for the build review, or the orchestrator)

- **F1 (minor, for the orchestrator: K4 and K5, and P19's list). A bool beside integers is still read as 1 on the
  uniform layer.** `ux.entries((True, 0, 1))`, `ux.entries((np.True_, 0, 1))`, `ux.entries(([True, False], [0, 1],
  [1, 2]))` and the same three through `ut3_entries(ux.data, idx)` run on the prototype and give `x.to_dense()[1, 0,
  1]`, where `x.entries` refuses each (R1) and `pack_batch` refuses each (R1, `pack_index:`). R1u reads the dtype of
  `np.asarray(index)`, and numpy promotes a bool mixed with integers to an integer dtype, so the check never sees the
  bool; the uniform frontend's D6 (`check_index(tuple(_as_index(index)), shape)`) converts first, so it does not
  either. The design keeps the uniform frontend and the uniform engine's sequence reading until K4 and K5, and
  2026.5.0 ran these calls too, so this is not K3's regression. Two things follow: R1u's docstring ("of an integer
  dtype, not bool (a bool would be read as 0 and 1 ...)") and row R1u's "a sequence read as one array" claim more
  than the check does on a mixed sequence; and K4 (the uniform frontend refuses a tuple) and K5 (the uniform engine
  takes packed only) close it by construction, which their reviews should check. Evidence: `r4_partA.py` section E
  (printed, never failing).
- **F2 (minor, the prose as signed off). `_index_member`'s signature in prose §3 has its first comment one column
  right of the rest:** `member`'s `#` at column 71, its continuation line's and `where`'s at 70
  (`prose_edits.md:565-567`). A byte-for-byte paste reproduces it. `r4_scope.py`'s alignment check flags it; the other
  21 signatures of §3 pass. Resolve: one space, in the prose or in the build (and say which).
- **F3 (a fact for (e)).** Sphinx `-W` at zero warnings does not mean every reference resolves: the August HTML in
  `docs/_build/html` has unresolved `:py:` names on many pages (for example `tv_apply`'s See Also). So the docs check
  is base vs build, new unresolved names only.
- **Checked and not a finding:** `x.entries`' docstring states the list caveat (a list is a fancy index to numpy);
  `r2_partA.py`'s 14 failures on the prototype are its four stale regexes, its K2-through-the-batch expectation (K2 is
  reachable through the oracle's own sums: two rows in `r4_partA.py`), its `d - 1` / `d + 1` batch and `dense_entries`
  expectations (the design: the batch does not know `d`; `dense_entries` reads `d - 1` members as a stack, D21), and the
  prototype's placeholders; `r4_partA.py` on the prototype: 223 ok, 6 failed, exactly the placeholders (C1's `<d>`,
  A2 x 3, A3, K1).
