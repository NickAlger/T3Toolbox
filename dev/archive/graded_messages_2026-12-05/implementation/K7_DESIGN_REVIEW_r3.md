SIGN OFF. Round 2's three should-fix findings and ten minors are closed on a prototype I remade myself; one new minor below, for the builder.

# K7 design review, round 3

Reviewer 2 (Claude), 2026-12-05, of `K7_DESIGN_NOTE.md` revision 2, `k7/prose_edits.md` and `K7_DESIGN_RESPONSE_r2.md`,
with decision 180, on `d4b76690` (the library unchanged since `126b2b90`). **Prototype:** `scratchpad/k7_reviewer2/r3/`
= `git archive HEAD`, then `k7/proto_lib.py` (all six parts), then `k7/helpers_hostile.py`, then the registry draft
copied into `tests/`.

## 1. Round 2, checked

- **The registry:** 7 tests, 108 subtests, 2.3 s; `case_count()` = 22 enumerated names, 35 frontend entries, 64 rows,
  4 known. As stated.
- **m1 (every edit asserted) and the mutants:** I reran the designer's `k7/r2_registry_mutants.sh` on my tree. All 22
  rows have the record's failure counts:
  - every one of the 18 mutants killed;
  - the finite-core control 0, so its edit now really applies (the tool asserts it);
  - the junk writer writing nothing 44;
  - `_fits.uniform` with its junk off 2, both in `TestTheHelpersJunk` (the batch and the start).
- **S1:** `TestTheTwinsWithJunk` is kept, and the note and prose §3.1 say what each test is for. `TestEachTwin` is gone
  from the note.
- **S2:** F6 sits at the end of `_require_ragged_engine_sample`, for `kind != 'entries'`.
  - `members_today.py` on my tree is identical to `members_r2_tD.txt`: the oracle's sums-only query now gives the same
    `TypeError` for all five member kinds.
  - My `r2_partD.py`: `f` and `y_block_sumsq` are refused alike, and a traced jax sample still runs under `jit`.
- **S3:** `r2_seed_check.sh` on `test_uniform_probing.py` gives the same junk in both orders, 17 of 17 tests.
  - **The tool can fail:** with revision 1's module-global counter put back into `_hostile.rng()`, it reports
    0 of 17 the same.
- **m2:** `g1_check.py` and my `r2_partD.py` (3) agree. A tangent at other rank masks, built under `unsafe()`, is
  refused in safe mode, in unsafe mode and under `jit`, with the words "its frame has other rank masks, a different
  tangent space". Junk in the padding is accepted, bitwise, also under `jit`. The P19 line names both halves (prose
  §5).
- **m4:** the bucket and its two tests are gone. G-3's sentences stay, and the rule no longer says "registered".
- **m5 to m10:** read in the drafts.
  - One junk module (`_hostile.dirty` with an optional generator); a table of lambdas instead of `eval`.
  - `TestTheHelpersJunk`.
  - Checklist item 3 covers every uniform op.
  - The controls' `junk='finite'` is in their own methods. `test_sampling_uniform.py` passes whole under design B:
    27 passed, 2 skipped, 5,357 subtests, 55 s.
  - The clean padding asserted zero, and the trial tangent added to the landing check.
  - "Padding zero" claimed only where a row names it.
  - One exact-local-model row.

## 2. New finding (minor, for the builder)

- **n1.** `TestTheHelpersJunk` checks the start's TT supercore only (`start[1]`). Add the Tucker one (`start[0]`
  against `e.real['point'][0]`): one row.

## 3. For the build

**Do the note and the prose stand on their own for fresh builders?** Yes.
- Every library change that is code is scripted (`proto_lib.py`, each edit asserted once).
- The texts that are not code are in prose §1 in full: E7, E8 and E9's fixes, `frame_form`'s paragraph, the `Raises`
  items and the `corewise_equal` docstrings.
- The two test modules exist as drafts that run green; the helper edits are scripted (`helpers_hostile.py`).
- Part D's tests are described row by row in note §5, with their drafts (`g1_check.py`, `store_refusals.py`,
  `members_today.py`, `s4_fixes.py`).
- A builder should not read the plugin's files (`proto/plugin_withdrawn/`, `b1_runs.sh`, `m1_*`, `meta_mutants.sh`);
  the note's working-files table marks them as withdrawn.

**Parts and order: two parts, as the orchestrator leans, on `k7-wip`, as step scripts.**
- **Part D first:** the library (G-1, F1 to F6, S4, E7 to E9, G-3 and the docstrings) and the tests that pin it,
  including the replaced `test_a_store_given_as_a_sequence_of_cores` and `test_pickle`. It changes library behaviour
  (new refusals, one bug fixed), so it should be reviewed alone.
- **Then A+B+C:** the registry, `_hostile.py`, the helpers, the two controls and the page. It changes tests and one
  page only.
- **Why not one part:** the registry depends on D (its G-1 rows fail on today's library), so D must land first in
  any case. Splitting costs one more review and keeps each diff small: a library diff, and a test-only diff.

**What each build review checks first.**
- **Part D:**
  - the built library against a `proto_lib.py`-applied tree (`diff -r`): the only differences should be the
    prose-only texts listed above;
  - `members_today.py`, `store_refusals.py`, `g1_check.py`, `s4_fixes.py` and my `r2_partD.py` on the built tree,
    against their `_tD` / `_lib` records;
  - the G-1 regression test in its three modes, with its words;
  - F6's row through the oracle's sums-only query;
  - the suite's tally against K6's log: only the new nodes, and the one replaced test.
- **Part A+B+C:**
  - `r2_registry_mutants.sh` on the built tree: 22 rows, the record's counts;
  - `r2_seed_check.sh`, and the same tool with a counter-based `rng` failing;
  - the 14 helper files and `test_dispatch.py`'s 21 helper tests by `-k` (the list is in the carryover), never the
    file whole;
  - `TestTheTwinsWithJunk` still present;
  - n1;
  - the page's doctests and Sphinx on a copy made from the commit (`K_BRIEF.md` on the other sessions' pages).

## 4. What I ran

All on the remade `r3/`, one run at a time:
- the registry;
- `r2_registry_mutants.sh` (22 rows);
- `r2_seed_check.sh`, and its counter mutant;
- `members_today.py`, `g1_check.py` and my `r2_partD.py`;
- `test_sampling_uniform.py` whole.

No suite. Nothing left running.
