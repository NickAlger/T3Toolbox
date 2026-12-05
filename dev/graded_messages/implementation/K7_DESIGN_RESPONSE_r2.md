# K7 design, response to review round 2

The second K7 implementer, 2026-12-05. Answers `K7_DESIGN_REVIEW_r2.md` under decision 180, which takes every finding.
The maintainer confirmed the lean design (decision 178).

`K7_DESIGN_NOTE.md` is now at revision 2: "provisional" and the section on the maintainer's choice are gone, and §4
"Considered and not recommended" is kept. `k7/prose_edits.md` changes with it.

How it was checked:
- The drafts were rerun on a scratch tree: `proto_lib.py` (all six parts) plus `helpers_hostile.py` plus the registry.
- The registry: 7 tests, 108 subtests, 2.0 s. It has 22 enumerated names and 35 frontend entries, which make 64 rows,
  4 of them known.
- Records are in `k7/records/r2/`.

## Should-fix

- **S1: `TestTheTwinsWithJunk` is kept** (note §2 A, §5; prose §3.1). The note now says what each test is for:
  - the class compares the 19 twins with their ragged twins at a stack (`C = (2,)`, `K = (2,)`), under hostile junk;
  - the registry compares clean against junk, unstacked, and adds the frontend.
  - The false reference to `TestEachTwin` is removed.
- **S2: F6 moved into `_require_ragged_engine_sample`**, after the entries count, for `kind != 'entries'` (prose §0 and
  §1.7; `proto_lib.py` part `F6`).
  - `members_today.py` now has a row for the oracle's sums-only query (`y_block_sumsq`).
  - Today that query **runs** on all five member kinds. With the moved check it gives the same `TypeError` as every
    other reader (records `members_r2_base.txt`, `members_r2_tD.txt`).
  - Test row: note §5.
- **S3: the helpers' junk is seeded by the test.** `_hostile.rng()` is keyed to the test's id (`PYTEST_CURRENT_TEST`,
  its phase stripped) and to a counter that resets when the test changes.
  - Measured: `test_uniform_probing.py` run in its own order and in reverse order gave identical junk in 17 of 17
    tests (`r2_seed_check.sh`, record `r2/seed_check.txt`).

## Minors

- **m1: every mutant edit is asserted to apply** (`r2_registry_mutants.sh`, record `r2/r2_registry_mutants.tsv`).
  - The registry kills all 18 mutants.
  - The finite-core control now really applies, and gives 0 failures: with finite junk in the cores the product
    mutant survives, as it should.
  - The junk writer writing nothing gives 44 failures.
  - `_fits.uniform` with its junk off gives 2.
  - Revision 1's finite-core figure came from a hand edit, not from the tool the note cited; the note now says so.
- **m2: G-1's regression test.**
  - The tangent at the other masks is built under `unsafe()`, then the model is called in safe mode, unsafe mode and
    under `jax.jit` (`g1_check.py`, records `g1_check_r2_*.txt`).
  - Today: safe mode refuses only numerically, while unsafe mode and `jit` **accept**. With the fix, all three refuse,
    with the words "its frame has other rank masks". The words say "other mode sizes (...)" only when those differ.
  - The note states that a difference of rank masks is structural.
  - P19's line names both halves of the released bug: the false refusal of frames that differ only in their padding
    (safe mode), and the silent acceptance of frames of other masks (unsafe mode and `jit`).
- **m3:** the "57%" is now attributed to round 1's 142-helper run. The four helpers' exposure is stated as not
  measured.
- **m4:** the `PRECONDITION` bucket and its two tests are dropped. G-3's two sentences stay, and the rule's third
  option no longer says "registered".
- **m5:** there is one junk module. The registry uses `_hostile.dirty` with its own generator, and `_hostile.dirty`
  now writes into a copy of the array's layout. The tensor-method rows are a table of argument lambdas instead of
  `eval`.
- **m6:** `TestTheHelpersJunk` asserts junk in every padded slot of the output of `_fits.uniform` (its batch and its
  start), `_fits.frontend_batch` and `_derivative_data._packed`, and that `UniformCase`'s default is `'hostile'`.
- **m7:** checklist item 3 now covers every uniform op: finite garbage where the op masks by a product, `inf`/`nan`
  where it selects. A sampling name or a frontend entry point also gets a registry case.
- **m8:** `junk='finite'` is set only in the two control methods; the class's `setUp` stays hostile. With that,
  `test_sampling_uniform.py` passes whole under design B: 27 passed, 2 skipped, 5,357 subtests.
- **m9:** two checks strengthened.
  - The clean inputs' padding is asserted zero, and the trial tangent's frame and variations are included in the
    landing check.
  - "Padding zero" is now stated only where the row names its output's padding; the engine's and the oracle's rows
    are held equal to the clean run instead.
- **m10:** taken, one row for the exact local model (`hessian='exact'`).

## Not taken

Nothing.
