# K7 part ABC: the reviewer's plan (2026-12-05, written before the handover)

The part ABC reviewer (Claude), a fresh agent. Against: `K7_DESIGN_NOTE.md` rev 2 (§2 A, B, C; §3; §5),
`k7/prose_edits.md` §2 and §3, `K7_DESIGN_REVIEW_r2.md` / `_r3.md`, `k7/partABC_progress.md`. Scratch:
`scratchpad/k7_partABC_reviewer/` (`abc/` = `f832a93a` + D1..D11 + ABC1..3 by `remake.sh`; `d/` = the same without
ABC; `out/` the records; `tools/` drafts). My tools: `k7/reviewer_tools/c_*`. One single-process run at a time, 4 GB
available first; `test_dispatch.py` by `-k` only (`partABC_records/dispatch_k.txt`).

## When the handover comes, in this order

1. **Freeze and start the suite at once:** `k6/reviewer_tools/b_snap.sh F`, then `c_suite.sh F runs/F` (`-v -n 2`,
   detached, PID; wait with `tail --pid`). About 35 min. Nothing else heavy beside it; read the diff and the handover.
2. `diff -rq` of `F/` against a remake (`BASE=8293413d remake.sh ABC1_new_test_modules ABC2_helpers ABC3_page`;
   part D is committed there, with D12, a docstring step my `abc/` lacks); `diff -r F/t3toolbox` against
   `git archive 8293413d t3toolbox`: **empty** (bar 6).
3. **Slow tier, serially:** `c_suite.sh F runs/slow T3TOOLBOX_SLOW_TESTS=1 -- tests/test_oracle_sweep.py
   tests/backend/test_uniform_curvature.py tests/test_sampling_uniform.py` (no `-n`).
4. **Docs on a copy from the commit:** `git archive <part D commit>` + ABC1..3 + `CHANGELOG.md`, `run_gate.sh` and
   `timed.py` copied in; steps `doctest-pages` and `sphinx` only. A warning under the other sessions' files is not ours.
5. **The floor** (`tttt`, single process): `test_junk_coverage.py`, `test_sampling_uniform.py`,
   `test_uniform_probing.py` (the three changed helpers' heaviest user).
6. **The mutants:** `partABC_registry_mutants.sh F` (29 rows: the record's counts); my `c_registry_self.sh F`;
   `r2_seed_check.sh` and `b_seed_counter.sh` on `tests/test_uniform_probing.py`; `c_page_follow.sh F`.
7. **The helpers' users, file by file:** `partABC_files_alone.sh` on a copy of `F` with `c_helper_log.py` at its
   root (`PYTEST_ADDOPTS='-p c_helper_log'`, `C_HELPER_LOG`): each file green alone, and who calls which helper.
8. **Static, while the runs go:** `b_fold.py d F` on the changed test files; `r4_static.py` (no library change);
   `TestTheTwinsWithJunk` byte for byte (`git diff` of `tests/test_sampling_typed.py`: none); line counts.

## The bars, each with its check

1. **The registry cannot pass vacuously.** `c_landing.py` (junk in every padded slot of every input, by prefix boxes
   of the ragged cores' shapes, not the registry's converter-of-ones; the real slots bitwise the clean Env's; the
   frontend objects hold the junked arrays; no input changed by running the rows); `c_rows` (every row: leaves > 0,
   clean vs junk, EQ or DIFF: **any non-known DIFF is a leak, reported at once**); the builder's 29 mutant rows
   (18 doors killed; finite-core control 0, non-finite 45; no-op writer; each helper's junk off; a new name in either
   `__all__`; a stale entry; a known row without a reason). **Mutants of the registry itself** (`c_registry_self.sh`,
   each crossed with the 17 door mutants and three of mine: `apply` = `ut3_apply_masks` unmasked, a finite leak
   downstream of the doors; `phantom` = the point's masks claim one more Tucker rank; `tanpad` = the frontend
   tangents' padding 1): `self` (the junk run compared with itself), `masks` (the real region read from the point's
   own masks), `padtan` / `leavestan` (a tangent output's padding, or its values, not checked), `wrongcall` (a
   frontend row calling another function than it names; caught by `c_names.py`, which wraps each named target and
   asserts the row reaches it).
2. **The frontend list.** `c_enum.py` (public methods of the uniform frontend classes) against `FRONTEND`;
   `c_extra_rows.py` runs the candidates not listed through the registry's own harness (the local model's other
   trial-tangent operations, a user's frame given to `local_model` / `newton_cg`, the uniform geometries' operations,
   `LeastSquaresBatch.take` / `unpack`, the corewise `mc_sgd`, `adam` on the manifold). The 4 known rows: their
   real slots equal, their padding junk, their reason true (G-2).
3. **The helpers.** `junk=True` / `'hostile'` default, the opt-out visible at the call (`grep junk=`: only the two
   controls' `'finite'`); the junk the same in both orders and not with a counter; `TestTheHelpersJunk` with n1's
   Tucker row; who uses each helper (step 7) against the note's list; every user green; no assertion lost (fold).
4. **Nothing lost.** `k3/reviewer_tools/r2_tally.py` of `runs/F_v.log.gz` against part D's reviewed run
   (`scratchpad/k7_build_reviewer/runs/F_v.log.gz`): NEW only `test_junk_coverage.py`'s 7; SAME everything else;
   `TestTheTwinsWithJunk` unchanged.
5. **The page.** Text against prose §2.1 to §2.3 (the one dash departure); each sentence against the built tests;
   `c_page_follow.sh` (a contributor adds a sampling function: red, then a case written from the page: green; the
   same function reading padding: red).
6. **The size.** Registry 442 lines, `_hostile.py` 85, the helpers' diff, the page +56: anything that is machinery
   the design does not have; `t3toolbox/` unchanged.

## Read fresh on the design (to weigh, not to block)

Recorded in the report, with evidence, once measured on `F`.
