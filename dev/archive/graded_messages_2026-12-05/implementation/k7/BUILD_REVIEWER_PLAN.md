# K7 build review: the plan (the build reviewer, 2026-12-05, before part D's handover)

Written before the handover, against the design (`K7_DESIGN_NOTE.md` rev 2, `k7/prose_edits.md`, `K7_DESIGN_REVIEW_r3.md`
§3). Scratch: `scratchpad/k7_build_reviewer/` (`base/` = `git archive f832a93a` (library = `126b2b90`), `lib/` = base +
`proto_lib.py`, `abc/` = lib + `helpers_hostile.py` + the registry draft, `out/` the records). My tools:
`k7/reviewer_tools/b_*`. One single-process run at a time, 4 GB available first; `test_dispatch.py` by `-k` only.

## At the handover, in this order

1. Freeze the working tree (`k6/reviewer_tools/b_snap.sh F`), then start the suite on it at once (`b_suite.sh`-style,
   `-v -n 2`, detached; about 40 min). Read the diff and the handover while it runs; no second run beside it.
2. Remake from the steps (`k7/steps/remake.sh`) and `diff -rq` against the frozen tree; `diff -r` of the built library
   against `lib/` (expected: only the prose-only texts, E7, E8/E9, `frame_form`'s paragraph, the `Raises` items, the
   `corewise_equal` docstrings).

## Part D's bars and their checks

1. **The guard** (`b_guard.py`, base vs built, diffed): 2 uniform geometries x {Gauss-Newton, exact} x every operation
   that takes a trial tangent (7, and the 2 curvature ones on the exact model) x the tangent's frame {own, value copy,
   finite junk in every padded slot, inf/nan junk, one real slot moved, other rank masks built under `unsafe()`, other
   mode sizes, padded wider, a `K = (2,)` stack at the junk frame} x {safe, unsafe, jit}. Expected on the built tree:
   junk, copy and the K stack accepted in every mode with the own frame's values (array_equal; jit against jit), the
   corewise `retract` excepted (G-2, the known padding pass-through); moved refused in safe mode only ("at a different
   frame"); masks and sizes refused in all three modes with the designed words; the ragged rows (MANIFOLD, COREWISE)
   and a ragged tangent on a uniform model with today's words. Cost: `gn_hessian` per call, own frame and a copy,
   base vs built (the prototype: 5.84 / 5.88 ms own, 6.21 / 6.24 ms copy: noise).
2. **Every refusal is the table's** (`b_refusals.py`; expected words written from the prose table, compared whole):
   F1 to F4 through 9 readers each (engine, twin, `frame_shape`, `frame_stack_shape`, `frame_padded_width`, the
   oracle's `f` and sums-only query, `geometry._require_frame_form`, the frontend `_frontend_frame`), every store
   (`U`, `L`, `R`; `G`), five wrong containers; F5/F5b/F5c on all six faces (the frontend two, the backend four,
   `apply_rescale_direction` included), five non-members and three numbers; F6 through the engine (probe, apply),
   `t3_probe`, `t3_apply`, `tv_probe_transpose`, the oracle's `f` and sums-only query; E7 (both layouts, an apply
   transpose's `Jp`), E8 on a frame padded unequally (`rL=3, rR=5`), E9 on a point padded wider; C3, C4c, C8. Every
   named fix run to its end (no second refusal; bitwise where the call only moves, 1e-12 through a converter); under
   `jax.jit`: traced stores, a traced ragged sample, the sums-only query traced, the rescalings traced. Plus the
   designer's `members_today.py`, `store_refusals.py`, `g1_check.py`, `s4_fixes.py` and `r2_partD.py`, against their
   records (all reproduce on `lib/` today, byte for byte). The type of each by the exception rule.
3. **Nothing that ran is refused beyond the note** (`b_sweep.py`, 1,396 malformed calls, base vs built, `--diff`):
   odd members (array-likes, numpy and Python scalars, `Fraction`, `Decimal`, subclasses, jax) through 14 routes, odd
   stores (lists, mixed, object arrays, generators, jax, slices) through 7 readers on 4 forms. On `lib/` today: 506
   rows change, 320 of them RUNS -> refused, every one inside the note's rules (F1 to F6); none refused -> RUNS.
   The built tree must give the same diff; anything else is a finding.
4. **No value moved.** Part D adds checks and changes one guard; no check writes data. Compared base vs built:
   `k5/reviewer_tools/k5_values.py` (the uniform surface, every output whole), `k6/reviewer_tools/k6_today.py`
   (658 rows of the jets and data preparation), `b_guard.py`'s accepted rows, `b_refusals.py`'s fix rows; and the
   suite green. A per-call witness of the suite is out of proportion here (no computation changed).
5. **The tests able to fail** (`b_mutants_D.py`, 26 mutants, each edit asserted once, each against the tests the
   handover names, then against the whole files if it survives): the guard unmasked / one side masked / reading the
   model's frame twice / without the mask compare / without the size compare / structural only in safe mode;
   `frame_form` without either layout's check, or checking the second store only; each of the six rescalings without
   the member check, the number check gone; F6 gone, F6 on the entries index too; the old words of E7, C3, C4c, C8,
   E8/E9 without the widths, E8's `rL`/`rR` and `nD`/`nU` swapped; K5's X12 (the TT widths read off the other store,
   for the carried bond-width test); `_masked` without `dtype=bool` (the float masks). **The tally** against K6's final
   log (`k6/partR_suite_v.log.gz`: 2,047 passed, 7 skipped, 1 xfailed, 95,856 subtests) by node and label
   (`k3/reviewer_tools/r2_tally.py`); expected to differ: new nodes of part D, `test_a_store_given_as_a_sequence_of_cores`
   replaced, `test_pickle` rewritten, the word rows of `test_ragged_sequences.py` (E6/E7, E8-E10, the held rows),
   `test_jets.py` (C3, C8, C4c), `test_fitting.py` (the guard), `test_data_preparation.py` (F5b/c). The fold
   (`b_fold.py`) on every changed test file: no assertion lost.
6. **Texts:** the changed words, old and new, complete in the handover's list for P19 (E7, E8, E9, C3, C4c, C8, the
   guard's two halves, F1 to F6 as new refusals); docstring sentences checked true (G-3's two, by the arithmetic;
   `corewise_equal`'s, by a `nan` object); `r4_static.py` base vs built: on `lib/` the diff is one import edge
   (`fitting -> backend.ufv_masking`) and one `typ.Any` (`jets._require_sample_members`' sample), both designed;
   anything else is a finding. Module doctests of the changed modules.

## Part ABC's bars (tools readied)

- The registry cannot pass vacuously: `k7/r2_registry_mutants.sh` on the built tree (on `abc/` today: 22 rows equal to
  `records/r2/r2_registry_mutants.tsv`, every edit asserted); where a test-side edit no longer applies, the same mutant
  rewritten against the built text. Also by hand: a new name in a twins' `__all__`, a stale entry, a known row
  without a reason, each failing.
- `TestTheTwinsWithJunk` present and unchanged; the helpers' junk seeded by the test: `r2_seed_check.sh` (on `abc/`:
  17 of 17 the same) and `b_seed_counter.sh` (a module-global counter put back: must give 0); n1 (the Tucker
  supercore in the helpers' landing test).
- The two controls' `junk='finite'` in their own methods only; `test_sampling_uniform.py` whole; the 21 helper tests
  of `test_dispatch.py` by `-k` (carryover's list); the 14 helper files come with the suite.
- The page (§2.1 to §2.3 of the prose) read against the code; its doctests and Sphinx `-W` on a copy made from the
  commit (`git archive`, plus the part's steps, `CHANGELOG.md`), never the working tree.
- The size built against the size designed (registry about 440 lines, `_hostile.py` about 80, helpers about 40).

## Read fresh: points on the signed-off design (to weigh with the build, not to block it)

- **q1.** A trial tangent at the model's frame **padded wider** (`n=5, r=5` against `n=4, r=4`, same real slots) is
  refused with "its frame has other rank masks, a different tangent space": the masks differ only in length. Today
  it gets "different core shapes". The new words are not true there (same ranks, same tangent space); refusing it is
  right (structural). Comparing the masks only once the supercore shapes agree would keep today's words.
- **q2.** F6's promise "a batch gets one verdict whatever is asked of it" holds for non-array members, but a **number**
  member still runs through the oracle's sums-only query (`y_block_sumsq`) while the engine refuses it (the shape's
  `ValueError`). Pre-existing, unchanged by K7; one `np.ndim(w) == 0` there would close it.
- **q3.** F3/F4's condition says "one array"; the code refuses any store that is not a tuple or a list (a generator,
  a `map`, `None`, a `PackedVectors`), which ran in four readers today. Within the rule's spirit; P19's line should
  state the rule ("a store that is not a tuple or a list"), not the example.
- **q4.** The guard masks both frames on every call, also when `p.frame is frame` (the masked arrays then unused):
  measured as noise; not a finding.
