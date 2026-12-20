# Carried over: the live parts of older notes

Copied verbatim on 2026-12-20, when the notes they came from were archived, so that this unit does not depend on
the archive. Headings are demoted; paths and line numbers inside are as they were written, and may name files
that have since moved (`dev/refactor/...` is now `dev/archive/refactor_notes_2026-12-20/...`,
`dev/validator/...` is `dev/archive/matcher_arc_2026-12-20/...`, `dev/howdoi/...` is
`dev/archive/howdoi_pages_2026-12-05/...`, `dev/simplification/...` is `dev/archive/simplification_surveys_2026-12-08/...`,
`dev/graded_boundary_messages/...` is `dev/units/engine_boundaries/...`). The unit's `README.md` says what each
section bears on.

---

## Loose ends of Part 1 (07 §7): verify each first; many are probably moot

_From `dev/refactor/07_REMAINING_PART1.md`, lines 1046 to 1194; now at `dev/archive/refactor_notes_2026-12-20/07_REMAINING_PART1.md`._

##### 7. Loose ends

###### Purpose

Small items that finished slices handed on and never reported closed, and nits found in passing. None changes a
design. Each can be done in a few minutes or folded into the nearest slice. They are listed so that a clean-up pass
can close them in one go; several are status unknown and need only a look.

###### 7.1 The old P20's leftovers

The Part 1 plan ended with P20 (deleting the old kernels), with a check-in with the maintainer before it. P20 ran early,
as K0 (`282b46a9`, 2026-11-25), without that check-in.

1. **The check-in on `t3_corewise_frame` and `ut3_corewise_frame`.** The plan: between P19 and P20, show Nick every
   use; delete them with every reference if unused, else keep them and say why (PLAN:2618-2621). The packing rulings
   moved it "after P19" (`TD`, packing rulings). P19 ends with the note listing the uses. Uses at `8530f679`
   [checked]: `t3toolbox/manifold.py:1408` (the frontend `COREWISE` geometry's frame), `t3toolbox/fitting.py:1025-1027`
   (`LocalModel`'s tangents on a corewise point sit at the four-store frame `(B, G, G, G)`; its queries run on the
   point `(B, G)`), `t3toolbox/uniform_manifold.py:1176`, `t3toolbox/backend/t3_linalg.py:794`; docstrings and
   doctests in `tv_operations.py` (506, 551), `sharing.py` (791), `probing.py` (264), `apply.py` (235), `entries.py`
   (252), a mention in `geometry.py` (276); tests `tests/backend/_curvature_oracles.py`, `test_curvature.py`,
   `test_geometry.py`, `tests/test_packing.py`, `test_sampling_functions.py`; the page
   `docs/contributor/parameters_not_closures.md`. Shaped by the audit's decision 3 (09). The slot it was scheduled in
   no longer exists; this document gives it "after P19" (S02 #39; S06 D; S11 #5, #6; S12 #10; S17 #33; S16 #18;
   S03 #44; S27 oddity 4).
2. **The `_by_old_order` test adapter** (`tests/backend/test_uniform_curvature.py:487`). It was to go at P20 with the
   `*_from_sweep` functions it paired with; K0 deleted those, and the adapter now only reorders the test's own
   arguments. Remove it [checked] (S11 #7; S02 #40).

###### 7.2 Items carried between the K slices, never reported closed

3. Checkers that read `value[i]` where a shape would do; a message saying `vectors[i]` to a frontend user who called
   `x.probe(ww)` (K1 → K3, K2 → K3) [unknown] (S02 #67; S17 #18).
4. `pack_batch`'s width check of a packed member, and `PackedVectors.pack` reading the widths only after
   `pack_vectors` has checked (K1 → K4, K2 → K4). Probably covered by `test_the_width_and_the_packed_members`
   [unknown] (S02 #68; S17 #21; S20 #16).
5. A `PackedVectors` with no edge given as a ragged apply or entries `c` (it met the engine's "the held Jp has shape
   ()" or numpy's reshape error); the backend batch's `_W` given a `PackedVectors` without naming `.unpack()`. K6 took
   the probe and apply helpers' half; these cases are not named anywhere as done [unknown] (S19 #1, #3; S22 #17;
   S01 #28; S02 #72).
6. K0's hygiene control: its three patch points (`_UNIFORM_MASKS`, `_mask_variable`,
   `ufv_masking.ufv_apply_variations_masks`) must follow K5's masking points; the scan floors in
   `tests/test_contractions_interpreter.py` (call sites `> 90`, vocabulary `> 60`, ...) were to be re-measured at K5,
   and K0's third floor "waits for the orchestrator's confirmation" [unknown] (S02 #75; S17 #14, #15; S22 #26).
7. Mutant gaps found by reviews: dropping `utv`'s re-mask (a second layer behind the exit mask) survived; `pack_batch`
   with `N=None` one too wide survived (probably killed since); K5 part R's C8, D7, F2 [unknown] (S20 #16; S22 #29).
8. K7's G-2 (the corewise `retract` is the only accepted call that differs in the guard matrix) and G-4 (a list
   member passing the ragged engine's checks and crashing later) [unknown] (S22 #20).
9. K3 part A review findings 1 and 2, "for the orchestrator": the numpy 1.22 rows of the refusal table, and a page
   line on how numpy reads a list. The local floor env (numpy 1.22) is older than CI's floor (numpy 1.26) [unknown]
   (S22 #24).
10. K6 design review: three test texts state the old arity of `aligned_padded_frame`
    (`tests/backend/test_padded_start.py`, `tests/test_dispatch.py`; lines have moved). Lines 48 and 719 of
    `test_padded_start.py` say "return two" of the public loops, which may be right (the loops return two; the
    member returns four) [unknown] (S22 #30).
11. K5 part R minors: two comment columns off in `optimizers.py`; KAD 156's test could assert "not the library's"
    [unknown] (S22 #29).
12. Optional, K5: a one-line comment on the probe `TestKpAtTTSlack`'s second control naming the entries subclass that
    drops it; a wider layered exit-mask test (judged unnecessary) [unknown] (S20 #15, #17).

###### 7.3 Small test nits

13. Three test comments point at notes by their old path and go stale with the archive move:
    `tests/_generic_twin.py:7` (`dev/graded_messages/scripts/graded_messages_prototype.py`),
    `tests/test_dispatch.py:3857` (`IMPL/P16_CI_FIX.md`), `tests/backend/test_uniform_curvature.py:1821`
    (`IMPL/M2_CI_FIX.md`). Better than re-pointing: replace each pointer by the one sentence it stands for [checked]
    (orchestrator, 2026-12-05).
14. `TestTheEngineShardsOverW` (`tests/test_contractions_sharding.py:204`) has no `skipUnless(jax)` though its
    `setUpClass` imports jax [checked] (S02 #56; S17 #36).
15. `tests/backend/test_curvature.py:1025`: `_flat_inner` is unused [checked] (S02 #57; S17 #35).
16. `tests/backend/_curvature_oracles.py:6`: "Two oracles" over three bullets [checked] (S17 #37).
17. Docstrings naming the removed `uniform_least_squares_problem`: `tests/backend/test_uniform_curvature.py` 25, 841,
    858, 1648, 1764 [checked] (S12 #9; S22 #5; S17 #34; S02 #23).
18. A history phrase about "the old kinds": `tests/_fits.py:19` and `tests/test_fitting.py:42` (`oracle.py:146` is
    P17's item 8; the others listed in K0 are gone) [checked]
    (S17 #12; S02 #23).
19. `tests/test_sampling_typed.py:180` and `tests/test_transposes_typed.py:209`: the comment "the uniform layer's
    index stays one (d,)+W array until K4, K5" is wrong (the uniform layer takes one array for good); the code is
    right, fix the comment [checked] (S19 #32).
20. `type_column()` (`tests/test_sampling_typed.py:423`) should refuse a repeated engine-table name
    (`len(rows) == len(set(names))`); the test at 448 compares sets, so a duplicated row hides [checked] (S14 #12).
21. `tests/test_data_preparation.py:831`: refusal row J4 for `entries_data_block_norms` runs
    `probe_data_block_norms((), [a[0] for a in v])`, not the call its message names [checked] (S21 #29).
22. `tests/test_equality_semantics.py:96`: "deterministic sweep: bitwise too" now checks only real slots [checked]
    (S23 F).
23. Optional: `test_dispatch.test_jit_ragged_local_model_parameterized_kind` could assert that the eager products
    differ (`2w` gives four times `w`'s) [checked: absent] (S12 #24; S02 #58).
24. Dispatch coverage: `tests/test_dispatch.py` has no rows for `PackedVectors` or the frontend batch under `jit`
    (covered in `test_packed_frontend`); more generally, check that every new public backend function has a dispatch
    row (the house rule) [unknown] (S19 #30; S04 #21).
25. Optional test hygiene: fold the 16 test files' private junk helpers (`_corrupt`, `junked`,
    `packed_with_garbage`, `GARBAGE`) into `tests/_junk.py` (finite junk); a direct junk test of the unshared
    `ut3svd` [not checked] [placement uncertain] (S21 #27; S23 F).
26. P10 asked that P11's sharding test include the unsummed blocks (`sum_over_samples=False`); the sharding test has
    none (each unsummed literal is swept by the contract tests) [checked] [placement uncertain] (S11 #15).
27. Optional: 372 test lines exceed 120 columns; no rule sets a width for tests (KAD 111) [placement uncertain]
    (S19 #33).
28. Two tests owed by `TD` row 8.1 (`⟨p, JtJp⟩ = Jp_norm_sq`; `g` the derivative of `f` by finite differences with a
    random weight): probably landed (`Jp_norm_sq` appears in five test files); confirm [unknown] (S03 #48).
28a. `tests/test_fitting.py:620` (`TestUniformLayerLocalModel.test_same_frame_guard`): `default_rng(0)` seeds only
    the batch; both `TuckerTensorTrain.randn` calls and `UNIFORM_MANIFOLD.randn` draw from the global `np.random`
    stream and the class has no seeding `setUp`. Add `np.random.seed(0)` [checked] (KAD 135; S01 #17).

###### 7.4 Small library nits

29. `t3toolbox/backend/optimizers.py:1091`: the arity message reads "returned a NoneType"; "returned None" reads
    better [checked] (S21 #28).
30. A message for `stack_shape=2` reads "got a int" [not checked] (S17 #40).
31. `_check_data`'s `except` branch rebinds the parameter `what` (harmless) [not checked] [placement uncertain]
    (S17 #39).
32. `t3toolbox/backend/optimizers.py:2491`: `x_norm`, a display figure, reads a uniform iterate's padding (known
    gap G-2 of the corewise-mask plan). Since the padding fixes, only a junk-padded `x0` may reach it [unknown] (S23 F).
    Also listed among the defects after Part 1 (`08_ROADMAP.md` §1b).
33. `UNIFORM_MANIFOLD.random_orthogonal` did not get `zero_padding`; a `SharedGeometry` over a ragged base with
    `zero_padding=False` raises `TypeError` [not checked] [placement uncertain] (S23 F).

###### 7.5 Tools, gate and CI

34. CI's documentation-doctest step (`.github/workflows/tests.yaml:61-63`, `python -m doctest $(ls ...)`) stops at the
    first failing page and hides later failures. The gate runs pages one by one since K1; CI was left "for the
    maintainer's attention after the arc" (KAD 57) [checked] [placement uncertain: may be a question for 09] (S18 #17;
    S01 #20). The question is asked as `09_DECISIONS.md` A20.
35. The slow test `tests/backend/test_optimizers.py:1758` (`test_the_remainder_is_small`) is switched on by
    `T3TOOLBOX_SLOW_TESTS` but neither `CLAUDE.md`'s command nor the gate's `slow` step runs its file; include it or
    say why not [checked for `CLAUDE.md`] (S09 #1).
36. The gate's tools now live in `dev/refactor/tools/` (`run_gate.sh`, `timed.py`, `versions.py`, `inventory.py`,
    `inventory_names.json`, and the small `tally`, `any_table`, `kept_text_check` tools). `run_gate.sh` computes the
    repository root as three folders above itself (line 57), and `inventory.py` likewise (line 93);
    `dev/refactor/tools/` is also three deep, so this should hold; confirm on first use (S23 §1).
37. Gate known limit: a descendant that ignores SIGTERM outlives a timed-out step, and the lock is released; after a
    timed-out step check `pgrep -f pytest`. Optional fix: kill what is left of the process group. Also, the pytest
    flags `-rfEs` count the expected failure but do not name it (`-rx` would) [not checked] [placement uncertain]
    (S09 #3, #16; S02 #60).

###### Caveats for loose ends

- Machine and gate practice (memory: `-n 2`, `-n 1` below 1.5 GB free, nothing beside the suite; hold pushes while
  a CI run is being read; stale bytecode after same-size edits — use `python -B`) are in `10_PROCESS.md` (S02 #83-85).
- Recorded limitations, not to be "fixed" without a decision: a sample with no jet axes, given at a jet shape, has its
  first `W` axis scaled as a jet axis by the direction rescalings (not closable without `len(W)`); a bare packed array
  built for other mode sizes at the same `N` is accepted by the uniform backend and read wrongly (only the frontend
  closes it); a `None` leaf in a `mask=` tree is accepted silently; the frontend `LeastSquaresBatch` constructor accepts any member kind until `check` or the
  model's build (S02 #80-82; S21 #19-23; S20 #10; S23 F; S01 #26).
- Test practice from K5: a gate test across `W` uses `W ≥ 5` (S20 #12, #13). The dense reference accepts a probe full weight whose modes
  disagree in their size-1 `W` pattern while the engine refuses it; test that as a refusal on its own; keep the
  reference independent of the engine (S22 #32, #33; S18 #21).


---

## Question A20

_From `dev/refactor/09_DECISIONS.md`, lines 492 to 498; now at `dev/archive/refactor_notes_2026-12-20/09_DECISIONS.md`._

###### A20. CI's documentation step stops at the first failing page

`.github/workflows/tests.yaml` runs `python -m doctest` over all documentation pages in one call, which stops at the
first failing file and hides later failures. The local gate runs each page alone since K1 (KD 57), when a red page
hid another for two parts; CI was left "for the maintainer's attention after the arc". Change CI the same way? A few
lines. If unanswered: as is. (The work item is `07_REMAINING_PART1.md`, section 7.5, item 34.)
