# Coverage check C: survey reports 15 to 27 against `07`, `08`, `09`, `10`

Checked 2026-12-06 against `dev/refactor/07_REMAINING_PART1.md`, `08_ROADMAP.md`, `09_DECISIONS.md`,
`10_PROCESS.md` (and, where an item is a design limit, `03`/`04`). Method: each item of section 5 (and of section 7
where it is an unresolved item; report 27: sections 4 and 5) was searched by its names and its survey citation
(`S15 #3`, "survey 15, item 3", "survey 26, O-n"), the hit read, and the code checked with `grep` where that settled
it. Items a report marks done or closed, and items found closed in the code, count as present.
`dev/howdoi/` and `dev/validator/` items count as present when the roadmap points to their file.

## 1. Counts

"Present" includes the items listed as "present but wrong". "Missing" means absent from all four documents.

| Report | Items checked | Present | Missing | Present but wrong or misleading |
|---|---|---|---|---|
| 15 packing investigation | 28 | 28 | 0 | 1 (item 25: stale line number) |
| 16 packing plan | 30 | 30 | 0 | 0 |
| 17 slices K0, K2 | 40 | 40 | 0 | 0 |
| 18 slice K1 | 22 | 21 | 1 (item 19) | 1 (item 22) |
| 19 slices K3, K4 (33 items + the 5 of §5.6) | 38 | 37 | 1 (half of item 25) | 1 (§5.6, the seeding) |
| 20 slice K5 | 22 | 21 | 1 (item 11) | 0 |
| 21 slices K6, K7 | 30 | 30 | 0 | 1 (items 26/30: pointer to 09 leads nowhere) |
| 22 K carry-over notes | 34 | 33 | 1 (item 27, the same as 18 #19) | 0 |
| 23 process and last day (sections A to I, counted per bullet) | 41 | 41 | 0 | 0 |
| 24 how-do-I (128 findings + 27 other items) | 155 | 155 | 0 | 10 (findings 106, 116–119, 121; 25, 26, 52, 78) |
| 25 matcher plan (31 + first step + doubt 11) | 33 | 32 | 1 (doubt 11) | 2 (items 12, 13) |
| 26 handoff and backlog (O-1 to O-51) | 51 | 51 | 0 | 0 |
| 27 commits and code (§4: 3, §5: 14) | 17 | 17 | 0 | 0 |
| **Total** | **541** | **536** | **5 (4 distinct)** | **16 (in 8 corrections)** |

**The known cases, all found:**

- Survey 21 #26 (junk-in checker): in 08 §5e item 38, but its pointer to `09` leads nowhere (W1).
- Survey 21 #30 (the `project` alternative): in 08 §5e item 38, "may be dropped". Not asked in 09 (W1).
- CI's page-doctest step: in 07 §7.5 #34, 08 §5f #41, 09 A20 and 10 §9 #14 (four copies; see the note at the end).
- `CLAUDE.md`'s slow-tier command (survey 20 #1): in 07 §4 #19 and §6.11 #93.
- `testing_strategy.md` and the engine's docstrings stating the plain rule (survey 21 #9): in 07 §6.9 #77, #78. The
  line numbers in #77 (`sampling_variables.py` 208, 741, 1687; 353, 1597) are right at HEAD.
- Riemannian Adam in the deferred ledger (survey 23 E): in 07 §6.11 #99 and 08 §5c #7.
- Release-note lines owed by the pieces of 2026-12-05 (survey 23 D): in 07 §6.1 #4, §6.2 #22–23, §6.4 #33, #35.
- `packing` and `PackedVectors` in `docs/api_reference.rst` (survey 22 #6): in 07 §6.8 #69.
- `OPEN_QUESTION_extension_surface.md` reads as open (survey 26 §7.3, O-39): in 09 A7 and 07 §6.11 #97.

## 2. Missing items

**M1. K1's unfinished weights audit.** Source: survey 18, item 19; survey 22, item 27. Note:
`dev/archive/graded_messages_2026-12-05/implementation/K1_part5_HANDOVER.md` §8 ("Not done"). The
positional-binding extension of `k1/diff_audit.py` was never done: an old-to-new callee map, with positional
arguments bound by `inspect.signature`, tested on a planted case. The whole-K1 weights audit with the reasons of
parts 1 to 4 merged (`k1/full_weight_reasons_k1.tsv`) was not done either. K1 was approved without them: reviewer 10
judged the structural argument enough, since a full weight has `r`'s rank, so a block table passed as a full weight is
refused wherever the data have a sample or stack axis. Probably moot, but nowhere recorded.
Belongs: `08_ROADMAP.md` §5f, appended to item 45 ("Verification debts"):

> Also from K1: the positional-binding extension of `k1/diff_audit.py` and the whole-K1 weights audit with merged
> reasons were never done; reviewer 10 judged the structural argument enough; probably moot, drop after a look
> (`dev/archive/graded_messages_2026-12-05/implementation/K1_part5_HANDOVER.md` §8; survey 18, item 19; survey 22, item 27).

**M2. Mixed edges cannot be packed.** Source: survey 20, item 11. Note: `.../implementation/K5_partR_HANDOVER.md` §2
(`TestTheUniformEdgeOfOne`, rows 6→4, 8→4, 4→2). On the uniform layer, a probe `y` or full weight whose modes have
different size-1 `C` patterns cannot be held in one packed array, so those inputs are ragged only. This is a known
limitation, not a bug. Today it appears only as a design limit in `04_DESIGN_data_space_and_packing.md:237`.
Belongs: `07_REMAINING_PART1.md`, "Caveats for loose ends", appended to the "Recorded limitations" bullet:

> ; a probe `y` or full weight whose modes differ in their size-1 `C` pattern ("mixed edges") cannot be packed into one
> array, so it stays ragged only (`IMPL/K5_partR_HANDOVER.md` §2) (S20 #11)

**M3. jax 0.4.30's `pjit` `Leaf` rebuild (the second half of survey 19 #25).** Note:
`.../implementation/K4_partA_HANDOVER.md` lines 294-295; KAD 132 ("left as found"). jax 0.4.30's `pjit`
explain-cache-misses path (a debugging option) rebuilds pytrees from a class named `Leaf`, which `common._rebuilt`
does not let through. 08 §5f item 40 has the other half (the `repr` error) but not this one.
Belongs: `08_ROADMAP.md` §5f item 40, after "...surfaces as an `AttributeError` from its `repr`;":

> jax 0.4.30's `pjit` explain-cache-misses path (a debugging option) rebuilds from a class named `Leaf`, which
> `_rebuilt` does not let through ("left as found", decision 132);

**M4. Stale memory notes.** Source: survey 25, doubt 11; survey 24, last doubt. The maintainer's Claude memory note
`validator-plan.md`, and the memory index, say the plan's branch is "not merged anywhere". It was merged into
`graded-messages` at `2200e159` (2026-12-05). `howdoi-docs-project.md` was the only place saying the promoted findings
are owed after Part 1; 08 §1 now says it. Memory notes outside the repository mislead new sessions the same way
`CLAUDE.md`'s stale pointers do (07 #91). Belongs: `07_REMAINING_PART1.md` §6.11, after item 91:

> 91a. The maintainer's memory notes go stale with this consolidation too: `validator-plan.md` says the plan's branch
> is "not merged anywhere" (merged into `graded-messages` at `2200e159`); refresh them with item 91, sooner than P19
> [checked] (S25 doubt 11; S24 doubts).

**Checked and not missing** (in case another checker flags them):

- Survey 22 #22 (the registry self-mutants): closed. `K7_partABC_REVIEW_r1.md` §2 found that `leavestan` is now
  caught, `wrongcall` is caught by `c_names.py`, and every library mutant is still killed under `self` and `masks`:
  "no single point of vacuity". The second half (the guard masks before the `is` fast path) is in 08 §4d #27.
- Survey 23 I (the frontend `rescale_coordinates` message for a sample of the wrong form): closed. Since K6/K7 a
  single array raises a `TypeError` naming the fix (`backend/data_preparation.py`, `probe_rescale_coordinates`).
- Survey 23 F ("not run in the pieces"): covered by each piece's green CI (floor and examples legs) and by the release
  gates of 08 §7.
- Survey 16 #29 (caveats for later slices): design facts, kept in 03 (line 925, the engine's blind spot), 04 (lines
  461, 487, 733) and 09 C.10 (row "core padding is assumed finite").

## 3. Present but wrong or misleading

**W1. 08 §5e item 38 points to `09_DECISIONS.md` for the junk-in checker, and 09 has no such entry** (survey 21,
items 26, 30). `grep` of 09 for the checker, "test-only" or Q5 finds nothing. The `project` alternative is asked
nowhere either. Correction: add to `09_DECISIONS.md` §A.5:

> ### A23. A public junk-in checker, and the `project` alternative
>
> K7's reviewer suggested a public tool for backend users who write their own uniform functions: it puts junk in the
> padding and checks that the output does not depend on it, as `tests/_hostile.py` and `tests/test_junk_coverage.py`
> do for the library. The reviewer proposed keeping it test-only and recording it "for the maintainer"; you were never
> asked (`GM/implementation/k7/REVIEWER_PRENOTES.md` §6 Q5). Also never put to you: the junk-rule survey's
> alternative for `UNIFORM_COREWISE.project` (return the whole tangent as given; fix the leak in `retract` only),
> which KD 191 and 203 did not take. Build the checker, or drop it? Drop the alternative? If unanswered: neither is
> built, and both stay in `08_ROADMAP.md` §5e item 38. (Survey 21, items 26, 30.)

**W2. 08 §5b "Need the maintainer (`09_DECISIONS.md`)" names the gauge group, and 09 holds only part of it.** 09 A13
has 29 and 120, and A19 has the reciprocal guard. The how-do-I findings 106, 116, 117, 118, 119 and 121, all marked
"Q" in survey 24 §5.1, and the idea of a both-gauges or "centre-k" check, are not in 09. Correction: add to §A.5:

> ### A24. Mirrored gauges (how-do-I findings 106, 116 to 119, 121)
>
> A reversed tangent is in the mirrored gauge. `MANIFOLD.inner`/`norm` (and their uniform and shared twins) refuse it
> in safe mode, though its value is right (106, 116). The inner product of a library-gauged and a mirrored-gauged
> vector is wrong by 8–83%: safe mode refuses it for the wrong stated reason, and unsafe mode is silent (117). Tangent
> `allclose` compares coordinates (118). The weighted metrics check no gauge (119). `MANIFOLD.project` changes a
> mirrored vector by 22–57% (121). Idea, not decided: a check that accepts both gauges at the cost of
> `tv_gauge_residual`, or a general "centre-k" check (`dev/howdoi/reviews/gauge_requirements_scout.md` §(c)). Accept
> both gauges, keep refusing, or only document? If unanswered: they wait with the rest of `08_ROADMAP.md` §5b.

**W3. 08 §5b's groups leave out four findings** (25, 26, 52, 78). They are in `dev/howdoi/LIBRARY_FINDINGS.md`
(lines 225, 227, 374, 498), so they count as present. But §5b presents itself as grouping every finding outside the
promoted set, and these four are in no group, so someone working from the roadmap would miss them. Correction:
append to "Missing functions or layer asymmetries": `25, 26 (jet_contract takes only the group letters P, W, K, C;
over_orders has no default and GroupLengths needs all four fields; branch only), 52 (tree_to_jax(u.data) raises on a
T3Tangent; no backend tree_to_numpy; common.to_numpy and is_jax_ndarray are lambdas, unlinkable in the API
reference)`. Append to "Behaviours worth knowing; possibly naming": `78 (t3svd's rank arguments in opposite orders:
frontend (max_tucker_ranks, max_tt_ranks), backend (x, max_tt_ranks, max_tucker_ranks))`.

**W4. The appendix of 07 calls `test_same_frame_guard` "now seeded"; 07 §7.3 item 28a and the code say otherwise**
(survey 19 §5.6; S01 #17). In `tests/test_fitting.py:620-630`, `default_rng(0)` seeds only the batch. The two
`TuckerTensorTrain.randn` calls and `UNIFORM_MANIFOLD.randn` draw from the global `np.random`, and the class has no
seeding `setUp`. Item 28a is right. Correction: delete the appendix bullet "The unseeded
`test_fitting::TestUniformLayerLocalModel::test_same_frame_guard`: now seeded", or change it to "only the batch is
seeded; see 7.3 item 28a".

**W5. 08 §5f item 44 still lists "a history line naming `jet_to_dual_jet` in `tests/test_data_metric.py` line 244"**
(survey 18, item 22). The 07 appendix records it as closed, and the file now has only the per-kind names (lines 200,
203). Correction: drop that clause and "survey 18, item 22" from item 44.

**W6. 08 §6 item 7 places `fitting._frontend_frame` "near line 507"** (survey 15, item 25). At HEAD it is
`t3toolbox/fitting.py:1017`, and the hand-written layer test is at line 1022. Correction: "line 1017". The other half of
survey 15 #25 (`check_coordinate_scales` takes the ragged form only) is now by design: it refuses packed scales and
names `unpack_vectors`.

**W7. Two pointers to 09 lead nowhere for the matcher's tensions** (survey 25, item 13 and doubt 4).
- 08 §1b's row on the four `zip` truncations says "reconcile (`09_DECISIONS.md`)", and 08 §2c item 10 says the same.
  09 A13 does not mention them.
- 08 §2c's header says "each a question in `09_DECISIONS.md`", but tension 5 (the tested order of checks: container
  before kind, count before members, structural before packing) is in no 09 entry.

Correction: add to A13: "Also: the four `zip` truncations on raw backend tuples (`08_ROADMAP.md` §1b), which the
matcher plan leaves to the matcher arc: fix them with the §1 set, or leave them to the arc?" Then either add tension
5 to A12's "related detail", or change 08 §2c's header to "most are questions in `09_DECISIONS.md`; 5 is for the
arc's design note".

**W8. 08 §1b takes the items of `dev/validator/FOR_THE_REFACTOR.md`'s last section one by one but drops
"`t3svd(assume_orthogonal=True)` is not checked"** (survey 25, item 12; survey C I1: the verdict was to check it in
safe mode, at the cost of Gram products per core, cached per object). It is present through the pointer.
`tucker_tensor_train.py:857` confirms it is unchecked. Correction: add a row to 08 §1b: `t3svd(...,
assume_orthogonal=True)` does not check its input's orthogonality (the type survey's verdict: check it in safe mode) |
survey 25, item 12 | unscheduled`.

**Note on duplicates** (the "exactly one home" rule, not a loss):
- CI's page-doctest step has four copies (07 #34, 08 #41, 09 A20, 10 §9 #14). A20 is the question; the other three
  could point to it.
- `CLAUDE.md`'s slow-tier command has three copies (07 #19, #93; 10 §9 #13).
- The last day's small gaps (survey 23 F) are in both 07 (#22, #25, #33) and 08 §5e #36.
- Survey 17 #38/#39 are in both 07 §7.4 and 08 §6 #7.
- Survey 17 #40 is in both 07 #30 and 08 #46.
- 08 §5f #46 still lists as "probably closed" the `W = (0,)` index and `pack_batch`'s `IndexError`, which the 07
  appendix records as done.

## Applied

Applied 2026-12-06. Each fact about the code was checked first.

- M1 (K1's unfinished weights audit): applied at `08_ROADMAP.md`, §5f item 45 (appended).
- M2 (mixed edges cannot be packed): not applied: the checker's premise is wrong. Such inputs are not "ragged only": they are refused on the ragged layout too (`tests/test_engine_data_space.py:554-596` assert a `ValueError`, naming `np.broadcast_to` for differing size-1 axes), and the uniform layout cannot express them. "Mixed edges" also means an edge of 1 in some modes, not a `C` pattern. It is a design rule with its limit, already in `04_DESIGN_data_space_and_packing.md` ("The modes agree"), not an open item.
- M3 (jax 0.4.30's `pjit` `Leaf` rebuild): applied at `08_ROADMAP.md`, §5f item 40; attribution adjusted: decision 132 left only the `repr` error "as found"; the `Leaf` path is "seen, not acted on" in `K4_partA_HANDOVER.md` lines 294-295.
- M4: not applied, done by the orchestrator on 2026-12-06.
- W1 (junk-in checker, `project` alternative): applied at `09_DECISIONS.md`, A.5, new question A23; the pointer in `08_ROADMAP.md` §5e item 38 now names A23.
- W2 (mirrored gauges): applied at `09_DECISIONS.md`, A.5, new question A24; `08_ROADMAP.md` §5b "Need the maintainer" now names A13, A24, A19. Part A now has 24 questions (`dev/HANDOFF.md` and `story/09_where_it_stands.html` updated).
- W3 (findings 25, 26, 52, 78): applied at `08_ROADMAP.md`, §5b (two groups).
- W4 (`test_same_frame_guard` appendix bullet): already done: the bullet is gone from `07`'s appendix and `07` §7.3 item 28a is present.
- W5 (`jet_to_dual_jet` history line): applied at `08_ROADMAP.md`, §5f item 44 (clause and citation dropped).
- W6 (`_frontend_frame` line): applied at `08_ROADMAP.md`, §6 item 7 ("line 1017").
- W7 (pointers to 09 for the matcher's tensions): applied at `09_DECISIONS.md`, A13 (the `zip` truncations, together with check B's M2 raw-tuple case, and its "If unanswered"), and A12's related detail (tension 5); `08_ROADMAP.md` §1b's `zip` row now points to A13.
- W8 (`t3svd(assume_orthogonal=True)` unchecked): applied at `08_ROADMAP.md`, §1b, new row after the complex-cores row.
- Duplicate (CI's page-doctest step): applied at `08_ROADMAP.md`, §5f item 41 (one-line pointer to 07 §7.5 item 34 and A20); cross-references added at `07` item 34, `09` A20 and `10_PROCESS.md` §9 item 14.
- Duplicate (`CLAUDE.md`'s slow-tier command): applied as cross-references at `07_REMAINING_PART1.md` §4 item 19 (to item 93) and `10_PROCESS.md` §9 item 13.
- Duplicate (the last day's small gaps): applied at `08_ROADMAP.md`, §5e item 36 (pointers to 07 §7.4 item 33, §7.3 items 22 and 25, and §7's caveats).
- Duplicate (survey 17 #38, #39): applied at `08_ROADMAP.md`, §6 item 7 (pointers to 07 §6.9 item 85 and §7.4 item 31).
- Duplicate (survey 17 #40): applied at `08_ROADMAP.md`, §5f item 46 (pointer to 07 §7.4 item 30).
- Duplicate (08 #46's closed items): applied at `08_ROADMAP.md`, §5f item 46: the `W = (0,)` index and `pack_batch`'s `IndexError`, and likewise the bool in a uniform index and the 121-column line, now point to `07`'s appendix as closed.
