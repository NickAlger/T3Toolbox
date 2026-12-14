# Coverage check B: survey reports 04 to 14 against `dev/refactor/` 07, 08, 09, 10

Checked 2026-12-05. For each item of section 5 (and of section 7 where it is an unresolved item), the four documents
were searched (`grep -n -i` on distinctive words, then on the survey citations `S0N #k` / "survey 0N, item k") and the
lines around each hit read. Where a report was unsure whether an item was overtaken, the code was checked. Two
defects were reproduced with a short script (no test suite run).

## 1. Counts

| Report | Items checked | Present | Overtaken | Missing | Present but wrong or misleading |
|---|---|---|---|---|---|
| 04 origin and first design | 44 | 39 | 5 | 0 | 0 |
| 05 review decisions log | 38 | 31 | 5 | 0 | 2 |
| 06 Part 1 plan (A1-A6, B, C, D, E1-E12, F1-F5, G1-G3) | 29 | 28 | 0 | 0 | 1 |
| 07 plan reviews (17 items + the O-44 "REVISIT" row of §4) | 18 | 16 | 2 | 0 | 0 |
| 08 notation, names, types | 16 | 14 | 2 | 0 | 0 |
| 09 slices P0 to P3 | 36 | 27 | 9 | 0 | 0 |
| 10 slices P4 to P7 | 30 | 16 | 13 | 1 | 0 |
| 11 slices P8 to P12 (17 items + doubt 3) | 18 | 15 | 1 | 2 | 0 |
| 12 slices P13 to P16 | 31 | 29 | 1 | 0 | 1 |
| 13 data-metric plan, M0, M1 (31 items + the `K`-in-`r` doubt) | 32 | 19 | 11 | 2 | 0 |
| 14 slices M2 to M5 | 21 | 19 | 2 | 0 | 0 |
| **Total** | **313** | **253** | **51** | **5** | **4** |

"Overtaken", with the check that settles each:

- 04: #17 (the engine closes with ones and selects padding away on entry, `sampling_steps.close_step`), #20 (07
  appendix: `HISTORICAL` settled at P5), #30 and #37 (08 §5i), #34 (08 §5i; lesson kept as 4d item 35).
- 05: #19 (K0 deleted the kernels), #21 (07 appendix), #22 (F10: the shape layout `P + W + [K] + C + (edge,)` is the
  engine's docstring table), #37 (08 §5i), #38 (the Claude doc: 09 A21).
- 07: #16, #17 (amendments to `TARGET_DECISIONS.md`, now archived; marked resolved by the report).
- 08: #14 ("mode edge" double meaning: handled in `02_GLOSSARY.md` lines 260, 597), #16 (resolved per the report).
  The §7 advice to fold `TYPE_CATALOG.md` §8-12 into the P19 `.tex` plan is covered: the flip-is-not-a-Riesz-map
  and arrow content is in `04_DESIGN` and `02_GLOSSARY`, and 07 §6.6 item 46 carries the arrows.
- 09: #4 (the gate's documented limits are in `dev/refactor/tools/run_gate.sh`'s header), #12 (inherent, pinned in a
  test), #13 (no site group, Nick 2026-11-17), #17 (resolved), #18 (settled at P9; 07 §6.6 item 43), #22 (CI runs both
  legs since 2026-11-19), #24 (P10's absorbing dtype rule), #27 (backend `LeastSquaresBatch.check` and the
  `backend/packing.py` checkers), #28 (`probe_rescale_coordinates` refuses a packed array, naming `unpack_vectors`).
- 10: #6, #8, #11, #12, #13, #14, #19, #22, #26 to #29 (built or deleted; #28's dtype note is in
  `sampling_variables.py:291`), #30 (answered at the pause after P11: "keep the checks", `PART1_PLAN.md:1649`).
- 11: #8 (done in K0). Doubt 4 (the oracle maps `variations` to `core_directions` on a corewise point) is recorded
  with the decision (`TARGET_DECISIONS.md:755-757`).
- 12: #18 (done in K0; 07 appendix).
- 13: #9, #17, #18, #23, #25 to #30 (M2/M3 fixes; report 14's resolved list; #30 an archived script), #31 (07
  appendix).
- 14: #16 (moot), #21 (encoded in `tests/_typing_laws.py`).

## 2. Missing items

**M1. A float32 numpy frame is refused by every safe-mode precondition.**
Source: report 10, item 7 (`dev/archive/graded_messages_2026-12-05/implementation/P4_HANDOVER.md` 4.1,
`P4_REVIEW_r1.md` #14). The first half of the item (enforcement uses `safety.effective_rtol`) is done
(`fitting.py:1171`, `manifold.py:1125`). The second half is not recorded anywhere: `safety.effective_rtol`
(`t3toolbox/safety.py:149`) picks `rtol_numpy` (1e-9) by jax-ness, not dtype, while a float32 frame's orthogonality
residual is about 1.2e-7. Reproduced: `T3Frame.from_t3` of a float32 numpy point, then `MANIFOLD.randn(frame)` raises
"ManifoldGeometry.project requires an orthogonal frame". How-do-I finding 54 (the same rule in `allclose`, listed in 08
§5b) and finding C (the jax analogue) do not cover the safe-mode refusal.
Home: `08_ROADMAP.md`, §1 "Bug fixes after Part 1", "1b. Other unfixed defects, recorded only in slice notes". Row:

> | A float32 numpy frame is refused by every safe-mode precondition: `safety.effective_rtol` (`safety.py:149`) picks `rtol_numpy` (1e-9) by jax-ness, not dtype, while a float32 frame's orthogonality residual is about 1e-7, so `MANIFOLD.randn(frame)`, `project`, `retract` raise "requires an orthogonal frame" (reproduced 2026-12-05). Finding C is the jax analogue; finding 54 the same rule in `allclose` | survey 10, item 7 (`P4_HANDOVER.md` 4.1; `P4_REVIEW_r1.md` #14) | unscheduled; bears on float32 end to end (§5d item 25) |

**M2. The engine does not check a raw point's cores against each other (a silent wrong answer).**
Source: report 11, item 16, second bullet (`implementation/P12a_HANDOVER.md` §2). Reproduced 2026-12-05:
`backend.apply.t3_apply((B, G), ww)` with `G[1]` of left rank 1 against `G[0]`'s right rank 2 returns a number
(11.88) with no error; only the frontend's `validate()` refuses it. The other bullets of item 16 are placed (jax index:
08 §1b; unread `Vc`: 09 B.2) or overtaken (`y`/weight shapes are checked since K3/K5). 08 §1b lists the four `zip`
truncations on raw tuples, not this broadcast.
Home: `08_ROADMAP.md`, §1, "1b. Other unfixed defects, recorded only in slice notes", beside the "Four silent wrong
answers on raw backend tuples" row:

> | On raw `.data` the engine does not check a point's cores against each other: `apply.t3_apply((B, G), ww)` with `G[1]` of left rank 1 against `G[0]`'s right rank 2 broadcasts and returns a number (reproduced 2026-12-05); only the frontend's `validate()` refuses it | survey 11, item 16 (`P12a_HANDOVER.md` §2) | "candidate for the matcher/validator arc"; as a silent wrong answer it is a candidate for §1 (`09_DECISIONS.md` A13) |

**M3. The data metric now accepts a `K`-stacked residual, reversing the maintainer's answer Q3, unrecorded.**
Source: report 13, §7 doubt "`K` in `r`" (`dev/archive/graded_messages_2026-12-05/DATA_METRIC_PLAN.md` §3 line 91
"Never `K`. An object carrying a stack of directions raises by rank", and §8 row 3, "the maintainer, 2026-11-22":
"`r` without `K` (raises by rank)"). The change came in `PACKING_PLAN.md` §2.3 (lines 255-264: `r: F+W+[K]+C+(Ni,)`
for all three kinds), drafted by agents and covered only by the plan's sign-off of 2026-11-25. Code:
`backend/jets.py:941`. 09 B.4 lists the metric's renames but not this; `02_GLOSSARY.md:252` still says data-space
objects are "never `K`" (wrong for `r` here and for `c` in the transposes).
Home: `09_DECISIONS.md`, Part B, "B.2 Calls by the orchestrator or an agent on something that reads like the
maintainer's", table "Behaviour and contracts":

> | The data metric takes a residual with the tangent stack `K` (`probe_data_metric`'s `r: F+W+[K]+C+(Ni,)`, `backend/jets.py:941`; apply and entries alike), reversing your answer Q3 of 2026-11-22 ("`r` without `K` (raises by rank)") | agents, in the packing plan's §2.3 signatures; covered only by the sign-off of 2026-11-25 | PP §2.3; DMP §3, §8 Q3 | A `K`-stacked `r` is weighted where it used to raise; `02_GLOSSARY.md` ("never `K`") now disagrees with the code | Record it as decided, or restore the refusal; fix the glossary entry either way |

**M4. `backend/jets.py` mixes the objective-free and the objective-side halves (audit point N4).**
Source: report 13, §5 E item 22 (`dev/archive/graded_messages_2026-12-05/SAMPLING_AUDIT.md:309` (N4) and `:429`
(L2(ii))). The audit proposed splitting the module or documenting its weight half as fitting-side. The packing arc
moved the checkers to `backend/packing.py`; `jets.py` still holds `affine_jet`, `index_to_one_hot` beside the per-kind
data metrics, the dual-jet functions and the derivative-data preparation. 09 A1 covers where the corewise operations
live, not this module. Audit points P1, P2, D6 are in 08 §5c items 14 to 16; N4 is not.
Home: `08_ROADMAP.md`, §5 "Part 3: the backlog", "5c. Features and design work", after item 16:

> **`backend/jets.py` holds both sides of the objective line** (audit point N4): the objective-free input jets (`affine_jet`, `index_to_one_hot`) beside the objective-side weight functions (the per-kind data metrics, the dual-jet functions, `derivative_block_weight_to_taylor`, `prepare_*_derivative_data`). The audit's L2(ii) proposed splitting the module or documenting its weight half as fitting-side; the packing arc moved the checkers to `backend/packing.py`, the rest is open and follows A1. (Survey 13 §5 E, item 22: `SAMPLING_AUDIT.md` N4.)

**M5. `_DIRECTION_MASKS` is a record kept as code (low).**
Source: report 11, §7 doubt 3 (the P8 review recommended `_DIRECTION_STORE`; the build kept `_DIRECTION_MASKS`
beside P11's `_UNIFORM_MASKS`). Checked: `t3toolbox/backend/sampling_variables.py:771` is read only by
`tests/test_sampling_graph.py:173-177`.
Home: `08_ROADMAP.md`, §6 "The simplification pass", item 7 ("Small code smells"); append:

> `sampling_variables._DIRECTION_MASKS` (line 771) is read only by a test (`tests/test_sampling_graph.py:173-177`): a record kept as code beside `_UNIFORM_MASKS` (survey 11, doubt 3).

## 3. Present but wrong or misleading

**W1. `07_REMAINING_PART1.md:128` lists `error_table` as unconfirmed.** It reads "Whether `error_table`'s naming was
confirmed at the 2026-11-19 sign-off (recorded 'to be confirmed')", under "Questions that shape these pieces (all in
`09_DECISIONS.md`, Part A)". It was confirmed: `TARGET_DECISIONS.md:693` "N42 confirmed: `error_table=True`"; 09 A22
("`error_table=True` was confirmed on 2026-11-19") and 08 §5i say so. Correction: delete the bullet (report 05,
item 34).

**W2. `08_ROADMAP.md` §4a item 2 puts flop counts among the order helpers without the maintainer's view.** It lists
"helpers to choose an order (by flops, by intermediate memory, or measured)". `REVIEW_DECISIONS.md` entry 79: "He does
not trust flop counts ('flops often don't reflect real world performance'), counts a bound on the memory of the
intermediates as a good criterion, and holds measuring test contractions to be the ideal, tied to the `measure`
policy." Correction: "helpers to choose an order: a bound on the intermediates' memory, or measured test contractions
tied to the `measure` policy (he does not trust flop counts: 'flops often don't reflect real world performance', RD
79), which 'need a design phase. We can do several'" (report 05, item 6).

**W3. `08_ROADMAP.md` §5d item 33 leaves as "unknown" a question the code answers.** "Also unknown: whether the
frontend's safe-mode refusal of a zero weight in the dual-jet conversion (O-20 of the plan review) survived the
per-kind split." It did not: since K1 the frontend has no dual-jet conversion (07 §6.5 item 42; nothing in
`t3toolbox/fitting.py`), and the backend `probe_/apply_dual_jet_to_jet` divide by a zero weight silently, as
documented (`backend/jets.py:505, 516`). Correction: replace the sentence by that statement; what remains is whether a
check is owed in the backend (report 06, F5).

**W4. `09_DECISIONS.md` A6, second row ("A stacked local model took one residual per stack element") presents as a
live change something already lifted.** The row says per-element `y` "may be back; nobody has confirmed it end to end".
The backend `LeastSquaresBatch` docstring (`backend/fitting.py`, `y`: "exactly `z`'s shape with the model's stack of
base points `C` ... Only its `C` axes may be 1") and `07_REMAINING_PART1.md` §4 caveats ("lifted in M2 ... No upgrade
line is owed") agree that 2026.5.0's behaviour is restored. Correction: move the row to "for the record" with "lifted
in M2 (`y` carries `C`)"; at most an end-to-end test of per-element `y` is owed (report 12, item 2 and doubt
"Decision D's status"; report 13, item 13).

## 4. The known cases

- Gauss-Newton fusion for probes (04 #7): present, `08_ROADMAP.md` §4d item 21, marked "possibly lost".
- `T3Frame.to_t3` reads `(D, R)` (04 #14, 05 #23): present, 08 §1b row and 09 A18; the code still reads
  `self.right_tt_cores` (`frame_variations_format.py:730`).
- The bad-scaling example (05 #14): present, 07 §6.6 item 49 (not in `examples/`, checked).
- `order=()` default on the sampling methods (07, O-44 "REVISIT"): present, 09 B.5 second row; code default `()`
  confirmed (`tucker_tensor_train.py:3606, 3702`).
- `type_column()` refusing a repeated name (14 #12): present, 07 §7.3 item 20 (and again in 08 §5f item 44).
- §4.6 prose of `docs/fitting_and_optimization.md` (14 #3): present, 07 §6.6 item 54, first sub-bullet.
- `probe_data_metric` accepting `K` (13): missing, M3 above.

## 5. Side note: items placed twice

Not losses, but against "exactly one": 07 §7 and 08 §5f/§6 both carry `type_column()`, the missing `skipUnless(jax)`
of `TestTheEngineShardsOverW`, `_flat_inner`, "Two oracles", `_by_old_order`, the eager-products assertion, the
`PackedVectors` dispatch rows, the stale "until K4, K5" comments, the junk-helper fold, the unsummed blocks in the
sharding test, "returned a NoneType", `_check_data`'s rebinding, the J4 refusal row, the gate's SIGTERM and `-rx`
limits, and the exact-equality sort. 07 §7.5 item 34 and 09 A20 both carry CI's doc-step; 07 §7.4 item 32 and 08 §1b
both carry `x_norm`.

## Applied

Applied 2026-12-06. Each fact about the code was checked first (M1 and M2 reproduced again with a short script).

- M1 (float32 frame refused in safe mode): applied at `08_ROADMAP.md`, §1b, new row after the `tt_squash_tails` row.
- M2 (engine does not check a raw point's cores against each other): applied at `08_ROADMAP.md`, §1b, new row after the `zip` truncations row; `09_DECISIONS.md` A13 now mentions it, so the row's pointer leads somewhere.
- M3 (data metric accepts a `K`-stacked `r`): applied at `09_DECISIONS.md`, B.2 "Behaviour and contracts", last row; the glossary entry "data space" in `02_GLOSSARY.md` corrected to state the code (the transposes' `c` and the metrics' `r` may carry `K`), and the row's last column worded to match.
- M4 (`backend/jets.py` holds both sides): applied at `08_ROADMAP.md`, §5c, new item 16a.
- M5 (`_DIRECTION_MASKS`): applied at `08_ROADMAP.md`, §6 item 7.
- W1 (`error_table` listed as unconfirmed): applied at `07_REMAINING_PART1.md`, §1 "Questions that shape these pieces" (bullet deleted).
- W2 (flop counts among the order helpers): applied at `08_ROADMAP.md`, §4a item 2 (cited as `REVIEW_DECISIONS.md` entry 79, since 08 does not use "RD").
- W3 (zero weight in the dual-jet conversion): applied at `08_ROADMAP.md`, §5d item 33.
- W4 (A6's stacked-`y` row): applied at `09_DECISIONS.md`, A6: row removed from the table, a "For the record, no longer a change" paragraph after it.
- §5 duplicates, 07 §7 against 08 §5f/§6 (`type_column()`, `skipUnless(jax)`, eager products, `PackedVectors` dispatch rows, "until K4, K5", unsummed blocks): applied at `08_ROADMAP.md`, §5f item 44 (pointers to 07 §7.3 and §7.2; the item keeps only its two clauses not in 07).
- §5 duplicates (`_flat_inner`, "Two oracles", `_by_old_order`, the junk-helper fold; also check A's leftover "old kinds" clause): applied at `08_ROADMAP.md`, §6 item 8, reduced to one line of pointers.
- §5 duplicates ("returned a NoneType", `_check_data`'s rebinding, the J4 row): applied at `08_ROADMAP.md`, §6 item 7 (pointers).
- §5 duplicate (SIGTERM and `-rx`): applied at `08_ROADMAP.md`, §5f item 47, reduced to one line.
- §5 duplicate (the exact-equality sort, whose 07 copy is §4 item 9, not §7): applied at `08_ROADMAP.md`, §5f item 45 (pointer; the counts kept).
- §5 pair (CI's doc step, 07 #34 and 09 A20): applied at `07_REMAINING_PART1.md`, §7.5 item 34, and `09_DECISIONS.md`, A20 (cross-references).
- §5 pair (`x_norm`, 07 #32 and 08 §1b): applied at `07_REMAINING_PART1.md`, §7.4 item 32, and `08_ROADMAP.md`, §1b row (cross-references).
- Noticed, not changed (no correction asks for it): `08_ROADMAP.md` §5f item 45 still asks whether `InputLaw.ambient` was built; `07`'s appendix records it as built.
