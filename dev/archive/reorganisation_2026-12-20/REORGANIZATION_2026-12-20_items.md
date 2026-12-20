# Reorganisation of `dev/`, 2026-12-20: every open item, by proposed unit

The detail behind `dev/REORGANIZATION_2026-12-20.html`. Each unit's table becomes that unit's page when the
reorganisation is carried out. Nothing here has been moved yet.

Sources: three read-only surveys of 2026-12-20, each checked against the working tree of branch `matcher-arc`
(`0fc0c759` plus the uncommitted follow-up of six items): **A** the matcher arc, **B** `dev/refactor/`,
`dev/graded_boundary_messages/` and the loose top-level files, **C** `dev/simplification/` and `dev/howdoi/`.
An item's id is the survey's own (A#12, B:P2-3, C:T9, C:#54 for a `LIBRARY_FINDINGS.md` number, C:S1 for an S-finding
of that file).

Column "Checked": **ran** = reproduced on 2026-12-20 by a short script; **read** / **grep** = seen in today's code;
**no** = taken from the note, not re-checked. Column "Kind": **D** a design question for the maintainer, **B** a build
with a clear specification, **F** a bug fix, **Doc** docs or docstrings, **R** a move or removal already decided,
**I** an investigation, **H** housekeeping.

File abbreviations: `LF` = `dev/howdoi/LIBRARY_FINDINGS.md`; `SR` = `dev/simplification/README.md`;
`GBM` = `dev/graded_boundary_messages/README.md`; `SEG` = `dev/graded_boundary_messages/SEGMENTS_AND_ENVIRONMENTS.md`;
`07`, `08`, `09` = `dev/refactor/07_REMAINING_PART1.md`, `08_ROADMAP.md`, `09_DECISIONS.md`;
`OQ` = `dev/OPEN_QUESTION_extension_surface.md`; `LAYERS` = `dev/fitting_and_optimization_layers_2026-12-19.html`;
`V/` = `dev/validator/`.

---

## U1. Fitting below, optimizers above (the fitting mini-arc)

Purpose: put the least-squares model at a point and its data on the fitting side, the algorithms above it, and
remove what only served a user's own geometry, oracle or batch. Decided 2026-12-19; next.
Session: a planning session with the maintainer, then independent work.

| Item | What | Written today | Checked | Kind |
|---|---|---|---|---|
| A#1 | Move backend `LocalModel`, `local_model`, `point_objective`, `flat_draw` to the fitting side; remove lookups by name and branches for user geometries, oracles, batches (keep `Regularizer`, `draw`); one home for the two "reduce to minimal ranks" steps | LAYERS steps 1-3; OQ top | grep: `backend/optimization/optimizers.py:304, 506, 637, 716`; protocols at 73, 176 | B + R |
| A#2 | Drop the oracle argument: `newton_cg(MANIFOLD, batch, x0)`; ~160 call sites | LAYERS step 4; OQ top | grep: `backend/optimization/fitting.py:554`; `docs/aligned_padded_frame.md:92-135` shows it | B |
| A#3 | Reword the guide's line "An optimizer knows nothing of what is fitted"; the draft is approved | OQ top, item 3 | read `CLAUDE.md` | H |
| A#4 | The batch checks itself when built; the eight `check_*` of `packing.py` (569-870) and `LeastSquaresBatch.check` (frontend `fitting.py:452`, backend `fitting.py:223`) reviewed one by one | `V/workshop_2026-12-14/OUTCOMES.md`, last section | grep | D then B/R |
| A#5 | Parser: pick the stated class of a `Union` by the value's class, so frontend `LeastSquaresBatch` and `LocalModel`'s `p` can be parsed; whether a `Union` may mix a stating and a non-stating class | `V/STATUS.md` top (B7a); `V/REPORT_matcher_arc_2026-12-19.html` decision E; `V/CLOSING_BRIEF.md` | read `fitting.py:241-258`, 742 | D then B |
| A#6 | Stale sections of `docs/fitting_and_optimization.md` (§1, §3, §4.3, §4.4: `SamplingKind`, `Problem`, `least_squares_problem`, writing your own) and glossary line ~608 | STATUS top (B7b); CLOSING_BRIEF piece 3 | grep: lines 19, 258, 263-280, 314, 327 | Doc |
| A#7 (part) | `typ.Any` in `backend/optimization/optimizers.py` (80 lines), `optimizers.py` (22), `fitting.py` (14), `packing.py` (15) | `V/PLAN.md` §10 | grep | D per case then B |
| A#8 | Frontend `probe_rescale_modes`, `apply_rescale_modes` become re-exports of the backend ones (decided this session). **Done** in `b9b711a0` after this page was written | not in any file | read `t3toolbox/fitting.py:488, 569` | R |
| A#11 | `T3BasePoint.padded`, `UT3BasePoint.padded` take a frame like their siblings? (a short question first) | conversation only | read `tangent_vectors.py:1152`, `uniform_tangent_vectors.py:1252` | D then B |
| C:#120, 09 A13 | `align_padded` docstring "gauged or not"; the function's role changed 12-20 | `LF` #120; 09 A13 | no | Doc / D |
| B:F1, 09 A6 row 1 | The regularizer under minibatching (misfit scaled by `n/batch`, regularizer not; 2026.5.0 did the opposite); docs line ~520 states the old rule | 09 A6; HANDOFF "Stale text in docs" | read docs line | D |
| B:F2 | Two objective values per point (history: point route; floor and display: frame route) | 03 §8 item 12; 09 B.2 | grep: `point_objective` 32 refs | D |
| B:F3 | Two classes named `LeastSquaresBatch` (frontend `fitting.py:180`, backend `optimization/fitting.py:98`) | B §2.5 | grep | D (naming) |
| B:E2 part; HANDOFF "Noticed" | `geometry.py:1098, 1151` "uniform layer requires a minimal-rank start" against "minimal rank is a precondition of nothing" | HANDOFF "Noticed"; 08 §1b | read | D |
| HANDOFF "Not written" | Whether a packed batch with a uniform geometry needs the rank guard the old sampling kinds had | HANDOFF "Not written, and each needs the maintainer" | no | D |
| C:T15 | Metric applied whole in one place; frontend translation in one place (`LocalModel`, `LeastSquaresBatch` each defined in both layers) | SR candidates | grep | D + B |
| C:T14 (part) | Jets, packing, data preparation: checks first, per-block decomposition once, the dual jet in one place (the checks half overlaps A#4) | SR candidates | read (names moved 12-20) | B |
| C:S19 | Backend uniform manifold geometry reads masks from two places | `LF` S19 | no | F (latent) |
| B:P19 §3 | The upgrade note for custom geometries and oracles is overturned; rewrite it for P19 after this unit | `dev/refactor/P19_owed_by_the_redesign.md` §3 | read | Doc (record for U22) |
| OQ | Close `OPEN_QUESTION_extension_surface.md`: fold its live top (lines 6-56) into this page, archive the rest | OQ | read | H |
| B:H1 | Re-run the T3Polynomial dry port against the new call form, at the end of this unit; consumer observations (k! hazard, validation batch by hand, `uniform_jax` compile cost) | HANDOFF "What is next" 3; `dev/dry_port_t3polynomial/NOTES.md` | read: `dry_port.py` uses removed `padded_from`, `'cone'`, `start_frame` | I |

Known stale: LAYERS' call-site and line counts (recount); OQ below line 68 (describes `SamplingKind`); 03 §5 (kinds,
oracle as extension point). Read first: LAYERS; OQ lines 6-56; OUTCOMES' last section; `CLAUDE.md` "optimization" row.

## U2. The annotations and the type language (with the maintainer)

Purpose: align what signatures state with the intended mathematics, since the annotations are the definitions later
work builds on; first trial of the tentative guidance. Decided 2026-12-20, after U1.
Session: interactive with the maintainer throughout; mechanical remainders afterwards as independent work.

| Item | What | Written today | Checked | Kind |
|---|---|---|---|---|
| A#7 (rest) | `typ.Any` in signatures: 293 non-import lines; 37 in the dense reference, 33 in `sampling_variables.py`, the rest scattered | `V/PLAN.md` §10; report "Noticed" | grep | D per case then B |
| A#14 | The rule for inputs outside the stated type: the seven cases talked through produced the tentative guidance; that check-in 2's old rule is withdrawn is not recorded | `V/AUDIT_kept_looseness_2026-12-20.html` Q3; OUTCOMES last section | — | H (record) |
| A#15 | The tentative guidance on trial; then a home in `docs/contributor/` or edits; fix its line 5 path | `dev/GUIDANCE_tentative_what_a_signature_says.md` | read | H now, D at end of trial |
| A#20, C "corewise stacks" | Corewise vectors have one stack; the maintainer's model: the point carries `C`, a perturbation `K+C`; the masks of a stacked uniform corewise vector (undecided) | SR "The stacks of a corewise vector"; OUTCOMES 2026-12-18 | read `corewise_vectors.py` | D then B |
| C:T6 | Keep the `K` tangent stack independent of `C`: settled in effect (`tangent_stack_shape=`), confirm | SR T6 | read | D (confirm) |
| A#23, C "stack_frame" | `stack_frame` (both layers, cotangents too) fails on leaves whose frames are already stacked: limitation or support | `LF:855` | ran (C): `ValueError ... disagree on C` | D then F/Doc |
| C "redesign left" | `UT3CorewiseTangent.data` still a plain-UT3 tuple with shape and masks | SR "What the redesign left" | no | D |
| A#28 | `HeldVariables` fields are comments in old notation beside `_SHAPES`, not annotations | STATUS top; report E | read `sampling_variables.py:1069ff` | B or D |
| A#30 | The column checker's 27 lines: 16 older (`padded_frames`, `sharing`, `common`, `contractions`, `corewise`), 11 in `manifold.py` overload stubs (probably a false alarm) | STATUS top | ran `tools/check_signature_columns.py` | B + I |
| A#31 | `space=` not written in the geometries' signatures (would bring them under `test_laws_from_comments`); better after U1 | STATUS top (B7a) | read | D then B |
| A#35 | Left out of the arc: the data side as classes (`c` against `z`); an arrow convention for plain T3 cores; mask values in a pattern (that last part waits on U10's traced masks) | `V/PLAN.md` §10 | — | D |
| 09 A9 | Base-point arrows; site-index placement; ambient transposes and the metric | 09 A9 | no | D |
| 09 A22 | Four unconfirmed readings of decisions (row 3.7 stacks; frames squashed by default; ...) | 09 A22 | no | D (confirm) |
| C:#39, #43 (meaning) | `size` per element against `data_size` per stack; a tangent's `data_size` counts its frame | `LF` | ran | D/Doc |
| Added at the move | The docs build writes the shapes into each parameter list from the annotations, the docstring holding words only: the maintainer's "Tentative: let's try the build for now and see how it goes for the rest of this arc. We may change this later" (2026-12-15); the cost named then: `help()` does not show the shapes neatly. Not revisited since the arc ended | `V/workshop_2026-12-14/OUTCOMES.md`, "Objects, boundaries, the docs" item 3 | no | D (confirm) |
| Added at the move | `SharedFrameData`: the maintainer asked (2026-12-16) whether its ragged and uniform forms could be one, as `LiftFactors` now is ("a difference in form between ragged and uniform is a code smell"); `LiftFactors` was unified in B5, `SharedFrameData` not checked | OUTCOMES, "After reading the night's transcript" | no | D then B |

Read first: `dev/GUIDANCE_tentative_what_a_signature_says.md`; `docs/type_patterns.md`; OUTCOMES; the audit page.

## U3. Docs that are false today, and the how-do-I guard

Purpose: remove statements that are false of today's code, so readers and agents stop planning from them; get the
how-do-I guard running in CI. Not page rewrites (U22) and not the fitting page (U1).
Session: independent work on a list.

| Item | What | Written today | Checked | Kind |
|---|---|---|---|---|
| A#24 | The `sum_over_probes` story: `batching_and_stacking.md` (86, 155, §11 435-452), `transposes.md` (8, 71, 95, 105, 159-170), `user_guide.rst:227`; the code has `sum_over_samples` | STATUS top | grep | Doc |
| A#25 | Glossary names not in the code: `chunk_size`, `estimate_chunk_size`, `entries_derivatives`, `val_data`, `val_sample`, `from_ut3`, `down_tt_cores`, `_shift_up`; the dense `_trs` twins (~480) | STATUS top; HANDOFF | grep | Doc |
| A#26 | `docs/entries_apply_probe.md` §8 paper-to-code map (line 409) and ~332 (removed `*_derivatives`); `numerical_contracts.md` ~141 | STATUS top; HANDOFF | grep (content not re-read) | Doc (may wait on the sampling-variable grammar going public, P19 item 43) |
| A#27 | `backend/algebra/t3_svd.py:496-507` docstring writes `typ.` | STATUS top | read | Doc |
| B:D4 | Stale docstrings: `ut3_linalg.py:386-389` (no `ut3_norm` twin; cites a missing ledger entry); `ValueHashedMasks` "np.array_equal" (`common.py` 579/637); `ValueHashedFields` "call from `__post_init__`", "sampling kind" (666, 704); `contractions.py:70` names `_grouped_einsum`; `utv_operations.py:265` boundary slots "ones"; `probing.py` comment on `sum_over_samples` | HANDOFF "Noticed" | read | Doc |
| C:S16 | Docstrings say masks are "canonically a prefix" (`uniform_tucker_tensor_train.py:413`, `uniform_tangent_vectors.py:59`) | `LF` | grep | Doc |
| C:#28 | Glossary "jet" = order-stacked derivatives; the branch says Taylor coefficients | `LF` | read glossary 487 | Doc |
| C:#10 | `t3svd` docstring says the zero tail is dropped; the no-argument call keeps it | `LF` | ran | Doc |
| C:#12a | `docs/t3svd_minimal_ranks.md` (~46-50, 122) claims tolerance results are minimal; 6 of 60 runs are not (high priority, 2026-12-04) | `LF` | ran | Doc |
| C:#78, #79 | Frontend/backend `t3svd` argument order; stale See Also lines | `LF` | partly read | Doc |
| C:#96 | `numerical_contracts.md` lists a uniform `resize(sharing=)` that does not exist | `LF` | ran | Doc |
| C:#65, #66, #76, #77, #19 | Documented behaviours to confirm the docs say: `resize` truncates by slicing; `continuation_ranks` with large `tau`; transposed square factor; tensor-ring cores; ragged→uniform tangent not addable to one drawn at the uniform frame | `LF` | 65 ran, others no | Doc |
| C:#87, #89, #91 | Docs and docstrings model weights computed at the wrong gauge or on unrounded cores | `LF` | no (`docs/weighting.md` changed in the working tree) | Doc |
| HANDOFF | "garbage" and "junk" both used for padding (~two dozen lines of `docs/`); "bit for bit" on ~10 contributor pages | HANDOFF "Stale text in docs" | no | Doc |
| B:D5 | Ledger entries owed in `docs/contributor/deferred_and_rejected.md`: Riemannian Adam, ambient transposes with jets, fast algorithms for several jet variables | 08 §5c 7, §5g 50 | no | Doc |
| C wiring | Run `check_howdoi.py` in CI (copy `dev/howdoi/wiring/test_howdoi.py` into `tests/`), then re-run the guard: the matcher arc rewrote messages that `errors.md` quotes; check whether stopgap passages for findings A, B remain (B and C disagree) | `dev/howdoi/wiring/README.md` steps 6-8 | read: nothing runs it | B |
| C wiring | Link `howdoi/index` from `docs/index.rst`, drop `orphan`, front-page teaser, README section | wiring steps 1, 2 | read | Doc |
| C:#61 | Padded-frame completion ignores `np.random` (docs) | `LF` | no | Doc |

## U4. The bug list: re-run, then fix what still happens

Purpose: one scripted re-run of every recorded finding, then the remaining small defects fixed one at a time.
Defects that belong to a design unit are listed there instead (shown at the end of this table).
Session: independent work on a list; a few items need a one-line ruling.

| Item | What | Written today | Checked | Kind |
|---|---|---|---|---|
| B:E1 | Re-run `08` §1 and `LF` end to end; recompute the "promoted set" | 08 §1; `LF` | partly (B ran 15, C ran ~60) | I |
| C:#33 | `tree_map` / optax over a T3 and a gradient of other ranks silently returns a T3 when shapes broadcast | `LF` | ran | F (or docs) |
| C:#42 | `T3Tangent.from_vector` returns views of a numpy vector | `LF` | ran | F |
| C:#34, #35 | `load('my_t3')` does not append `.npz`; `.npz` records no class | `LF` | ran | F |
| C:#94 | `safe(None, None)` is not unsafe mode; first check raises `TypeError` | `LF` | ran | F |
| C:#11; HANDOFF | Uniform `rank_adjustment_sweep('left_to_right')` after a capped `t3svd` changes the tensor (rel. 0.098); its orthogonality precondition is not checked | `LF`; HANDOFF "Behaviour" | ran | F + D (check?) |
| B:E2 | `(x - y).norm()` loses accuracy across gauges; `_tt_difference_norm` private (`fv_operations.py:534`) | 08 §1b | read | F |
| A#36 | `t3svd(assume_orthogonal=True)` is unchecked (the complex-cores half is not reproduced: B ran) | `V/FOR_THE_REFACTOR.md`; 08:190-192; `LF` #32 | B ran complex; rest no | F/D |
| A#33 | A float32 SVD in a padded-frame test once failed to converge under test mode; the parser's "fit exchanged" hint where beside the point | report "Noticed" | no | I |
| A#29 | Masks are always boolean, so the dtype in `ValueHashedMasks`' key is redundant (`common.py:645`) | STATUS top; HANDOFF | read | R |
| A#10 | Search for iterative functions that stop on a tolerance and take a stack (the maintainer's principle: none should) | OQ "Also offered" | not done | I |
| C:#41 | `t3svd_dense` on a stacked array reads stack axes as modes | `LF` | not cleanly | D/Doc |
| C:#107 | `segment(1, 10)` clamps silently | `LF` | ran | D/F |
| C:#4 | `X * x` with dense `X` now returns the elementwise product through `__array__`: wanted? | `LF`; 08 §1 | ran | D (one line) |
| HANDOFF | `ut3_conversions.py:76` `t3_to_ut3` names `t3svd` as a way to cut `N` (fold into a later change there) | HANDOFF "Small cleanups" | read | F |
| B:H7 | The 2026.2 recon backlog: re-verify each | 08 §5 | no | I |
| — | Placed in design units: S1 (U15), S2/#38/#64/#80/#58/A#12 (U14), #24 (U5), S19 (U1), S8/S9 (U12), #22/#54/C/S7 (U13), S3/#62/#63 (U17), stack_frame (U2), #73/S5/S14 (U8), #50 (U10) | | | |

## U5. The contraction interpreters: speed and layout

Purpose: `contract` and `jet_contract` laid out to mirror their specification, with numpy's contraction order inside
one jet step fixed (possibly the largest single speed win). The interpreters are guarded designs: a plan first.
Session: a planning session with the maintainer, then independent work.

| Item | What | Written today | Checked | Kind |
|---|---|---|---|---|
| B:P2-2 | Inside one step of `jet_contract` on numpy, the carried jet is contracted with the core first; measured 2-6x slower than the old kernels at scale, 2-3x faster fixed; per-term orders | 08 §4 (row 5.5) | read markers `contractions.py:587, 1028`; xfail `tests/test_jet_contract.py:1038` | B (+ D) |
| C:T12 | `contractions.py` laid out to mirror its specification; `jet_contract` as two named parts | SR T12 | no | B |
| C:T20 (part), HANDOFF | `_grouped_einsum` has no caller; the comment at line 70 says every contraction routes through it | SR T20; HANDOFF | grep | R + Doc |
| C:#24 | `jet_contract` gives wrong coefficients when `order` exceeds a truncated operand's jet (documented) | `LF` | ran | F/D |
| C:#25, #26 | Only letters P, W, K, C; `lens=` and `over_orders=` required | `LF` | ran | D |
| C:S4 | `contract('XaY,XaY->')` refused as underdetermined though every split gives the same value | `LF` S4 | ran | D/F |
| HANDOFF "Not written" | An internals section for `jet_contract` | HANDOFF | — | Doc |
| C drafts | The contractions how-do-I draft: re-run against the current API, add unusual group lengths (written in U21 once this unit lands) | `dev/howdoi/drafts/contractions/` | read | Doc |

## U6. A benchmark against 2026.5.0 at scale

Purpose: measured ground for every "no loss" claim of performance work, on CPU and GPU, with T3Polynomial on the
branch. The maintainer's rule: architecture is not settled by small CPU tests.
Session: independent investigation, after U1 (needs the dry port re-run).

| Item | What | Written today | Checked | Kind |
|---|---|---|---|---|
| B:P2-8 | The benchmark against 2026.5.0; old scripts run only on a `v2026.5.0` checkout | 08 §4 | read | I |
| B (inputs) | Lessons of the uniform CPU cost attribution (copied into 08 §4d item 36) | `dev/uniform_cpu_cost_attribution_2026-08-26.md` | done record | — |
| B:08 §5h | T3Polynomial's migration to the branch (the consumer side of the benchmark) | 08 §5h | no | I |

## U7. What padding may hold

Purpose: one ruling on what uniform code promises about padding (nan included), and the code that exists only to
clean or compare padding. `CLAUDE.md` reserves new padding rules for the maintainer.
Session: a decision with the maintainer, then independent work.

| Item | What | Written today | Checked | Kind |
|---|---|---|---|---|
| B:H4 | A possible design: real outputs never depend on padding, nan included; select padding away from operands | 08 §5g 56b | — | D |
| C:T17 | Code that only cleans an output's padding (16 `out_mask` uses); rulings owed: a gradient's padding zero? the checkers' nan guards? | SR T17, question 3 | grep | D then R |
| C:T18 | Code and tests that exist only for bitwise equality | SR T18 | no | R |
| B:H3 / 08 §5e | Padding leftovers of the packing arc | 08 §5e | no | I |
| B §2.4 | The Newton display's `x_norm` reads uniform padding (`optimizers.py:2402`) | 08 §1b | no | F |
| CLAUDE.md | Known rough edges: some functions fail on nan or inf in padding | `CLAUDE.md` "Ragged and uniform" | — | D |

## U8. Boundary conventions across the library

Purpose: decide the default environment of a boundary leg (closed with ones, or open) and how a boundary argument is
written, then apply it to the ~35 functions with `left_boundary=`/`right_boundary=` and the sampling functions.
Needed before U9. Session: interactive decisions, then mostly mechanical independent work.

| Item | What | Written today | Checked | Kind |
|---|---|---|---|---|
| A#19, B:B2 | The default environment; `None` / `'ones'` / a vector is "somewhat awkward"; one idea is `'ones'` / `'open'` | `GBM` "Open"; `SEG` §4 item 10 | read (defaults `'ones'`) | D (wide reach) |
| A#18, B:B3 | `t3m` closes its operands' legs with ones only when truncating (`tucker_tensor_train.py:2309`) | `GBM` "Open" | no (documented) | D |
| B:B5 | A second look at the redesign's boundary calls: partial `sum`; `+`/`*`/`to_t3`/retract without boundary arguments; truncation squashing a closed leg first; metric members refusing an array; `squash_tails` on frames; optimizers closing a T3 start's wide legs; rank functions; uniform closing vectors | `SEG` | no | D |
| B:B9 | Small boundary behaviours chosen with only vectors in view: `x + s` on an open leg; `concatenate` meaning two things; `allclose`/`to_vector` without boundary arguments; ambient transposes' open legs; uniform stacks with different real leg lengths; size-1 data on open legs; `has_minimal_ranks()` on a wide leg | `SEG`; `GBM` | no | D |
| C:#73, S5 | `left_orthogonalize_tt_cores()` result is not `is_left_orthogonal()`; with boundary ranks > 1 the centre core does not hold the norm: what the two mean with wide legs | `LF` | ran (1082.9 vs 1531.4) | D |
| C:#74 | No frontend left/right-form call; uniform has no `orthogonalize_relative_to_*` | `LF` | ran | F (after #73) |
| C:S14 | Uniform `from_point` message on wide boundary legs speaks of minimal rank | `LF` S14 | no | M |
| C:T2 | A rule for the boundary ranks of every result: settled in effect by `docs/boundary_legs.md`; confirm | SR T2 | — | D (confirm) |

Read first: `docs/boundary_legs.md`; `docs/contributor/boundary_internals.md`; `SEG`; `SEGMENT_VIEW.html`.

## U9. The engine at its boundaries: tier 3 and open legs

Purpose: let the sampling engine's entry take every incoming message at the two boundary bonds (tier 3 of "a chain
is a segment in an environment"), and settle how open legs run (extra sample axes, or a leg letter in each of the ~92
step strings). Both rewrite the same step strings and sweep starts, so they are one design.
Session: interactive design with the maintainer, then independent work in slices. The largest unit.

| Item | What | Written today | Checked | Kind |
|---|---|---|---|---|
| B:B1 | Tier 3 at the engine's entry; ten open questions (record form and names; a start that reads an argument for every grade; public names for `_Jp.mu_tilde`, `_Jp.nu_tilde`, `_frame.nu_L_dot`; a piece of a base point without the last site; uniform masks in the other basis; held variables depend on boundary data; general Gram matrices; which side carries the apply seed; the redesign's boundary calls (U8); the default environment (U8)) | `GBM`; `SEG` §2-§7 | read: `sampling_variables.py:85`; `TestAcrossACut` at `tests/test_sampling_boundary.py:473` | D then B |
| B:P2-3 (legs) | Open legs as extra sample axes (today: the engine widens `W`) against a leg letter in each step; leaves broadcast; costs the redesign accepted unmeasured | `dev/refactor/IDEA_open_leg_leaves_for_part2.md` | read | D (needs U6's measurements) |
| A#17, B:B4 | Should the engine take only a frame (corewise callers convert `(B, G)` to `(B, G, G, G)`; option C is in place, `_ARGUMENT_TYPES`); bound up with whether environments mean different things in corewise and manifold | `GBM` last section | read | D |
| B:H9 | `t3_corewise_frame` check-in: show every use (7 call sites), keep or not (now part of B4; "no consumer" is not a reason to cut) | 07 §7.1 item 1 | grep | D |
| A#16 | Uniform core direction at two padded widths: the engine accepts `G_dot` at the frame's width or wider on both bonds then trimmed; lean: a padded layout is part of the type; find why the uniform lift produces the wider layout. Can go alone and early if the cause is local | Audit H; OUTCOMES case 7 | read `sampling_variables.py:1280-1295`, `_in_the_left_width` 2198 | I then B |
| A#32 | Two weaker messages accepted when the entry's rows were merged (a ragged argument at a uniform frame; `D_dot`/`G_dot` width without the frame's width) | report D; STATUS B8b | by design | D (keep or restore) |
| C:T8 | Engine entry and bookkeeping; held values as a class or a checked dict | SR T8, question 5 | read | D then B |
| C "redesign left" | The exact Hessian's curvature query as a T3 call on the base point (deferred by ruling 2026-12-11); with genuine end cores the `2d` centers follow from the frame and one boundary center | SR | — | D |
| B:P2-5 | Smaller engine efficiencies, after the design and against U6: Gauss-Newton product fusion for probes; cheaper rules (`nu` via `L`; `nu_tilde` as residual x `nu`); route selection by what is held; exact mode recomputing `nu_L` each `Kp`; entries scatter `np.add.at` (`sampling_steps.py:848`); bond arrays of length `d+1`; zero slots of affine jets; scan over several jet axes (`PART 2 (row 5.4)` markers); the end step of each sweep (must not be skipped: `SEG` assumption 2) | 08 §4 | partly read | I then B |
| 03 §8 | Soft spots of the engine design still open: items 1, 2, 7, 8, 10, 11, 13, 14 (not itemised by survey B; read and sort when this page is written) | `dev/refactor/03_DESIGN_sampling.md` §8 | no | — |
| B:B8 | Fitting an open tensor (data space, oracle, model, optimizers carry no legs; works at boundary size 1, a stated limitation): after this unit and U1; parked | `GBM` | — | D (parked) |

Read first: `docs/boundary_legs.md`, `docs/contributor/boundary_internals.md`, `SEG`, `GBM`, `SEGMENT_VIEW.html`,
`TestAcrossACut`, the rule table in `sampling_variables.py`, the open-leg IDEA note, U6's results.

## U10. Performance options: plan, chunking, sharding, traced masks

Purpose: the framework that gives users control over performance (the refactor's original aim), with good defaults:
restore memory control (2026.5.0's `chunk_size` has no replacement), shard the sample stack, avoid recompiles on
rank change. Session: interactive design with the maintainer ("hooks and defaults"), then independent work.
After U1 (where the model lives), U6, U7.

| Item | What | Written today | Checked | Kind |
|---|---|---|---|---|
| B:P2-1 | A plan object and sample chunking: firm 2026-11-14: no executor; chunking is a `scan` over a sample-stack axis inside the compiled program; the user pads and reshapes. Open: the plan's form, where it lives (09 A15.4), sizing helpers, `measure`, padded last chunk | 08 §4; 09 A15 | grep: no chunking | D then B |
| B:P2-4 | Sharding the sample stack over devices (`shard_map`, `psum` at reductions over `W`); three scope questions; old design written for deleted code | `dev/sharded_fitting_plan.md` | goal live, design stale | D |
| B:P2-6 | Defaults decided in principle, not built: trial-point policies (b)/(c); `over_orders` name; order 0 as a jet; skip-entry-masking (premise false since 12-06); several MC-SGD steps in one program; `optimize='greedy'` in the dense reference (`sampling_definitions.py:515-516`) | 09 A15 rows 3, 5, 8-12, 14 | partly read | D |
| B:P2-7, C | Traced masks: no recompile when uniform ranks change; masks are now host numpy booleans by rule, which a traced mask must revisit | `dev/howdoi/IDEA_traced_masks_for_part2.md`; `dev/howdoi/reviews/jit_recompile_scout.md`; 08 §4e | — | D |
| B:P2-3 (sites) | Sites scanned or vectorized as a user option (the maintainer, 2026-12-11); drivers stay regular per term; after U9's design | memory note; 08 §4 | — | D then B |
| B:P2-9 | Tests the plan design called for (plan invariance, memory affine in chunk size, no reference cycles); test-time costs (`test_dispatch.py` `jet_contract` jit test ~1 min) | 08 §4 | no | B |
| C:#50 | Under `jit`, a traced rank cap gives "iteration over a 0-d array"; `rtol` a raw `ConcretizationTypeError`; uniform `t3svd` has no `rtol` | `LF` | ran | M + F |
| B:H3 | `corewise_stack_norm` speed (S7b carry-over) | 08 §5d | no | I |
| A#35 (part) | Mask values in a type pattern (waits on traced masks) | `V/PLAN.md` §10 | — | D |

Known stale: the consumer acceptance list (old `newton_cg(padded_from=)`), "plan on `LocalModel`" (U1 moves it),
`sharded_fitting_plan.md` (written for `SamplingKind`). Read first: 08 §4 against the code; 09 A15 and B.2 (RD 1, RD 8
are proposals, not decisions); the archived `EXECUTION_PLANS.md`, `EVALUATOR.md`, `TARGET_DECISIONS.md` rows 5.3-7.8.

## U11. Per-site data: the packed layout

Purpose: decide what per-site data is as an object: `PackedVectors` as a typed object or a plain packed array, and
per-site data with axes after the mode axis ("PackedTensors"), which an open right leg on the uniform `probe` needs.
After U9's answer on open legs. Session: interactive design, then independent work.

| Item | What | Written today | Checked | Kind |
|---|---|---|---|---|
| C:T5 | `PackedVectors`: typed object or plain packed array | SR T5, question 4 | read `uniform_tucker_tensor_train.py:60` | D |
| B:B7 | "PackedTensors": per-site data with axes after the mode axis | `GBM` | — | D |
| B:B6 | An open right leg on the uniform frontend's `probe` and its transposes and Hessians raises only because `PackedVectors` keeps the mode axis last (a stated limitation) | `GBM` | read `_require_right_leg_closed` | B after D |
| A#21 | "packed" against "uniform" as words: `form_of` says `'uniform'`; `PackedVectors`, `pack_vectors`, `packing` say "pack" | HANDOFF "What is next" 7 | read | D (naming) |
| 04 §6 | Open soft spots of the data-space design: items 4, 7, 10, 11, 13 (not itemised by survey B; sort when the page is written) | `dev/refactor/04_DESIGN_data_space_and_packing.md` §6 | no | — |

Note: U1's A#5 (a `Union` with `PackedVectors`) is settled for U1's needs; this unit may revisit it.

## U12. The optimizers after the mini-arc

Purpose: on U1's new layering, make the Newton loop readable and settle which options and defaults stay.
Session: a planning session with the maintainer, then independent work. After U1.

| Item | What | Written today | Checked | Kind |
|---|---|---|---|---|
| C:T7 | Newton loop readable: contiguous iteration, instruments wrapping calls, one history-row builder, one reference-norm function, named CG state; all options kept; the sketch must be redone | SR T7 | read `'switch'` at `optimizers.py:234` | B |
| C question 2 | Which of `hessian='switch'`, `timing`, reference-norm modes are settled (partly overtaken by the 12-19 scope) | SR | — | D |
| C:S11 (third case) | Reference norm on a seeded frame | SR S11 | no | D |
| 09 A16; `ci_floor_fix` §4 | The default trust-region radius ties CG's first step (`_initial_radius`, `optimizers.py:1827`) | 09 A16 | read | I then D |
| 09 A17 | Which Newton mode a continuation level starts in | 09 A17 | no | I then D |
| C "redesign left" | Newton-CG has no general preconditioner argument (lean: revisit if a good one turns up) | SR | — | D (parked) |
| C:S8 | `adam` gives different results on the two layers (moments in coordinates; different gauges) | `LF` S8 | no | D |
| C:S9 | Unsafe mode on a non-orthonormal start: the Riesz map is not a projection, the residual grows | `LF` S9 | no | I |
| B:H3 | `Kp` with curvature damping > 0 "not examined" | 08 §5d | no | I |
| A#9 | Split the optimizers into a blind algorithm and a T3 driver: not decided; look again when `fit(...)` is built | OQ last paragraph; LAYERS "Not proposed" | idea | D (waits) |

## U13. Gauges, closeness and tolerances

Purpose: one answer, per class, to what "equal", "close" and "gauged" mean and how a tolerance is chosen (today by
"is it jax" rather than dtype): the numerical checks of `CLAUDE.md` "Errors and checks".
Session: a planning session with the maintainer (a design table), then independent work.

| Item | What | Written today | Checked | Kind |
|---|---|---|---|---|
| C `allclose` audit | Whether `allclose` compares arrays or the represented object, consistently; settled for frames, tangents, cotangents; base point open | SR last section (asked 2026-12-11) | not started | I then D |
| C:C, #54, S18; B:E2 | Default tolerances follow "is it jax" rather than dtype (`safety.py:27-32, 149-155`); float32 numpy frames refused by safe-mode preconditions; float32 roundoff grows with `d` | `LF`; 08 §1 | 54 ran; B read | D |
| C:#93 | `is_orthogonal`/`is_gauged` keep fixed `atol=1e-9` | `LF` | ran | D |
| C:#113 | `x == x` is `True` by identity while `x == y` raises | `LF` | ran | D |
| C:S7 | Uniform orthogonal representation's `U` store differs between jit and eager | `LF` S7 | no | I |
| C:#22, B §2.4 | `safety.frames_equal` takes `.data`, raises on frame objects | `LF` #22 | ran (both) | F/D |
| C:#49 | `x.to_jax().to_numpy()` stays float32 | `LF` | ran | D |
| B:H5, 09 A24 | Gauges: mirrored-gauge vectors refused though correct; mixed gauges wrong silently; weighted metrics check no gauge; a possible "centre-k" gauge check | 09 A24 | no | D |
| C:#119 | Weighted metrics do not gauge | `LF` | no | D |
| C:S11 (fourth case) | Ten gauge-moving methods on the tensor class: carry or drop | SR S11 | no | D |
| B:H3 | float32 end to end (a patch exists for pre-refactor code) | 08 §5d | no | D then B |

## U14. Rank 0, `d = 1` and non-minimal points

Purpose: one ruling (is a rank-0 edge legal everywhere; do `d = 0, 1` chains go through the general formulas), then
the degenerate cases fixed to follow it. The maintainer's firm goal: degenerate points handled correctly.
Session: a ruling with the maintainer, then independent work.

| Item | What | Written today | Checked | Kind |
|---|---|---|---|---|
| C:T3 | Rank 0, `d = 1`, empty chains through the general formulas; `d == 1` branch `t3_linalg.py:1118`; `utv_to_ut3` refuses `d < 2` | SR T3, question 1 | ran / read | D then B |
| C:S2 | `truncated_svd` floors rank at 1: ragged rank-0 cap gives `(1,1,1,1)`, uniform `[1,0,0,0]` | `LF` S2 | ran | F after D |
| A#12 | `MANIFOLD.base_point` fails on a rank-0 uniform T3 (`ValueError: all input arrays must have the same shape`); ragged works | not written | ran | F |
| C:#38, #64, #80 | `from_canonical` gives boundary ranks = CP rank; rank-0 `zeros` reports non-minimal; `has_numerically_minimal_ranks` True on zeros | `LF` | ran | F/D |
| C:#58 | `MANIFOLD.retract` at a non-minimal point returns Tucker ranks neither the frame's nor minimal | `LF` | ran | D/F |
| C:S15 | Uniform tangent at `d = 1` not implemented (a ruling); the message says little | `LF` S15 | read `utv_operations.py:373` | M |

## U15. Shared factors: what "tied" promises

Purpose: decide what rank, dimension and conversion functions promise for tied factors, fix the silent untying, and
rewrite `sharing.py` to one partition form. Session: a planning session with the maintainer, then independent work.

| Item | What | Written today | Checked | Kind |
|---|---|---|---|---|
| C:S1 | A shared companion (`shared_data=`) made at another base point is accepted and gives a wrong answer (`_companion` checks only the layer, `manifold.py:835`) | `LF` S1 | read | F (silent) |
| C:#97, #98 | `has_minimal_ranks()` ignores sharing; `tangent_space_dimension()` of a shared frame gives the unshared count (69 vs 55) | `LF` | ran | D (`sharing=`?) |
| C:#99, #100 | A tied tangent's `to_t3` has untied factors; several operations silently untie | `LF` | 99 ran | D |
| C:#102, #103 | Backend grouped ops trust ties (by design); `fv_share_tucker_variations_corewise` with manifold coordinates: numpy error / uniform silent | `LF` | no | D/M |
| C:T13 | One partition form; tied projection as `U diag(keep) Uᵀ`; continuation on explicit edges; leafwise stack | SR T13 | partly | B |
| B:H3 | The uniform tied projection clips (17% off ragged near a singular point) | 08 §5d | no | F/I |

## U16. Weights and regularizers: the experimental folder

Purpose: decide the rules of an experimental folder and whether edge weights and regularizers move there (backend
only), then the weights' own open questions. The maintainer's lean, not a decision; a move, not a removal. U1 keeps
`Regularizer` and decides its minibatch scaling. Session: a decision with the maintainer, then independent work.

| Item | What | Written today | Checked | Kind |
|---|---|---|---|---|
| C:T4 | Move `T3Weights`, `T3FrameWeights`, uniform twins and regularizers to an experimental folder; state the split: weights in the data space are structural, edge weights are the research part | SR T4, question 2 | read | D then R |
| C:#18a, #108 | Uniform weights have no `stack`/`unstack`/`reverse` | `LF` | ran | F |
| C:#86, #90; 09 A19 | Reciprocal weights blow up after a lossless `t3svd` keeping a zero σ; a guard (`1/max(eps,σ)`): open research, deferred | `LF` (reciprocal-guard section); 09 A19 | no | D (deferred) |
| C:S12 | The regularizer refuses a stacked point with a reason no longer true (`optimizers.py:608`) | `LF` S12 | read | M/D |
| C drafts | Singular-value weights page draft; waits on the Grasedyck-Kramer ideas | `dev/howdoi/drafts/weights_singular_values/` | — | Doc (parked) |
| B:H8 | Grasedyck-Kramer frame metric in a geometry; `SingularValueRegularizer` | 08 §5c | — | parked feature |

## U17. Rewrites toward the mathematics

Purpose: rewrites with no change of behaviour that bring code closer to the mathematical statement. The maintainer
asked to see two or three first (simplification question 7). Session: a short planning session (sketches shown),
then independent work through the list.

| Item | What | Written today | Checked | Kind |
|---|---|---|---|---|
| C:T9 | Padded and aligned frames: a pass as loops in the math note's order; six duplicate helpers; one schedule for both layers (after the 12-20 rebuild; recount) | SR T9 | no | B |
| C "redesign left" | `ufv_padded_centers` takes two arguments that must be `None` together (`uniform_padded_frames.py:306`); the maintainer's idea of a helper for new centers from old centers and the new frame | SR | read | D then B |
| C:S3 | With `alternate=False` the alignment can stop right after the truncating pass, which the docs say never happens | `LF` S3 | not re-read after 12-20 | F/Doc |
| C:#62, #63 | Uniform aligned frame compacts to the grown point's widths; `level_widths` order comment | `LF` | no | Doc/M |
| C:T10, S28 | Uniform T3-SVD written once, pad-safe, one rank recurrence; two complete T3-SVD algorithms; sketch `survey2/checks_r7/sketch_ut3svd.py` to port | SR | no | B / D |
| C:T11 | Ragged algebra: one inner-product sweep; `tv_to_t3` as the general block core; named steps in the truncating Hadamard product | SR T11 | no | B |
| C:T16, S17 | Dense reference readable in place and independent: `reference/sampling_definitions.py` imports `probing`, `apply`, `entries` (lines 166-168, 772-807) | SR T16; `LF` S17 | read | B |
| C:T19 | Compatibility code in the library and in tests' translation layer (backward compatibility is not a consideration now) | SR T19 | grep, not read | I then R |
| C:T20 (rest), C:#18 | `items_are_uniform` (`common.py:487`, no caller); commented-out `t3_sum_stack` (`t3_operations.py:268`) | SR T20; `LF` #18 | grep | R |
| C "redesign left" | Stacking helpers keep `n_supercores` (always 4) (`ufv_operations.py:120, 140`) | SR | read | B |
| C:S22 | ~40 one-line members on frames and tangents mirroring another member | SR S22 | no | I |
| B:H2 | Packing-arc rulings upstream of sampling (Nick, 2026-11-24): `tt_left/right_orthogonalize` return both results; the pad-safe sweep to its own uniform function; `t3_orthogonal_representations` and `fv_to_t3` ragged only; masks required on two uniform orthogonalizations; remove `use_jax` from rank functions; recursive tree types on `ut3_to_t3` | 08 §5a item 2 | not re-checked one by one | R (re-verify) |
| C:T14 (rest) | The per-block decomposition once; the dual jet in one place (if not done in U1) | SR T14 | — | B |

Read first: `dev/simplification/survey2/BRIEF_ROUND2.md` ("What simple means", "structure that must be preserved");
SR "The maintainer's rulings" and "Withdrawn" (do not revive).

## U18. Gaps between the layers, and conveniences

Purpose: missing features and ragged/uniform asymmetries, each small; none is cut for lack of a local consumer.
Session: a short triage with the maintainer (mostly "add it"), then independent work through the list.

| Item | What | Written today | Checked | Kind |
|---|---|---|---|---|
| C:#1 | No `__radd__`: `1.5 + x`, `sum([x, y])` raise | `LF` | ran | F |
| C:#13 | No backend helper to read ranks off raw cores | `LF` | grep | F |
| C:#15, #16, #20 | No indexing/slicing of stacks; uniform `sum_stack` has no `axis`; `to_t3()` of a stacked uniform T3 returns a tuple | `LF` | ran | F |
| C:#21, #45, #36 | No backend whole-tangent ragged↔uniform conversion; no uniform flat-vector helper (`UT3Tangent` has `save`, no `to_vector`) | `LF` | grep/ran | F |
| C:#23 | No uniform backend sum/scale/norm of coordinates (maybe moot: coordinates are bare pairs) | `LF` | read | F? |
| C:#40 | `UniformTuckerTensorTrain` lacks `size`, `data_size`, `core_shapes`, `to_vector`, `from_vector`, `has_numerically_minimal_ranks` | `LF` | ran | F |
| C:#69, #71 | No uniform partial `sum(axis=)`; tangents have no `sum`; no helper to weight one mode's index | `LF` | ran/grep | F |
| C:#104 | No uniform `share`, `resize`, `continuation_ranks` | `LF` | ran | F |
| C:#110 | `UT3Masks` not exported at top level | `LF` | ran | F |
| C:#114 | No frontend dense TT-SVD/Tucker SVD; no warning when a tolerance yields a T3 bigger than the array | `LF` | ran | F |
| C:#115; B:H3 | No random constructor takes a `seed`/`rng`; jax draws come from numpy; the legacy global random stream caused two flakes. A small design of its own | `LF`; 08 §5d | ran (signature) | D then B |
| C:#46, #47, #48, #52 | Pytree/jax utilities over raw uniform data, frames as leaves, `ravel_pytree`, no `tree_to_numpy` | `LF` | no | Doc/F |
| B:H3 | `UT3Tangent.__truediv__` absent (S7b carry-over) | 08 §5d | no | F |

## U19. The API surface and names

Purpose: function by function, which public names are mathematics, which help a user with the library's conventions,
and which are plumbing; with the naming questions that reach the whole surface. Late: after the interface-changing
units. Session: interactive with the maintainer throughout.

| Item | What | Written today | Checked | Kind |
|---|---|---|---|---|
| A#22 | The API surface audit: ~450 backend functions and the frontend unread; its question 2 partly answered (`check_*`, `partition_static` named in how-do-I pages) | `dev/API_SURFACE_AUDIT.md` | not started | D |
| C "redesign left" | Prefixes `fv_ ufv_ tv_ utv_` and aliases `bvf ubvf` no longer spell their words (~150 functions; not asked) | SR | read | D (naming) |
| 09 A10 | What goes in the "reference" tier (`dense_probe` etc.) | 09 A10 | partly | D |
| B:H8 | A public reader of the engine's names | 08 §5c | — | D |
| C "redesign left" | `ut3_corewise_frame` and `ut3svd_supercores(squash_tails_first=True)` unused: no action (kept by rule); listed so the audit sees them | SR | no | — |

## U20. CI, tests and tooling

Purpose: small, specified fixes to CI, the test suite and the tools. Session: independent work on a list.

| Item | What | Written today | Checked | Kind |
|---|---|---|---|---|
| 09 A20 | CI's page-doctest step stops at the first failing page (`.github/workflows/tests.yaml:81`) | 09 A20 | read | B |
| B:H6 | Sphinx `nitpicky` off (~80 dangling roles) | 08 §5f | no | B |
| B:H6 | `vmap` on jax 0.4.30 over validating classes (nice to have) | 08 §5f | no | B |
| B:H6 | The ~35 small loose ends of 07 §7 (test nits, messages, the `_by_old_order` adapter): verify first, many probably moot | 07 §7 | no | I then B |
| B:H6 | The `tttt` floor env | 08 §5f | no | H |
| B:H7 | 251 lines over 120 columns since the backend move ("Part 3", maintainer 12-06) | 08 §5g | no | B |
| B:H7 | Private `_unfold`/`_fold` misnamed; `TuckerTensorTrain.__mul__`'s unused `use_jax` (now overloads at 2157-2180) | 08 §5g | no | B |
| HANDOFF "Parked" | Shorter CI runs (cache packages and compiled programs); the measured reductions to optimizer tests (`dev/archive/process_2026-12-08/speed/data/optimizer_reductions.patch`) | HANDOFF "Parked" | — | B (parked) |
| A (archive) | `tools/signature_comments.py` writes into `dev/validator/` (see the archive list below) | survey A §4 | read | H (at the move) |

## U21. How-do-I pages

Purpose: the task pages, each written when what it describes is settled. Session: writer and critic as independent
work, then the maintainer's review; the fitting pages need him in the loop.

| Page | Waits on | Written today | Kind |
|---|---|---|---|
| 11 sample a T3 (entries, applies, probes); 16 sample derivatives (`order=`); one page or two (a question) | nothing: the sampling API exists on both layers | `dev/howdoi/PAGE_IDEAS.md` | Doc |
| 15 contractions (draft exists) | U5 | `dev/howdoi/drafts/contractions/` | Doc |
| 12 fit a T3 to samples; 13 objective, gradient, HVPs; 14 tune a fit | U1 (and U12 for 14) | PAGE_IDEAS | Doc |
| The fitting section of `shared_factors.md` | U1 | PAGE_IDEAS; `dev/howdoi/README.md` | Doc |
| 10, 17, 28 differentiation; 17 "minimize my own objective" must be re-posed after the 12-19 scope | U1 | PAGE_IDEAS | D then Doc |
| 25 memory and cost; 26 own jit on uniform T3s; 27 a backend function for numpy and jax; 29 batched SVD helpers | U10 | PAGE_IDEAS | Doc |
| 32 upgrading between releases | U22 | PAGE_IDEAS | Doc |
| Singular-value weights on `weights.md` | U16 | drafts | Doc |
| 31 merge into 4 (a question) | — | PAGE_IDEAS | D |

## U22. Release documentation (P19)

Purpose: the record of the branch for a 2026.5.0 user: CHANGELOG entries, the upgrade notes, the pages rewritten to
the new architecture. After the interface-changing units, or written twice. Session: interactive with the
maintainer (prose, names, conventions).

| Item | What | Written today | Checked | Kind |
|---|---|---|---|---|
| B:D1 | The P19 checklist: CHANGELOG 6.1-6.4 (Part 1, jets, data metric, packing; "Unreleased" holds only `from_t3`, the matcher arc and the padded start), upgrade notes 6.5 ("Upgrading from 2026.5.0" absent from `docs/release_notes.md`), page rewrites 6.6-6.12; new material: a `.tex` note on the sampling variables, `examples/tour_sampling_variables.py`, `examples/fit_badly_scaled_data.py`, `docs/paper_to_code.md`, a doctest per function of the dense reference, generated dependency diagrams; census numbers of 12-05 to redo; the "left from the checklist" lines of 07 §3-§4 | 07 §6, §3-§4 | read (what exists) | Doc |
| B:D2 | What the redesign owes P19: changelog items of its ten slices (boundary arguments on ~35 functions, `sum_stack` a direct sum, base point = frame + centers, coordinates, `T3Cotangent`, corewise classes, one geometry per kind), wrong answers fixed, stale pages (`docs/frame_variations.md`), reviewers' observations | `dev/refactor/P19_owed_by_the_redesign.md` | read | Doc |
| C "sampling-variable grammar" | The grammar `<letter>[_<basis>][_tilde][_dot]` is not yet in public docs (P19 item 43) | memory; dense reference docstring | — | Doc |
| 09 A6 (rest) | Confirm changes made without the maintainer (`flat_draw(batch, batch_size)`, same-frame guard structural, untied frame refused by a shared geometry, entries index refusals ...); re-list first, several moot | 09 A6 | no | D |
| B:H7 | Docs-side items of 08 §5g not taken by U3 | 08 §5g | no | Doc |

## U23. Release mechanics

Purpose: what is done once, at the release. Session: the maintainer's decisions, with mechanics.

| Item | What | Written today | Checked | Kind |
|---|---|---|---|---|
| B:D6 | Complete review of code and docs; release gates (`10_PROCESS.md` §8.5; the floor env recipe §8.2) | 08 §7 | — | D + B |
| 09 A5; HANDOFF | Push the fifteen `archive/*` tags (two exist nowhere else) and delete the side branches on `origin` (commands in HANDOFF "Waiting on the maintainer") | HANDOFF | not verified (network) | H |
| B:D6 | PR #26 (not to be merged before Part 1 and Part 2 are done, as recorded); Zenodo DOI; dead `gh-pages` | 08 §7 | — | D |
| 09 A21 | Retire the abandoned Claude Doc mirror | 09 A21 | — | H |

## Long horizon: math notes and the paper (`dev/paper/`)

| Item | What | Written today | Checked | Kind |
|---|---|---|---|---|
| B:D3 | 62 glossary rows waiting for each `.tex` note's rebuild (`exact_hessian_two_hole` 37, `padded_frame_cone` 12, `pad_safe_svd` 8, `symmetric_probe_derivatives` 4, `shared_t3_math` 1); `padded_frame_cone.tex:51` says 2026.4.0; `pad_safe_svd.tex:29, 336` cite an archived path; the 12-20 removal of `'cone'` changes what `padded_frame_cone.tex` describes | 08 §5g item 49; `dev/glossary_naming_decisions_status.md` | read the two `.tex` lines | Doc (math) |
| B:D7 | The toolbox reference paper (ACM TOMS): walk the 11 groups; the "design principles" thread; group 6 (sampling) in Taylor form | `dev/paper_scope.md`; 08 §5c item 23 | — | writing |

## Parked ideas (`dev/parked/`)

Each waits on a use case or a design the maintainer has not asked for. None is to be dropped for lack of a local
consumer.

| Item | Written today |
|---|---|
| The ambient derivative transpose (to be rewritten in jets if taken up) | `dev/parked_ambient_derivative_transpose_note.md` |
| Slab-by-slab compression of a too-large dense array, with its program | `dev/howdoi/FEATURE_IDEAS.md`; `dev/howdoi/drafts/slab_compression/` |
| Forward-only probing; shared sample vectors; weights on internal edges as inner products; unsummed per-sample blocks; input-space weighting; an operator data metric | 08 §5c (B:H8) |
| Riemannian Adam (needs design; "doesn't make sense" on the manifold as is); re-gauging for corewise optimization (recorded as "agreed", treat as a proposal); a display for the other optimizers; the switch's deferred items; the `fit(...)` facade (the ladder of ranks) | 08 §5c items 5, 7, 8, 17, 18, 21 (B:F5) |
| Fitting an open tensor (after U9 and U1) | `GBM` (B:B8) |

---

## Items not placed

| Item | Why not placed | Suggested |
|---|---|---|
| 03 §8 items 1, 2, 7, 8, 10-14; 04 §6 items 4, 7, 10, 11, 13 | Survey B listed them as open but did not itemise them | Read when U9 and U11 pages are written; anything about fitting goes to U1 |
| 08 §5 backlog not itemised by survey B (§5b ~100 how-do-I findings are `LF`, covered above; §5c-§5g partly) | Only the items with a clear identity were itemised | Read 08 §5 line by line when U4's re-triage runs; each line to the unit its region names |
| `LF` #67 (`compute_manifold_dim` not found under that name) | Renamed; not traced | U4 re-triage |
| `LF` #112 (the backend validates little) | Probably fixed by the matcher arc; not re-checked | U4 re-triage |
| 09 Part B (register of tentative or agent decisions) | A caution list, not work | Archive with `dev/refactor/`, cited from the new HANDOFF |
| HANDOFF "Parked": a copy of the session transcripts; an automatic backup of the maintainer's configuration | Personal setup, outside the repo | The maintainer's private process notes |
| HANDOFF "Not written": a home for the design reasons of the oracle | Overtaken: the oracle argument goes (U1) | Drop at the move |
| Simplification question 6 (functions split by kind, `probe_*` etc.) | Effectively answered by the matcher arc keeping them separate; not recorded | One line in U2's page |
| `CLAUDE.md` sentence "Files not yet converted say the same in a trailing `#` comment" (A#34) | A one-line decision, now | Decision 7 of the briefing |

---

## Proposed for the archive

Dates in folder names follow `dev/archive/`'s habit: the date the work closed. Each new folder gets an `ARCHIVED.md`
that says what it holds and where each live part went.

### First: the matcher arc → `dev/archive/matcher_arc_2026-12-20/`

| What | Action |
|---|---|
| `dev/validator/` (159 files, 8.4 MB) | Move whole, after its live items are in U1, U2, U4, U8, U9, U11, U19 pages (table above) |
| `dev/validator/__pycache__/`, `dev/validator/prototype/__pycache__/` | Delete (untracked bytecode) |
| `dev/validator/a2_findings/records.json` | Delete (git-ignored output of the tool) |
| `dev/FOLLOWUP_BRIEF_2026-12-20.md` | Move, after the follow-up is committed |
| `dev/PADDED_START_BRIEF.md` | Move (built; its implication is A#11 in U1) |
| `dev/optimizers_what_they_know_2026-12-19.html` | Move (superseded by LAYERS; A#9 is in U12) |
| `dev/OPEN_QUESTION_extension_surface.md` | Move after its top is folded into U1 (decision 5) |

References to update at that move (survey A §4):

| File:line | What |
|---|---|
| `tools/signature_comments.py:39` (`FINDINGS = REPO/dev/validator/a2_findings`) | Run time, writes; would silently re-create `dev/validator/a2_findings/`. Point at a git-ignored folder outside `dev/` |
| `tools/signature_comments.py:381` (`CHECK_REPORT = REPO/dev/validator/a3_findings.md`) | Run time, writes, no `makedirs`: fails once the folder is gone. Same new folder, with `makedirs` |
| `tools/signature_comments.py:10, 19` | Usage docstring |
| `.gitignore:161` (`dev/validator/a2_findings/records.json`) | Update to the new folder |
| `tests/test_comment_checks.py:90` | Docstring cites `A3_BRIEF.md` §1: path |
| `tests/test_type_patterns_named.py:6, 420-421` | Cites `WORKED_EXAMPLES.md`, `demo_worked_examples.py`: path |
| `dev/HANDOFF.md:54, 62, 69, 79, 81, 207, 233, 258` | Rewritten anyway |
| `dev/API_SURFACE_AUDIT.md:31` | Points to OUTCOMES' list of plumbing: path, or copy the list into U19's page |
| `dev/GUIDANCE_tentative_what_a_signature_says.md:5` | "in `dev/archive/`": make exact |
| `dev/README.md:12`; `dev/names_after_the_redesign.md:4` | Rewritten / archived |
| `dev/refactor/*` (README:85; 01:126; 02:345; 03:861, 921; 06:672; 07:243, 279, 283, 805, 944; 08:69, 80, 212, 223, 265-279, 303, 321-322, 366, 1293, 1305; 09:71, 90, 350, 367; 10:332, 574, 674; `story/08_side_arcs.html`) | Archived in the second step; leave as written (08:321-322 gives obsolete instructions to run `dev/validator/` scripts) |
| `dev/simplification/survey/lane_H_sampling_engine.md:8, 196`; `lane_O_history_decisions.md:3, 139, 262, 426` | Archived records: leave |
| Outside the repo: memory `MEMORY.md`, `validator-plan.md` | The maintainer's; update after the move |

No reference in `docs/`, `t3toolbox/`, `CLAUDE.md`, `.github/` (survey A; `docs/_build/` not searched).

### Second: the refactor notes → `dev/archive/refactor_notes_2026-12-20/`

| What | Action |
|---|---|
| `dev/refactor/01_OVERVIEW.md`, `05_BUILT_part1.md`, `06_BUILT_packing_and_after.md`, `10_PROCESS.md`, `story/`, `tools/`, `README.md`, `02_GLOSSARY.md` | Move (records). One line each for `10_PROCESS.md` §8.5 and §8.2 in U23's page first |
| `dev/refactor/03_DESIGN_sampling.md`, `04_DESIGN_data_space_and_packing.md` | Move, after their soft-spot lists are sorted into U9, U11, U1 |
| `dev/refactor/07_REMAINING_PART1.md` | Move, after §6 and the §3-§4 leftovers are in U22 and §7 in U20 |
| `dev/refactor/08_ROADMAP.md` | Move, after §4 is in U5, U6, U9, U10; §1 in U4; §5 in the units named above; §7 in U23 |
| `dev/refactor/09_DECISIONS.md` | Move, after the open Part A rows are in their units; Part B stays as the archived caution list |
| `dev/names_after_the_redesign.md` | Move here (it translates these notes) |
| `dev/refactor/IDEA_open_leg_leaves_for_part2.md` | Not archived: moves into U9's folder |
| `dev/refactor/P19_owed_by_the_redesign.md` | Not archived: moves into U22's folder (§3 marked "rewrite after U1") |

### Third: the simplification surveys → `dev/archive/simplification_surveys_2026-12-08/`

| What | Action |
|---|---|
| `dev/simplification/survey/`, `survey2/` (all, scripts and csvs included), `briefing.html`, `readability_by_area.html` | Move |
| `dev/simplification/survey2/checks_r7/__pycache__/` | Delete |
| `dev/simplification/README.md` | Move, after its live sections are in U2, U7, U9, U11, U12, U13, U14, U15, U16, U17, U19 (the "Withdrawn" list kept as one line, "do not revive", in U17) |

### Fourth: the how-do-I working notes → `dev/archive/howdoi_pages_2026-12-05/`

| What | Action |
|---|---|
| `dev/howdoi/reviews/` (except `jit_recompile_scout.md`, which goes to U10), `PAGE_IDEAS.md`, `README.md`, `wiring/NOTE_for_refactor_handoff.md` | Move, after the unwritten pages are in U21 and "Owed now" in U3 |
| `dev/howdoi/LIBRARY_FINDINGS.md` | Move whole, after every still-open item is in a unit (above); the fixed ones stay recorded there |
| `dev/howdoi/wiring/__pycache__/` | Delete |
| `dev/howdoi/wiring/README.md`, `test_howdoi.py` | Not archived: into U3's folder |
| `dev/howdoi/drafts/contractions/` | Not archived: into U5's folder (then U21) |
| `dev/howdoi/drafts/weights_singular_values/` | Not archived: into U16's folder |
| `dev/howdoi/drafts/slab_compression/`, `FEATURE_IDEAS.md` | Not archived: into `dev/parked/` |
| `dev/howdoi/IDEA_traced_masks_for_part2.md` | Not archived: into U10's folder |

### Loose files

| What | Action |
|---|---|
| `dev/HANDOFF.md` | Copy to `dev/archive/handoff_2026-12-20_pre-reorganisation.md`, then rewrite as the entry page |
| `dev/README.md` | Rewrite (layout, routing rule kept) |
| `dev/sharded_fitting_plan.md` | `dev/archive/sharded_fitting_plan_2026-07-17_stale.md` (goal and three scope questions in U10) |
| `dev/uniform_cpu_cost_attribution_2026-08-26.md` | `dev/archive/` as is (lessons in U6) |
| `dev/ci_floor_fix_2026-11-15.md` | `dev/archive/` as is (the radius tie is in U12) |
| `dev/dry_port_t3polynomial/` | `dev/archive/dry_port_t3polynomial_2026-12-08/` (NOTES' observations in U1) |
| `dev/glossary_naming_decisions.md`, `glossary_naming_decisions_status.md` | Into the existing `dev/archive/glossary_docs_pass_2026-11-15/` (the 62 rows in `dev/paper/`) |
| `dev/fitting_and_optimization_layers_2026-12-19.html` | Not archived: into U1's folder |
| `dev/API_SURFACE_AUDIT.md` | Not archived: into U19's folder |
| `dev/paper_scope.md` | Not archived: `dev/paper/` |
| `dev/parked_ambient_derivative_transpose_note.md` | Not archived: `dev/parked/` |
| `dev/graded_boundary_messages/` | Not archived: becomes U9's folder; its README's convention items copied to U8, its packed-layout items to U11 |
| `dev/GUIDANCE_tentative_what_a_signature_says.md` | Stays at the top of `dev/` during its trial |
| This file and `REORGANIZATION_2026-12-20.html` | Archived when the reorganisation is done |
