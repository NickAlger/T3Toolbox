# The matcher arc: where it stands

_The orchestrator's page: read this first when picking the arc up. Keep it to a screen or two and edit it as
stages land; it is not a log._

## Where the arc stands (2026-12-19, written before an intended compaction of the conversation)

**Done and pushed** (all on `matcher-arc`; each step had the whole suite in test mode, doctests, examples and `docs-check` green):
Part A; B1 to B4 (the ragged layer); the types moved into annotations; B5 (the uniform layer; `LiftFactors` has one form); returned objects
state their structure; `typing.overload` cases for `+`, `-`, `*`; B6a (`packing`, `jets`, `data_preparation`, `PackedVectors`; the parser's
`first=`; nested lists of integers; `form_of` returns `'uniform'`); B6b (the typed sampling entries and the frontend's sampling methods); B6c's
docs (fitting weights, the checking tools named); `MANIFOLD.transport` across padded widths.

**The dense reference is in the annotated form** (the maintainer chose (a), 2026-12-19; `B6C_REFERENCE.md`): the guard of
`tests/test_sampling_definitions.py` allows exactly `from ...type_patterns import Spec`, in annotations only. With it B6 is complete, and test
mode's list of known findings is 21 keys (it was 216): 3 returns refused, 18 inputs accepted beyond the stated type.

**B7a is built** (2026-12-19): `backend/optimization/geometry.py` (about 80 parses), `fitting.py`, `uniform_fitting.py`, `regularization.py` and
the frontend `t3toolbox/fitting.py`. Left open by it, for the closing step or the maintainer:
- The frontend `LeastSquaresBatch` cannot state its fields: a field is a tuple or a list in one form and a `PackedVectors` in the other, and
  the parser refuses a `Union` of a sequence and a class with stated fields. So the reader calls the class unreadable and its methods do not
  parse `self` (the backend batch they hand to does). 15 unreadable comments remain in `t3toolbox/fitting.py`. Proposed for the closing step:
  the parser picks a stated class of a `Union` by the value's class, the other members as today. The backend batch states no field types
  (they depend on the kind): it is a class the parser passes over, so **the pass-over rule is still in use and is not to be removed**.
- `LocalModel`'s methods do not parse the trial vector `p` (its class checked its structure, the same-frame guard the rest).
- `aligned_padded_frame` (both layers) lets `x_old` have a stack of its own (`C_old`), since `test_zero_rank_old_points` reaches a guard
  through a mismatch: accepted beyond the type, class (iii).
- `space=` is not written in the geometries' signatures (it would bring them under the movement laws of `test_laws_from_comments`).

**B7b is built** (2026-12-19): `backend/optimization/optimizers.py`, `optimizer_display.py`, `t3toolbox/optimizers.py`. Results state ranks of
their own (`n_opt`, `r_opt`); the alias `Point` and the class `_Setup` are gone; one parse (`padded_from` against `x0`); the backend optimizers
parse nothing, since the geometry they call parses the same point. Test mode's list is 15 keys. The backend optimizers state their point as T3 cores
(and `tests/test_import_graph.py` lets the module import `type_patterns`): that stands, by the maintainer's framing of 2026-12-19 (the
optimizers are for least-squares fitting of T3s to sampling data, not general optimization; `dev/OPEN_QUESTION_extension_surface.md`, top).
What follows for how fitting and optimization are divided is decided: a mini-arc right after this one (`dev/HANDOFF.md`).
Stale and left: `docs/fitting_and_optimization.md` (about line 325) and `docs/glossary.md` (line 606) describe `least_squares_problem`,
`LeastSquaresSetup`, `.rewrap`, which do not exist.

**B8a is built** (2026-12-19): `sampling_steps.py` in annotations (50 functions, no parse; eight false comments corrected, the main one
that a leaf's sample axes may be of size 1, the strings' `P~W`); nine pass-through helpers of `sampling_variables.py`; and
`tests/test_engine_table_against_reference.py`, which holds the engine's table of shapes to the reference's return annotations (800
comparisons; it found the reference's `nu_L_dot` false at bond `d` in the frame's form, corrected). For B8b: `_in_the_left_width` is called
before the engine's checks and meets a malformed `G_dot` (a key added to test mode's list, to go when the entry parses first); `block_weight`
of shape `(3,)` from `tests/test_engine_data_space.py` (in chunked runs only); `tools/check_signature_columns.py` reports 22 lines in the
entry's untouched signatures; `import typing as typ` and `typ.` remain in the entry.

**B8b is built** (2026-12-19; `a64d922f`, then the reduction of its table): the entry parses in one `match_types` call. `centers`,
`coordinates`, `core_directions` and the two boundary arguments state their types in the signature, once for both layouts and for a frame and
a point; the table `_ARGUMENT_TYPES` beside the entry holds only the frame's four forms and the sample's two kinds (the maintainer's option C:
a corewise point `(B, G)` is read as the frame `(B, G, G, G)` it stands for; `tests/test_sampling_corewise.py` fixes that identity). Eight
hand-written readers are gone; the fix sentences are in `packing._notes`. Test mode's list is 7 keys. **With this every stage of Part B is
built.** For later, by his word: whether the engine should take only a frame (`dev/graded_boundary_messages/README.md`, last section).
Weaker messages accepted with the merge of the layouts: a ragged argument at a uniform frame is told the two forms and the fix but not its
shape; `D_dot` and `G_dot` of different padded widths are named without the frame's width.

**The closing step is built** (2026-12-19): the docs and the tools' descriptions no longer speak of a comment form; 33 straggler comments
became annotations; the column checker no longer ties the comment on a closing bracket to the block above it (and has tests); one finding
resolved (a test built masks from `int8`). On the last commit the complete gate passed (suite 2,708; module doctests 422; quickstart; 52 docs
pages; 14 examples; the full docs build), all 21 how-do-I pages pass their guard, and test mode has 6 findings, all listed: four are the two
predicates `fv_weights_consistent` and `t3_weights_consistent` (they return `False` for a misfit by design), two a matrix given as a nested
list to `truncated_svd` and `down_svd_pair` (accepted on purpose; the language reads nested lists only under `int`).

**After the report (2026-12-20): what the arc kept that did not matter is removed** (`AUDIT_kept_looseness_2026-12-20.html`,
`REMOVAL_BRIEF.md`; the maintainer's words in `workshop_2026-12-14/OUTCOMES.md`, last section). Arrays are given as arrays: the parser no
longer reads nested lists, an entries index member is an integer array or a Python integer, ten `linalg` functions parse first; masks at the
engine's entry are boolean; two annotations state the mathematics; the rule for a class without stated field types is gone; tests of
refusals assert the exception's type and the argument named, not a sentence. The library is 137 lines shorter and the tests 614. Test mode's
list is 4 keys (the two predicates). The whole gate passed on it.

**The padded start is built** (2026-12-20; `dev/PADDED_START_BRIEF.md`; the maintainer's design at the top of
`dev/OPEN_QUESTION_extension_surface.md`): the alignment loop takes no stack; the frontend twins are frame in, frame out; `padded_start`
takes the old point and the target ranks and returns a base point, the movement of each pass and the total seconds; `padded_from`,
`'cone'` and their twelve options are out of `newton_cg`, with the cone reference computed outside (the recipe in
`docs/aligned_padded_frame.md`); both geometry members are gone. The library is 678 lines shorter, the tests 625. The backend `padded_start`
takes `sharing`, not a geometry (a uniform backend geometry is tied to one set of ranks).

**Under way: a follow-up of six decided things** (`dev/FOLLOWUP_BRIEF_2026-12-20.md`), one implementer on Opus at medium effort:
`gradient_descent(g0norm=)`; `at_padded_frame` on the base points; `shared()` parses its labels; the weight predicates removed, the uniform
ones after hoisting their mask check; `check_mode_scales` removed with the rescale functions stating `(N[i],)`. After it test mode's list
should be empty. When it reports: the whole gate, commit, push.

**In conversation with the maintainer (2026-12-20):** a walk through concrete cases for the rule on inputs outside the stated type (question
3 of the audit). He asked that his earlier rulings not be used as constraints in that discussion. Case 1 (`aligned_padded_frame`) led to
the padded start; case 2 (`batch.take([0, 3])`): the representation is part of the type, with a short list of equivalences to be named one
by one; cases 3 to 5 are decided (`workshop_2026-12-14/OUTCOMES.md`, last section). Two cases remain to talk through: a precondition on boundary legs (is a precondition part of the type?), and the uniform core direction in the lift's wider padding (is a padded layout part of the type?). Still waiting on
him: the `CLAUDE.md` line (question 1 of the arc's report).

**The arc's report for the maintainer: `REPORT_matcher_arc_2026-12-19.html`.** Waiting on him: one line of `CLAUDE.md` ("Files not yet
converted say the same in a trailing `#` comment": delete it, question 1 of the report). When he has read it: this folder goes to
`dev/archive/` as a dated folder, with the references to it updated (`dev/HANDOFF.md`, `dev/OPEN_QUESTION_extension_surface.md`,
`dev/graded_boundary_messages/README.md`, `dev/simplification/README.md`, the tools that write here).

Left by the closing step, not the arc's: the `sum_over_probes` story in `docs/batching_and_stacking.md` section 11, `docs/transposes.md` and
`docs/user_guide.rst` (old name and default); older stale names in the glossary (`chunk_size`, `estimate_chunk_size`, `entries_derivatives`,
`val_data`, `val_sample`, `from_ut3`, `down_tt_cores`, `_shift_up`); `entries_apply_probe.md` section 8; `t3_svd.py`'s docstring writes
`typ.`; the column checker still reports about fifteen older lines and the compact overload stubs of `manifold.py`; `HeldVariables`' fields
are comments beside the table `_SHAPES`; the dtype is still in the masks' hash key; the engine's entry accepts float 0/1 masks.

**What follows this arc: the fitting mini-arc** (`dev/HANDOFF.md`; it starts with a plan), which also takes the parser's reading of a
`Union` with a stated class (the frontend batch) and the stale sections of `docs/fitting_and_optimization.md`.

**How the work is run**: one implementer agent at a time in the working tree, briefed by a page in this folder; a watchdog
(`/media/nick/Expansion/t3toolbox_work/watch.sh TRANSCRIPT`); when it reports, read the diff, run the whole gate in test mode
(`T3TOOLBOX_TYPE_TEST_MODE=FOLDER tools/run_gate.sh --detach -n 4 -l LOGDIR suite doctest-modules doctest-pages examples docs-check`), then
`check-findings`, `write-findings`, commit, push. Scratch on the external drive (exFAT: never a worktree or commit there). At the end of a stage
also the full docs build and `docs/howdoi/check_howdoi.py` page by page. Agents are told: checks in the foreground in pieces under two minutes,
no `pgrep -f` loops, no `git stash`, no commit, a permission refusal is reported and not worked around.

**Open with the maintainer**: nothing blocks. Noted for later by his word: the stacks of a corewise vector (`dev/simplification/README.md`);
`t3m` closing its legs when truncating (`dev/graded_boundary_messages/README.md`); "packed" against "uniform" as words (`dev/HANDOFF.md`, what is
next, item 7); the API surface audit. Told to him and not objected to: a list of numbers as the `c` of an ambient transpose is refused; uniform
eager `+` costs 50 microseconds; `stack_frame` fails on leaves with stacked frames (`dev/howdoi/LIBRARY_FINDINGS.md`).
His standing words: uniform objects are spelled out in the backend; masks are numpy arrays outside `jit` too; bitwise equality with earlier
results is not required of numerical code; the parse stays in `+` and `-`; a signature is a table where it can be one (`CLAUDE.md`, "Types in
signatures").

The rest of this page is the record up to 2026-12-15; where it says that something waits for him or is next, the above replaces it.

## State (2026-12-15)

- **The plan is approved** (2026-12-14). **Part A is built**, on the branch `matcher-arc` (off `graded-messages`
  at `74f6bc35`), pushed, CI green up to A3. Nothing in the library calls `match_types` yet, and no existing
  signature comment has been rewritten: Part A changes nothing a user sees.

  | Stage | Commit | What exists |
  |---|---|---|
  | A1 | `e368fbb4`, `fe282a6b` | `backend/base/type_patterns.py` (the reader of a pattern, `match_types`, `TypeMatch`, the vocabulary); the named patterns in `backend/algebra/algebra_types.py` and `backend/sampling/sampling_types.py`; `tests/test_type_patterns.py`, `tests/test_type_patterns_named.py`; `docs/type_patterns.md` (a draft the maintainer read and found clear); `demo_worked_examples.py`, `measure_cost.py` here |
  | A2 | `7c6df481`, `19779759` | the reader of comments `tests/_signature_comments.py`; the ratchet `tests/test_signature_comment_ratchet.py` with `tests/signature_comment_baseline.json` (1,124 unreadable comments); test mode `tests/_comment_test_mode.py` (on with `T3TOOLBOX_TYPE_TEST_MODE=FOLDER`; same suite results, 2 to 8% more time); the command `tools/signature_comments.py`; findings in `a2_findings/report.md` |
  | A3 | `8fae1e26` | `tests/_comment_checks.py`, `tests/test_comment_checks.py`, `tests/comment_check_findings.json`: a comment agrees with itself (7 findings), families across the seam (5), flow (0 of 98 passes); `a3_findings.md` |
  | A4 | `69cfc51c` | `tests/_laws_from_comments.py`, `tests/test_laws_from_comments.py`: both laws on the 78 functions with movers derived from the comments' spaces (179 of 280 movements derived, none disagreeing; 101 supplied by a table of eleven rows with reasons) |
  | A5 | `d8a6b5ab` | `tests/_step_typing.py`, `tests/test_sampling_step_typing.py`: 166 of the engine's 274 rows typed against the library's leg tables, 108 listed (steps that are not contractions); no typing error |

- **Check-in 1 is answered** (`workshop_2026-12-14/OUTCOMES.md`, last section) and applied (`fe282a6b`): one
  word, `uniform` (firm); a tag sits in the alternative it describes (a lean); no far-leg table, to revisit with
  the graded boundary messages; the names stay (firm).
- **Check-in 2 is answered** (2026-12-15; `workshop_2026-12-14/OUTCOMES.md`, last section): inputs accepted
  today beyond the comment are judged function by function from what the function means, never refused on a
  default (the three classes are in that section; class (iii) goes to the maintainer in the slice's report); the
  two examples are changed (B6); **comments spell their shapes out, a frame included: no naming of a declared
  pattern in a comment**; test mode becomes a CI leg against a committed list of findings, built with the first
  converted slice; a short report per slice and one check-in after B3.
- **B1 is built** (`efb64841`, 2026-12-15): `contract` and `jet_contract` are exact, with `~` on a group; the
  engine's steps mark the operands that receive its leaves; the padded-frame sweeps start from each end's own
  width (outputs bitwise unchanged). Reviewed once; the review's fixes are in. For the slice report to the
  maintainer: one slot of `H_tilde_step` is marked although in the probe kind it holds the full `xi_tilde` (the
  reviewer and the implementer both prefer this to a separate step: the same `xi_tilde` passes through unmarked
  slots in the same graph); and the sentence proposed for the project guide's paragraph on `contract` ("Its sizes
  are exact: a size of 1 against another size raises, unless the string marks that operand's group with `~`,
  which is written only where the operand really is the same for every element of the group"), which is his to
  add.
- **B2 is built** (`12cd4e40`, 2026-12-15; `B2_BRIEF.md`; the two follow-ups named below are in): 14 functions of
  `backend/base/linalg.py` open with `match_types`; comments of `linalg`, `common`, `corewise` made canonical
  (ratchet 1124 to 1079); the helper `_check_pinned_operands` removed; the call-against-comment check added to
  `tests/_comment_checks.py` (`TestCallAgainstComment`, with a list `UNPARSED` of 7 arguments and reasons); a
  changelog entry. Its gate and the whole suite under test mode passed. The implementer is making two follow-ups
  (`eps` of the damped functions accepts axes of size 1, as `~C`; `shape=() | shape=C` is no longer refused by
  `type_patterns.py`). When it reports: rerun the nearest tests, commit as one change, push.
  **For the maintainer, in the slice report** (told in the conversation on 2026-12-15, his ruling pending):
  inputs that worked and are now refused, judged from the function's meaning: the two arrays of an SVD pair, and
  `pinned`/`seeds`, with different stacks (parts of one object have one stack); an `eps` with more axes than the
  matrices' stack. Left accepted with no meaning found (class (iii)): `xcat` of two strings; masks with more
  leading axes than the matrix. What the language could not state, left unparsed: the masks of the pad-safe
  functions (`(N,)` or broadcast to `stack+(N,)`), `rcond` (`()` or `stack+C+(1,)`), the trees of `corewise.py`.
  A fourth class was needed beside the three of check-in 2: (iv) the function's meaning excludes the input (a
  mistake the caller would want to hear about): refused, and listed in the slice's report.
- **Test mode is a CI leg** (`6f2b5585`, `68763a5c`; two commits because the first held only the list, a staging
  mistake): the Python 3.11 leg runs the suite with it on, and the last step runs
  `python tools/signature_comments.py check-findings` against `tests/comment_test_mode_findings.json` (636
  findings on 2026-12-15; `write-findings FOLDER` rewrites it from a local run). Look at the first CI run of that
  leg: a finding that occurs on CI and not locally fails it by design, and its printed key is pasted into the list.
- **B3 is under way** (`B3_BRIEF.md`), in three parts, one implementer each, each committed before the next:
  B3a (`tt_operations`, `tt_orthogonalization`, `t3_constructors`, `t3_conversions`, `t3_operations`, `stacking`),
  B3b (`t3_linalg`, `t3_orthogonalization`, `t3_svd`, `ranks`, `sharing`), B3c (`tucker_tensor_train.py`, ending
  with the whole gate). **B3a is built** (`e1a91a2b`, reviewed, the review's fixes in; CI on that commit to be looked at, since the
  fixes were checked by targeted tests only). **B3b is built** (`a9102eaf`; look at CI on it: the test-mode leg failed on the B3a commit and should pass
  now). **B3c is built** (`73cfd0d7`; look at CI on it). **Check-in 3 is with the maintainer**:
  `checkin3_2026-12-15.html`, eight questions. **His first answers are in `workshop_2026-12-14/OUTCOMES.md`, last section**
  (2026-12-15): continue, costs acceptable, reviewer as I see fit; keep refusing a damping with more axes; refuse
  `x + ux` (principle: ragged with ragged, uniform with uniform, mixed is an error that says how to convert);
  refuse a vector of the wrong length in `t3_from_vector`; on the uniform layer weights must be stacked (a lean);
  `xcat` and the home of the sentence on exact sizes were put back to him. **Question 2 is settled** (OUTCOMES, "Check-in 3, continued"): within one object
  every part carries the object's stacks exactly; an extra leading stack by design is named (`K+C` over `C`);
  `fv_to_t3` promotes every core to `K+C` so that a term of a tangent is an honest T3, and `t3_to_dense`
  requires one stack (both done in B4); `xcat` may refuse strings; the sentence on exact sizes stays in
  `docs/grouped_contractions.md` and does not go in `CLAUDE.md`. **The three rulings are applied** (`680ba4eb`): ragged with uniform
  refused with a message that says how to convert; `t3_from_vector` refuses a wrong length; `xcat` refuses
  strings. Two narrowings that came with them were undone before the commit (`t3_scale` with one value per stack
  element; `xcat` of arrays of different kinds): both worked and had a meaning. Read an implementer's "further
  narrowing" notes with that in mind. **The fitting
  weights are settled for this arc** (OUTCOMES, last sections): `~W` and `~C` on the full weight, the mode-space
  axis exact; one pattern of 1s across modes stays a packing limitation, outside the type; weights are not
  redesigned here. For B5 and B6: the tools
  that help a user with our conventions (`check_*`, `partition_static`, `rebuild_static`) are public, need the most
  care in their messages, and are named on no user page today. **B4 is under way** (`B4_BRIEF.md`, four parts):
  **B4a is built** (`272d32c1`, reviewed; look at CI on it). **The items between B4a and B4b are done**
  (`786980d9`: scaling and shifting by one number per stack element, which fixed a silent wrong answer; `ac29136d`:
  plumbing out of `__all__`, `xcat` joins cores of one kind). **The annotations weakened by B3 and B4a are repaired**
  (`223a9455`), and a static check holds every function with a parse to its comments' types (P16). Asked, not answered:
  a second type variable for inputs that take both layers, any sequence or one array (proposed name
  `RaggedOrUniform`), in place of the long unions. **B4b is built** (`486e21ee`, reviewed: no number changed, no
  meaningful input refused): `tv_operations`; findings 490 to 487, ratchet 893 to 871. **B4c is built** (`a89d50d0`, reviewed: no number
  moved, all 15 private steps' shapes checked against their docstrings), and **a refusal now says how many axes an
  argument has and how many it needs** (`729a7a32`). Ratchet 830, findings 486. Look at CI on that commit. **Nothing is
  running. THE TRIAL IS ADOPTED FOR THE WHOLE LIBRARY** (2026-12-15): the types in `Annotated` beside the Python type.
  **Read `ANNOTATED_DESIGN.md`, its last section above all, and OUTCOMES, "The trial is read"** (his answers verbatim).
  The trial is on the branch `matcher-arc-annotated` (`f8cde37c`, pushed, CI green; its worktree
  `scratchpad/wt_annotated` may be gone after a reboot), behind `matcher-arc` by B4c (the message change is in both).
  **How an object is stated, the boundaries (left as they are) and the docs (written by the build, tentative) are
  settled** (OUTCOMES, "Objects, boundaries, the docs"). This is a step between B4c and B4d; no finished stage is redone.
  Proposed to him, his go-ahead asked: (1) merge `matcher-arc-annotated` into `matcher-arc` (a test merge on 2026-12-15
  had no conflicts) and work only there afterwards; (2) apply his changes to `tv_operations.py`, teach the parser to read
  a class, the docs build to write the shapes, and convert `tucker_tensor_train.py`: he reads these two files; (3) the
  other finished files by script, a whole file at a time, each pattern checked to be the same object, with the TypeVar
  for "ragged or uniform" (52 functions; its name asked, `RaggedOrUniform` proposed, tuples only); (4) the docs pages,
  the project guide's "Signature comments" (his to change), P14 of the plan. B4d to B8 are written in the new form.
  Then B4d (the frontend, with the sharing
  functions' new signatures and names; whole gate), and a check-in with the maintainer. For B5: `ut3_scale` parses only its Tucker supercore and `s`, because a
  signature comment cannot state a tuple of parts of different sorts (a uniform T3's `.data`); B5 has to settle how
  such a comment is written. B4a in short: 30 functions of `fv_operations`,
  `fv_conversions` and the `fv_*` of `sharing` parse; `fv_to_t3` returns an honest T3 at `K+C` and `t3_to_dense`
  requires one stack (`t3_broadcast_to_common_stack` removed); 3,448 calls compared with the old code; ratchet 916 to
  893; findings 496 to 490. Four refusals its review found and I kept, to tell the maintainer at the check-in (told in the
  conversation too): half of a pair of coordinates, a frame without a store, a tangent stack of size 1 beside a larger
  one in `fv_weighted_inner`, weights on a trailing part of the other's stack in `fv_kronecker_weights`. Also: three findings were ADDED for the predicate `fv_weights_consistent`
  (it answers `False` for misfit weights; `t3_weights_consistent` has the same entry); `fv_lift_factors` keeps a
  `who=`; `curvature_damping` is unparsed; docs prose changed in `docs/batching_and_stacking.md` section 5 and the
  glossary entry "heterogeneous stack" (for the maintainer's review at the next check-in).
  **An intermittent failure to watch:** `tests/backend/test_padded_frame.py::TestStepInvariances::test_float32`
  failed once in B2's and once in B4a's whole-suite run under test mode (in B4a's: numpy's "SVD did not converge" in
  `pinned_leading_columns`, float32, on seeded inputs). Not reproduced in 1,758 runs alone at 1, 2, 4 and 8 threads;
  never seen on CI. Cause unknown. Earlier state:
  B4 waited for his answer to question 1 (Part B is past its estimate: B1 to B3 used 3.2 million agent tokens, the arc 7.2 million, and
  B4 to B8 look like 6 to 8 million more). The other seven are applied when answered: refusals of different
  stacks within one object (2), a damping with more axes (3), `xcat` and strings (4), `x + ux` (5),
  `t3_from_vector` (6), unstacked weights on the uniform layer (7), a sentence for the project guide (8).
  To start B4 afterwards: write `B4_BRIEF.md` on the model of `B3_BRIEF.md` (frames and tangents: `fv_*`,
  `tv_*`, `padded_frames`, the `fv_` functions of `sharing.py`, with `tangent_vectors.py`,
  `corewise_vectors.py`, `manifold.py`; spaces `X`, `X*` on coordinates; `require_open_or_size_one` replaces
  `fv_require_legs_open_or_size_one`; `t3_to_dense` with per-core stacks is decided there), in parts, each
  implementer comparing old against new itself. B3c in short: 41 methods and functions of
  `tucker_tensor_train.py` parse under their own names (`TuckerTensorTrain.inner: other...`); `validate` of both
  classes is a parse; `_require_t3_weights_consistent` removed; 3,996 calls compared with the old module, the
  1,798 both accept bitwise equal; the whole gate passed; five how-do-I pages changed. Its suite run under test mode passed (findings 536 to 496, none a false
  return comment). From B3c for that brief: class (iv): a closing
  vector that does not fit the leg in the rank methods (it was ignored); unstacked against stacked weights in
  `T3Weights.allclose`. Construction is cheaper than before (4.7 against 8.5 microseconds at d=3). B3b in short: 49 functions of
  `t3_linalg`, `t3_orthogonalization`, `t3_svd`, `ranks`, `sharing` parse; the implementer compared old and new
  bitwise on 1,847 calls; ratchet 1029 to 934; findings 599 to 538; its gate and the whole suite under test mode
  passed. CI FAILED on the B3a commit in the test-mode leg, as designed, on two findings B3a's last fix left (the
  tangent zippers take a tuple of zippers beside supercores, and the comment states one form); that comment
  is corrected in the B3b commit (the `zippers` argument states both forms). For the check-in after B3c,
  from B3b: class (iv) refusals (two T3s with different numbers of modes used to be truncated by `zip`; a rank
  given as a float; spectra with a stack in `edge_condition_numbers`; a `stack_shape` that is not the tensor's
  leading axes in `dense_t3svd`; a closing vector of the wrong size at a step that does not read it); class
  (iii): `x * ux` and `x + ux` reach `t3_scale`, `t3_plus_scalar` with a non-number and build a T3 that fails
  later (`docs/howdoi/errors.md` shows it); newly accepted: a negative mode index `ii` counts from the end (two
  functions gave a silent wrong answer for it before); what the language could not state: the rank caps (a
  number, or `d` entries each an int or `None`), left unparsed with comments in words. B3a in short: 32 functions parse; ratchet 1079 to 1029; the findings list
  636 to 599; its gate and the whole suite under test mode passed; three how-do-I pages and the changelog
  changed.   For the check-in after B3c, from B3a's report: the class (iv) refusals (wrong-length ranks and shapes; a T3
  whose cores differ in number or rank; segments, weights, zipper chains with stacks that do not fit); left
  accepted (class (iii)): `t3_to_dense` with per-core stacks (its caller is `tv_to_dense`), the mixed tuple and
  supercore zipper path (B5), `t3_from_vector` with a longer vector (a docs page shows it as a known gap);
  newly accepted (class (i)): a zipper closing vector with stack `C` beside chain A at `K+C`, unstacked weights
  in `t3_weights_consistent` (the uniform twin still says `False` until B5; `docs/howdoi/weights.md` shows both), sizes as any
  integer sequence, one unstacked operand in `t3_kronecker_weights`; the zippers take the extra stack `K` only on
  chain A; a boundary string other than `'ones'` now raises `TypeError`, not `ValueError`;
  `require_open_or_size_one` exists in `tt_operations.py` with no caller yet; what the language could not say:
  a stack per core, a size that depends on a tag, a length `d-1`. After B3c: a check-in with the maintainer (a brief as
  the `briefing` skill describes: what a user sees differently, every newly refused input, the class (iii) list).
- **Then:** B4 (frames and tangents), B5 (the uniform twins, on the strongest model), B6, B7, B8, as `PLAN.md`
  section 6 lists them. The briefs
  for A2 to A4 (`A2_BRIEF.md` and so on) are the model for a slice's brief; `PLAN.md` section 6 says when a slice
  is done and section 7 how one function is converted.

### How a stage has been run (what worked)

- A brief in this folder; one implementer; it returns its report as its final message and does not commit, add,
  stash or push; the orchestrator reruns the light checks, commits with explicit paths and pushes. A reviewer was
  used once, for A1, and found six real defects: worth it where a mistake is a wrong answer.
- While an agent has the working tree, notes are committed with `git commit --only -- <paths>`.
- One heavy run at a time. The whole suite under test mode:
  `T3TOOLBOX_TYPE_TEST_MODE=<folder> tools/run_gate.sh --detach -n 4 -l <logs> suite`, then
  `python tools/signature_comments.py report <folder>` (about 18 minutes).

### What A1 settled beyond `A1_DESIGN.md`

- Canonical text always writes `shape=`; `took` values read that way.
- A mistake of the calling function is a `SyntaxError` (an unreadable pattern, a guard with no tag, a name used as
  two kinds); a caller's mistake is `TypeError` or `ValueError`.
- A tuple of parts cannot be a member of alternatives yet (`pad_masks` in two functions will need it).
- A family has `d` or `d+1` members only when some pattern of the call indexes it from `d`; otherwise the members
  its own sequence shows. A block of no axes has every part `()`.
- `renamed` renames groups, families, sizes and length names; not part names, guards, the name or the space. A
  far family cannot be renamed inside a bracket (question 3 of check-in 1 may remove the far-leg table).
- The parsed body is plain named tuples (`Leaf`, `Constant`, `Alternatives`, `Parts`, `Given`; terms `Group`,
  `Axes` of `Axis`, `Whole`, `Bracket`), importable from the module, for the tools of A2 and A3.
- On a uniform array only `[i]`-indexed axes are pads; a fixed-index axis (`r[0]`, `r[d]`) is a true size, which
  is what a uniform probe's open leg has.

## Reading order

1. This page.
2. `PLAN.md`: sections 1 and 2 (what and why), 3 and 4 (the language and the matcher), 6 (stages and when each is
   done), 9 (when to stop).
3. `WORKED_EXAMPLES.md`: the ten functions, each with what was decided there. They are A1's acceptance cases.
4. `workshop_2026-12-14/OUTCOMES.md` when a question of "what exactly did he say" comes up.
5. The project guide `CLAUDE.md` is loaded in every session; `docs/contributor/boundary_internals.md` before
   anything near a boundary.

## First steps

1. **A branch of its own** off `graded-messages`, and a first commit holding these notes. Done (2026-12-14).
2. **Settle A1's open details in writing before an implementer starts.** Done: `A1_DESIGN.md` (2026-12-14). The list was (they are marked *(A1)* in `PLAN.md`
   sections 3 and 4). The orchestrator does this, so that the language stays one design:
   - the result record: its fields and keys (sizes; tags such as `form`, `left_open`, `right_open`; pads; which
     alternative each argument took);
   - the grammar's exact tokens: `value=`, `elm_value=`, `each len=d` and `lens`, the guard after `if`, quoted
     strings and `None` among alternatives, `~` on a group, tags before the body;
   - the rule for alternatives (told apart by number of axes; a pattern that cannot be is refused when declared);
   - the vocabulary's form as data: spaces and the block each occupies; which families are mode families and which
     bond families; the leg table (what the state of an end's argument does to each leg);
   - named patterns: the list, their folders, `renamed`;
   - how a uniform object is matched: padded axes, pads returned, true mode sizes from the `shape` tuple;
   - what the reader accepts from unconverted files (`PLAN.md` 3.8);
   - `~` and exactness for `contract` and `jet_contract`: designed in A1, switched on in B1.
3. **A1 itself**. Done (2026-12-14), as was step 4, the check-in's page. What the brief was: `backend/base/type_patterns.py` and its tests, the declaration modules, a case in
   `tests/test_dispatch.py`, the import-graph pins, and a drafted page for the language. One implementer on the
   strongest model, then a reviewer. The prototype (`prototype/shapespec.py`) is a reference for the solver and
   the messages, not a base to patch.
4. **Check-in 1** with the maintainer: the language's page, the names as they read in real signatures, and a short
   script that parses the ten worked examples on real objects and shows a refusal for each. Ask then: one word or
   two for the form ("uniform", "packed").

## Carried to the check-ins

| What | When |
|---|---|
| "uniform" or "packed", or both as one tag value | check-in 1: asked, built as `uniform` only |
| the two examples that pass a `Y*` where a `Y` is due (`examples/fit_hilbert_from_apply_derivatives.py:145` and its `_flat` twin): change them or not | check-in 2 |
| every input a pattern would refuse although it works today (known: weights of stack `()` on a stacked train; coordinates with `K=(1,)` against `K=(3,)`; an entries index as nested lists, or with a Python integer among array members; input jets with one axis too many are accepted, `W` absorbs it) | check-in 2 |
| the cost of the test mode: in CI or a release gate (measured: 2 to 8% of the suite's time) | check-in 2 |
| A5: what the leg tables do not declare: legs for the boundary vectors `b_left`, `b_right`; the leg at bond `d` of the chains swept through `G` (`nu_L`, `mu_dot`, their tildes), where `G[d-1] = Hc[d-1]`; which names are directions. And its one rule beyond legs: a term has as many tilde and dot operands as its result | check-in 2 |
| the twelve contractions in `padded_frames.py` where a size of 1 meets a size of 0: looked at, cause and repair in `PLAN.md` section 12 | B1 |

## Things said that are easy to lose

- Hoisting matcher functionality into callers, so that helpers thin out or disappear, is a principle of the arc:
  "a sign that things are going well".
- Do not add a form to the language for a one-off condition; a note and a line.
- The uniform padding is a watch item: "revisit it rather than barreling on".
- Boundary arguments are whole environments; no separate `left_*` arguments; never close, squash or force a leg to
  make a caller work.
- When a parse cannot pin a split it is a smell to look at, not an error.
- The comments are content: no scripted rewrite across files; keep the columns straight.
- Messages to the maintainer: letters for items, numbers only for the questions he is to answer; a document for
  him is an HTML page built around tables.

## Evidence and scripts

- `scouting_2026-12-14/`: five reports; `contract_broadcast_probe.py` (a pytest plugin that records `contract`
  calls relying on a size of 1) and `zipper_probe.py` (the same idea around one function) are reusable patterns for
  "what do callers actually pass": they change nothing in the repository.
- `workshop_2026-12-14/candidates_*.md`: 24 candidate functions with verbatim signatures and today's checks; the
  fourteen not walked through are a ready list of kinds for A1's tests and for the first conversions.
- The scouts' other scripts were in a scratch folder that a reboot clears; the reports quote what they ran.
