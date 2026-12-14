# Survey 21: slices K6 and K7 of the packing arc, and the junk-rule survey

Surveyor: one agent, 2026-12-05, read-only. Documents surveyed: everything in
`dev/graded_messages/implementation/` named `K6_*` or `K7_*`, the folders `k6/` and `k7/`, and `JUNK_RULE_SURVEY.md`.
Paths below are relative to `dev/graded_messages/implementation/` unless they start with `t3toolbox/`, `tests/`,
`docs/` or `dev/`.

Read in full: both design notes (and revision 0 of K7's note from git `2456e5c4`, §0 and §2.5 to §2.9, for the story),
the five K7 design reviews and responses, the five handovers, the five `*_progress.md` files and `JUNK_RULE_SURVEY.md`.
Summarized from verdict, headings and their open points: the K6 design reviews and responses and the seven build
reviews. Skimmed: the reviewer prenotes and plans. Head and scan: the two `prose_edits.md`. Inventory only: the
scripts, steps, records and logs. To find who made a decision and the maintainer's words, I read the entries of
`K_ARC_DECISIONS.md` (160 to 213) and `LOG.md` ("K6 complete", "K7 complete") that my documents cite. Those files are
another surveyor's.

**Vocabulary used below** (the refactor's own words, defined once):
- *kind*: the sampling kind, one of `probe`, `apply`, `entries` (the three ways of sampling a tensor; see
  `docs/entries_apply_probe.md`).
- *kind-switched helper*: a function that took the kind as a string argument and branched on it. *Kind-first name*:
  its replacement, one function per kind, named `probe_...`, `apply_...`, `entries_...`.
- *G2, G3*: principles from `PACKING_REFACTOR.md`. G2 is "liberal in, canonical out": a uniform function reads none of
  its inputs' padding and returns zero padding. G3 is "one mathematical operation per function, one return type".
- *ragged / packed / `PackedVectors`*: per-mode data as a tuple or list of arrays (ragged), as one padded array
  (packed), or as the frontend's wrapper of a packed array plus its mode sizes (`PackedVectors`, with `.unpack()` and
  `.array`).
- *padding, junk*: the slots of a uniform (padded) array outside the real data. *Junk* is any value put there.
  *Hostile junk* is `+inf`, `-inf` and `nan`; *finite junk* is large finite numbers. A *selection* is
  `where(mask, x, 0)`; a *product mask* is `x * mask`. Only non-finite junk can tell them apart, since `0 * 1e3 = 0`
  but `0 * nan = nan`.
- *the doors*: the three functions that hold the masks and select every input on entry and every output on exit: the
  engine (`backend/sampling_variables.sampling_variables`), the oracle's `LeastSquaresOracle.query`, and
  `data_preparation.ut3_unscale_coordinates`.
- *the twins*: the 19 public uniform sampling functions of `ut3_sampling` and `utv_sampling`, each the uniform twin of
  a ragged function.
- *the engine*: the one contraction engine of the graded-messages refactor (`sampling_variables`).
- *part A / T / R / D / ABC*: the build of a slice split into reviewable parts on a side branch (`k6-wip`, `k7-wip`),
  each a set of step scripts that edit a tree and assert each replacement once. The side branch is squashed into
  `graded-messages` at the end.
- *battery*: a script that runs old and new functions on thousands of generated inputs and compares the results
  bitwise. It is kept as a record, not as a test.
- *registry*: K7's coverage test `tests/test_junk_coverage.py`.
- *G-1 to G-4*: K7's names for the library bugs it found (§3.3).
- *O1, S1, m1, n1...*: a designer's open points (O), and a reviewer's should-fix (S), minor (m) and new minor (n)
  findings, numbered per document.

---

## 1. Inventory

| path | what it is | dates | status | disposition |
|---|---|---|---|---|
| `K6_DESIGN_NOTE.md` | K6 design, revision 1: the split, the checks, `aligned_padded_frame`, tests, parts | 2026-12-04 | RECORD (built as designed); §3.2, §3.4, §7.3, §9 still accurate | FOLD |
| `K6_DESIGN_REVIEW_r1.md` | design review round 1: NOT YET, S1 to S3, m1 to m5, O1 to O3 | 2026-12-04 | RECORD | ARCHIVE |
| `K6_DESIGN_RESPONSE_r1.md` | the designer's answer: every finding taken; `typ.Any` recount | 2026-12-04 | RECORD | ARCHIVE |
| `K6_DESIGN_REVIEW_r2.md` | design review round 2: SIGN OFF, n1, n2; what to check per part | 2026-12-04 | RECORD | ARCHIVE |
| `K6_partA_HANDOVER.md` | part A (new functions beside old): steps, tests, evidence | 2026-12-04 | RECORD | ARCHIVE |
| `K6_partA_REVIEW_r1.md` | part A review: SIGN OFF, m1 to m3 | 2026-12-04 | RECORD | ARCHIVE |
| `K6_partT_HANDOVER.md` | part T (tests, examples, pages converted to the new names) | 2026-12-04 | RECORD | ARCHIVE |
| `K6_partT_REVIEW_r1.md` | part T review: SIGN OFF, no finding | 2026-12-04 | RECORD | ARCHIVE |
| `K6_partR_HANDOVER.md` | part R (end state): deletions, refusals, member; §5 to §7 lists for P19 | 2026-12-04 | RECORD; §5 to §7 LIVE | FOLD |
| `K6_partR_REVIEW_r1.md` | part R review: SIGN OFF, m1 (fixed by step R13) | 2026-12-04 | RECORD | ARCHIVE |
| `K7_DESIGN_NOTE.md` | K7 design, revision 2 (the lean design); §3 and §4 say what it misses and why the plugin was dropped | 2026-12-05 | RECORD; §3, §4, §6 REFERENCE | FOLD |
| `K7_DESIGN_REVIEW_r1.md` | review of revision 0 (the plugin): NOT YET, B1, S1 to S5, m1 to m8; O1 both sides | 2026-12-05 | RECORD (the plugin it reviewed was withdrawn) | ARCHIVE (story material) |
| `K7_DESIGN_RESPONSE_r1.md` | answer to round 1, written across the change of direction to the lean design | 2026-12-05 | RECORD | ARCHIVE |
| `K7_DESIGN_REVIEW_r2.md` | review of revision 1 (lean): NOT YET, S1 to S3, m1 to m10 | 2026-12-05 | RECORD | ARCHIVE |
| `K7_DESIGN_RESPONSE_r2.md` | answer to round 2: every finding taken | 2026-12-05 | RECORD | ARCHIVE |
| `K7_DESIGN_REVIEW_r3.md` | review of revision 2: SIGN OFF, n1; why two parts | 2026-12-05 | RECORD | ARCHIVE |
| `K7_partD_HANDOVER.md` | part D (library: G-1 fix, refusals, words); §5 the user-visible changes for P19 | 2026-12-05 | RECORD; §5, §7 LIVE | FOLD |
| `K7_partD_REVIEW_r1.md` | part D review: SIGN OFF, m1 (fixed by step D12), o1 | 2026-12-05 | RECORD | ARCHIVE |
| `K7_partABC_HANDOVER.md` | part ABC (registry, junk module, helpers, page); §7 how to add a registry row | 2026-12-05 | RECORD; §6, §7 REFERENCE | FOLD |
| `K7_partABC_REVIEW_r1.md` | part ABC review: SIGN OFF, no finding, o1, o2 | 2026-12-05 | RECORD | ARCHIVE |
| `JUNK_RULE_SURVEY.md` | where "junk in, clean out" was read too literally: 9 findings, 14 sentence groups | 2026-12-05 | partly SUPERSEDED by decisions 198 to 206 (findings 2, 3, 5, 7 settled); the sentence list and finding 4 LIVE | FOLD |
| `k6/partA_progress.md`, `partT_progress.md`, `partR_progress.md` | the builders' running records; `partT_progress.md` holds the 34-site table | 2026-12-04 | RECORD | ARCHIVE |
| `k6/REVIEWER_PRENOTES.md`, `BUILD_REVIEWER_PLAN.md`, `PARTR_REVIEWER_PLAN.md` | reviewers' first looks and plans | 2026-12-04 | RECORD | ARCHIVE |
| `k6/prose_edits.md` | every K6 refusal row (151), signature, docstring and page text, as applied | 2026-12-04 | RECORD (applied to the code); §5 `typ.Any` list REFERENCE | ARCHIVE (after folding §5 into the `typ.Any` audit) |
| `k6/` top-level scripts and records (about 25 files) | `battery.py`, `refusals.py`, `k6_sites.py`, `today_verdicts.py`, `dead_copies.py`, `any_count.py`, `mutants_A.py`, `mutants_R.py`, prototype editors, their `.txt` records, three suite logs (`.log.gz`) | 2026-12-04 | TOOL / DATA | ARCHIVE |
| `k6/proto/` (3 files) | designer's prototype fragments of part A | 2026-12-04 | DATA | ARCHIVE |
| `k6/steps/` (42 files) | step scripts A1 to A4, twelve T steps, R1 to R13, `remake.sh`, `new_code/`, `new_tests/` | 2026-12-04 | TOOL (reproduces the parts; the squash `e2dbba9b` and the remote side branch make them redundant) | ARCHIVE |
| `k6/partA_records/` (9), `partT_records/` (15), `partR_records/` (38) | gate logs, tallies, scans, witness records, small tools | 2026-12-04 | DATA; `partT_records/tools/label_tally.py` and `partR_records/tools/surface.py` were reused by K7 as tally and surface tools | ARCHIVE (keep the two tools findable if slices keep tallying suites) |
| `k6/reviewer_tools/` (21) | the reviewers' scripts (`b_*`, `c_*`, `k6_*`) and two records | 2026-12-04 | TOOL | ARCHIVE |
| `k7/partD_progress.md`, `partABC_progress.md` | builders' running records | 2026-12-05 | RECORD | ARCHIVE |
| `k7/REVIEWER_PRENOTES.md`, `BUILD_REVIEWER_PLAN.md`, `PARTABC_REVIEWER_PLAN.md` | reviewers' first looks and plans; the prenotes hold the census that motivated the plugin | 2026-12-04/05 | RECORD | ARCHIVE |
| `k7/prose_edits.md` | K7's refusal rows, library texts, the testing-page section, test docstrings | 2026-12-05 | RECORD (applied) | ARCHIVE |
| `k7/proto/` (2 files) | drafts of `tests/test_junk_coverage.py` and `tests/_hostile.py` (lean design) | 2026-12-05 | SUPERSEDED by the built tests | ARCHIVE |
| `k7/proto/plugin_withdrawn/` (3 files) | the withdrawn plugin's revision-1 drafts (below) | 2026-12-05 | SUPERSEDED (withdrawn) | ARCHIVE (story material) |
| `k7/` top-level scripts (about 40 files) | measurement tools of revisions 0 to 2 (`k7_shim.py`, `mutate.py`, `lean_mutants.sh`, `r2_registry_mutants.sh`, `r2_seed_check.*`, `g1_check.py`, `members_today.py`, `store_refusals.py`, `s4_fixes.py`, `battery_D.py`, `mutants_D.py`, `proto_lib.py`, `helpers_hostile.py`, the plugin's runners) | 2026-12-04/05 | TOOL | ARCHIVE |
| `k7/steps/` (28 files) | step scripts D1 to D12, ABC1 to ABC4, `remake.sh`, `new_tests/` | 2026-12-05 | TOOL (redundant after the squash `37415450`) | ARCHIVE |
| `k7/records/` (49), `partD_records/` (40), `partABC_records/` (18) | measurement records, gate logs, tallies, mutant tables, suite logs | 2026-12-05 | DATA | ARCHIVE |
| `k7/reviewer_tools/` (24) | the reviewers' scripts | 2026-12-05 | TOOL | ARCHIVE |

**What was withdrawn** (`k7/proto/plugin_withdrawn/`): `_hostile_padding.py` (448 lines), the revision-1 test-only plugin
that `tests/conftest.py` would install in every pytest run. It had two layers: (1) library constructors called from
test code return junk in their padding (decided by inspecting the call stack); (2) every call of the three doors gets
`inf`/`nan` written into every input's padding, whoever calls it. It had an on/off switch, an opt-out decorator and,
after review round 1, a rule that it never passes a call silently. `test_hostile_padding.py` (227 lines) is the
plugin's own test. `test_junk_coverage_rev1_draft.py` (647 lines) is the registry as first redrafted: it classifies
every library module (60 modules, 398 names, in buckets `CASES`, `PRECONDITION`, `CANONICAL`, `RAGGED`, `STRUCTURE`,
backlog), so that an unclassified new module fails. The plugin and the classification were both withdrawn (§6).

**Is anything in `k6/` or `k7/` still used?** Nothing is run by CI or by the tests. The tally and surface scripts
(`k1/tally.py`, `k6/partT_records/tools/label_tally.py`, `k6/partR_records/tools/surface.py`) were reused across
slices, and `K_IMPLEMENTER_CARRYOVER.md` / `K_REVIEWER_CARRYOVER.md` point at reviewer tools. The battery record that
K6's `battery.py compare` needs is not in the repository (10 MB; remade by `battery.py save` on `984732a4`).

---

## 2. What was done

### K6: the remaining kind-switched helpers split, ragged only; `aligned_padded_frame` (2026-12-04, about 11:00 to 23:16 CT)

- **Plan phase** (from about 10:40 CT). The reviewer wrote its first look before the design existed
  (`k6/REVIEWER_PRENOTES.md`, 10:40 to 11:20). The design note's revision 0 was written at `533168b7` (library = K5's
  `9bf45937`), with prototypes of parts A and R on scratch copies.
- **Design review** (2 rounds; `K6_DESIGN_REVIEW_r1.md`, `_r2.md`). Round 1 (12:02) said NOT YET, with three
  should-fix findings that mattered:
  - S1: a geometry member of the wrong arity passed silently through the public `padded_start`;
  - S2: `probe_rescale_coordinates` paired `y`, `sample` and `scales` by index with no count check, so a `y` missing a
    mode was divided by another mode's scales;
  - S3: a page sentence (`docs/aligned_padded_frame.md`) that K6 made false had been missed.

  The minors added `t3_unscale_coordinates` refusing a uniform `x` (m4) and recorded one case as not closable (m5).
  The orchestrator ruled O1 to O3 (decision 161). Round 2 (12:19) signed off, with two minors for the builders (n1,
  the words "a tuple of four"; n2, three test texts on the old arity). Approved (decision 162).
- **Part A** (additive; 12:20 to about 14:02; committed `25b8ef96`, decision 166). Eleven backend functions and two
  frontend ones were added beside the old five; seven files changed. Suite: 2,055 passed, 7 skipped, 1 xfailed,
  95,790 subtests (40 min at `-n 2`). The battery: 5,620 cases, bitwise. 14 of 14 mutants killed. Review: SIGN OFF in
  round 1. The window of R4 (the frontend docstrings say `TypeError` before part R makes it so) was accepted with a
  condition on part R. The review also found memory pressure from concurrent runs (m3; decision 166 made agents check
  free memory).
- **Part T** (tests, six examples, two pages converted to the new names on part A's library; 14:03 to 17:36;
  committed `b066ec96`, decision 169). 78 of 93 test calls converted (34 of them pass the kind as a variable and now
  read the function from a dict keyed by the kind); 15 examples' calls; 2 page doctests. Suite identical to A node for
  node and label for label (2,055 passed, 95,790 subtests). A per-test "value witness" (a pytest plugin recording
  every call of a K6 function) showed 13,530 calls on each side and 0 nodes differing; the reviewer validated it on
  planted wrong conversions. Review: SIGN OFF, no finding.
- **Part R** (end state; built 15:25 to 16:27 on a scratch copy by one builder, finished on the tree by a "closer" that
  took over at the builder's context limit; 18:33 to 21:27; committed `816e8199` with text step R13, decision 174).
  21 files, +987 −1,588. Deleted: the five helpers, their `fitting` re-exports, `fitting.rescale_coordinates`, six
  private helpers of the kind, `import inspect` in the optimizers, and three dead nested function copies in
  `backend/sampling_steps.py`. Suite: 2,047 passed, 7 skipped, 1 xfailed, 95,856 subtests (41 min). Slow tier:
  81 passed, 28,795 subtests. Refusal table 151 of 151 (146 again under `jit`). 12 of 12 mutants killed. Floor
  environment green. Review: SIGN OFF, one minor, fixed by R13 (a docstring naming the deleted
  `rescale_coordinates`).
- **Squash** `e2dbba9b` (2026-12-04 23:16 CT): "K6: the remaining helpers, kind-first and ragged only", 31 files,
  +2,425 −975. CI green on both legs, the examples and the docs (`LOG.md` "K6 complete").
- **Agents**: about eight (designer, design reviewer, part A builder, part T builder, part R builder and closer, one
  build reviewer for A and T, one for R), plus the orchestrator. Every part signed off in its first round.
- **What K6 changed in the library**, by module:
  - `backend/jets.py`: added `probe_derivatives_to_taylor`, `apply_derivatives_to_taylor`,
    `probe_taylor_to_derivatives`, `apply_taylor_to_derivatives`, and the private readers `_is_packed_vectors`,
    `_require_ragged`, `_require_probe_data`, `_require_one_array`, `_require_same_count` and the core
    `_factorial_scaled`. Removed `derivatives_to_taylor`, `taylor_to_derivatives`, `_require_kind`, `_kind_and_order`,
    `_KINDS`, `_arrays`, `_of_type_of_z`, `_scale_slots`. K1's functions (`prepare_*_derivative_data`, the three data
    metrics, the four dual-jet converters, `derivative_block_weight_to_taylor`, `affine_jet`) now refuse a
    `PackedVectors` in words naming `.unpack()` (rows C1 to C8).
  - `backend/data_preparation.py`: added `probe_data_block_norms`, `apply_data_block_norms`,
    `entries_data_block_norms`, `probe_rescale_direction`, `apply_rescale_direction`, `probe_rescale_coordinates`,
    `apply_rescale_coordinates` (and the private `_read_lengths`, `_read_direction_order`). Removed `data_block_norms`,
    `rescale_direction`, `rescale_coordinates`. `check_coordinate_scales` raises a `TypeError` for a wrong container.
    `t3_unscale_coordinates` checks its scales' container and count and refuses a uniform `x`. New imports:
    `contractions`, `numbers`.
  - `fitting.py`: its own `probe_rescale_coordinates` and `apply_rescale_coordinates`, and the private
    `_sample_widths`; re-exports the nine other new names.
  - `backend/geometry.py`: both geometry members `aligned_padded_frame` return four elements always.
  - `backend/optimizers.py`: `_aligned_padded_frame(geom, ...)` is the one checked call of the member; the signature
    inspection is gone; the `Geometry` protocol's text is updated.
  - Texts: `tucker_tensor_train.py` and `uniform_tucker_tensor_train.py` (`unscale_coordinates`); three pages
    (`docs/aligned_padded_frame.md`, `docs/fitting_and_optimization.md` §4.13, `docs/glossary.md`).
- **Values**: nothing moved. The battery passed on 5,620 cases and the reviewer's own on 3,688 more. Of 13,048 helper
  calls in the suite, 13,030 were identical and 18 were the designed change of an exception type (decision 173).

### K7: the guards against code that assumes zero padding (2026-12-04 23:40 to 2026-12-05 11:22 CT)

- **Plan phase, revision 0** (the first implementer; git `2456e5c4`, 03:06). The design was a test-only `conftest.py`
  plugin with two layers (§6) and a coverage "meta-test" classifying 316 public names into seven buckets. The
  reviewer's first look, written before the note (`k7/REVIEWER_PRENOTES.md`), had independently arrived at the same
  mechanism (its "option A").
- **Design review round 1** (03:24, `K7_DESIGN_REVIEW_r1.md`): NOT YET.
  - **B1 (blocking)**: the plugin's door passed a call through unread whenever its own code raised, so a broken plugin
    was silent. Measured: a selection mutant was killed 6 times with the door working and 0 times with it broken.
  - **S1**: classify every module so that a new module cannot escape.
  - **S2**: the meta-test could pass vacuously.
  - **S3**: a later by-name import could bypass the door.
  - **S4**: three refusal messages named `.array` as the fix, which is true only of zero padding.
  - **S5**: the new store refusal reaches three public readers the table did not name.

  The reviewer recommended the plugin under six conditions. The orchestrator put O1 (the mechanism) to the maintainer
  with that recommendation (decision 176).
- **The maintainer rejected the plugin** (03:55, decision 177). The orchestrator withdrew the recommendation and the
  module classification and redirected a second implementer to a lean design. Nick confirmed it at 04:20
  (decision 178).
- **Revision 1** (04:26, `K7_DESIGN_RESPONSE_r1.md`, decision 179) carried six measurements for his decision (§6).
  B1, S3, m1 and m8 fell with the plugin; S2, m6 and m7 were applied to the registry; S4, S5 and m2 to m5 went into
  part D.
- **Design review round 2** (04:41, a fresh reviewer, `K7_DESIGN_REVIEW_r2.md`): NOT YET, "the lean design is the
  right size for its goal". Three should-fix findings:
  - S1: the note deleted `TestTheTwinsWithJunk`, citing a test that does not exist;
  - S2: the sample-member check (F6) sat in `_check_stacks`, a check marked removable, where a list member was refused
    for one query and ran for another;
  - S3: the helpers' junk was not seeded per test.

  m4 dropped the registry's `PRECONDITION` bucket ("the one piece larger than the goal"). All taken (decision 180).
- **Round 3** (04:56): SIGN OFF, one minor (n1). Approved; two parts (decision 181). Nick then said "Once K7 is
  complete, please pause" (05:21, decision 183).
- **Part D** (library; 05:00 to 07:10; committed `8293413d`, decision 185). 12 files (6 library, 6 tests),
  +813 −88, steps D1 to D12. Step D11 was ruled after the scratch proof (decision 182): the guard keeps "different core
  shapes" for a wider-padded frame, and the oracle's sums-only query refuses a number member. Step D12 rewrote two
  docstrings after review. Battery: 5,657 cases, bitwise. 24 of 24 mutants killed. Suite: 2,066 passed, 7 skipped,
  1 xfailed, 96,054 subtests (35:41). Slow tier: 85 passed, 28,831 subtests. Floor green. Review: SIGN OFF, minor m1
  (two docstrings still called the guard purely numerical: fixed by D12) and observation o1 (masking before the
  identity fast path, not taken).
- **Part ABC** (tests and one page; 05:21 to 10:02; committed `955290e5`, decision 187). New files `tests/_hostile.py`
  (85 lines) and `tests/test_junk_coverage.py` (454 lines). Changed: `tests/_fits.py`, `tests/_derivative_data.py`,
  `tests/test_sampling_uniform.py` and `docs/contributor/testing_strategy.md` (+57 −6). Step ABC4 (decision 186) added
  two rows for a caller-supplied frame and a check that every row compares at least one array. Registry: 22 enumerated
  names, 36 frontend entries, 66 rows, 4 known; 7 tests, 111 subtests, about 2 s. All 18 door mutants killed by the
  registry alone. Suite (before ABC4): 2,073 passed, 96,163 subtests; `LOG.md` gives 96,165 at the end. Review: SIGN
  OFF, no finding.
- **Squash** `37415450` (2026-12-05 11:22): "K7: the guards against junk in the padding; the local model's same-frame
  guard reads the real slots", 17 files, +1,456 −109. CI green on both legs (`LOG.md` "K7 complete"). The packing
  sub-arc K0 to K7 was complete, and the arc paused at 11:53 (decision 188).
- **Agents**: about eight: two designers, two design reviewers, two builders, two build reviewers (part D, part ABC),
  plus the orchestrator. About twelve hours in all, of which the plugin detour was revision 0 to 04:20.
- **After K7, the same day** (other surveyors' material; listed because they changed K7's outputs): the corewise mask
  mini-arc (`8cea63d9`; uniform `corewise_equal` reads real slots); `JUNK_RULE_SURVEY.md` (12:55 onward); the local
  model keeps a caller's frame (`99f0d17a`); the "padding gaps" fixed (`d8bc281f`: the four KNOWN rows became ordinary
  rows, and the registry gained `_same_frame`, an identity check of a returned frame); the `randn` `zero_padding`
  keyword and `docs/contributor/padding_zeroing_guidelines.md` (`6ade2284`). At `HEAD` the registry is 22 enumerated
  names, 44 frontend entries, 74 rows, 0 known (measured: `case_count()`).

### JUNK_RULE_SURVEY.md (2026-12-05, after decision 194)

One read-only agent, ordered by Nick: "survey the library looking for cases where a blind reading of the junk-in
clean-out rule may have led to unintended or undesirable consequences, similar to the narrowly avoided idea of zeroing
a frame that is just carried along" (decision 194). It ran at `b0e533cb` with seven measuring scripts in a scratch
folder that is not kept. It found nine findings, a table of weakened test assertions K2 to K7 (K7 weakened none), and
14 groups of sentences stating the plain rule (§3.4, §5).

---

## 3. The design as it stands

### 3.1 K6: kind-first data-preparation helpers, ragged only

- **The split (G3, "one operation, one return type").** Each kind-switched helper became one function per kind
  (`K6_DESIGN_NOTE.md` §3.1). The names came from `PACKING_PLAN.md` §5; the note says "the names are the
  maintainer's" (§2.7).

  | old (deleted, never released) | new |
  |---|---|
  | `jets.derivatives_to_taylor(kind, order, jets)` | `probe_derivatives_to_taylor(order, jets)`, `apply_derivatives_to_taylor` |
  | `jets.taylor_to_derivatives(kind, ...)` | `probe_taylor_to_derivatives`, `apply_taylor_to_derivatives` |
  | `data_preparation.data_block_norms(kind, order, y)` | `probe_data_block_norms(order, y)`, `apply_data_block_norms(order, y)`, `entries_data_block_norms(y)` |
  | `data_preparation.rescale_direction(kind, order, sample, y, length)` | `probe_rescale_direction`, `apply_rescale_direction` |
  | `data_preparation.rescale_coordinates(kind, order, sample, y, scales)` and `fitting.rescale_coordinates` | `probe_rescale_coordinates`, `apply_rescale_coordinates`, in both tiers |

  - The entries kind has no converters: it has no jets.
  - The converters multiply or divide each Taylor slot by `k!` (core `_factorial_scaled`).
  - The block norms reduce different axes per kind.
  - `rescale_direction` rescales jets by lengths.
  - `rescale_coordinates`: probe data are divided by the scales; apply data are unchanged.
  - `fitting` re-exports the nine backend functions as the same objects and has its own two `*_rescale_coordinates`.
- **What each face checks** (§3.2), by the arc's exception rule (decision 85(c)): a wrong container is a `TypeError`;
  a wrong count, shape, size or dtype is a `ValueError`; a number is read as a 0-d array (decision 89). Every refusal
  names its fix, and each fix is run to its end in a test.
  - **Container**: a probe object, a sample and the scales must be a tuple or list. A packed array is told to call
    `packing.unpack_vectors`; a `PackedVectors` is told `.unpack()`. An apply or entries object must be one array; a
    tuple, a list or a `PackedVectors` is told the probe twin's name (for a `PackedVectors`, "call probe_X on its
    .unpack()").
  - **Jet shape**: every data array must lead with the jet shape `F` exactly (K1's `_read_jet_axes`). This includes
    the rescalings, which would compute a right answer on data of another jet shape: a deliberate choice for one rule
    (O2).
  - **Counts**: per-mode sequences paired by index have the same count (`jets._require_same_count`), in
    `probe_rescale_coordinates`, `apply_rescale_coordinates` and `t3_unscale_coordinates`.
  - **Not checked**, by the backend doctrine "checkers, not guarantees" (`TARGET_DECISIONS.md:318-327`): the widths of
    `scales` (`check_coordinate_scales` does that), `y`'s widths against the sample's in the backend, and input jets'
    jet sizes.
- **The frontend faces** read the sample members' form first (`fitting._sample_widths`), then call
  `check_coordinate_scales`, then the backend. The probe face also checks `y`'s count and widths against the sample.
  `apply_rescale_coordinates(order, sample, y, scales)` returns `y` itself; `order` is read only to check `y` (kept for
  one signature across the family).
- **`check_coordinate_scales`**: `TypeError` for a wrong outer container or a member that is a tuple, list or
  `PackedVectors`; `ValueError` for count and shapes.
- **`t3_unscale_coordinates`** (ragged) refuses scales in another container, another count, and a uniform `x`
  (naming `ut3_unscale_coordinates`). The words mirror K5's refusal of a ragged `x` in the uniform twin.
- **Private readers live in `backend/jets.py`** (D5): `_is_packed_vectors`, `_require_ragged`, `_require_probe_data`,
  `_require_one_array`, `_require_same_count`, and K7's `_require_sample_members`. `data_preparation` and `fitting`
  import them.

### 3.2 `aligned_padded_frame` (the geometry protocol's optional member)

- A geometry's `aligned_padded_frame(x0, x_old, project, hint, *, use_jit, timing, **options)` **takes `timing` and
  returns a tuple of four, `(frame, centers, movements, seconds)`**, with `seconds` `None` unless `timing=True`. The
  centers date from P16; the keyword-always and the fourth element from K6. The movements are layer-natural: a tuple
  of 0-d arrays on ragged, a NaN-padded array on uniform.
- `backend/optimizers._aligned_padded_frame(geom, ...)` is the optimizers' only call of the member, from
  `_padded_start` (so `padded_start` and `newton_cg(padded_from=)`) and `_cone_reference`. It always passes `timing`.
  A tuple of another length raises a `ValueError`; anything else (a list of four included) raises a `TypeError`. Both
  name the class and the protocol: "`<Class>.aligned_padded_frame returned a tuple of N elements; the Geometry
  protocol's member returns a tuple of four elements, (frame, centers, movements, seconds), seconds None unless
  timing=True (see t3toolbox.backend.optimizers.Geometry)`".
- A member without `timing` meets Python's own `TypeError`. There is no signature reading and no wrapper, since a
  wrapper would hide errors raised inside the member.
- `padded_start` returns the first three of the checked four.
- Why (§3.4): the old `timing` switch chose the result's type (three elements or four), which G3 forbids.
- Released change: 2026.5.0 returned `(frame, movements)`, or three elements with `timing`. A 2026.5.0 custom member
  was already broken on the branch by P16's centers (decision 161).

### 3.3 K7: the junk guards, the guard fix, and the refusals

**The goal** (from `PACKING_INVESTIGATION.md` §10.9, quoted in `k7/REVIEWER_PRENOTES.md` §1.1): "Over time, new code
may start taking for granted that the padded regions are zero, because in all of their examples the arrays are fed in
from library functions which make this guarantee."

**What already guarded it** (since K5): each door selects every input on entry and every output on exit, and the doors
have dedicated junk tests: `test_sampling_uniform.py`'s covering design with hostile junk, `TestJunkIsNeverRead`,
`TestHeld`, `TestKpAtTTSlack`; `test_sampling_typed.py::TestTheTwinsWithJunk`; the oracle's and the unscaling's junk
rows; the slow tier's junk matrix. With these switched on, the suite kills all 18 "dropped selection" mutants
(`K7_DESIGN_NOTE.md` §0, measurement 1).

**The lean design, as built** (A + B + C, plus D):
- **A. `tests/test_junk_coverage.py`, the registry.**
  - `surface()` enumerates `ut3_sampling.__all__`, `utv_sampling.__all__` and the three doors. A public name without a
    case fails `test_every_name_has_a_case`, and so does a case for a name no longer public;
    `test_a_new_public_function_is_caught` checks this under `mock`.
  - `FRONTEND` is a hand-written list of entry points that take padded objects:
    - `UniformTuckerTensorTrain`'s sampling methods, `sum` and `unscale_coordinates`;
    - `UT3Tangent`'s six sampling methods;
    - `PackedVectors.unpack`; the frontend batch's `data_metric`;
    - the uniform `LocalModel`'s operations, four of them on a user's trial tangent, the exact `hessian`, and
      `local_model(frame=)`;
    - the four optimizers on a uniform point (`newton_cg` with and without `start_frame=`);
    - `UNIFORM_COREWISE.project`. Later pieces added rows; 44 entries at `HEAD`.
  - A row is `case(call, pad=None, cores='hostile', known=None)`, run on an `Env` twice: clean, and with junk in every
    padded slot.
    - Junk is non-finite in data, and in cores wherever a mask is held. It is finite in the cores of calls that run
      code masking by product (the local model, the optimizers, the geometry), which is the users' contract.
    - Real regions are derived from the ragged inputs, never from an output's own masks.
    - `test_the_junk_landed` checks that every input was junked, and that the clean inputs' padding is zero.
    - Each output must be bitwise equal between the two runs and finite. Where the row names its output's padding
      (`'edge'`, `'pv'`, `'point'`, `'variations'`, `'tangent'`), that padding must be exactly zero; engine and oracle
      rows name none.
    - Since the padding-gaps fix (decision 203), `_same_frame` asserts that a returned tangent carries the given frame
      object.
  - A *known* row carries its reason, fix and owner. It runs, must agree on real slots, and fails with "the KNOWN row
    now holds: move it to the cases" when fixed. There are none at `HEAD`; K7 had four (G-2, below).
  - `TestTheHelpersJunk` checks that each shared helper junks its padding by default.
  - How to add a row: `K7_partABC_HANDOVER.md` §7.
- **B. Shared test helpers hostile by default**, with an opt-out:
  - `_fits.uniform(..., junk=True)`, `_fits.frontend_batch(..., junk=True)` and `_derivative_data._packed(..., junk=True)`
    each take the keyword;
  - `UniformCase`'s default `junk` is `'hostile'`;
  - `TestKpAtTTSlack`'s two negative controls build their own case with `junk='finite'`;
  - the junk comes from `tests/_hostile.py` (`rng`, `junk_like`, `dirty`, `edge`, `packed`, `packed_vectors`,
    `point_pair`). `rng` is keyed to the current test id (`PYTEST_CURRENT_TEST`) and a counter reset per test, so a
    test sees the same junk alone, in any order, and under xdist.
- **C. The rule** in `docs/contributor/testing_strategy.md`, section "Junk in the padding: where it is checked, and the
  rule for new code" (with item 3 of its checklist):
  - a function taking uniform objects hands them to a door untouched, or selects their padding away
    (`where(mask, x, 0)`, never `x * mask` on data), or states "zero padding in" as its precondition ("It holds no
    masks: ...");
  - a new sampling name or frontend entry point gets a registry case in the same change;
  - a test of uniform code builds with the helpers or junks its inputs itself, and compares real slots only;
  - three things are named as not covered automatically.

  **This page still states the plain rule ("every output's padding is exactly zero", "Its outputs' padding is zero");
  see §5 and §7.**
- **What the lean design does not catch, by decision** (`K7_DESIGN_NOTE.md` §3; `K7_partABC_HANDOVER.md` §6):
  - a new inline test of an existing function (inline builds are 836 of 1,090 build sites) sees clean padding only;
  - an edit on a path that neither a registered row nor a helper-built test runs (the rows are unstacked, at order
    `()`, and the local model and optimizers rows use the probe kind only);
  - code outside the doors that a row does not reach;
  - a new module of uniform functions.

**D. Library changes, as built** (`K7_partD_HANDOVER.md` §1, §5):
- **The same-frame guard (G-1)**, in `fitting._require_at_frame` on a uniform frame (released bug, since 2026.2.0):
  - it compares supercore shapes first ("different core shapes"); then mode sizes and rank masks, structurally, in
    safe mode, unsafe mode and under `jit` ("trial tangent must live at the model's frame: its frame has other rank
    masks, a different tangent space", or "other mode sizes ((...) vs (...))");
  - then it masks both frames (`ufv_masking.ufv_apply_frame_masks`) and compares them numerically in safe mode
    (`frames_equal_or_skip`);
  - before K7 it compared the frames unmasked, so it wrongly refused a tangent whose frame differed only in padding
    (safe mode), and silently accepted a tangent at a frame of other rank masks (unsafe mode and `jit`).
  - New import edge: `fitting` → `backend.ufv_masking`.
- **Stores by their container (F1 to F4)**, in `sampling_variables.frame_form`, on every reader of a frame: the
  engine, every sampling function, `frame_shape`, `frame_stack_shape`, `frame_padded_width`, the oracle's `query`, the
  uniform geometries, `LocalModel.frame`.
  - Uniform layout: each store after the first must be one array (numpy, jax or a tracer).
  - Ragged layout: each store after the first must be a tuple or list. A generator, which ran in four readers, is now
    refused.
  - The words name `np.stack(...)`, `tuple(...)` or a whole conversion.
- **Sample members**:
  - on the six rescalings (both frontend faces and the four backend ones), `jets._require_sample_members`: a member
    that is not an array is a `TypeError`; on the backend faces a number is a `ValueError` (F5, F5b, F5c);
  - in the ragged engine's reader `sampling_variables._require_ragged_engine_sample(…, order)`, which the oracle's
    sums-only route also calls: a non-array member is a `TypeError`, and a number or 0-d member the engine's
    `ValueError`, so a batch gets one verdict whatever is asked of it (F6, D11). Before, a list member crashed the
    ragged engine, `t3_probe`, `t3_apply` and the oracle with `AttributeError` in `contractions.jet_contract` (G-4);
  - an entries index's members may still be lists (K3's ruling).
- **Reworded messages** so that the fix they name is true: E7 (a held `PackedVectors`), E8 and E9 (the conversion
  named with the frame's own widths `N`, `nD`, `nU`, `rL`, `rR`), C3 and C8 (name `.unpack()`), C4c (states "whose
  padding must be finite: this function holds no masks").
- **Stated preconditions (G-3)**: `affine_jet` and the backend `LeastSquaresBatch.data_metric` say "It holds no masks:
  ...".
- **`corewise_equal` docstrings** said the stored arrays are compared, padding included. Superseded the same day by
  the corewise mask mini-arc: uniform `corewise_equal` now reads the real slots only (decision 190).

### 3.4 The padding rule after the junk-rule survey (pointer to decisions outside my set)

The rule K5 to K7 applied ("every output's padding is exactly zero", decision 142(a); G2 read literally) was refined
by Nick on 2026-12-05:
- **Decision 191**: "what is NEW in an output has zero padding; what is carried through from the input is returned
  untouched." A frame bundled with a tangent is carried: "A user who asks for their tangent vector to be projected
  does not intend to get a new frame."
- **Decision 198**, his two questions, as he put them on the survey's finding 3 (a firm decision):
  1. "the contract": what the function promises to hand back as the same thing. "The contract of the function is that
     the returned T3 represents a scaled version of the input T3. There is no contract on what that representation is
     ... In contrast, the expectation of a returned tangent vector is that [it] is represented with respect to the same
     frame as was given."
  2. "the practical analysis": "nothing I can see would break if the tt cores are zeroed out (it seems safe), while I
     can envision many workflows breaking if the frame cores are modified in a tangent vector (unsafe)."

  So "carried" is not "any array that passes through unchanged".
- These became `docs/contributor/padding_zeroing_guidelines.md` (decisions 208 to 213), another surveyor's material.

How the survey's findings ended (decisions 198 to 206):
- finding 3 (the unscaling's TT supercore stays zeroed) was not taken, firm;
- finding 1 (the uniform `'w'` echo is a zeroed copy) and finding 8 (a held variable comes back cleaned) are left,
  tentative;
- finding 5 (the local model keeps the caller's frame) was done (`99f0d17a`);
- finding 2 was settled by the padding-gaps fix: the corewise `project` returns the given frame with zeroed
  variations, the corewise `retract` and `UT3Tangent.to_ut3` return zero padding, and the registry checks frame
  identity;
- finding 7: `take` is left as a holder (decision 200);
- the sentences (finding 6 and the list of 14) and finding 4 are open (§5).

---

## 4. Decisions

"Orchestrator" decisions are the `K_ARC_DECISIONS.md` entries in which the orchestrator writes "ruled" or "my
rulings". None of them records a firmness; I write "not recorded".

| source | decision | who | how firm | purpose and limit, if stated | still in force? |
|---|---|---|---|---|---|
| `K6_DESIGN_NOTE.md` §0, §3.1; plan §5 | Split the five kind-switched helpers into eleven backend and two frontend kind-first functions; the entries kind gets no converters | unclear (the plan's rows; the note says "the names are the maintainer's") | not recorded | G3: the computation and the structural check depend on the kind (plan §1.4) | yes |
| K6 note §3.2; decision 161 (O2) | Every new face checks container, jet shape `F` exactly, and no-mode; this includes refusing, in the rescalings, data of another jet shape on which they compute a right answer | orchestrator (designer recommended; the reviewer agreed) | not recorded | one rule over every function that takes data; "a choice, not a fix" (note §9 O2) | yes. **REVISIT**: refuses a working call for uniformity; sits uneasily with Nick's later "generous to inputs" (decision 208) |
| decision 161 (S2); note D12 | Per-mode sequences paired by index must have one count | orchestrator, on the reviewer's finding | not recorded | a short `y` was divided by another mode's scales, silently | yes |
| note D1 | `check_coordinate_scales`: `TypeError` for a container | agent (designer), by decision 85(c) | not recorded | the arc's exception rule | yes |
| note D2, D13; decision 161 | `t3_unscale_coordinates` refuses another container, count, and a uniform `x` | orchestrator, on the designer's and reviewer's points | not recorded | "no mixing" (plan §1.1) | yes |
| note D3; decision 161 (O3) | `apply_rescale_coordinates` keeps `y` and `order`; returns `y` itself; `order` read only to check `y` | orchestrator | not recorded | one signature across the family | yes. **REVISIT**: the reviewer noted "derive, do not store" argues for dropping `order` and called it "yours if you prefer it"; decided without Nick |
| note D4 | "Bitwise against the function it replaces" is a battery run per part, not a permanent test | agent (designer) | not recorded | a test cannot compare with a deleted function | yes (process) |
| decision 160; plan §4.3; `PACKING_REFACTOR.md` C5 | Geometry member returns a tuple of four always; optimizers always pass `timing`; inspection deleted | unclear: the plan's ruling; the orchestrator "told the maintainer ... proceeding as the plan rules unless he says otherwise" (160) | not recorded | G3 (no switch on return type) | yes. **REVISIT**: changes a released protocol; Nick informed, not asked |
| decisions 161, 162; note D9 | The member's return is checked in one helper: `ValueError` for another length, `TypeError` for a non-tuple (a list of four included); a member without `timing` meets Python's `TypeError` | orchestrator | not recorded | no wrapper (it would hide errors); no signature reading | yes |
| note D8; decision 95(b) | Delete the three dead nested copies in `sampling_steps.py` | agent (designer), on a backlog item | not recorded | executed every call, never read | done |
| note D11; decision 162 | Build in three parts A (additive), T (call forms converted), R (end state), each as step scripts with a fresh reviewer | orchestrator | not recorded | each part's evidence is its own | done. **REVISIT**: notable machinery (29 step scripts, a value-witness plugin, a battery) for unreleased helpers; see decision 195 |
| decision 163(1), (2) | Part T: a literal kind becomes the new name; a variable kind reads the function from a dict keyed by kind; the entries case keeps the old call, no identity stand-in | orchestrator, on the build reviewer's points | not recorded | (2): a stand-in would keep a label and test nothing | done. **REVISIT**: the dict dispatch over 34 sites and in `docs/fitting_and_optimization.md`'s helper is "the honest cost of G3 on kind-generic user code" (review r1 §4) |
| decisions 163(3), 168 | The frontend faces read the sample members' form before their widths; a number member is a `ValueError` | orchestrator, accepting the reviewer's reading | not recorded | ragged: the sequence is the container, a number a 0-d array | yes, extended by K7 F5 |
| decisions 164 to 167, 170 | Fold A's value tests into the converted classes; rename the examples' comment lines in T; container rows on both frontend faces; rename `test_dispatch` labels naming deleted functions; accept three tally differences from file:line labels | orchestrator | not recorded | | done |
| decision 172 | The gate's docs steps run on a copy made from the commit, never on the working tree | orchestrator, after Nick relayed the documentation session's caution | not recorded | other sessions draft pages in the tree | yes, for the arc |
| `k6/prose_edits.md` §5 | Exact types in every new signature; `typ.Any` only for refusers' `value` and `geom` | agent, under decision 92 ("no alias, the maintainer's ruling") | not recorded | a refuser takes any object | yes; for the `typ.Any` audit |
| revision 0 (`2456e5c4`) §0; decisions 175, 176 | A test-only `conftest.py` plugin wrapping the library in every test run (two layers), recommended to Nick | designer, reviewer and orchestrator, all recommending | n/a | exposure of downstream code to junk | **withdrawn** (decision 177). **REVISIT** (overruled; the central example) |
| decision 176 (S1) | The registry classifies every library module; an unclassified module fails | orchestrator | not recorded | | **withdrawn** (decision 177). **REVISIT** (overruled) |
| decisions 177, 178 | The lean design: (A) registry, (B) helpers hostile by default, (C) the rule in the testing page, (D) the library items | Nick, agreeing to a recommendation: "This sounds about right." (2026-12-05 04:20) | not recorded | his objection: a small goal must not restructure all testing | yes |
| decision 177; `K7_DESIGN_NOTE.md` §2 | Each registry row: outputs bitwise equal clean vs junk, every leaf; padding zero where named | orchestrator and designer (G2 read literally) | not recorded | | partly. **REVISIT**: it forces carried outputs to be cleaned (survey finding 2); since amended by `_same_frame` (decision 203) |
| decision 176 (O3); K7 note §2 A | The corewise optimizers' and `project`'s padding pass-through registered as KNOWN, fix named "one selection of the result ... in retract / project" | orchestrator | not recorded | the uniform retraction audit is the backlog's | superseded: the fix text was corrected by decision 191 (read plainly it would have zeroed a carried frame), and the gaps fixed by 203. **REVISIT** (narrowly avoided) |
| decision 180 (S1, S2, S3, m4) | Keep `TestTheTwinsWithJunk`; the member check goes in `_require_ragged_engine_sample`; helpers' junk seeded per test; drop the `PRECONDITION` bucket | orchestrator, on the reviewer | not recorded | m4: "the one piece larger than the goal" | yes |
| decisions 176 (O2), 182 (q3) | A frame's stores are refused by container on both layouts; a generator store, which ran in four readers, is refused; P19 states the rule | orchestrator | not recorded | structural | yes. **REVISIT**: new refusals of inputs that ran; compare "generous to inputs" (decisions 195, 208) |
| decisions 176 (O4), 179, 182 (q2) | A non-array sample member is refused on the six rescalings (a list member ran there) and in the engine's reader; a number on the sums-only query too | orchestrator | not recorded | one verdict per batch; G-4 was a crash | yes. **REVISIT**: the list-member half refuses a call that worked |
| decisions 180, 182 (q1) | A difference of rank masks is structural: refused in safe, unsafe and `jit` modes; compared only after the supercore shapes agree | orchestrator, accepting the reviewer's judgement | not recorded | the masks are the uniform layer's ranks | yes |
| decision 176 (S4) | Refusals whose named fix was `.array` now name `.unpack()` or state the finite-padding precondition | orchestrator | not recorded | a named fix must be true of a junk-padded object | yes |
| decision 176 | `corewise_equal`: no behaviour change in K7, docstrings only | orchestrator | not recorded | kept for the discussion after the arc | superseded by decision 190 (Nick: "compare real slots only") |
| decision 181 | Two parts, D (library) then ABC (tests and page) | orchestrator | not recorded | the registry fails on the base library (G-1) | done |
| decision 186 | Rows for caller-supplied frames; `run_case` asserts each row compares an array; `take` and `to_ut3` to the backlog; plain-`unittest` seeding not addressed | orchestrator, on the ABC reviewer's preparation | not recorded | | done; `to_ut3` fixed later, `take` left (decision 200) |
| decision 183 | "Once K7 is complete, please pause." | Nick, his own words (2026-12-05 05:21) | firm (an instruction) | | done (paused 11:53) |
| decision 191 | Refined rule: new outputs zero padding; carried objects returned untouched | Nick, his own words (2026-12-05 12:45) | not recorded | read through decision 198's two tests | yes |
| decision 198 | The unscaling's TT supercore stays zeroed; "carried" means what the contract promises to hand back as the same thing | Nick, his own words (2026-12-05 16:15) | firm ("a firm decision") | the contract; the practical analysis | yes; the survey's recommendation not taken |
| decision 199 | Leave the uniform `'w'` echo zeroed and a held variable cleaned | Nick, his own words: "the preference is weak, and the decision may be reversed later with little fanfare" | tentative | not to be quoted as binding | yes (tentative) |
| decision 199 | The local model keeps a caller's frame; the known-gap rows name the fix by his rule | Nick: "not so confident in it as to make it a hard rule" | medium confidence | | done (decisions 202, 203) |

Routine entries not given rows: decisions 162, 169, 171, 173, 174 (approvals and closings of K6's parts);
184, 185, 187, 188 (K7's approvals, commits and CI).

---

## 5. Open items

Each has its source and its schedule. Items closed later are listed at the end, with where they were closed.

**For P19 (the documentation slice and release notes):**
1. **Upgrade note for custom geometries**: `aligned_padded_frame` now takes the keyword `timing` and returns a tuple
   `(frame, centers, movements, seconds)`, `seconds` `None` unless `timing=True`. The centers came in P16, the keyword
   and the fourth element in K6. Another arity is refused in the optimizers' words; a member without `timing` meets
   Python's `TypeError`. (`K6_partR_HANDOVER.md` §7; note §3.6, §7.3)
2. **`docs/naming_conventions.md`**: the kind-first preparation names. (`K6_partR_HANDOVER.md` §7; `k6/prose_edits.md`
   §6)
3. **The narrative of `docs/fitting_and_optimization.md` §4.6** (the derivative-data recipe with the two weights).
   (`K6_partR_HANDOVER.md` §7)
4. **For branch users, the deleted names and their successors**: `derivatives_to_taylor(kind, ...)` →
   `probe_`/`apply_derivatives_to_taylor`; likewise `taylor_to_derivatives`; `data_block_norms` →
   `probe_`/`apply_`/`entries_data_block_norms`; `rescale_direction` → `probe_`/`apply_rescale_direction`;
   `rescale_coordinates` (backend and frontend) → `probe_`/`apply_rescale_coordinates`; no entries converters.
   (`K6_partR_HANDOVER.md` §7)
5. **CHANGELOG "Fixed" line for the same-frame guard (G-1)**, naming both halves: (a) in safe mode it falsely refused
   a trial tangent whose frame differs from the model's only in its padding; (b) under `unsafe()` and `jit` it silently
   accepted a tangent at a frame of other rank masks (another tangent space). Released since 2026.2.0. A frame padded
   to other widths keeps "different core shapes". (`K7_partD_HANDOVER.md` §5, §7; note §6; `k7/prose_edits.md` §5)
6. **Upgrade notes for K7's new refusals, stated by their rules, not by examples** (decision 182 q3):
   - stores by container on both layouts (a list of padded slices on uniform; a ragged store given as one array; a
     generator);
   - a non-array member of a ragged probe or apply sample (engine, every ragged sampling function, the oracle);
   - a number or 0-d member on the oracle's own sums;
   - non-array members on the six rescalings, and a number on the four backend ones.

   Changed words: E7, E8, E9, C3, C4c, C8 and G-1 (old and new in `K7_partD_HANDOVER.md` §5).
7. **Stale pages on the local model's guard**:
   - `docs/numerical_contracts.md` §`fitting.LocalModel` ("FRAMES — `p` must live at the model's frame (checked
     numerically, identity fast path)");
   - `docs/contributor/numerical_contract_catalog.md` §`LocalModel (fitting)` and its "blurs" item 1, which call the
     guard numerical.

   The guard is now partly structural. (`K7_partD_HANDOVER.md` §7)
8. **`fitting._require_at_frame`'s own docstring** opens with "else a NUMERICAL frame compare". It was left as it is;
   it goes on to state the structural checks. (`K7_partD_HANDOVER.md` §7) Unscheduled; fold into P19's sweep.
9. **The plain-rule sentences** (`JUNK_RULE_SURVEY.md`, "Sentences that state the plain rule", 14 groups) should say
   "every **new** output has zero padding; what is carried is returned as given". Per decision 199 the engine's
   docstrings are "corrected in the documentation slice". Checked at `HEAD`, still present:
   - `docs/contributor/testing_strategy.md` (the K7 section: "every output's padding is exactly zero", "Its outputs'
     padding is zero");
   - `uniform_tucker_tensor_train.py:82` ("every `PackedVectors` the library returns has zeros there", survey finding
     6);
   - `backend/sampling_variables.py` contradicts itself on `'w'`: `:208`, `:903`, `:2114` say "the sample as given";
     `:353`, `:1597` say "its padding zero";
   - `tests/test_junk_coverage.py`'s module docstring ("the same outputs, bitwise");
   - `PACKING_PLAN.md` (dev).

   Any rewrite should follow decision 198's contract reading, not "anything that passes through", and match
   `docs/contributor/padding_zeroing_guidelines.md`. Schedule: P19 (the documentation slice); not sure all 14 are in
   its list.
10. **Release-note items from post-K7 pieces touching K7's outputs**, for completeness (other surveyors'):
    - uniform `corewise_equal` reads real slots (decisions 190, 196);
    - `UNIFORM_COREWISE.project(v)` no longer returns `v` itself (decision 203);
    - `utv_to_ut3`'s docstring says "FULL ones" where the code appends zeros (decision 203).

**For P17:**
11. **The examples' packing lines and their use of the 2026.5.0 call form** stay P17's; K6 converted only the call
    names. (`k6/prose_edits.md` §4, lines 2843 to 2845)
12. **The old call form's entries index given as a `PackedVectors`** stays P17's (K5's ruling, restated in
    `K6_DESIGN_NOTE.md` §3.5 row 2).

**Part 2 (performance) or before planning it:**
13. **The premise of the Part 2 option to skip the engine's entry masking is false.** `PACKING_PLAN.md:407-408` says
    K7 delivers "canonical outputs everywhere". Under decision 191 a carried frame keeps the caller's padding:
    tangents from `project`, `project_oblique`, `transport`, `+`, `randn`, a `local_model(frame=)` or a
    `newton_cg(start_frame=)`, and a batch's `take`. The option needs its own precondition ("every input made by the
    library"). The backlog's "audit of the rest of the uniform library for G2" (`PACKING_PLAN.md:912`) should audit new
    outputs only. (`JUNK_RULE_SURVEY.md` finding 4) Schedule: before Part 2 or that audit is planned.
14. **Per-call cost of the engine re-selecting a frame held fixed through a CG loop** ("junk in" cost); the remedy is
    item 13's option. (`JUNK_RULE_SURVEY.md`, "Not covered") Part 2.
15. **The guard masks both frames even when `p.frame is frame`** (0.07 to 0.15 ms per call). Recorded and not taken
    (decisions 182, 184; `K7_partD_REVIEW_r1.md` o1; survey finding 9). Unscheduled; Part 2 if anywhere.
16. **The new `utv_corewise_inner` is on the CG path** (0.53 ms vs 0.64 ms eager in the survey's measurement): "worth
    knowing". (`JUNK_RULE_SURVEY.md`, "The in-progress change") Part 2, informational.

**The matcher arc (the `typ.Any` audit):**
17. **`typ.Any` left in place by K6** (`K6_partR_HANDOVER.md` §6; `k6/prose_edits.md` §5):
    - `value: typ.Any` in `jets._is_packed_vectors`, `_require_ragged`, `_require_probe_data`, `_require_one_array`
      (refusers take any object);
    - `geom: typ.Any` in `optimizers._aligned_padded_frame` (duck-typed, read for its class name);
    - the six pre-existing ones in `_aligned_padded_frame` (`x_old`, `hint`, the options' values, and the frame,
      centers and movements in the return);
    - `hint: typ.Any` in both geometry members (opaque by design).
18. **`typ.Any` added by K7**: `jets._require_sample_members(sample: typ.Sequence[typ.Any], ...)`.
    (`K7_partD_HANDOVER.md` §6; `k7/prose_edits.md` §4)

**Known limitations, recorded (no schedule; keep findable):**
19. **Not closable**: a sample with no jet axes, given at a jet shape, has its first `W` axis scaled as a jet axis by
    the direction rescalings. The function is not told `len(W)`. (`K6_DESIGN_NOTE.md` §9; review r1 m5; `LOG.md` "K6
    complete")
20. **Not checked by the backend helpers** ("checkers, not guarantees"): the scales' widths (the checker's job), `y`'s
    widths against the sample in the backend, the input jets' jet sizes. A scale of length 1 is broadcast silently in
    the backend, and `test_the_backend_functions_do_not_check_scales` pins it. (`K6_DESIGN_NOTE.md` §3.2, §5.1 item 10)
21. **What the lean K7 design does not catch**, by decision: inline-built tests see clean padding; paths that no row
    or helper-built test runs; code outside the doors with no row; a new module of uniform functions. The rule asks
    author and reviewer to cover these. (`K7_DESIGN_NOTE.md` §3; `K7_partABC_HANDOVER.md` §6)
22. **The helpers' junk under plain `python -m unittest`** (no `PYTEST_CURRENT_TEST`) keys on the empty id, so it
    depends on test order. The reviewer's point was not taken (decision 186). (`K7_partABC_HANDOVER.md` §9)
23. **The frontend `fitting.LeastSquaresBatch(...)` constructor accepts any member kind**; it is checked later by
    `check` or the model's build. Seen, not changed. (`K7_partD_HANDOVER.md` §7) Unscheduled.
24. **Areas the junk-rule survey did not cover** (`JUNK_RULE_SURVEY.md`, "Not covered"):
    - `ut3_operations` arithmetic, `ut3svd`, the `ufv_*` conversions, the weights' `absorb`, `align_padded`,
      `sharing`;
    - the shared geometries over a uniform base;
    - stacked `C`/`K` cases, float32, `jit`;
    - the optimizers' internal per-step objects.

    Commit `b58752e3` (a later library survey, decisions 214 to 222) touched some of this; not sure how much is closed.
25. **`_check_stacks` is marked "removable, pending O-18"** (`K7_DESIGN_REVIEW_r2.md` S2). K7 kept its member check
    out of it for that reason. O-18 is tracked elsewhere.

**Suggestions recorded and never answered (unscheduled; may be dropped):**
26. **A public junk-in checker for backend users** writing their own uniform functions. The reviewer's first answer:
    keep it test-only and "record it as deferred, for the maintainer". (`k7/REVIEWER_PRENOTES.md` §6 Q5) No answer in my
    documents.
27. **The 16 test files' private junk helpers** (`_corrupt` five times, `junked`, `packed_with_garbage`, `GARBAGE`
    constants...) were not folded into `tests/_hostile.py`. The reviewer recommended folding the duplicates
    (`k7/REVIEWER_PRENOTES.md` §6 Q10); the lean design changed only the four shared helpers. A possible cleanup.
28. **The member-return message for `None` reads "returned a NoneType"**; "returned None" would read better.
    (`k6/PARTR_REVIEWER_PLAN.md` §6) Still so at `HEAD` (`optimizers.py:1091`). Trivial.
29. **A refusal row's fix not quite the named call**: J4 for `entries_data_block_norms` runs
    `probe_data_block_norms((), [a[0] for a in v])` instead of the call the message names. "Part R's fold may tidy it."
    (`K6_partA_REVIEW_r1.md` m2) Still so at `HEAD` (`tests/test_data_preparation.py:831`). Trivial.
30. **The `UNIFORM_COREWISE.project` row**: the survey argued the whole tangent should come back as the given object,
    with the leak fixed in `retract` only (finding 2). Decision 191 instead zeroes the variations and keeps the frame,
    and decision 203 built that. Listed only because the survey's alternative was never explicitly answered.

**Closed after the documents were written** (listed so nothing is lost; verified in decisions or code):
- K6's carry to K7 (a `None`/string sample member got shape words; a list member accepted where the scales' are
  refused) was closed by K7's F5, F5b, F5c (`K7_partD_HANDOVER.md`).
- K7's backlog: the corewise retraction, `project` and `UT3Tangent.to_ut3` now return zero padding in what is new
  (decisions 200, 203; `d8bc281f`). `take` was left (a holder, decision 200), and `model.batch` was left (decision
  205).
- `UNIFORM_COREWISE.randn`'s padding was fixed, with a `zero_padding` keyword (decisions 204 to 212).
- `corewise_equal` with `nan` padding now reads real slots (decision 190).
- `local_model(frame=)` keeps the caller's frame object (decision 202; survey finding 5).
- The memory-pressure note of K6 part A review m3 became an agent rule (decision 166).

---

## 6. Story material

- **K7's goal was narrow, and its first design was not.** The goal was to stop new code from coming to rely on zero
  padding. Revision 0 (03:06, 2026-12-05) found that tests build uniform objects mostly with the library's own
  constructors (1,090 build sites, 836 inline), so "make the test helpers hostile" (the plan's words) would leave most
  tests clean. It proposed a `conftest.py` plugin that wrapped the library in every test run.
  - Layer 1 junked whatever test code built, by inspecting the call stack.
  - Layer 2 wrote `inf`/`nan` into every input at the three doors.
  - It came with opt-out categories, a switch, a report-header line and its own test file.
- **The evidence offered for it**:
  - only 7% of the suite's 41,585 uniform engine calls saw any junk (0.4% non-finite), and the optimizers saw none
    (`newton_cg` 0 of 3,327);
  - with the plugin, 59% of calls;
  - "6 of 8 input mutants survive" without it;
  - it found a real bug, G-1.

  The design reviewer measured the same census, found a blocking flaw (B1: the door switched itself off silently when
  its own code failed, so a mutant went from 6 kills to 0), and still recommended the plugin under six conditions. The
  orchestrator put the choice to Nick with all three recommending it (decision 176). The reviewer's first look, written
  before the note, had independently reached the same mechanism (`k7/REVIEWER_PRENOTES.md` §1.2, option A).
- **The maintainer's objection** (2026-12-05 03:55, decision 177): "This feels like an overly complicated solution
  which arises when trying too hard to satisfy mis-specified constraints ... Automatically preventing drift in the
  uniform layer padding is a small goal in the grand scheme of the library, but the proposed solution involves a
  complete restructuring of the way testing is done."
- **The orchestrator's own diagnosis** (same entry): "I let a proxy become the goal (the share of the suite's engine
  calls that see junk) and passed on a number that flattered the plugin (six of eight selection mutants surviving)
  which was measured with the dedicated junk tests switched off: those tests exist, since K5, and are what pins the
  invariant."
- **The re-measurement** (revision 1, decision 179):
  - with K5's dedicated junk tests left on, today's suite killed **all 18** dropped-selection mutants, each within 24
    to 68 s;
  - the lean registry alone also killed all 18;
  - it found G-1 too, because it has rows that hand the local model a user's tangent;
  - the shared helpers made hostile broke only five negative-control nodes.

  The lean design cost 2 seconds of test time and about 80 library lines. Nick: "This sounds about right." (04:20,
  decision 178)
- **Proportion, applied by a reviewer**: round 2 called the lean design "the right size for its goal" and cut the
  registry's `PRECONDITION` bucket as "the one piece larger than the goal" (`K7_DESIGN_REVIEW_r2.md` m4, §4).
- **The second near-miss** came from the rule, not the mechanism. The registry's known-gap rows named the fix "one
  selection of the result ... in retract / project". Read plainly, that would have zeroed a frame that a projection
  only carries. Nick caught it (decision 191): "A user who asks for their tangent vector to be projected does not
  intend to get a new frame." He then ordered the survey of blind readings (decision 194). It found the uniform `'w'`
  echo cleaned on exit (K5), the unscaling's TT supercore cleaned (K5, a review ruling overturning the design's own
  "returned as given"), a registry that demands carried outputs be cleaned, and a Part 2 premise that no longer holds.
- **The maintainer then disagreed with the survey on one point.** The survey recommended returning the unscaling's TT
  supercore as given; Nick kept it zeroed, giving his two tests, contract and practical analysis (decision 198, firm).
  On the other points he graded his own confidence: "the preference is weak, and the decision may be reversed later
  with little fanfare" (tentative), and "not so confident in it as to make it a hard rule" (medium) (decision 199).
- **His wider diagnosis** (decision 195, 14:06): the K slices became over-complicated; "a rule of good hygiene
  ('generous in what a function accepts, strict in what it returns') codified and then taken too far (a carried frame
  nearly modified)"; "trying too hard to satisfy mis-specified constraints, rather than taking a look at the
  constraints themselves ... where the constraints came from; their spirit and limitations".
- **K6 as a contrast in pace**: about twelve hours (11:00 to 23:16 CT, 2026-12-04) against K5's eighteen. Every part
  signed off in its first round. The reasons given (`LOG.md` "K6 complete"): the reviewer wrote its first look before
  the design, and the library change was the designer's reviewed prototype copied mechanically. "The tests, which the
  design described and did not write, were where the builders' judgement went." The machinery was still heavy for
  unreleased helpers: a 151-row refusal table, a 5,620-case battery, a value-witness plugin, three parts and 29
  step scripts.
- **Bugs found by measurement**:
  - K6: a size-1 jet axis silently broadcast to the jet shape, giving wrong numbers of the right shape (branch only);
    a short `y` divided by another mode's scales;
  - K7: G-1, a released bug since 2026.2.0, both a false refusal and a silent acceptance; G-4, a crash in the ragged
    engine on a list member.
- **A reviewer's insistence that a guard be able to fail** ran through K7: B1, the vacuous-pass checks, the
  seed check with its counter mutant (0 of 17), and "the finite-core control" (0 failures, as it must). Its round-1
  closing line: "the prototypes' strength is their reach, and their risk is that the guard can be green while off."

---

## 7. Doubts

- **The testing page contradicts the later padding rule.** `docs/contributor/testing_strategy.md`'s K7 section still
  says "every output's padding is exactly zero" and "Its outputs' padding is zero". Decisions 191 and 198 and the newer
  `docs/contributor/padding_zeroing_guidelines.md` say carried objects come back untouched. A reader of both pages gets
  two rules. (Verified at `HEAD`.)
- **The engine's docstrings contradict each other on `'w'`**: "the sample as given" at `sampling_variables.py:208`,
  `:903`, `:2114`, versus "its padding zero" at `:353`, `:1597`. Decision 199 leaves the behaviour (zeroed copy) and
  defers the docstrings to the documentation slice. Still contradictory at `HEAD`.
- **Stale counts**: `K7_DESIGN_NOTE.md` says 35 frontend entries and 64 rows; the build had 36 and 66 (ABC4), with 4
  known; `HEAD` has 44, 74 and 0. `LOG.md` "K7 complete" says "the registry's 62 rows" in one place and "66 rows" in
  another.
- **Decisions on inputs**: K6 and K7 added several refusals of calls that ran and gave right answers: data at another
  jet shape in the rescalings; list members in the rescalings; a list of padded slices or a generator as a store; a
  number member on the oracle's sums. Each was ruled by the orchestrator under the arc's "structural problems always
  error" rule. Decisions 195 and 208 later describe "generous to inputs" as the maintainer's principle. I do not
  adjudicate; flagged REVISIT in §4.
- **Who decided `aligned_padded_frame`'s protocol change** is not clear: decision 160 says the orchestrator told Nick
  and proceeded "unless he says otherwise"; I found no reply in my documents. Decision 161 then corrected what he had
  been told (the promise was already broken by P16).
- **`JUNK_RULE_SURVEY.md`'s finding 2 recommended a different outcome** for the corewise `project` (return the very
  tangent) than what was built (decision 203: given frame, zeroed variations). Decision 191 governs. The survey is
  stale on that point.
- **The plugin was born of the plan's literal words as much as of the agents**: the plan said "the test helpers put
  garbage in the padding". Revision 0 argued that reading reached too few tests, and the lean design returned to it
  ("the plan's literal reading", decision 177). Whether the plan's author meant the helpers alone is not recorded.
- **K6's `typ.Any` count** differs by counting method: "25 removed, 5 added" by header versus "22 removed and 5
  added" by signature (`K6_partR_REVIEW_r1.md` §7). Not a contradiction, but the audit should pick one.
- **The K6 battery's base record is not kept** (10 MB). Its claims cannot be re-checked without remaking it on
  `984732a4`.
- I did not read revision 0 of `K7_DESIGN_NOTE.md` whole (only §0 and §2.5 to §2.9) or the 2,893-line
  `k6/prose_edits.md` beyond its head, §0's member rows, §4 to §6 and a scan.
