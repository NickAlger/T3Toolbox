# K7 design, response to review round 1

The second K7 implementer, 2026-12-05, answering `K7_DESIGN_REVIEW_r1.md` with the orchestrator's rulings
(`K_ARC_DECISIONS.md` 176) **and the change of direction that followed them.** While this revision was being written,
the maintainer answered O1 against the `conftest.py` plugin, and the orchestrator withdrew the recommendation. He also
withdrew decision 176's ruling on S1. `K7_DESIGN_NOTE.md` revision 1 is therefore **the lean design**, a note for the
maintainer to decide from:
- A: one junk-in coverage test, nothing wrapped;
- B: the shared test helpers hostile by default;
- C: the rule for new uniform code, in `testing_strategy.md`;
- D: the library part, which never depended on the mechanism.
The plugin is one paragraph under "Considered and not recommended". `k7/prose_edits.md` changes with it.

**How it was checked.**
- The library changes that are code are `k7/proto_lib.py` (parts `G1`, `F14`, `F5`, `F6`, `S4`, `G3`; each edit
  asserted once; no new line over 120 columns).
- The coverage test's draft is `k7/proto/test_junk_coverage.py` (8 tests, 96 subtests, 2.0 s, green on part D's
  library). The helpers' draft is `k7/helpers_hostile.py` with `k7/proto/_hostile.py`.
- The plugin's revision-1 drafts and their measurements are kept in `k7/proto/plugin_withdrawn/` and
  `k7/records/b1/`, `k7/records/m1/`.

## The findings about the plugin fall with it: B1, S3, m1, m8

These four were about the plugin's mechanism. Each was answered in a first draft of this revision, before the change
of direction, and is recorded here; none applies to the lean design, which wraps nothing.

- **B1** (the door passed a call on silently when its own code failed). The draft made the door raise a
  `HostilePaddingError` unless the library itself refused the call. Measured (`k7/b1_runs.sh`, `k7/records/b1/`), with
  the selection of `V` removed: the door killed it (32 failing reports in 9 nodes; 0 without the plugin). With the
  door's adapter broken, 54 test nodes failed, 307 of 310 reports in the plugin's words, with or without the mutant.
- **S3** (a by-name import could bypass the door). The draft scanned every loaded module for an alias of the 21
  wrapped originals and found none. The library's `from ... import` lines bind no wrapped function today.
- **m1** (which builders layer 1 wraps). The draft's rule was "what writes padding", which adds
  `UT3Variations.from_t3variations` and `t3variations_to_ut3variations`. Measured (`k7/m1_runs.sh`): wrapping the
  operations on a uniform input (`from_ut3`, `ut3_orthogonal_representations`, `ut3_corewise_frame`) fails the
  reviewer's `TestPadSafeFrame::test_deterministic` and three subtests of `test_uniform_with_forced_padding`. Wrapping
  the direct constructors was not measured to the end once the direction changed.
- **m8** (`python -m unittest`, collection-time builds, the report header). Moot: there is no plugin to bypass.

## S1: withdrawn by the orchestrator; what remains

The module-by-module classification (S1, ruled in 176) is withdrawn. The first draft of this revision built it, and
it is kept in `k7/proto/plugin_withdrawn/test_junk_coverage_rev1_draft.py`: 60 modules, 398 names, and a mutant module
caught.

The lean registry instead enumerates the plan's surface from the library: `ut3_sampling.__all__`,
`utv_sampling.__all__` and the three doors, so that a new name there fails. A hand-written list covers the frontend's
entry points that take padded objects. A new module of uniform functions is a stated residual: a sentence of the rule
in `testing_strategy.md` (prose §2.2, "Not covered automatically").

## S2, m6, m7: they apply to the registry, and are met

- **S2.**
  - The registry makes all its own junk and its clean run is clean (there is no plugin to dirty it).
  - `test_the_junk_landed` asserts that all fifteen inputs are junked in every padded slot, with `inf`, `-inf` and
    `nan` all present where hostile, and that the clean inputs are not junked.
  - The cores get `inf`/`nan` where a mask is held, and finite junk only in calls that run the rest of the uniform
    library.
  - Measured (`k7/records/lean/registry_mutants.tsv`): a junk writer that writes nothing gives 34 failures. A product
    mask on the store `D` alone gives 45 failures with the design's junk and **0 with the cores' junk forced finite**:
    the registry alone tells a product from a selection.
- **m6.** Every output's padding is judged by real regions derived from the ragged inputs (the library's converter of
  cores of ones), never by an output's own masks.
- **m7.** Every known row carries `reason`, `fix` and `owner`, checked by `test_every_known_row_has_its_reason_fix_and_
  owner`. There is no BACKLOG any more (no classification).

## S4, S5, m2, m3, m4, m5: part D, accepted and drafted (unchanged by the change of direction)

- **S4.** Rows C3 and C8 now name `.unpack()`, since both functions take the ragged form. C4c (the full weight of a
  packed `r`) states its precondition: "whose padding must be finite: this function holds no masks". Each fix was run
  on a hostile `PackedVectors` (`k7/s4_fixes.py`, `k7/records/s4_fixes_lib.txt`):
  - `.unpack()` equals the ragged call;
  - C4c's `.array` with finite junk in the weight gives zero padding and equal real slots;
  - with `inf` there, the real slots are equal and the padding is non-finite, which is what the words warn of.
  The other `.array` endings belong to the mask-holders and are true of any padding. These are three library
  messages, listed as changed words. Rev 0's opt-out (its row 24) is withdrawn. Prose §0, §1.8.
- **S5.** My own trace (`k7/frame_form_trace.py`, `k7/records/frame_form_trace_base.txt`) finds the reviewer's set of
  `frame_form`'s callers. The pinned test makes three engine calls, two of them with a mixed frame, which agrees with
  the review.
  - The F1 to F4 table's "where" column names every reader, with today's behaviour per reader (`k7/store_refusals.py`,
    `k7/records/store_refusals_*.txt`).
  - Today, `frame_shape`, `frame_stack_shape` and `frame_padded_width` **run** on a mixed uniform frame, and the
    frontend raises `AttributeError`. On the prototype every reader refuses, and each fix runs bitwise.
  - jax stores, and traced ones under `jit`, read as one array.
  - One test row goes through `frame_stack_shape`. Prose §0, §1.1.
- **m2.** `_require_at_frame` compares the mode sizes and rank masks, then the frames masked (prose §1.4). Measured
  (`k7/g1_check.py`): **today, under `safety.unsafe()`, the guard accepts a valid tangent at a frame of other rank
  masks**; the fix refuses it in both modes. Junk in the padding is accepted, with values bitwise the model's own
  frame's. The guard was released in its unmasked form since 2026.2.0 (tags `v2026.2.0` to `v2026.5.0`). The registry
  finds the bug on today's library (note §0, measurement 3).
- **m3.** No change of behaviour. The two `corewise_equal` docstrings say the stored arrays are compared, padding
  included, by numpy's rule for `nan` (prose §1.9). `test_pickle` is rewritten to compare real slots and bytes.
- **m4.** `UNIFORM_COREWISE.project` is a known row beside the three corewise optimizers, each with its reason, its fix
  and its owner.
- **m5.** One private reader, `jets._require_sample_members`, serves the two frontend rescalings and the four backend
  ones (F5, F5b; prose §0, §1.6). A number member is now a `ValueError` on the backend faces (F5c): **today it returns
  the wrong shape silently, like `None`** (measured).

## The rulings O2 to O4, and one new point

- **O2:** built (S5).
- **O3:** a known row (m4).
- **O4, one point to confirm.** As ruled, I checked every reader of a sample's members (`k7/members_today.py`, 14
  readers × 5 member kinds, `k7/records/members_base.txt`).
  - **A list member runs today only in the six rescaling functions**, whose arithmetic turns it into an array.
  - Everywhere a sample is sampled, it is refused (the frontend, the checkers) or crashes (the backend engine).
  - So the refusal takes away no sampling call, but it is a new refusal of a call that runs today. The note's O4 asks
    for confirmation. The prototype refuses.
- **G-4 and O5 (new).** The ragged engine, `t3_probe`, `t3_apply` and the oracle on a ragged batch **crash** on a list
  or tuple member: `AttributeError: 'tuple' object has no attribute 'ndim'` in `contractions.jet_contract`.
  Recommended: the same member rule in the engine's `_check_stacks` (F6, part D). Drafted and run (`proto_lib.py` part
  `F6`).

## Nothing in a finding or a ruling is contradicted by the code

The review's measurements were reproduced where this revision needed them: the `frame_form` callers, G-1, `test_pickle`
(m3), the corewise `project` (m4) and the backend's `None` member (m5).
