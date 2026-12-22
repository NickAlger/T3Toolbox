# Survey 19: slices K3 and K4 of the packing arc

Surveyor: Claude (Opus), 2026-12-05. Read-only survey. Brief: `dev/consolidation_work/SURVEY_BRIEF.md`.
All paths below are relative to `dev/graded_messages/implementation/` unless they start with `dev/`, `t3toolbox/`,
`tests/` or `docs/`.

**Vocabulary used here** (defined once):
- **ragged layer / ragged form**: per-mode data as a tuple or list of `d` arrays of their own widths `N_i`
  (`TuckerTensorTrain`, `T3Tangent`, the `t3_*` / `tv_*` backend functions).
- **uniform layer / packed form**: the same data zero-padded into one array `(d,) + ... + (N,)` with `N >= max N_i`
  (`UniformTuckerTensorTrain`, `UT3Tangent`, the `ut3_*` / `utv_*` twins).
- **per-mode object**: an operand with one member per mode (probe/apply input jets `ww`, probe `y`, probe full weight,
  probe `c`, scales). **an object with no edge**: one with no per-mode width (apply/entries `y`, `c`, weights, the index).
- **entries index**: the integer positions at which `entries` evaluates the tensor; `W` is its sample-stack shape.
- **face**: a public backend sampling function (`t3_probe`, `tv_entries_transpose`, ...); its **twin** is the same
  function of the other layer (`ut3_probe`, ...).
- **the engine**: `backend/sampling_variables.sampling_variables`, the single graded-messages evaluator all faces call.
- **the translation**: `optimizers._old_fit` and friends, which run the 2026.5.0 optimizer call form
  (`newton_cg(geometry, kind, sample, data, x0)`) on today's machinery, until P17 deletes it.
- **part**: a reviewed sub-unit of a slice built on a side branch (`k3-wip`, `k4-wip`) and squashed at the end.
  K3 had parts **T** (tests converted on the unchanged library) and **A** (library). K4 had **A** (additive library),
  **T** (tests), **R** (refusals and removals).
- **step script**: a Python script in `k3/steps/` or `k4/steps/` that applies one step's edits to a tree root, each
  replacement asserted to occur exactly once; `remake.sh` rebuilds a part from its base commit.
- **prose**: `k3/prose_edits.md`, `k4/prose_edits.md`: every changed docstring and error message, before and after,
  written and reviewed before the code; its **§0 table** is the table of refusals (row ids like E1, U4, B7n).
- **floor**: the oldest supported environment (local `tttt`: Python 3.9, numpy 1.22.4, jax 0.4.30; CI's floor is
  numpy 1.26).
- **G1, G3**: library principles from `PACKING_REFACTOR.md` (G1: no silent reinterpretation of a packed array; G3: one
  operation per function, one return type). **decision N**: entry N of `K_ARC_DECISIONS.md` (outside my set; cited for
  who ruled and when).

---

## 1. Inventory

| path | what it is | dates | status | disposition |
|---|---|---|---|---|
| `K3_DESIGN_NOTE.md` | K3 design, rev 3: rule, per-function design, tests, decisions D1-D25 | 2026-12-01/02 | REFERENCE (design as built; some per-file plan superseded by handover) | FOLD |
| `K3_BUILD_NOTES.md` | first builder's reading of design rev 0: blocking B1, B2-B7, part order | 2026-12-01 | RECORD | ARCHIVE |
| `K3_DESIGN_REVIEW_r1.md` | design review r1, NOT YET (B1 blocking, S1-S5, M1-M8) | 2026-12-01 | RECORD | ARCHIVE |
| `K3_DESIGN_RESPONSE_r1.md` | answers to review r1 and build notes | 2026-12-01 | RECORD | ARCHIVE |
| `K3_DESIGN_REVIEW_r2.md` | design review r2, SIGN OFF, 5 minors, checks for each part | 2026-12-01 | RECORD | ARCHIVE |
| `K3_partT_HANDOVER.md` | part T: tests converted on unchanged library; 81 nodes left; evidence | 2026-12-01/02 | RECORD | ARCHIVE |
| `K3_partT_REVIEW_r1.md` | part T review, SIGN OFF; 3 nodes missing from left list | 2026-12-01/02 | RECORD | ARCHIVE |
| `K3_partA_PLAN.md` | part A build plan rev 3: step order, tests, evidence | 2026-12-01/02 | SUPERSEDED by `K3_partA_HANDOVER.md` | ARCHIVE |
| `K3_partA_BUILD_NOTES.md` | part A builder's orientation (import edges, `numbers`) | 2026-12-01 | RECORD | ARCHIVE |
| `K3_partA_TEXTS_REVIEW_r1.md` | review of part A texts, NOT YET (S1-S7, M1-M13) | 2026-12-01 | RECORD | ARCHIVE |
| `K3_partA_TEXTS_RESPONSE_r1.md` | answers to texts review r1 | 2026-12-01 | RECORD | ARCHIVE |
| `K3_partA_TEXTS_REVIEW_r2.md` | texts review r2, SIGN OFF; risks for builder | 2026-12-01 | RECORD | ARCHIVE |
| `K3_partA_HANDOVER.md` | part A as built; evidence; leftovers for K4/K5/P19; after-review fixes | 2026-12-02 | REFERENCE (§5-§7 live open items) | FOLD |
| `K3_partA_REVIEW_r1.md` | part A build review, SIGN OFF; 2 points for ruling, 5 minors | 2026-12-02 | RECORD | ARCHIVE |
| `K4_DESIGN_NOTE.md` | K4 design rev 4: `PackedVectors`, uniform methods, frontend batch, D1-D18, O1-O9 | 2026-12-02 | REFERENCE (design as built, plus §9 open points) | FOLD |
| `K4_DESIGN_REVIEW_r1.md` | design review r1, NOT YET (F1 blocking, F2-F14) | 2026-12-02 | RECORD | ARCHIVE |
| `K4_DESIGN_RESPONSE_r1.md` | answers to r1 (and revision 2 items) | 2026-12-02 | RECORD | ARCHIVE |
| `K4_DESIGN_REVIEW_r2.md` | design review r2, NOT YET (S1, S2, M1-M5) | 2026-12-02 | RECORD | ARCHIVE |
| `K4_DESIGN_RESPONSE_r2.md` | answers to r2 | 2026-12-02 | RECORD | ARCHIVE |
| `K4_DESIGN_REVIEW_r3.md` | design review r3, SIGN OFF | 2026-12-02 | RECORD | ARCHIVE |
| `K4_partA_BUILD_NOTES.md` | part A builder's readings (interim `_accept_packed`, texts split) | 2026-12-02/03 | RECORD | ARCHIVE |
| `K4_partA_HANDOVER.md` | part A as built; floor `vmap` finding; A5 fixes; leftovers | 2026-12-03 | REFERENCE (§7 open items) | FOLD |
| `K4_partA_REVIEW_r1.md` | part A review, NOT YET (rebuild rule; check-at-entry test) | 2026-12-03 | RECORD | ARCHIVE |
| `K4_partT_HANDOVER.md` | part T: 106 nodes converted; 13 left for R; evidence | 2026-12-03 | RECORD | ARCHIVE |
| `K4_partT_REVIEW_r1.md` | part T review, SIGN OFF, 4 minors | 2026-12-03 | RECORD | ARCHIVE |
| `K4_partR_BUILD_NOTES.md` | part R builder's readings R-D1-R-D9; closer's C1-C5 | 2026-12-03 | RECORD | ARCHIVE |
| `K4_partR_HANDOVER.md` | part R as built; K4 whole; leftovers to K5/K6/P17/P19/audit | 2026-12-03 | REFERENCE (§5-§7 live open items) | FOLD |
| `K4_partR_REVIEW_r1.md` | part R review r1, incomplete (reviewer out of context) | 2026-12-03 | RECORD | ARCHIVE |
| `K4_partR_REVIEW_r2.md` | part R review r2, NOT YET on one missing test row | 2026-12-03 | RECORD | ARCHIVE |
| `k3/partT_progress.md` | part T file-by-file conversion table and closing log | 2026-12-01/02 | RECORD | ARCHIVE |
| `k3/prose_edits.md` | K3 texts rev 7: refusal table §0, every changed docstring | 2026-12-01/02 | RECORD (applied to code; §0 pinned by tests) | ARCHIVE |
| `k3/REVIEWER_PRENOTES.md` | first K3 reviewer's independent look before the design | 2026-12-01 | RECORD | ARCHIVE |
| `k3/REVIEWER2_PLAN.md` ... `REVIEWER5_PLAN.md` (4 files) | reviewers 2-5's review plans and preparation findings | 2026-12-01/02 | RECORD | ARCHIVE |
| `k3/steps/` (16 files) | part A step scripts, `remake.sh`, `mutants6.py`, `check4.py`, new test draft | 2026-12-02 | TOOL (reproduces part A from `c63e7886`) | ARCHIVE |
| `k3/records/` (7 files) | part A evidence: `typ.Any` table, surface, import graph, mutants, sites | 2026-12-02 | DATA | ARCHIVE |
| `k3/reviewer_tools/` (32 files) | reviewers' scripts, logs, base records | 2026-12-01/02 | TOOL; **`r2_tally.py` still used by K5-K7 reviews** | KEEP until the K arc closes, then ARCHIVE |
| `k3/` top level, non-Markdown (40 files) | scans, prototypes (`proto_edit*.py`, `protoA.py`), attack scripts, suite logs, `released_rows*`, red lists, audits | 2026-12-01/02 | DATA/TOOL; `released_rows_v2026.5.0.txt` and `released_rows_A_records.txt` are evidence for P19 upgrade notes | ARCHIVE (P19 reads the released-rows records) |
| `k4/partT_progress.md` | part T file table, counts, findings for orchestrator | 2026-12-03 | RECORD | ARCHIVE |
| `k4/partR_progress.md` | part R step table and light runs | 2026-12-03 | RECORD | ARCHIVE |
| `k4/prose_edits.md` | K4 texts: refusal table §0, signatures, `PackedVectors`, batch, all docstrings, adam texts | 2026-12-02/03 | RECORD (applied; §0 pinned by tests) | ARCHIVE |
| `k4/prose4_before.md` | generated listing of the old docstrings K4 replaces | 2026-12-02 | DATA | ARCHIVE |
| `k4/REVIEWER_PRENOTES.md` | first K4 reviewer's look before the design | 2026-12-02 | RECORD | ARCHIVE |
| `k4/REVIEWER2_PLAN.md` ... `REVIEWER5_PLAN.md` (4 files) | reviewers 2-5's plans; findings while preparing | 2026-12-02/03 | RECORD | ARCHIVE |
| `k4/steps/` (39 files) | step scripts A1-A5, T_* (15), R1-R8, `remake.sh`, new-test drafts | 2026-12-02/03 | TOOL (reproduces K4) | ARCHIVE |
| `k4/partA/` (17 files) | part A tools and records (`surface.py`, `import_graph.py`, `jit_check.py`, mutants) | 2026-12-03 | TOOL; **`surface.py` and `import_graph.py` reused by later K slices** | KEEP until the K arc closes, then ARCHIVE |
| `k4/partR_records/` (18 files) | part R evidence: suite logs, tallies, floor, mutants, `typ.Any` tables, surface | 2026-12-03 | DATA | ARCHIVE |
| `k4/reviewer_tools/` (59 files) | reviewers' tools, witness logs, 2026.5.0 pins (`r2_pins_v265.npz`) | 2026-12-02/03 | TOOL; **`r5_witness.py` reused by a later slice** | KEEP until the K arc closes, then ARCHIVE |
| `k4/drafts/` (4 files) | drafted doctests as run on the prototype | 2026-12-02 | DATA | ARCHIVE |
| `k4/` top level, non-Markdown (31 files) | scan, prototypes `proto_edit*.py`, `released_rows/fits.py` and records, shim, logs, left list | 2026-12-02/03 | DATA/TOOL; `released_fits_records*.txt` are the 2026.5.0 pins for P19 | ARCHIVE (P19 reads the released records) |

No gate script lives in these folders (`run_gate.sh` and `k1/tally.py` are elsewhere).

---

## 2. What was done

### K3: the ragged layer takes sequences only

- **Base and commits.** Planned on `graded-messages` at `569baaa6` (library = K2's `8771fe33`). Built on side branch
  `k3-wip`: part T committed as `c63e7886` (2026-12-02 02:05 CT), part A committed 07:54 CT. Squashed onto
  `graded-messages` as **`13439805` "K3: the ragged layer takes sequences only"** (2026-12-02 07:55; 54 files, +2,205
  / -1,209); records `fdf6c5e4`; **CI green** `d84bc5f0` (08:54). K3 started at K2's CI green, 2026-12-01 17:43
  (`git log`). Wall time about 14 h.
- **Design phase (2026-12-01).** Reviewer's prenotes written before the design (`k3/REVIEWER_PRENOTES.md`). Design note
  rev 0 measured a prototype: 215 red test nodes in 29 files (plan said 135), 11 module doctests, one page, one example
  (`K3_DESIGN_NOTE.md` §0, §2). First builder's reading (`K3_BUILD_NOTES.md`) and reviewer r1 independently found the
  same blocking flaw (B1: with the index kept as a tuple, nothing checked members against each other, so members of
  shapes `(3,)` and `(1,)` broadcast silently). Review r1 NOT YET; revision 1 (one index reader on every path, parts
  reordered T then A); review r2 SIGN OFF about 19:30 CT (decision 99). Re-measured: 220 red nodes (§2.4). The second
  reviewer's preparation added the count-before-members rule (decision 100). The first builder ran out of context before
  converting a test (decision 101); each part got its own implementer.
- **Part T (2026-12-01/02).** 29 files under `tests/` (+159 / -155), nothing in the library. An entries index handed to
  the ragged layer as one `(d,)+W` array became `tuple(array)` (classes MADE, CALL, IDIOM). Suite on the unchanged
  library: 1,939 passed, 91,159 subtests, tally against K2's log 0 nodes differ. Shim: 222 nodes handed one array to the
  ragged layer before, 81 after, each classed for part A (`K3_partT_HANDOVER.md` §2). Found: the design's premise
  ("today's library already takes a tuple index") is false under `jax.jit` (§5). Agents: a second and a third part-T
  implementer. **Review:** one round, SIGN OFF (reviewer 2): AST diff, value hashing of 352,008 values (0 differ),
  mutants (no lost kill); caught three nodes missing from the left list that would have stayed green while testing the
  packed reading instead (`K3_partT_REVIEW_r1.md` §6).
- **Part A texts (2026-12-01).** Written in full before any library line (K1's practice). Texts review r1 NOT YET
  (S1-S7, incl. S4: the design's D5 opened a silent wrong answer, a bool packed index read as 0/1 in a uniform fit,
  `f = 150.047`); r2 SIGN OFF 20:58 CT (decision 105).
- **Part A build (2026-12-02).** Four builders in turn plus a closer, as step scripts `k3/steps/step{2,3,3_tests,4,
  4_tests,5,5x,6,7_tests,8}.py` (`K3_partA_HANDOVER.md`). 43 files changed (+1,252 / -1,060) and new
  `tests/test_ragged_sequences.py` (20 tests, 914 subtests, refusal table of 376 rows). Library changes:
  - `jets.check_sample`, `check_data`, `_check_of_type_of_z`, `_require_input_jets` **deleted**; callers moved to
    `packing`'s checkers.
  - New private `sampling_variables._require_layout` (18 ragged faces refuse a uniform object) and
    `_require_ragged_engine_sample` (renamed from `_require_ragged_sample` after review); `probing._require_per_mode`.
  - `packing._index_member` / `_require_index_members` return the members as arrays; `check_vectors` reads the form
    first; refusals name `unpack_vectors`.
  - `index_to_one_hot`, `dense_entries`, `t3_entries_ambient_transpose`, the dense reference take the tuple.
  - `LeastSquaresBatch` (backend) `check` rebuilt from `packing`, readers dispatch on the container, exact field types;
    `pack_batch`/`pack_sample` pack a ragged index; `fitting._is_packed` knows entries; translation `tuple(index)`.
  - Frontend: `TuckerTensorTrain` / `T3Tangent` entries methods stop calling `_as_index`; `_sample_shape` returns
    `None` for a non-sequence (decision 110 b).
  - Docs: `getting_started.rst`, `README.md:74`, `entries_apply_probe.md` (new passage "The ways of asking for entries",
    35 examples), `glossary.md:419`, example `fit_hilbert_from_entries_lbfgs.py`.
  - Evidence: suite 1,946 passed, 5 skipped, 1 xfailed, 91,809 subtests; tally vs part T: 34 nodes differ, all
    explained; slow tier 52 passed, 13,076 subtests; battery 774 records bitwise; 14/14 mutants killed; gate green,
    Sphinx `-W` clean.
  - **Review:** one round, SIGN OFF (reviewer 5), two points for ruling (numpy-1.22 refusal rows; a page line depending
    on numpy's list indexing) and five minors; fixed as step 8 without a second round (decisions 114, 115). Also caught:
    the fourth reviewer's mutant runner counted only `FAILED`, not `SUBFAILED`, reporting 20 of 24 false survivors.
- **Released bugs found and closed in K3** (each a 2026.5.0 behaviour; `K3_DESIGN_NOTE.md` §3.12):
  - `x.entries((True, 0, 1))` read the bool as 1 (`X[1,0,1]`): now `ValueError` R1 on the ragged layer.
  - `x.probe(packed)`: numpy broadcast error deep inside; now `TypeError` naming `unpack_vectors`.
  - a ragged face on a uniform point: `too many values to unpack`; now `TypeError` naming the twin (the branch's
    mirroring since P12 was never released).
  - `t3_entries_ambient_transpose` silently dropped a `(d+1)`-th index member and leaked `IndexError` for `d-1`: now A6.
  - the old optimizer call form with a nested-list or tuple index raised `AttributeError`: now runs.
  - Branch-only silent results also closed: `dense_entries(T, ())` returned `T`; `n_measurements` of a batch with
    `sample=None` was 1 (B0); the dense reference on a stacked frame returned a wrong shape (D1).
- **Agents.** About 11 implementer agents (designer, first builder, part-T implementers 2 and 3, part-A texts
  implementer, four part-A builders, closer, step-8 fixer) and 5 reviewers (decisions 95-115).

### K4: the frontend

- **Base and commits.** Planned on `2b4965ae` (library = K3's `13439805`). Side branch `k4-wip`: part A `b5be7453`
  (2026-12-03 04:22 CT), part T `6af185e5` (09:20), part R committed 16:15. Squashed as **`614676f9` "K4: the
  frontend takes one form per layer; PackedVectors"** (2026-12-03 16:13; 37 files, +3,069 / -538); records `d46c3c47`;
  **CI green** `a243214c` (16:45). Started with the reviewer's prenotes 2026-12-02 08:20; paused 09:45 to 22:43 CT at
  the maintainer's request (decision 119). Wall time about 32 h, about 19 h of it active.
- **Design phase (2026-12-02).** Rev 0 prototype: 117 red nodes, 10 module doctests, no page or example red; old call
  form on a uniform start gives the same fitted tensor to 10 digits (`K4_DESIGN_NOTE.md` §0, §2). Review r1 NOT YET on
  F1 (blocking: the translation dropped released call forms with an already packed sample) and F2-F7, F14. Rounds 2
  (new reviewer, NOT YET on S1 `pack()` reaching a raw `IndexError`, S2 `allclose` not traceable) and 3 (SIGN OFF,
  23:08 CT, rev 4; decision 124). During the design a measured drift of `adam` on manifold geometries against 2026.5.0
  was bisected (`ADAM_MANIFOLD_INVESTIGATION.md`, outside my set): 2026.5.0 itself is unstable under rounding there;
  no repair (decisions 122, 123, 125).
- **Part A (additive), 2026-12-02/03.** Steps A1-A5. 9 files (+918 / -59) and new `tests/test_packed_frontend.py`.
  Added `PackedVectors` (exported at top level), the frontend `t3toolbox.fitting.LeastSquaresBatch`,
  `backend/fitting._read_kind_and_order`, structural `__repr__` on both batches, `prepare_batch(batch, x, who, what,
  check)`, interim `_accept_packed` (uniform methods accepted a `PackedVectors` beside the old forms),
  `backend/common._rebuilt` (A5). Floor finding: every `jax.vmap` over a `PackedVectors` failed on jax 0.4.30 (jax
  rebuilds pytrees from `object()` placeholders); fixed by `_rebuilt` (decisions 127-129). Suite after review 1,971
  passed, 92,043 subtests; 33/33 mutants. **Review:** one round, NOT YET on two should-fix (the rebuild rule was broad
  and handed back malformed objects; no test pinned the check at entry); fixed as A5, the orchestrator read the diff in
  place of a round 2 (decisions 131, 132).
- **Part T (tests), 2026-12-03.** 15 step scripts, 18 test files (+243 / -122). Of the 117 red nodes: 105 converted,
  1 in part, 10 left for part R, 1 part A's; plus the one masked node (F14). Harness `tests/_fits.py` gained
  `frontend_batch(batch, x)`. Suite 1,971 passed, 92,043 subtests, 0 nodes differ from part A's run; shim of part R's
  refusals red exactly on the left list. **Review:** one round, SIGN OFF, four minors (unseeded test; padded-width fit
  not covered; junk-in-padding pinned only by class tests).
- **Part R (refusals and removals), 2026-12-03.** Steps R1-R8. 20 files (+1,472 / -512). Translation builds the frontend
  batch and packs at `x0.N` (rows T1-T4); `prepare_batch` final (E1-E5), `_is_packed` deleted; uniform methods take
  `PackedVectors` only (`_require_packed`, `_require_index_array`, `_require_no_edge`); `_accept_packed`,
  `_check_sample`, `tucker_tensor_train._as_index` deleted; `LocalModel.batch/residual/jacobian`; adam warning
  "ill-advised and unsupported"; O5 (ragged layer names `.unpack()` of a `PackedVectors`, touching `packing` and the
  engine, C4); page passage "On the uniform layer". Final suite 1,991 passed, 5 skipped, 1 xfailed, 92,294 subtests;
  slow tier 52 passed, 13,076 subtests; 29/29 mutants. **Review:** round 1 incomplete (reviewer 5 out of context, suite
  at 40 %); round 2 (reviewer 6) NOT YET on one missing test row (validation batch's type before its kind); fixed as R8;
  the orchestrator ran the slow tier and the floor (decisions 137-140).
- **Released bugs found and closed in K4:**
  - G1: a packed array built for other mode sizes at the same `N` was accepted silently by every uniform probe, apply,
    transpose and tangent map (decision 116; review r1's "8 silent -> refused" rows). Now U4 (mode sizes compared).
  - `ux.entries((True, 0, 1))` read the bool as 1: now refused by its container (I1).
  - `x.probe_corewise_transpose(ww, c=pv)` raised a raw `'PackedVectors' object is not subscriptable`: now names `.unpack()`.
  - A sample packed wider than `x0.N` in the old call form: engine broadcast error in 2026.5.0, now T1's words.
  - `probe_derivatives` with packed `ww` and ragged `pp` ran in 2026.5.0, was refused on the branch, runs again (P-2).
- **Agents.** About 10 implementer agents (designer; part A builder; part A closer; A5 fixer who also applied part T;
  part T implementer; part R builder; part R closer; R8 fixer; the adam investigator) and 6 reviewers.

---

## 3. The design as it stands (after K4)

### 3.1 The exception rule and the order of checks

- **A wrong container is a `TypeError`; a wrong count, shape, size or dtype is a `ValueError`** (decision 85(c);
  `k4/prose_edits.md` preamble). Test regexes match the words before the first `;`.
- **On every path that reads an index: the container, then the count, then the members (dtype, then shape, member by
  member), then the range (numpy only)** (decision 100; `K3_DESIGN_NOTE.md` §3.13). An empty index is a `ValueError`
  everywhere.

### 3.2 The ragged layer: what it accepts and refuses

- **Per-mode objects** (probe/apply `ww`, probe `y`, probe full weight, probe `c`, held per-mode variables): a tuple or a
  list of `d` arrays, one per mode. One array of any rank is a `TypeError` naming
  `packing.unpack_vectors(packed, mode_sizes)`; a `PackedVectors` gets "got a PackedVectors (its .unpack() is the
  ragged form)" (O5, written by `packing._ragged_refusal_end`, which recognises the class by its type's name; the
  backend imports nothing of the frontend). A list and a tuple are read alike.
- **The entries index is a tuple or a list of `d` integer arrays, all of one shape `W` exactly (not broadcast)**:
  numpy's own multi-index, so `x.entries(idx)` and `x.to_dense()[idx]` take the same object (for an unstacked `x`;
  a stacked result is `W + C`). A member may be an array, a Python integer or a (nested) list of integers. Exact type,
  written out wherever an index is annotated: `typ.Sequence[typ.Union[NDArray, numbers.Integral, typ.Sequence]]`
  (`K3_DESIGN_NOTE.md` §3.1, D25; the maintainer chose this long form, decision 109).
  - One `(d,)+W` array is refused with `TypeError` naming `tuple(index)` (rows C3, E1, A1).
  - **The member reader** `packing._require_index_members(index, prefix)` (with `_index_member`) is the one statement
    of the member rule on the backend: it converts a non-array member with the array module of its leaves (jax for
    traced leaves, so lists of tracers work under `jit`), refuses no member (R0), a dtype that is not integer or is
    bool (R1), members of two shapes (R2), a member numpy cannot read (R3), and **returns the members as arrays**; every
    caller uses the return (D23). Callers: the engine's ragged entry, `index_to_one_hot`, `dense_entries`,
    `t3_entries_ambient_transpose`, `check_index`, `pack_index`, the batch's `_W` and `take`.
  - **Caveat (decision 112):** a member's dtype is numpy's reading of it, so a list mixing bools and integers
    (`[True, 0]`) reads as integers and passes, as in 2026.5.0.
  - The dense reference (`backend/sampling_definitions.py`, the test oracle) states the same rule **in its own lines**
    (rows D2, D2b, D3): it may import nothing of the library but the `dense_*` functions (pinned by a test), which keeps
    its errors uncorrelated with the engine's. It refuses a stacked frame (D1) and a packed sample (A2, A7, A8).
- **The 18 ragged faces** (`t3_{probe,apply,entries}`, their `_corewise_{tangent,transpose,hessian}`, `tv_*` and
  `tv_*_transpose`) call `sampling_variables._require_layout(frame, 'ragged', name, twin)` first: given a uniform point
  or frame they raise `TypeError` naming the twin (row L1). Each face's docstring `See Also` names its twin (a test
  derives the twin as `'u' + face` from the two uniform modules' `__all__`).
- **Functions with no object** (the three ambient transposes, `dense_probe`, `dense_apply`, `dense_entries`,
  `index_to_one_hot`): ragged only, no twin; refuse one array for per-mode arguments (A1-A3). `dense_entries(T, index)`
  is `T[(Ellipsis,) + tuple(index)]` moved to `W + C`, its count `1 <= d <= T.ndim` (A5; `T`'s leading axes are `C`).
- **The engine's ragged entry**: `sampling_variables._require_ragged_engine_sample(kind, sample, d)` (container E1/E2,
  index count E3) runs before anything reads a shape; the index is then read by the member reader and **kept as a tuple
  through the per-site loop, never stacked** (D2). On a ragged frame the container of a probe `y`, full weight and every
  held per-mode variable (the `c` of a transpose, the `r` of a Hessian) is read on entry (E4, E5; K4's C4). The same
  helper is called by `LeastSquaresOracle.query` for its own block sums, so one batch is refused alike by `'f'` and
  `'y_block_sumsq'` (decision 111).
- **The checkers live in `backend/packing.py`** (`check_vectors`, `check_index`, `check_*_data`,
  `check_*_full_weight`). The old `jets` checkers are deleted. The checkers are called by the frontend and by exactly one
  backend function, `LeastSquaresBatch.check`, itself a checker (D12). `check_vectors` reads the form before `shape`.
- **`index_to_one_hot(index, shape)`** takes the tuple and returns `d` one-hot arrays (`W + (N_i,)`), member by member.

### 3.3 The backend batch (`t3toolbox.backend.fitting.LeastSquaresBatch`)

- One class for both forms; **its form is read from its container** (the plan's §1.1): a tuple/list sample is ragged,
  one array is packed. Fields `sample`, `y`, `full_weight` carry exact union types (D9). `check` is three-way on the kind
  over `packing`'s checkers; `_W`, `_w_axes`, `take` read a ragged index (tuple) and a packed one (array); **`take`
  returns a drawn ragged index as a tuple** (D3; a probe sample's list stays a list); a sample of neither form is a
  `TypeError` (B0). Structural `__repr__` naming its module (K4 D8). The kind and order are read by
  `_read_kind_and_order(kind, order, who)`, shared with the frontend batch (K4 D7).
- `uniform_fitting.pack_batch` packs a ragged entries index with `packing.pack_index`; a packed one is kept.

### 3.4 `PackedVectors` (`t3toolbox.uniform_tucker_tensor_train.PackedVectors`, also `t3toolbox.PackedVectors`)

- **The mathematics** (`K4_DESIGN_NOTE.md` §3.1): a per-mode object is an element of `⊕_i (lead ⊗ ℝ^{N_i})`; the packed
  array is its image under the zero-padding embedding into `ℝ^d ⊗ lead ⊗ ℝ^N`, injective but not surjective, whose left
  inverse needs the `N_i`. So the pair `(array, mode_sizes)` is the faithful object; the padding is a complement on which
  every uniform function is constant. Hence `mode_sizes` is part of the value (compared wherever data meet a tensor),
  the padding is not (never validated on input, zero on output), and **the class has no arithmetic**.
- **Surface:** frozen dataclass `PackedVectors(array, mode_sizes)`; `array` shape `(d,) + lead + (N,)`, a jax pytree
  leaf; `mode_sizes` a tuple of Python ints, static `aux_data` (so two objects of the same sizes and shapes share one jit
  compilation key; the comparison of sizes works under `jit`). `PackedVectors.pack(vectors, N=None, order=())` (widths
  read from the members `pack_vectors` accepted; `order` matters only for jets of differing sizes by mode);
  `unpack()` (numpy views); read-only `d`, `N` (decision 117, the maintainer); `allclose(other, rtol, atol)`: real
  parts only, norm-relative, **a 0-d boolean computed with `xnp`, traceable under `jit`**, one verdict for the whole
  object, raises on different mode sizes; `corewise_equal(other)`: a Python `bool`, bitwise, padding included; `==` and
  `hash` refused (`common.ExplicitEquality`); structural `__repr__`.
- **Validation** (rows P1-P7): `mode_sizes` a tuple/list of non-bool integers; `array` read by its structure (has
  `shape`, `ndim`, `dtype`, is not a tuple/list: numpy, jax, tracers and `jax.ShapeDtypeStruct` pass), `ndim >= 2`,
  `d >= 1`, `len(mode_sizes) == d`, `0 <= N_i <= N`. Dtype and padding not validated.
- **Rebuilds under jax:** both pytree classes unflatten through `backend/common._rebuilt`: built unchecked only when
  every leaf is one of jax's structural placeholders (a bare `object()`, jax 0.4.30's `vmap`; or jax's class named
  `PytreeLeaf`, recognised by name and module, current jax's `in_axes` error path); every other rebuild is validated
  (narrow rule, decision 131).
- **`vmap`:** `in_axes=1` for the whole object maps the sample axis; a per-leaf `in_axes` is refused (P1); mapping the
  mode axis is unsupported and **not always refused** (when `W == d` the tracer passes validation).
- **Padding promise until K5:** "Its padding may hold any finite value; it does not reach a real entry" (F3); `inf` and
  `nan` are K5's. Every `PackedVectors` the library returns has zero padding.

### 3.5 The uniform frontend

- Every uniform sampling method (12 on `UniformTuckerTensorTrain`, 6 on `UT3Tangent`) and
  `UniformTuckerTensorTrain.unscale_coordinates` take **a `PackedVectors` wherever a per-mode object is due** (`ww`,
  probe `c`, `scales`), checked by `_require_packed`: a ragged sequence is U1 ("pack it once with
  `PackedVectors.pack(ww, N=6)`"), a bare array U2 ("wrap ... `PackedVectors(array, (4, 5, 6))`"), other mode sizes U4,
  other `N` U5 (`ValueError`s), scales of `ndim != 2` U6. They pass `.array` to the backend twin and wrap a probe-type
  result as `PackedVectors(result, self.shape)`.
- **The entries index on the uniform layer is one bare integer array `(d,)+W`** (`_require_index_array`): a tuple or
  list is I1, naming `t3toolbox.backend.packing.pack_index` (decision 120, "Backend packing function"; the page shows
  `np.stack` beside it). An array of dtype bool is the engine's `ValueError` (R1u). So `(True, 0, 1)` is refused by
  its container at the frontend.
- Objects with no edge (apply's and entries' `c`, `y`, weights) are bare arrays; a `PackedVectors` there is U7
  (`_require_no_edge`).
- `N` is compared twice, at the frontend (names the fix) and in the engine (the backend user's check) (D2).
- `_check_sample`, `_as_index`, `_accept_packed` are gone. `UT3Tangent.unit(index)` is a mode index, untouched.

### 3.6 The frontend batch (`t3toolbox.fitting.LeastSquaresBatch`, also `t3toolbox.LeastSquaresBatch`)

- **Why the frontend has its own class** (`K4_DESIGN_NOTE.md` §3.5, "the maintainer's design F and §14.1" of the
  plan): its packed per-mode members are `PackedVectors`, so a packed batch carries its mode sizes (the backend batch
  holds bare arrays, which have lost them); a frontend user can build, pack, draw from and fit with a batch using only
  top-level names (a test reads its own source for the word `backend`); entries check the batch's type and form; its
  messages and `repr` name the frontend class. Two classes share the name; both `repr`s and every message name the
  module.
- Fields are the backend's, in the same order. Validated at construction (B0-B13): per-mode members a tuple, list or
  `PackedVectors`; the index a tuple, list or one array; members of one form (B4); packed members agreeing in mode sizes
  and `N` (B5, B6).
- Methods: `data` (property, the backend batch with each `PackedVectors` as its `.array`, rebuilt on each read);
  `pack(N=None)` (`N` defaults to the largest ragged width; a packed batch refused B7); `unpack()` (the inverse, no
  argument; a ragged batch refused B7u, by G3; decision 120); either on a batch with no per-mode member is B7n;
  `take(indices)`; `data_metric(r)` (a packed probe batch takes and returns `PackedVectors`, its padding selected to
  zero, D17); `check(shape, stack_shape)` (on a packed batch: mode sizes against `shape`, then the backend `check` on
  the members unpacked, "one verdict for a batch and its packed form", D5); `n_measurements`; pytree (kind and order
  static).
- **Where a batch enters** (`fitting.prepare_batch(batch, x, who, what, check=True)`, used by `local_model`, the four
  optimizers, `newton_cg`'s validation batch and each draw): a backend batch (subclasses included) is E1; a batch of a
  user's own type passes unread, its own `check` called (D14, Oracle protocol O-29); a packed batch on a ragged point
  E5 (names `batch.unpack()`); a ragged batch on a uniform point E2; other mode sizes or `N` E3, E4; then the whole
  `check`. Returns `.data`. Type is read before kind and order (R-D6). `_is_packed` is gone.
- **`LocalModel`**: `batch` is the frontend batch; `residual` and `jacobian(p)` are `PackedVectors` for the probe kind on
  a uniform frame, arrays otherwise.

### 3.7 Where a uniform object is refused, and the reverse

- On the ragged backend: the 18 faces (L1). On the ragged frontend: a `TuckerTensorTrain` holds tuples by construction;
  its methods refuse a `PackedVectors` or one array as a per-mode argument (O5 words or `unpack_vectors` words).
- On the uniform frontend: a ragged sequence (U1), a bare packed array (U2), a tuple index (I1), a ragged batch (E2), a
  backend batch (E1).
- Still accepting both forms (K5's, not done in K3/K4): the uniform backend twins (`ut3_sampling`, `utv_sampling`),
  which mirror the form given.

### 3.8 The 2026.5.0 call form (the translation, until P17)

Old index `tuple(index)`; builds the frontend batch; on a uniform start packs it (and the validation batch and each old
draw) at `x0.N`; an old packed sample of width `x0.N` is unpacked with `x0.shape` (F1); another width is T1; a packed
sample on a ragged start T2; a `PackedVectors` given to the old form T3/T4 (refused, not accepted: "the old form is
kept, not widened", D15). The old form's batch is checked before packing (R6) and again at entry.

### 3.9 `adam` on a manifold geometry

Allowed, with a `RuntimeWarning` that it is "ill-advised and unsupported", the reason in the mathematics (the frame's
gauge, chosen by rounding at repeated singular values, enters adam's elementwise moments); no number pinned against
2026.5.0 (decisions 123, 125; D18).

---

## 4. Decisions

Routine entries grouped: wording of individual refusal messages (K3 prose §0 rows; K4 prose §0 rows), signature column
layouts, line re-wraps (decision 126's rule), test file placement (one new file per slice, K3 D-110(a), K4 D11), and
which part converts which test are not listed row by row.

| source | decision | who | how firm | purpose / limit | still in force? |
|---|---|---|---|---|---|
| K3 note D2 | The engine keeps a ragged index as a tuple of members, never stacked. | agent (designer) | not recorded | no `(d,)+W` array on the ragged layer | yes. **REVISIT** (b): it removed the shape guarantee one array gave, forcing B1's member reader on every path (5+ call sites plus the reference's own copy) |
| K3 note D13, D23; decision 96 | One member reader (`_require_index_members`) on every backend path; it returns the members. | agent; orchestrator ruled | firm (ruled) | one statement of the rule; no double conversion | yes |
| K3 note §2.4, D13 | The dense reference restates the member rule in its own code. | agent (from a pinned test) | not recorded | the oracle stays independent of the library | yes |
| decision 95(a), (c); K3 D17 | Engine and reference refuse a bool member; reference refuses a stacked frame. | orchestrator | firm | no silent wrong shape | yes |
| decision 100; K3 D18 | Count before members everywhere; empty index a `ValueError`; ambient transpose counts against `len(shape)`. | orchestrator, on reviewer 2's F1, F2 | firm | no leaked `IndexError`, no dropped member | yes |
| K3 note O5 (ruled r1) | `x.entries(np.array([9,4,7]))` (released) refused, naming `tuple(index)`. | orchestrator on agent's recommendation | firm | reading a 1-d array as one point is a guess by shape | yes; P19 must record it |
| K3 note O1 | Messages say `vectors[i]` (the checker's parameter) where the user wrote `ww`. | orchestrator | firm | message names the raising function's parameter | yes |
| K3 D12 | `packing`'s checkers are called by one backend function, `LeastSquaresBatch.check`. | agent | not recorded | the old `jets` arrangement carried over | yes |
| K3 D20 / S6 (decision 103) | `Raises` on six forward methods and three ambient transposes; twelve corewise methods point to them; each face's `See Also` names its twin. | orchestrator ruled S6 | firm | avoid twelve copies drifting | yes |
| decision 103(b) / K3 D25; decision 109 | One exact long type for the ragged index everywhere. | **Nick, his own words** (2026-12-01 23:55 CT): "Long is fine. Let's make sure we have examples that illustrate all the main ways of asking for entries." | firm | Claude had recommended the short one | yes |
| decision 109 | The examples of every main way of asking for entries, as doctests, in one page passage. | Nick, his own words (as above) | firm | teaching | yes (ragged in K3, uniform in K4) |
| decision 98; K3 §7.1 | Part T (tests on unchanged library) before part A. | orchestrator, on the builder's proposal | firm | strongest evidence: same tests green on old library | done; premise false under `jit` (corrected) |
| decision 103(a) / K3 D24 | The uniform engine refuses a non-integer or bool packed index (R1u). | orchestrator | firm | close the silent wrong answer D5 opened | yes; does not catch a mixed-bool sequence (decision 106) |
| decision 106 | R1u not widened for a mixed-bool sequence; K4/K5 close it by construction. | orchestrator | firm | no leaf scan | K4 closed it at the frontend; backend twins K5 |
| decision 107 | A held variable's refusal states the count it really has; `unpack_vectors` named only for per-mode objects. | orchestrator | firm | true words | superseded in part by K4 C4 (container read on entry) |
| decision 110(a) | New tests in one file (`tests/test_ragged_sequences.py`). | orchestrator, accepting the builder | firm | one table in one place | yes |
| decision 111 | One private check of the sample shared by the engine and the oracle's own sums. | orchestrator | firm | one rule, one message | yes |
| decision 112 | Ragged `[True, 0]` member stays numpy's reading; no leaf scan; documented; on P19's list. | orchestrator, on reviewer 5 | firm | cost of a leaf scan | yes; closed by no slice |
| decision 114(a), (b) | Refusal rows explicit by numpy version (<1.24); page does not show how numpy reads a list. | orchestrator, on reviewer 5 | firm | floor numpy 1.22 differs | yes |
| part T handover §4.2; decision 111 | Probe/apply samples in tests turned from list to tuple where a generic call wraps every kind; over-120-column test lines left. | agent; orchestrator | firm | no meaning lost | yes |
| decision 117 (O1, O2) | `PackedVectors` gets `d`, `N`, `allclose`, `corewise_equal`. | **Nick, his own words** (2026-12-02 09:30 CT): "Yes" | firm | library equality rule | yes |
| decision 124 / K4 S2 | `allclose` returns a 0-d boolean, traceable; `corewise_equal` a Python `bool`. | orchestrator | firm | as `UniformTuckerTensorTrain` | yes |
| decision 120 / K4 D3, O3 | Uniform entries refusal names `t3toolbox.backend.packing.pack_index`; the plan's "a uniform fit names no backend module" read as about fits only. | **Nick, his own words**: "Backend packing function" | firm | notes §3c rules out a frontend packing function | yes. **REVISIT** (a): conflicts with the plan's stated test; reconciled by narrowing the test's meaning |
| decision 120 / K4 O9 | Frontend batch gets a public `unpack()`. | Nick: "I lean towards adding a public unpack. But I could be convinced otherwise", then "Ok sounds good. Agree to add it." | firm | refusal of a packed batch names one fix; round-trip law | yes |
| decision 118(a) / K4 F1, D15 | Translation unpacks an old packed sample of width `x0.N`; another width refused (T1). | orchestrator | firm | keep released forms, do not widen | until P17 |
| decision 118(b) / K4 F3 | Texts promise finite junk in padding only, until K5. | orchestrator | firm | `inf`/`nan` give non-finite results until K5's masking | until K5 |
| K4 D2 | `N` compared at the frontend and in the engine. | agent | not recorded | frontend names the fix; engine is the backend user's | yes |
| K4 D4 | Backend refusals inside `PackedVectors.pack` and the batch's `pack` re-raised with the method's prefix (string rewrite, `from e`, guarded). | agent | not recorded | user never called the backend function | yes. **REVISIT** (b): message rewriting by prefix replacement is fragile machinery for wording |
| K4 D5 | `check` on a packed batch unpacks and runs the backend check. | agent | not recorded | one verdict for both forms | yes |
| K4 D14 | A user's own batch type keeps its own `check` at entry. | agent (Oracle protocol O-29) | not recorded | today's behaviour | yes |
| K4 D16 / decision 118(e) | `PackedVectors` validates on jax rebuilds (uniform T3 precedent), reading `array` by structure. | orchestrator | firm | `eval_shape` must work | yes, via `_rebuilt` |
| decisions 127, 131 | `_rebuilt` (narrow rule: only `object()` or a class named `PytreeLeaf` skips validation), in `backend/common.py`. | orchestrator | firm | floor `vmap` and malformed `tree_map` | yes. **REVISIT** (a)(b): Nick ruled `vmap` on old jax "not worth bending over backwards to support" (decision 128), yet the arc built name-sniffing of a private jax class and tests that probe jax internals |
| decision 128 | Library's old pytree classes not repaired for `vmap` on jax 0.4.30; P19 sentence in `batching_and_stacking.md` §7. | **Nick, his own words** (2026-12-03 01:25 CT): "Restricting ragged vmap to newer jax is fine. ... Vmap is nice-to-have if it works, but not worth bending over backwards to support." | firm | | yes; P19 sentence not yet written (checked) |
| decision 129 | The repair of the old classes goes on Part 3's list. | Nick, his own words (01:30 CT): "Please make a note of this in the list of things to consider for Part 3." | firm | | yes (Part 3) |
| decision 125 / K4 D18 | adam on a manifold: allowed, warned "ill-advised and unsupported", no figure. | **Nick, his own words** (2026-12-02 23:10 CT): "...I recommend we allow the user to use adam on the manifold if they want to ... but warn them that it is ill-advised and un-supported." | firm | | yes |
| decision 123 | adam drift vs 2026.5.0 is not an error; no adam-on-manifold pin; Riemannian adam is new design work. | orchestrator ("Judged by Claude, for the maintainer's confirmation"); Nick's 125 followed | tentative then confirmed in substance | | yes |
| decision 124 / K4 §7.1 | Three parts A (additive), T, R. | orchestrator on agent | firm | part T impossible on old library | done |
| K4 D10, R-D7 | `LocalModel` wraps only a library probe batch on a uniform frame; no padding selection (dead code). | agent | not recorded | | yes |
| R-D4 | A test whose subject was a removed path is replaced, not converted. | agent | not recorded | | yes |
| R-D6 | Draws and validation batch read type before kind. | agent (found by a new row) | firm after review 2's test | design's D9 order | yes |
| decision 133, 134 (O5, C3, C4) | O5 built in part R (ragged refusals name `.unpack()`), touching `packing` and the engine (held per-mode variables' container read on entry); translation refuses a `PackedVectors`. | orchestrator (overruled the builder's "not in any list") | firm | | yes. **REVISIT** (c): departs from K4's own scope "nothing in the backend (K5's)" |
| decision 134 | No-edge `PackedVectors` on ragged apply/entries `c` and raw-backend refusals left to K5 or K6. | orchestrator | firm | | open (§5) |
| K4 note §7.3, part A/R handovers §5 | `typ.Union[LeastSquaresBatch, object]` and new refusal-reader `typ.Any`s left for the audit after K7. | agent; orchestrator | not recorded | | open (matcher arc) |

---

## 5. Open items

Schedule tags: P17 / P19 / K5 / K6 / after K7 (the `typ.Any` audit, i.e. the matcher arc) / Part 3 / unscheduled.
"Status" says what I could verify today; K5-K7 are outside my set, so "for K5" items may since be closed.

### 5.1 Left by K3 and K4 to later K slices

1. **No-edge `PackedVectors` on the ragged layer (C5, decision 134; `K4_partR_HANDOVER.md` §6).** `x.apply_corewise_
   transpose(ww, pv)` raises the engine's `ValueError: ... the held Jp has shape (); expected (7,)`;
   `x.apply_ambient_transpose(ww, pv)` numpy's `cannot reshape array of size 1 into shape (7,1,1)`; the entries
   transposes, apply/entries Hessians, `T3Tangent.apply_transpose`, `entries_transpose` reach the same reader (not
   measured one by one). Fix: a refusal naming `.array`/no edge, as U7. **K5 or K6.**
2. **Old call form's entries index given as a `PackedVectors`**: `TypeError: 'PackedVectors' object is not iterable` from
   `tuple(index)` in `_old_fit`. **K5/K6** (or moot at P17).
3. **Raw-backend refusals that do not name `.unpack()` or what was given**: the backend batch's `_W` given a
   `PackedVectors` sample; `jets.prepare_probe_derivative_data` / `prepare_apply_derivative_data` probe data and the
   probe metric's `r` ("a single array ... is refused" without saying what was given). **K5 or K6.**
4. **The uniform backend twins still take both forms and mirror** (`ut3_sampling`, `utv_sampling`: the `Vectors` alias,
   "MIRRORS ww", "; or packed" in signatures; text scan: 27 EITHER, 7 MIRROR, 3 AUTOPACK lines in `t3toolbox/backend/`).
   Including `ut3_entries(ux.data, (True, 0, 1))` reading the bool as 1 (decision 106). **K5.**
5. **`inf`/`nan` in packed padding** give non-finite results in 14 of 20 methods (engine masks by product); texts
   promise finite junk only; `ut3_unscale_coordinates` writes `nan` into core padding from `inf` scales. K5 writes the
   stronger promise with masking by selection. **K5.**
6. **`pack_batch`'s raw `IndexError` on a batch with no per-mode member** (backend; the frontend never reaches it). **K5.**
7. **The oracle's own sums still call `pack_if_ragged`** (identity after K4). **K5** (`k4/REVIEWER_PRENOTES.md` §2.3).
8. **O6: a backend function for a uniform frame's padded width** (decision 91's leftover). **K5.**
9. **O7: `check_coordinate_scales` raises `ValueError` for a wrong container** (`x.unscale_coordinates(pv)` on the
   ragged layer), against the exception rule. **K6.**
10. **K3 items assigned to K5** (`K3_DESIGN_NOTE.md` §3.2, §3.5, §3.7, §3.8; `K3_partA_HANDOVER.md` §6): the twins call
    `_require_layout(..., 'uniform', ...)`; the engine's container refusals that keep `ValueError` (`_check_form` for a
    variable of no index or a packed one; `_data_space_arrays`' count on the uniform layout; `_check_stacks`' packed
    `d` and `N` check; `_uniform_index`); `w_one_hot_step` replaced by one comparison (and its dual-form signature);
    `pack_sample` deleted; `_data_space_arrays` reading a packed probe object through `value[i]` (K1's leftover,
    decision 64); the engine's and steps' signatures. **K5** (status unknown here).

### 5.2 For P17

11. **The translation of the 2026.5.0 call form** (`_translate`, `_old_fit`, `_old_sample_ragged`, `_old_given`,
    `_old_draw`, rows T1-T4) and its `typ.Any`s; the old form's batch checked twice (before packing and at entry).
    **P17.**
12. **The two uniform examples' packing line**: `examples/fit_hilbert_uniform_newton_cg.py` and
    `fit_hilbert_uniform_probe_derivatives_newton_cg.py` still use the old call form. **P17.**

### 5.3 For P19 (upgrade notes and pages)

13. **Released behaviour changed by K3** (`K3_partA_HANDOVER.md` §7): `x.entries` given one `(d,)+W` array, and every
    ragged entries function, frontend ambient transpose, dense function and `index_to_one_hot` given one array: refused
    (`TypeError`, naming `tuple(index)`); a bool member (array of dtype bool, or `(True, 0, 1)`) refused on the ragged
    layer; a list mixing bools and integers still read as integers; the old optimizer call form also takes a tuple or
    nested-list index; a probe `y` or full weight as one mode-leading array on a ragged frame refused; a ragged face on
    a uniform point refused naming the twin. **P19.**
14. **Released behaviour changed by K4** (`K4_partR_HANDOVER.md` §7): uniform per-mode arguments are `PackedVectors`
    only (U1/U2 for a sequence or bare array, which ran in 2026.5.0), probe-type results are `PackedVectors`
    (`.unpack()` = the 2026.5.0 ragged result, `.array` its packed one); `ux.entries` with a tuple, list, nested list or
    `(True, 0, 1)` refused (I1), one array runs with the same numbers; the transposes' argument order and forms; adam on
    a manifold warns, iterates differ from 2026.5.0 by about 1e-3 after a few steps; old call form with a packed sample
    wider than `x0.N` refused with T1's words. **P19.**
15. **`docs/fitting_and_optimization.md`** still describes the old call form's entries index as a "`(d,)+W` integer
    grid" (now line 127, checked today); add the version note of `k3/prose_edits.md` §9(a). Its uniform narrative shows
    ragged batches handed to a uniform start through the old form. **P19.**
16. **`docs/entries_apply_probe.md` §4's table** gives the transposes' old argument orders (decision 110). **P19.**
17. **`docs/batching_and_stacking.md` §7**: say that `vmap` of the library's pytrees needs a newer jax than 0.4.30 and
    that the library's own stacks are the recommended way to batch (decision 128). Not written (checked). **P19.**
18. **`docs/glossary.md`'s "packed vectors" entry and `docs/uniform_equivalence_contract.md`'s section title
    "packedness mirror"** (true of the backend until K5). **P19** (after K5).
19. **About 80 short Sphinx references render unlinked** on the touched modules' pages (they predate K4; `docs/conf.py`
    has no `nitpicky`, so nothing warns), incl. `local_model()` on `LocalModel`'s page and `LeastSquaresBatch` on the
    backend `LeastSquaresOracle`'s page. **P19 or a docs pass.**
20. **P19's narrative pages generally** (decision 97: K3 and K4 changed only definitional lines). **P19.**

### 5.4 For the `typ.Any` audit (after K7, the matcher arc)

21. `typ.Union[LeastSquaresBatch, object]` in `fitting.prepare_batch` (argument and return) and `LocalModel.batch`:
    "`typ.Any` in all but name"; the alternative is a `Protocol` of what a batch must have (`K4_DESIGN_NOTE.md` §7.3).
22. `typ.Any`s written by K4: `fitting._member_form.value`, `uniform_tucker_tensor_train._given_where_packed.value`,
    `packing._ragged_refusal_end.value`, `optimizers._old_given.value`, `_old_sample_ragged` (sample, return); left:
    `_old_fit` (sample, data, weight), `_Setup` fields, `LocalModel.jacobian` return, `LocalModel.geometry`,
    `local_model`'s `regularizer` and `frame` (`K4_partR_HANDOVER.md` §5; `K4_partA_HANDOVER.md` §3).
23. `typ.Any`s left by K3 (`K3_partA_HANDOVER.md` §5; record `k3/records/any_table_partA.txt`, 12):
    `fitting._take_data_space.value` and return; `sampling_variables._data_space_arrays.value`;
    `sampling_variables(y=, full_weight=)` (`Optional[Any]`) and its return tuple; `uniform_fitting.pack_sample.sample`
    and return; `probing._require_per_mode.value`; `sampling_variables._check_form.value` / `expected`;
    `_read_setting.held_Jp`; also `_check_y.value`, `_check_full_weight.value` (K5 rewrites them). The dense reference is
    exempt from the audit.

### 5.5 Part 3, backlog, and unscheduled

24. **The library's other pytree classes fail `jax.vmap` on jax 0.4.30** (`jax.vmap(lambda y: y.norm())(x)` over a
    stacked `TuckerTensorTrain`: `AttributeError: 'object' object has no attribute 'shape'`), predating the arc; a repair
    could share `common._rebuilt`'s narrow rule. In `dev/HANDOFF.md`'s backlog (decision 129). **Part 3.**
25. **On jax 0.4.30 a wrong `in_axes` over a `PackedVectors` or packed batch** surfaces as `AttributeError` from
    `PackedVectors.__repr__` (jax prints the placeholder-built object); a placeholder-tolerant `__repr__` would fix it.
    Also: jax 0.4.30's `pjit` explain-cache-misses path rebuilds from a class named `Leaf`, which `_rebuilt` does not let
    through. "Left as found" (decision 132). **Unscheduled.**
26. **`vmap` over a `PackedVectors`' mode axis is unsupported and not always refused** (when `W == d`). Documented
    limitation. **Unscheduled.**
27. **`_rebuilt`'s one hole**: a `tree_map` that returns `object()` itself passes unchecked. Accepted. **Unscheduled.**
28. **A ragged index member list mixing bools and integers** (`[True, 0]`) is read as integers; closed by no slice
    (decision 112). Documented; P19 notes it. **Unscheduled** (by design).
29. **A Riemannian adam with transported moments** would be new design work; for the ledger of deferred items
    (decision 123). Also recorded there: no battery of P12a or P16 ran adam on a manifold geometry against the release.
    **Unscheduled.**
30. **`tests/test_dispatch.py` does not cover `PackedVectors` or the frontend batch under `jit`** (covered instead by
    `test_packed_frontend`'s jax tests); "part T's or R's call" (`K4_partA_HANDOVER.md` §7). Not recorded as done;
    `test_dispatch.py` was converted in part T but no new rows for these classes are named. **Unscheduled; status
    unknown.**
31. **Callers in the research repo** of the 18 ragged faces on uniform objects were not scanned (`K3_BUILD_NOTES.md` §5;
    T3Polynomial and `scripts/` were). **Unscheduled caveat.**
32. **Stale comment in two tests**: `tests/test_sampling_typed.py:180` and `tests/test_transposes_typed.py:209` say
    `s = np.stack(s)  # the uniform layer's index stays one (d,)+W array until K4, K5`. Part T's handover said "K4 or K5
    deletes the two lines when the uniform layer takes the tuple", but after K4 the uniform layer takes one array for
    good, so the lines are needed and only the comment is wrong. **Unscheduled.**
33. **Optional width sweep for tests**: 19 converted test lines exceed 120 columns (372 such lines in `tests/`); no rule
    sets a width for tests (decision 111). **Unscheduled; only if wanted.**

### 5.6 Items I checked and found resolved

- Unseeded `test_fitting::TestUniformLayerLocalModel::test_same_frame_guard` (decision 135): the function now seeds
  `np.random.default_rng(0)` (checked today). Appears resolved; when is unknown.
- Nested dead copy of `xi_gather_step` inside `H_readout_step` (`k3/REVIEWER_PRENOTES.md` §6): one definition left today.
- Stale "checkers of `jets`" texts in `sampling_variables.py` (`k3/REVIEWER2_PLAN.md` F4): none found today.
- K3 → K4 handoffs: `_as_index` removal, `_is_packed` removal, the uniform entries examples, `jit` of `ux.entries` on a
  list index (now refused by I1): all done in K4.
- The oracle's sums-only path accepting a packed index on a ragged frame (`K3_partT_REVIEW_r1.md` §6.2): decision 111.

---

## 6. Story material

- **Two readers, one blocking flaw.** In K3's design round, the reviewer and the first builder, reading independently,
  both found that keeping the index as a tuple (D2) silently broadcast members of two shapes; the fix (one member reader
  on every path) shaped the slice (decision 96).
- **Tests first, on the old library.** The builder proposed converting the tests before touching the library, so the
  same tests could be shown green on the unchanged code (decision 98). It worked, with one surprise: the premise
  ("today's library already takes a tuple index") failed under `jax.jit`, so eleven conversions moved to part A.
- **K4 could not repeat the trick** (its new call forms did not exist yet), so it invented an additive part A that
  accepted both forms, then converted tests, then removed the old forms (A, T, R).
- **Context exhaustion was the main hazard.** K3's first builder ran out before converting a test; part A took four
  builders in turn; K4's part A builder ran out; K4's fifth reviewer ran out with its suite at 40 %. Lesson recorded
  (decision 137): a reviewer starts its first long run before it reads. The work survived because every part was step
  scripts, reproducible by `remake.sh` from a commit.
- **Mistakes caught in the process's own tools:** a mutant runner that counted `FAILED` but not `SUBFAILED` reported 20
  of 24 false survivors (decision 114); the orchestrator started runs with `nohup` and ended its turn, leaving the arc
  idle 35 minutes until the maintainer asked (decision 140).
- **The adam surprise.** A reviewer measured adam on manifolds drifting 3e-4 to 8e-4 from 2026.5.0; a bisection of 35
  commits showed 2026.5.0 itself moved 3.5e-4 under a 1e-14 change of the data (decision 123).
- **The floor caught a real CI failure in advance**: `vmap` over the new classes failed on jax 0.4.30 only.
- **Error-message tables.** K3's refusal table (prose §0) has about 30 rows (C1-C3, E1-E5, R0-R3, R1u, L1, A1-A8,
  D1-D3, K1-K2, B0); its test pins 376 rows. K4's §0 started at 40 rows (P1-P7, K1-K5, U1-U6, I1-I3, B0-B13, E1-E5)
  and grew (U7, T1-T4, O5a-O5d, B7u, B7n); reviewers' tables ran 219 and 295 rows.
- **Size and time.** K3: 54 files, about 14 h wall, ~11 implementer agents and 5 reviewers. K4: 37 files, about 32 h
  wall with a 13 h pause (~19 h active), ~10 implementers and 6 reviewers. Red-node measurements beat the plan's
  guesses (215/220 and 117 against the plan's 135, measured before K0 by another method).
- **Quotations of the maintainer** (all from `K_ARC_DECISIONS.md`):
  - 2026-12-01 23:55 CT: "Long is fine. Let's make sure we have examples that illustrate all the main ways of asking
    for entries." (109)
  - 2026-12-02: "Backend packing function" (120); "I lean towards adding a public unpack. But I could be convinced
    otherwise" ... "Ok sounds good. Agree to add it." (120)
  - 2026-12-02 23:10 CT: "I don't think adam actually makes sense on the manifold because the entries of the
    representation have no meaning there." (125)
  - 2026-12-03 01:25 CT: "Vmap is nice-to-have if it works, but not worth bending over backwards to support." (128)

---

## 7. Doubts

- **The caller's example "a ragged input wider than its declared width silently truncated"** is not in my documents.
  The nearest K3/K4 findings are G1 (a packed array for other mode sizes at the same `N`, accepted silently; closed by
  K4), K3's `t3_apply_ambient_transpose(packed_ww, c)` returning factors of the padded width silently (fixed by K3's
  A2), and the ambient transpose dropping a `(d+1)`-th index member. Probably from another slice's documents.
- **K4's scope claim vs what it did**: the note's §1 says the backend, the engine and the twins change "nothing (K5's)",
  and §7.3 says K4 writes no `typ.Any`. Part R changed `backend/packing.py`, the engine (C4), `backend/optimizers.py`
  (adam sentence) and `backend/fitting.py`, and K4 wrote six `typ.Any`s. Recorded in the handovers, not corrected in the
  note.
- **Counts that differ between records**: K4 part A converted 6 nodes (build notes said 7); K3 part T's progress file
  says 4 UNIFORM-TUPLE records, the handover 2 after fixes; K4 part T's CALL-U converted count is 44 in the progress
  file, "43 and 1 in part" in the handover. Each explained in place; harmless.
- **Line references are stale**: `docs/fitting_and_optimization.md:125` is now line 127; most `file:line` citations in
  these notes are to `569baaa6` or `2b4965ae`.
- **The part T comment in the two typed tests** (§5, item 32) assumed the uniform layer would take a tuple index; the
  design that won says one array. Either the comment or my reading is out of date; the code reads as needing the lines.
- **Status of the items handed to K5 and K6** (§5.1) I could not check; K5 to K7 surveys should confirm.
- **`test_dispatch` coverage of the new classes** (§5, item 30): no document says it was decided.
- **Decision 123 "for the maintainer's confirmation"**: the maintainer's reply (125) addresses what to do, not the
  judgement itself; I count it as confirmed in substance.
