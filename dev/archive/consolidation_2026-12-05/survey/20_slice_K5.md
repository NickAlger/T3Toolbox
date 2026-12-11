# Survey 20: slice K5 of the packing arc (the uniform backend takes packed input only)

Surveyor: Claude, 2026-12-05. Scope: every `K5_*` file in `dev/graded_messages/implementation/`, and the folder
`dev/graded_messages/implementation/k5/`. Paths below are relative to `dev/graded_messages/implementation/` unless they
start with `dev/`, `docs/`, `t3toolbox/` or `tests/`. Decision numbers ("decision 143") are entries of
`K_ARC_DECISIONS.md` (another agent's file; I read entries 141 to 159 only, for dates and who decided).

**Vocabulary used throughout** (the refactor's private terms, defined once):

- **ragged / packed form.** A per-mode object (one array per tensor mode, of different widths `N_i`) is *ragged* when
  given as a tuple or list of `d` arrays, *packed* when given as one array with the mode axis first and every mode
  zero-padded to a common width `N` (the frame's *padded width*). "The container is the form."
- **uniform layer.** Objects stored as padded supercores plus host-numpy boolean masks (for jax vectorization); the
  *ragged layer* stores tuples of cores.
- **the engine.** `t3toolbox/backend/sampling_variables.py::sampling_variables`, the one function that computes every
  sampling quantity (probe / apply / entries, derivatives, transposes, Hessians, the data-space sums).
- **the twins.** The 19 public uniform-layer wrappers of the engine: 13 in `backend/ut3_sampling.py` (12 + `ut3_full_sum`)
  and 6 in `backend/utv_sampling.py`. Each has a ragged twin (`probing.t3_probe`, `apply.tv_apply`, ...).
- **stores.** The supercores of a uniform frame, `D, U, L, R` (down, up, left, right); of a corewise point, `B, G`.
- **direction, `Vc`.** Tangent inputs: `V, H` (variations), `D_dot, L_dot` (core directions), `Vc` (Tucker centers).
- **held variable.** An intermediate the caller passes in (`held=`), e.g. the `c` of a transpose held as `Jp`.
- **the `'w'` echo.** The engine's output `'w'` for probe and apply: the sample itself, returned (not computed).
- **junk.** Whatever sits in the padded slots of an input. *Finite junk* vs *hostile junk* (`+inf`, `-inf`, `nan`).
- **masking by multiplication** (`x * mask`) vs **masking by selection** (`where(mask, x, 0)`): see §3.1.
- **canonical output.** An output whose padding is exactly `0`.
- **data-space steps.** The steps of the engine that act on the data side (`r`, `f`, `w_tilde`, `r_block_sumsq`,
  `Jp_norm_sq`, the entries one-hot `w`).
- **shape reads.** The engine's reading of sizes (`_read_setting`, `_read_K`, `_check_stacks`).
- **the program-size gate.** A test that the compiled and traced program does not grow with `d` (§3.6).
- **the junk matrix.** A run of many engine cases with junk written into every padded slot of every input.
- **the battery.** A save-and-compare script of every engine output on clean inputs, tree against tree.
- **parts T, S, R.** K5 was built in three parts: T (tests converted on the unchanged library), S (selection and single
  operations), R (refusals, deletions, texts).
- **builder / closer.** A part's first implementer agent / a second agent that finished and re-proved it.
- **G1, G2, G3.** Principles of the packing plan (`dev/graded_messages/PACKING_REFACTOR.md`, another agent's), as K5's
  documents use them: G1, mode sizes are checked where they are known (a bare packed array carries none; the frontend's
  `PackedVectors` does); G2, a function that holds the masks gives canonical output, echoes of inputs included; G3, one
  mathematical operation per function, one return type.
- **the floor.** The oldest supported environment, `tttt` (Python 3.9, numpy 1.22.4, jax 0.4.30).

---

## 1. Inventory

| path | what it is | dates | status | disposition |
|---|---|---|---|---|
| `K5_DESIGN_NOTE.md` | K5's design (rev 1): masking by selection, refusals, gate, tests, parts, decisions D1-D15 | 2026-12-03 | RECORD (its §3, §8 are the current design, see §3 here) | FOLD |
| `K5_DESIGN_REVIEW_r1.md` | Design review round 1: NOT YET, F1-F9, junk matrix on prototype | 2026-12-03 | RECORD | ARCHIVE |
| `K5_DESIGN_RESPONSE_r1.md` | Implementer's answers to F1-F9, with orchestrator rulings | 2026-12-03 | RECORD | ARCHIVE |
| `K5_DESIGN_REVIEW_r2.md` | Design review round 2: SIGN OFF; what each build review checks first | 2026-12-03 | RECORD | ARCHIVE |
| `K5_partT_HANDOVER.md` | Part T: 22 test files converted on unchanged library; 21 nodes left | 2026-12-03 | RECORD | ARCHIVE |
| `K5_partT_REVIEW_r1.md` | Part T review: SIGN OFF, values witness, mutants, two minors | 2026-12-03 | RECORD | ARCHIVE |
| `K5_partS_BUILD_NOTES.md` | Part S builder's seams S-1..S-4, F-S1/F-S2; closer's C-1..C-3 | 2026-12-03/04 | RECORD | ARCHIVE |
| `K5_partS_HANDOVER.md` | Part S: selection, single operations, new tests, evidence, items for R and P19 | 2026-12-04 | RECORD (holds a P19 item still open) | FOLD |
| `K5_partS_REVIEW_r1.md` | Part S review: SIGN OFF, dual-engine witness, five minors | 2026-12-04 | RECORD | ARCHIVE |
| `K5_partR_PREREAD.md` | Third reviewer's static first read of part R; the stores finding | 2026-12-04 | RECORD | ARCHIVE |
| `K5_partR_BUILD_NOTES.md` | Part R builder's R-1..R-10; closer's C-R1..C-R4, store trace | 2026-12-03/04 | RECORD | ARCHIVE |
| `K5_partR_HANDOVER.md` | Part R: refusals, deletions, texts; evidence; items for K6, K7, P17, P19; `typ.Any` table | 2026-12-04 | RECORD (§6-§8 hold open items) | FOLD |
| `K5_partR_REVIEW_r1.md` | Part R review: SIGN OFF, 150-row refusal table, seven minors | 2026-12-04 | RECORD | ARCHIVE |
| `K5_partR_FIX_r1.md` | Step R10: four review minors fixed (annotations, columns, test rows) | 2026-12-04 | RECORD | ARCHIVE |
| `K5_partR_REVIEW_r2.md` | Short second look at R10: SIGN OFF | 2026-12-04 | RECORD | ARCHIVE |
| `k5/partT_progress.md` | Part T file-by-file table and node accounting | 2026-12-03 | RECORD | ARCHIVE |
| `k5/partS_progress.md` | Part S step table, closer's jobs 1-2 | 2026-12-03/04 | RECORD | ARCHIVE |
| `k5/partR_progress.md` | Part R steps; closer jobs 1-2; notes for the handover writer | 2026-12-03/04 | RECORD | ARCHIVE |
| `k5/REVIEWER_PRENOTES.md` | Design reviewer's own first look, before the design; found B23 silent wrong answer | 2026-12-03 | RECORD | ARCHIVE |
| `k5/REVIEWER2_PLAN.md` | Second reviewer's plan for parts T and S | 2026-12-03 | RECORD | ARCHIVE |
| `k5/REVIEWER3_PLAN.md` | Third reviewer's plan for part S; four questions | 2026-12-04 | RECORD | ARCHIVE |
| `k5/REVIEWER4_PLAN.md` | Fourth reviewer's plan for part R; R25, E7 ending questions | 2026-12-04 | RECORD | ARCHIVE |
| `k5/prose_edits.md` | All K5 texts: refusal table with exact words, signatures, docstrings, page lines | 2026-12-03/04 | RECORD (applied to code) | ARCHIVE |
| `k5/` top level, 46 non-Markdown files | Prototype (`proto_edit*.py`, `remake_proto.sh`), batteries, junk/cast/jit scripts, gate script, mutant runners, scans, suite logs (`.log.gz`), tallies, red lists, records (`*_record*.txt`) | 2026-12-03/04 | TOOL / DATA | ARCHIVE. `gate_program_size.py` is superseded by the permanent test `tests/test_dispatch.py::TestTheProgramIsTheSameInD`. |
| `k5/steps/` (35 files) + `k5/steps/new_tests/` (8) | Step scripts T1-20, S1-S3, R1-R10, `remake.sh`, `_edit.py`, new test texts | 2026-12-03/04 | TOOL | ARCHIVE. Copied as the model for K6's steps (`k6/steps/_edit.py` says it is a copy). |
| `k5/partR_records/` (11) | Part R's tally, gate results, sigscan, surface, kept text, `typ.Any` table, R9 logs, slow/floor logs tarball | 2026-12-04 | DATA | ARCHIVE |
| `k5/reviewer_tools/` (24 + 14 in `records_b7f54141/`, 6 `.pyc`) | Reviewers' tools: junk matrix, values, refusals, released rows, witnesses, dual engine, mutants, walk; baseline records | 2026-12-03/04 | TOOL / DATA | ARCHIVE. **Still used:** `k5_values.py` was reused by K7's build review (`K7_partD_REVIEW_r1.md:128`, `k7/BUILD_REVIEWER_PLAN.md:44`). |

Total in `k5/`: 152 files (8 Markdown).

---

## 2. What was done

**Base.** `graded-messages` at `b7f54141`, library = K4's commit `614676f9`. Built on a side branch `k5-wip`, squashed
onto `graded-messages` at the end (`K5_DESIGN_NOTE.md` §7.1).

### 2.1 Design phase (2026-12-03, afternoon)

- 15:45 to 17:00 CT: the design reviewer wrote `k5/REVIEWER_PRENOTES.md` and seven tools **before the design note
  existed**, to avoid anchoring (decision 141). Its junk matrix (1,857 rows) showed that today's tree fails about two
  thirds of `inf`/`nan` rows; a 15-line selection prototype passed nearly all.
- The K5 implementer wrote `K5_DESIGN_NOTE.md` rev 0 and `k5/prose_edits.md`, with a measuring prototype
  (`k5/proto_edit.py`). Record run: 48 red test nodes, **no library path red**; 2 module doctests red; no page or
  example red (note §2.2).
- Design review r1: NOT YET, no blocking; should-fix F1 (a `PackedVectors` told to pack itself), F2 (the rounding class
  too wide), F3 (`ut3_unscale_coordinates` passes the TT supercore's junk), F4 (the open G1 gap not stated); minors
  F5 to F9. Response r1 accepted all; rev 1. Review r2: SIGN OFF. Approved 17:59 CT (decision 143, commit `41645382`).
- 18:08 CT: Nick confirmed the public name `frame_padded_width` (decision 145).

**Design review history (2 rounds).** What mattered: F2 narrowed the allowed rounding to keys measured to move (a
misplaced block weight could otherwise hide under a tolerance); F3 extended "zero padding out" to the TT supercore;
F1 gave the one shared refusal ending; F7 made the traced count recursive. The reviewer also settled that one part S
(not separate masking and single-operation parts) suffices (`K5_DESIGN_REVIEW_r1.md` F2).

### 2.2 Part T: the tests converted, on the unchanged library (2026-12-03)

- **What:** 22 test files (+190 / -101 lines), nothing under `t3toolbox/`, `docs/`, `examples/`. 20 step scripts
  (`k5/steps/stepT_*.py`). Every test that handed the uniform backend a ragged object, packed a packed batch, or used a
  name K5 deletes (`is_packed`, `pack_if_ragged`, `pack_sample`, `ut3_operations.pack_vectors`) was converted to the
  packed form at the object's own `N`. New: `TestKpAtTTSlackApply` (3 nodes), `TestKpAtTTSlackEntries` (2 nodes; no
  second negative control, since the entries index has no edge). (`K5_partT_HANDOVER.md` §1.)
- **Node accounting:** of the 48 red nodes, 27 converted, 5 converted in part, **21 left for part R**
  (`k5/partT_LEFT_FOR_PARTS_S_AND_R.txt`). The design's own split (33 T / 15 R) was miscounted; its table gives 36/12
  (handover §1).
- **Departure:** 4 nodes the design classed T were not converted, because their subject is the old form itself
  (`TestTheUniformTwins` x2, two `pack_batch(packed)` keepers). Rule from part T's reviewer via the orchestrator
  (`k5/partT_progress.md` "Decisions and notes").
- **Tests:** suite 1,996 passed, 5 skipped, 1 xfailed, 92,294 subtests (base 1,991 / 92,294); 2,002 nodes, 5 new;
  0 labelled-subtest rows differ. Slow tier 52 passed / 13,076 subtests. Floor: 26 files pass.
- **Review r1 (reviewer 2): SIGN OFF, one round.** Two suite runs with value witnesses (794,921 hashes; 7 nodes
  DIFFER, none a value change: packing moved outside `jit` traces, harnesses no longer re-packing); AST diff (no unit
  lost an assertion); 14 mutants, no kill lost on a kept path. Two minors (§5).
- **Committed** `31bd509d`, 2026-12-03 23:51 (decision 150).

### 2.3 Part S: selection masking, single operations, shape reads (2026-12-03 build, 2026-12-04 close)

- **What:** 9 files (+573 / -141), steps `S1`, `S2`, `S3_tests`. Built by the part S builder, re-proved and fixed by
  a closer (C-1 to C-3).
  - **S1:** `_masked` became `where(mask, x, 0)` with the zero of `x`'s own dtype on `x`'s own array module, masks read
    as host bool; every floating input selected before the dtype is counted and before the cast; every output selected
    on exit by `_mask_variable`, the `'w'` echo included; `data_preparation.ut3_unscale_coordinates` selects its scales,
    Tucker supercore and TT supercore with a private `_selected`. Texts: the engine's "Junk in the padding is never
    read" paragraph, `jets._metric`, `LeastSquaresOracle`.
  - **S2:** in `backend/sampling_steps.py`, `_modes` gains a fifth element `lead` (1 for a packed probe object);
    `_weighted_sum`, `w_tilde_step`, `r_block_sumsq_step` act on the packed array in one operation;
    `w_one_hot_step` on the uniform layout is one comparison `index[..., None] == arange(N)`; `sampling_steps` no longer
    imports `packing`. Shape reads off whole supercores (new `_core_shapes`); `C` by `frame_stack_shape`; messages
    unchanged (still name slice `[0]` until part R).
  - **S3:** the new tests (12 nodes, 2 slow): hostile covering design, value-by-value slow tier, `TestHeld` hostile,
    `TestJunkIsNeverRead` (each of 12 inputs alone, and all at once), `TestTheCast`, `TestAgainstTheDenseReference`,
    `TestTheProgramIsTheSameInD`, `TestTheGradientThroughTheSelection`, unscale junk test.
    (`K5_partS_HANDOVER.md` §1-§2.)
- **Tests:** suite 2,006 passed, 7 skipped, 1 xfailed, 95,078 subtests; 2,014 nodes. Gate steps: module doctests 342,
  47 pages, 14 examples, Sphinx `-W` 0 warnings. Slow tier: `test_sampling_uniform` 29 / 15,719; `test_oracle_sweep`
  7 / 12,790; `backend/test_uniform_curvature` 45 / 286. Floor: changed files green, gate flat on jax 0.4.30.
- **Review r1 (reviewer 3): SIGN OFF, one round.** A dual-engine witness replayed 357,974 engine calls of the suite on
  a frozen copy of part T's library: rounding only in probe `f` and `Jp_norm_sq`; signed zeros; junk zeroed; every
  ragged call bitwise. 195 malformed calls: 25 change, all in the handover's accepted list. 18 own mutants: X12, X16,
  Q17, Q18 survive (test gaps, §5). Five minors, carried to K7 (decision 153).
- **Committed** `8f420e40`, 2026-12-04 04:25 (decision 153).

### 2.4 Part R: refusals, deletions, texts (2026-12-03 build; 2026-12-04 closer, review, fix)

- **What:** 29 files (12 library, 14 tests, 3 pages; +1,480 / -522). Steps `R1` to `R10` (R1-R5 builder; R6-R9
  closer; R10 a fresh fixer). Handover written by a fresh agent from the records, because the closer ran out of
  context (decision 156).
  - **R1 (engine):** `packing._packed_refusal_end`; public `sampling_variables.frame_padded_width`; private
    `_require_uniform_engine_arguments` (rows E1-E5, E8-E10, E14, before any shape read); `_check_form` E6/E7 become
    `TypeError`; E11-E13 name whole supercores; D5 (rules stated once): `_data_space_arrays`, `_check_y`,
    `_check_full_weight`, `_check_block_weight` deleted, replaced by `_check_data_space` over
    `packing._check_against_z` and `jets._read_block_weight`. No more import of `ut3_operations`.
  - **R2 (19 twins):** `_require_layout` first (T1, naming the ragged twin); no mirror (a probe result is always
    packed); the `Vectors` alias gone.
  - **R3:** `ut3_unscale_coordinates` (S1-S3), `pack_batch` (B1, B2), `pack_sample` deleted, oracle (O1, O2), backend
    batch `_W` (W1), `optimizers.py` repointed to `packing.unpack_vectors`, frontend texts ("anything, `inf` and `nan`
    included"), frontend row U6 deleted, `ut3_operations.is_packed`, `pack_if_ragged` and the re-export of
    `pack_vectors` / `unpack_vectors` deleted.
  - **R4 (pages):** `docs/uniform_equivalence_contract.md` ("The vector I/O boundary — one form per layer"; "What the
    padding may hold"), `docs/naming_conventions.md`, `docs/glossary.md`.
  - **R5:** tests (refusal class `tests/test_ragged_sequences.py::TestTheUniformBackend`, `pack_batch` rows, the
    backend user's walk in `test_packing.py`, import graph).
  - **R6:** 18 `typ.Any` in `sampling_steps` become `RaggedOrPacked` or written unions.
  - **R7:** unscale rows S4, S5; `_core_shapes`' sequence branch dropped (decision 155); the corrected reason for
    "select, then cast".
  - **R8_item5:** the design's test item 5, which the builder had not built (C-R1).
  - **R9:** a test that each twin refuses each per-mode argument (killed the surviving mutant M16); `ut3_full_sum` given
    junk; a nested test class moved.
  - **R10:** `numbers.Number` in the `y` / full weight / `r` unions where a number runs; two comment columns; three test
    rows killing the reviewer's surviving mutants C8, D7, F2; store test asserts "not the library's message"
    (`K5_partR_FIX_r1.md`).
- **Public surface:** added `sampling_variables.frame_padded_width`; removed `uniform_fitting.pack_sample`,
  `ut3_operations.is_packed`, `pack_if_ragged`, `pack_vectors`, `unpack_vectors`. Import edges 382 -> 376
  (`K5_partR_HANDOVER.md` §3).
- **Tests:** after R1-R8, 2,033 passed / 95,183 subtests; after R9, 2,034 / 95,202; **after R10, 2,034 passed,
  7 skipped, 1 xfailed, 95,204 subtests** (`k5/partR_final_suite_v.log.gz`). Slow tier as part S's. Floor 14 of 14
  files after decision 156.
- **Reviews:** a static pre-read by reviewer 3 (one should-fix: a uniform frame's store given as a tuple still reaches
  the engine; ruled in decision 154, withdrawn in 155). Review r1 by reviewer 4: SIGN OFF, seven minors; dual-engine
  witness D3, 357,169 calls bitwise part S's, 45 newly refused (each a table row); `r4_table.py` 150 of 150 rows
  (whole message, fix run, also under `jit`); 106 of 110 mutants killed. Minors 1, 2, 4, 6 fixed in R10 (decision 157);
  review r2: SIGN OFF, no finding.
- **Committed** `b2de5de3`, 2026-12-04 10:34 (decision 158). **Squashed onto `graded-messages` as `9bf45937`**
  ("K5: the uniform backend takes packed only", 2026-12-04 10:35; 45 files, +2,229 / -732). **CI green on both legs,
  examples, docs**, recorded in `f0136d32` (10:57). Records commit `f7520d38`.

### 2.5 How the values were verified (selection and single operations change bytes, and a few sums by rounding)

- **Battery, tree against tree** (`k5/battery.py`, `k5/battery_oracle.py`; note §2.5): 1,264 engine cases, 1,384
  arrays: 1,320 bitwise, 48 differ only in signed zeros (asserted: only where both values are zero), 16 by rounding
  (exactly probe `f` and `Jp_norm_sq`, at most 3.81e-16), 0 otherwise. Oracle and twins: 380 arrays, 355 bitwise, 25
  rounding (probe `f`, `f_resolution`, `Jp_norm_sq`), 0 otherwise. **The rounding class is a list of keys, not a
  tolerance:** every other key must be bitwise or signed-zero equal (decision 142 (b)). Part R: every array bitwise
  part S's.
- **Junk matrix** (`k5/battery.py junk`): 5,056 runs with `0.0`, `1e3`, `inf`, `nan` in every padded slot of every
  input, real slots read off the ragged objects (not the masks, so a too-permissive mask would leave junk): every
  output finite and bitwise the clean run. Before K5: 2,544 runs fail (every `inf` and `nan` run).
- **Reviewers' independent tools:** reviewer 1's 1,857-row junk matrix and 550-array value record; reviewer 2's hash
  witness on the real modes; reviewer 3's dual-engine replay and `jax.grad` with respect to 17 inputs (plain, `jit`,
  float32): 0 bad cells (13 before); reviewer 4's dual replay of part R.
- **Permanent tests:** the ragged engine per element as oracle with every output's padding exactly `0`
  (`check_real_and_zero`); bitwise comparison with the zero-padded call (`TestJunkIsNeverRead`); the dense reference
  `sampling_definitions` with coinciding sizes (`TestAgainstTheDenseReference`); the gradient test.
- **Examples:** the uniform examples' printed lines identical to the tree before K5 but for timing lines.

---

## 3. The design as it stands (after K5; later slices may have changed details, see §5 and §7)

### 3.1 Masking by selection versus by multiplication

**K5's decision:** the sampling layer masks by **selection**, `where(mask, x, 0)`, on entry (before anything is
counted, cast or computed) and on exit. This is K5's call on the evidence below; **the maintainer has since declared
the choice of mechanism an OPEN question** (`dev/OPEN_QUESTION_masking_mechanism.md`, opened 2026-12-05; another
agent covers it). Nothing here is final.

**What each does** (note §3.1, D1; prose §3 "Junk in the padding is never read"):

| | multiplication `x * mask` | selection `where(mask, x, 0)` |
|---|---|---|
| `inf` / `nan` in padding | `0 * inf` and `0 * nan` are `nan` (IEEE 754): the `nan` lands in an output's padding and, through sums and contractions over the edge, in **real** outputs. Before K5 every `inf`/`nan` junk run was non-finite. | No arithmetic on the discarded slot; it chooses. Outputs finite and bitwise the clean call. |
| signed zeros | A negative real value times a `0` mask gives `-0.0` (e.g. apply/entries `nu_tilde`, `nu_L_tilde` padding) | Writes `+0.0` (48 arrays differ only in this sign) |
| dtype | The product of a float array with a bool mask keeps the float dtype | The zero must be `xnp.zeros((), dtype=x.dtype)` on `x`'s own module: a `np.float64(0)` would promote a float32 array under numpy 2 (NEP 50); a Python `0.0` is weak on numpy 2 but value-based on numpy 1.x. Built so: no promotion, no move of a numpy input onto jax. |
| cast | Before K5 the engine cast first: a float64 `1e200` in padding became `inf` in float32, then `0 * inf = nan` (decision 43) | Selection comes before the cast. **With selection the order no longer changes values** (selecting after the cast discards the `inf` too); it only avoids numpy's overflow warning, which `TestTheCast` turns into a failure (F-S1, decision 147). |
| under `jax.grad` | A cotangent through a product with `inf` can be `0 * inf` | `where`'s cotangent is exactly `0` in the padding; since selection is the first operation, no `0 * inf` in the backward pass |
| under `jit` | one `multiply` | one `select` per input and output; the combined mask is formed on the host (`&` of families, reshaped) and enters as a constant; no boolean indexing, no gather |
| mask dtype | 0/1 float or int masks work | `&` needs bool: masks are read as host bool (`np.asarray(m, dtype=bool)`, C-2), so 0/1 float masks still run; a 0.5-valued mask now selects where it scaled |
| cost | one multiply | the same order; controls grow 4 to 18 compiled instructions; data-space programs shrink 21 to 99 (loops removed) |

**A measured surprise** (decision 151, `k5/REVIEWER3_PLAN.md` Q4): under jax (eager), the old product masking did not
leak junk from the stores or directions, only from `w`, `y` and the full weight; so the hostile tests that pin
selection run on **numpy**.

**Why not slice to the real widths:** that is the ragged layer; on the uniform layer widths vary by mode and stack
element, and a static shape needs the padded slot read and discarded (note §3.1).

### 3.2 The padding contract (what padding may hold; what cores must satisfy)

- **Data** given to the sampling layer (the sample, the index, a probe `y` and full weight, held variables, a
  transpose's `c`, `ut3_unscale_coordinates`' scales): the padding **may hold anything, `inf` and `nan` included**. It
  reaches no output. (Replaced K4's "any finite value" in the frontend's six sentences and `PackedVectors`' docstring.)
- **Cores** (stores, a point's `B`, `G`, directions, `Vc`): the engine selects their padding away too, so a sampling
  call is robust to `inf` there; but **the texts promise only that a uniform tensor's core padding must be finite**,
  because the rest of the uniform library multiplies (D15; `docs/uniform_equivalence_contract.md` "What the padding
  may hold"). Two contracts coexist in the library by design.
- **Zero fill** is the robust fill; every packed object the library returns has zero padding. Packed vectors travel
  with their shape information; the fill is never used to infer shape.
- **Jet axes of a packed sample are data, not padding:** the packer brings each mode's jet axes to the largest size by
  zero coefficients; only the mode edge `N` is padding (prose §3).
- **Precondition the caller keeps (G1, open by design):** a packed array carries no mode sizes. One packed for other
  mode sizes at the same `N` is accepted with no error and read against the frame's sizes (slots beyond `N_i` dropped,
  missing ones read as zero). Stated in the engine's module docstring, `ut3_sampling`'s and `utv_sampling`'s module
  docstrings, and `ut3_unscale_coordinates` ("its widths cannot be checked once packed"). The frontend's
  `PackedVectors` carries the mode sizes and is checked (`K5_partR_HANDOVER.md` §5 row B24).
- **Masks** are static host numpy booleans; a traced mask raises (`require_concrete_masks`).

### 3.3 Which functions mask their output, and how

- **The engine:** every input selected on entry with its table's masks (`_UNIFORM_MASKS` and `_mask_variable` are the
  only two places masks are stated; the negative controls patch exactly those): stores with their own masks; `V`, `H`,
  `Vc` with the frame's variation masks; `D_dot`, `L_dot` with the **frame's** `D` and `L` masks, never the point's (a
  superset at TT slack); the sample, probe `y` and full weight on `N` only; held variables by their table. Not
  selected: the block weight, apply's and entries' `y` and full weight (no edge). **Every output selected on exit,
  the `'w'` echo included** (probe, apply: the sample as read, in its own dtype, not cast; entries: the one-hot).
  Every output's padding is exactly `+0.0`.
- **The 19 twins:** one engine call each, so canonical output; a probe-type result is always the packed array.
  `ut3_full_sum` is one engine call: `inf`/`nan` in its point's padding give the clean sum (R9 corrected the records
  that said it masks by a product).
- **The oracle's own sums** (`fitting._y_metric_y_terms`, `_selected`): selection since K1; packed input only.
- **`ut3_unscale_coordinates`:** selects scales (mode mask), Tucker supercore (down mask and mode mask), TT supercore
  (`left[:-1] & down & left[1:]`), each before the cast; output padding `+0.0` on both supercores; TT real slots as
  given; shape and masks returned as given (decision 142 (a)).
- **Left as products:** the start values (a product of two constants, not inputs);
  `utv_sampling._remasked_transpose_output` (multiplies the engine's output, already zero there, by the tangent's gauge
  masks: D10); the rest of the uniform library outside sampling (`ut3_add` -> `ut3_squash_tails`, `utv_operations`,
  `ut3_conversions`).

### 3.4 What the uniform backend takes (packed only) and the refusals

- **Rule of exceptions** (decision 85(c), carried): a wrong container is a `TypeError`; a wrong count, shape, size or
  dtype a `ValueError`. A Python float (not an array) is a `TypeError`; a 0-d array is a `ValueError` (decision 152(3)).
- **The engine on a uniform frame or point** takes one array per per-mode object (sample `(d,)+F_in+W+(N,)`; entries
  index `(d,)+W`, integer not bool; probe `y` and full weight `(d,)+F+W+C+(N,)`; held `z`-type variables likewise) and
  one supercore per direction and `Vc`. **The engine never converts a form.** Refusal rows (exact words in
  `k5/prose_edits.md` §0; code is the truth): E1 sample, E2 index, E3 `y`, E4 full weight, E5 held `z`-type (each a
  `TypeError` naming `packing.pack_vectors(..., N=<N>[, len_P=<m>])` or `packing.pack_index`); E6/E7 a held one-array
  variable given a sequence or a `PackedVectors` (`TypeError`, was `ValueError`); E8/E9/E10 directions and `Vc` not one
  supercore (`TypeError` naming the converters); E11-E13 whole-supercore shape errors; E14 a packed sample with fewer
  than `2 + m` axes. The reader runs **before** any shape is read.
- **One ending for every packed-only refusal:** `packing._packed_refusal_end(value, fix)`: a `PackedVectors`
  (recognised by its type's name; the backend imports nothing of the frontend) is told "got a PackedVectors (its .array
  is the packed array)", with no fix; anything else is named by `packing._given`, then the fix.
- **The twins:** T1, a ragged point or frame is a `TypeError` naming the ragged twin (`_require_layout`).
- **The rules stated once (D5):** `y` and the full weight are checked by `packing._check_against_z` (through the
  engine's five-line adapter `_check_data_space`), the block weight by `jets._read_block_weight`, on **both** layouts;
  these messages carry no `sampling_variables:` prefix.
- **`ut3_unscale_coordinates`:** S1 ragged `x` (`TypeError`), S2 scales not one array (`TypeError`), S3 scales not
  `(d, N)` (`ValueError`), S4 TT supercore not one array, S5 a part of `x` of the wrong shape (checked before any
  selection; assumes one TT rank `r`, as a uniform tensor has).
- **`uniform_fitting.pack_batch(batch, N=None)`:** packs a **ragged** batch once, and only that (G3): a member already
  packed, or a mixed batch, is B1 (`TypeError`); a batch with no per-mode member is B2 (`ValueError`, was a raw
  `IndexError`). `N=None` is the largest width of its ragged members, so a probe batch of `y` alone now packs.
- **Oracle:** O1 (a probe `y` or full weight on a uniform frame not one array, naming `pack_batch`); O2 (the sample's
  form read by the engine's own reader even when the engine is not asked). **W1:** the backend batch's `_W` given a
  `PackedVectors` names `.unpack()` and `.array`.
- **Frontend:** keeps its `N` comparison (a deliberate second statement, D9, because it runs first and names the
  frontend's fix `PackedVectors.pack(..., N=x.N)`); its own `(d, N)` check of scales (U6) went to the backend's S3.

### 3.5 New public name and deleted names

- **`sampling_variables.frame_padded_width(frame) -> int`**: the padded width `N` of a uniform frame or point (reads the
  Tucker supercore's last axis, the only store that carries `N`); a `TypeError` (F1) on a ragged one; `frame_form`'s
  error for anything else. Beside `frame_shape` (mode sizes) and `frame_stack_shape` (`C`): the three readers a backend
  user packs and checks with. Name confirmed by Nick (decision 145).
- **Deleted:** `ut3_operations.is_packed`, `pack_if_ragged`, the re-export of `pack_vectors` / `unpack_vectors` (their
  home is `packing` since K2), `uniform_fitting.pack_sample`, the `Vectors` alias of the twins.
- **A backend user's walk** (pinned by `tests/test_packing.py::TestABackendUsersWalk`): check the ragged data with
  `packing`'s checkers against `frame_shape` and `frame_stack_shape`; pack with
  `pack_vectors(..., N=frame_padded_width(frame))`; call the twin; unpack a probe result with `unpack_vectors` and the
  mode sizes.

### 3.6 Data-space steps and shape reads as single array operations; the program-size gate

- **Single operations** (`backend/sampling_steps.py`): on a packed probe object one application of the metric
  (`jets._metric`, which left-aligns the `(d,)+F` block table against the packed array), one flip of the jet axes after
  the leading mode axis, one reduction. The entries one-hot is one comparison against `arange(N)` (the engine has
  already range-checked and wrapped negative indices, so every one-hot is zero beyond its mode's size). **One code path
  for both layouts** (D12): the form is read off the operand (`_modes`' `lead`), so ragged and packed share the metric
  and cannot drift.
- **Shape reads** read the supercores' own shapes, `d` leading (`rL = (L.shape[-3],)*d + (L.shape[-1],)`, etc.); `W`
  and `F_in` off the packed sample; `C` by `frame_stack_shape` on both layouts.
- **The program-size gate** (note §2.4; `tests/test_dispatch.py::TestTheProgramIsTheSameInD`, about 15 s, skipped
  without jax). **What it measures:** (1) the instruction count of the optimized compiled program,
  `jax.jit(f).lower(*args).compile().as_text()` on CPU, counting lines `name = ...` (ROOT included), with masks and
  `shape` closed over as host constants and every array an argument; (2) the equation count of
  `jax.make_jaxpr(f)(*args)` **counted recursively through every sub-jaxpr** (scan, cond, pjit). **Bar:** each of 16
  cases (probe `xi`, `z` controls; probe `f`, `f, g`, `r_block_sumsq`, `w_tilde`, `Jp_norm_sq`, `JtJp` two ways, the
  `w` echo; apply `f, g` and `Jp_norm_sq, JtJp`; entries one-hot `w` and `f, g`; the oracle's probe and apply queries)
  has the same count at `d = 3` and `d = 5` (8 checked by hand), `W = (3,)`. **Why both counts:** the per-mode shape
  reads are a Python loop at trace time (forbidden by the plan's §1.6) but XLA removes them from the compiled program;
  only the jaxpr shows them. **A count, not a number:** absolute counts differ by jax release (jax 0.10.2 vs 0.4.30);
  sameness in `d` holds on both. Before K5: 9 of 16 grew (compiled), all 16 (traced); after: none.
- **Caveat:** `W = 3` is a poor point for any comparison across `W` (XLA choices for small sizes); a `W` comparison, if
  ever added, uses `W >= 5` (`K5_DESIGN_REVIEW_r1.md` F7; prenotes §5).

### 3.7 Testing conventions K5 established

- **Junk modes:** `UniformCase(junk=..., junk_in=...)`, default `'finite'`; `'hostile'` writes `+inf`, `-inf`, `nan`
  into different padded slots of one call. Always-on: finite and hostile covering design; slow tier: `0.0`, `1e3`,
  `inf`, `nan` each alone (decision 142 (c)). Slow rows live in `tests/test_sampling_uniform.py`.
- **Value comparisons across trees:** bytes first; signed-zero class asserted to differ only at zeros; rounding only
  on named keys.
- **`TestKpAtTTSlack` negative controls keep finite junk** (with `inf`/`nan` they fail on the junk itself, not the
  missing mask).
- **An order that does not change values** (select-then-cast; the oracle selecting before its metric, M13) is pinned by
  running with warnings as errors.

---

## 4. Decisions

| source | decision | who | how firm | purpose and limit | still in force? |
|---|---|---|---|---|---|
| note §3.1, D1; decision 143 | **Mask by selection** `where(mask, x, 0)`, zero of `x`'s dtype on `x`'s module, before the cast; every input on entry, every output on exit | agent (implementer), from the plan's K5 row (`PACKING_PLAN.md` §3.2) and decision 43; orchestrator approved | firm in K5 | Junk `inf`/`nan` reaches nothing; no promotion. Limit: only the sampling layer | **REVISIT** (c): the mechanism is now an open question (`dev/OPEN_QUESTION_masking_mechanism.md`, 2026-12-05) |
| D1's reason; F-S1; decision 147 | "Select, then cast" kept; reason corrected: with selection the order changes no value, it keeps junk out of the cast (overflow warning) | agent (builder found), orchestrator accepted | firm | Pinned by `TestTheCast` with warnings as errors | yes |
| D2; build S-4 | The `'w'` echo is selected on exit but keeps the sample's own dtype (not cast); entries' one-hot `'w'` selected too | agent | firm (accepted 147) | The echo is the caller's object | yes. **REVISIT** (d): an output dtype that differs from every other output, chosen by an agent |
| D3; decision 143 | Build in three parts T, S, R | agent, orchestrator approved | firm | Different evidence per part | done |
| D4 | Keep helper name `_masked`; `_UNIFORM_MASKS` and `_mask_variable` the only places masks are stated | agent | firm | Negative controls patch exactly those | yes |
| D5; O2; decision 142 (e) | Rules of `y`, full weight, block weight stated once (packing's core, `jets._read_block_weight`); engine's copies deleted; messages lose the `sampling_variables:` prefix | agent; orchestrator accepted | firm | One statement of a rule. Cost: the ragged layer's messages changed too, which the prose first said they would not (corrected in R9) | yes |
| D6 | A ragged direction or `Vc` names the converters, not a packer | agent | firm | Directions are per-site objects | yes (K7 later added widths to the fix, §5) |
| D7; O5; decision 142 (e) | `pack_batch` packs a ragged batch only; packed or mixed member refused; `N=None` reads every ragged member | agent; orchestrator accepted | firm | G3; matches frontend's `pack()` | yes |
| D8; O2 row | The oracle's own sums read the sample's form with the engine's reader, even when the engine is not asked | agent | firm | Same refusal whatever is asked (K3's rule, decision 113) | yes |
| D9 | Frontend keeps its `N` comparison (second statement on one path); drops its `(d, N)` scales check U6 | agent | firm | The frontend's check names the frontend's fix. Limit: a deliberate exception to "state a rule once" | yes |
| D10 | `utv_sampling._remasked_transpose_output` keeps its multiply | agent | firm | Its input is already finite and zero | yes. **REVISIT** (c): one of the mixed mechanisms the open question covers |
| D11 | Shape reads pinned by the recursive traced (jaxpr) count | agent; reviewer's F7 | firm | Compiled count cannot see them | yes |
| D12 | One code path for both layouts in the data-space steps | agent | firm | Layouts cannot drift | yes |
| D13 | Bool mixed with ints in a uniform index closed by the container refusal; no leaf scan | agent | firm | | yes |
| D14 | `ut3_full_sum` checks its layer, names `t3_operations.t3_sum` | agent | firm | | yes |
| D15 | Engine robust to `inf` in cores, but texts promise only finite core padding | agent | firm | The rest of the uniform library multiplies | yes. **REVISIT** (a)/(c): two contracts for one object kind; depends on the open masking question |
| §3.5, O1; decisions 142, 145 | Public `sampling_variables.frame_padded_width(frame) -> int` | **Nick, his own words** (2026-12-03 18:08 CT): "Also, yes to the name frame_padded_width." | firm | What a backend user needs to pack | yes |
| decision 142 (a), F3 | `ut3_unscale_coordinates` selects its TT supercore's padding too ("exact zero in every output's padding has no exception") | orchestrator | firm | G2 | yes. It broke an `assertIs(out[1], given[1])` test (converted in S) |
| decision 142 (b), F2 | Rounding allowed only on keys measured to move; every other key equal | orchestrator, on review | firm | No tolerance loophole | done (evidence rule) |
| decision 142 (c), O3, F9 | Junk: two always-on runs (finite, mixed hostile); full matrix value by value in the slow tier | orchestrator | firm | Coverage vs time | yes; caused the P19 slow-tier-command item (§5) |
| decision 142 (d), O4 | Program-size gate a permanent test in `test_dispatch.py` | orchestrator | firm | Pin plan §1.6 | yes |
| decision 142 (f), F1 | One shared ending for packed-only refusals; `PackedVectors` told its `.array` | orchestrator | firm | | yes |
| decision 142 (g), F4 | Texts state plainly the G1 precondition (packed array of other widths accepted) | orchestrator | firm | Open by design | yes |
| part T handover §4; `partT_progress.md` | 4 tests whose subject is the old form not converted in T (left as refusal rows for R); no ragged-labelled subtest converted | orchestrator, from reviewer 2's rule | firm | Keep labels and subjects honest | done |
| `K5_partT_HANDOVER.md` §1 | `TestKpAtTTSlackEntries` drops its inherited second control by setting it to `None` | agent | not recorded | Entries index has no edge | yes (reviewer suggested a comment; §5) |
| build S-2, S-3 | Part S changes no message; `_data_space_arrays` returns shapes until R deletes it | agent, accepted 147 | firm | Parts separable | done |
| C-2; decision 149 | Masks read as host bool so 0/1 float or int masks keep running | agent (closer), orchestrator accepted | firm | "Part S refuses nothing that ran." Outside the documented bool contract | yes; K7 later pinned it by a test. **REVISIT** (d): an agent effectively widened the mask contract |
| C-3; decision 149 | `_core_shapes` reads a sequence core by core (keeps engine words for a ragged direction) | agent | superseded by 155 | | dropped in R |
| decision 151 (a) | A 0-d array or float as sample/held/direction gets the engine's own `ValueError` | orchestrator | firm for 0-d | | narrowed by 152(3) |
| decision 151 (b) | Unscale's new refusals of malformed masks/TT ranks accepted; library words owed (became S4, S5) | orchestrator | firm | Structural errors always error | done |
| decision 151, item 3 | Hostile tests that pin selection run on numpy | orchestrator, from reviewer 3 | firm | Under jax the old product did not leak store junk | yes |
| R-1..R-10; decision 148 | 19 twins (not 17); six extra false texts rewritten; E7's two endings; engine's own adapter; `jets` imported by name; pages without roles; refusal tests in `TestTheUniformBackend` | agent (builder), orchestrator accepted | firm | | yes (E7 wording later changed by K7) |
| C-R1..C-R4; decision 152 | Build item 5 (missed); M13's kill is a warning; **a Python float is a `TypeError`, a 0-d array a `ValueError`**; `_with_K` annotated `Optional[RaggedOrPacked]` | agent (closer); orchestrator ruled | firm | Arc's container rule | yes |
| decision 154 | Keep `_core_shapes`' sequence branch; refuse a store by container in K7 | orchestrator | withdrawn | | **REVISIT** (c): overruled one minute later by 155 on a trace |
| decision 155 | Branch stays dropped; a test pins today's store behaviour; store refusal is K7's | orchestrator, on the closer's trace | firm | "A reach claim is settled by a trace before it is ruled on" | superseded by K7's store refusal |
| decision 156 | Store test accepts `ValueError` or `IndexError` (numpy 1.22 vs >= 1.24) | orchestrator | firm, temporary | | superseded by K7 (the test no longer exists; `test_F1_to_F4_a_store_in_the_other_layout_s_form`) |
| decisions 157, 158; `K5_partR_FIX_r1.md` | Fix review minors 1, 2, 4, 6 in K5 (R10); `numbers.Number` written where a number runs | orchestrator, applying Nick's rule "the type written is exactly true" (paraphrase in 157) | firm | Exact annotations | yes |
| decision 158 | `_check_data_space`'s long type gets its own blank-delimited group; two body comments one column apart left | orchestrator | firm | `signature_style.md` | yes |
| note §7.1 | Side branch `k5-wip`, squash at the end; step scripts with exact-match assertions | orchestrator | firm | Reproducible remakes | done |

Routine items not given rows: the wording of each refusal message (prose §0), the per-file conversion choices of part
T (`k5/partT_progress.md`), the record corrections (§7).

---

## 5. Open items

**Still open (verified in the tree on 2026-12-05 where noted):**

1. **P19: the project guide's slow-tier release command must gain `tests/test_sampling_uniform.py`** (it holds part S's
   slow junk rows). `run_gate.sh`'s slow step already runs it. **Verified still open:** `CLAUDE.md` line 376 names only
   `test_oracle_sweep.py` and `backend/test_uniform_curvature.py`. Source: `K5_partS_HANDOVER.md` §5 "For P19",
   decision 151, `k5/REVIEWER3_PLAN.md` Q1.
2. **P19: upgrade note for released (2026.5.0) behaviour K5 changes** (`K5_partR_HANDOVER.md` §8;
   `k5/released_rows_records_R.txt`):
   - ragged input to the uniform backend is refused, naming the packer and `N` (`ut3_probe`, `ut3_apply`,
     `ut3_entries` with a tuple index, the transposes, `utv_probe`, `utv_apply`, `utv_probe_transpose`, the probe
     Hessian: rows B1, B3, B6, B7, B9 to B12, B14 to B16); packed forms give the released numbers;
   - **a released silent wrong answer closed (B23):** a ragged mode wider than its `N_i`, within `N`, was packed and its
     extra entries dropped with no error; now refused;
   - names gone (`AttributeError`) and their homes: `ut3_operations.pack_vectors`, `unpack_vectors` ->
     `packing.*`; `ut3_operations.is_packed`, `pack_if_ragged` -> none (the backend never converts);
     `uniform_fitting.pack_sample` -> `uniform_fitting.pack_batch` or `packing.pack_vectors` / `pack_index`;
   - a 2026.5.0 transpose call with `c` first now gets `frame_form`'s `ValueError` (row R25);
   - the words of `y`, the full weight and the block weight change on the **ragged** layer too (old and new words in
     `k5/prose_edits.md` §0 "Unchanged");
   - `UniformTuckerTensorTrain.unscale_coordinates` with scales not `(d, N)` now gives the backend's S3 words;
   - the released argument orders of these functions changed in the P slices, not K5 (note §3.10).
3. **P19 (and K7): narrative pages that still describe product masking or "finite garbage"**: prose §5-§6 lists
   `docs/contributor/testing_strategy.md`, `docs/uniform_masks_vs_ranks.md`, `docs/contributor/weighted_internals.md`,
   `docs/contributor/verification_records.md`, `docs/contributor/fitting_internals.md`, the glossary's FINITE lines.
   **Partly done since:** `testing_strategy.md:76-80` now states the selection/multiplication split (likely K7's).
   The others not checked line by line: **unknown**. `utv_operations.py:2` and `ut3_conversions.py` lines are kept
   (true: they multiply).
4. **P17: the old call form's entries index given a `PackedVectors`** (`tuple(index)` in the translation `_old_fit`):
   not widened in K5 (decision 134 (a)); deleted with the translation in P17. Still present (`t3toolbox/optimizers.py`
   ~line 267). Source: note §3.9; handover §7.
5. **P17: the translation's three `packing.unpack_vectors` calls** (`t3toolbox/optimizers.py:230, 282, 308`) go when
   P17 deletes the translation (prose §4).
6. **P17: the uniform examples' packing line** (`fit_hilbert_uniform_newton_cg`,
   `fit_hilbert_uniform_probe_derivatives_newton_cg`, `fit_varied_rank_tensor_newton_cg` use the 2026.5.0 call form,
   which the translation packs). Note §6.
7. **Part 2: the option to skip the engine's entry masking.** Not in K5's own documents; deferred by
   `dev/graded_messages/PACKING_PLAN.md:407-408` ("moves to Part 2 (an execution option; it may become part of the Plan
   object). This sub-arc delivers what makes it safe: canonical outputs everywhere."). K5 delivered the canonical
   outputs. Its precondition would be zero padding on inputs (`PACKING_INVESTIGATION.md:643`). Now entangled with the
   open masking question.
8. **Matcher arc (`typ.Any` audit, moved there by decision 146):** 9 `typ.Any` left in signatures part R touched
   (`packing._packed_refusal_end`'s `value`; `_require_uniform_engine_arguments`' `sample`, `y`, `full_weight`, `Vc`,
   `variations`, `core_directions` (a refuser takes any object); `computed_names`' `sample` (accepted, not read); the
   engine's return `typ.Tuple[typ.Any, ...]` (heterogeneous by `want`)). Older ones left: `_closure_facts`' and
   `_read_setting`'s `held_Jp`, `_check_form`'s `value`, `_mask_variable`'s `value`. Also: `Jp_norm_sq_step`'s `Jp` runs
   with a number but is not annotated so; the `RaggedOrPacked` annotations (`_with_K`, `w_tilde_step`, `r_step`)
   receive numpy scalars (a `TypeVar` "form in = form out" cannot take a number). Sources:
   `K5_partR_HANDOVER.md` §6; `K5_partR_FIX_r1.md` §1; `K5_partR_REVIEW_r2.md` item 2.
9. **Docs bug (unscheduled): one unresolved role in the rendered API**, `t3_unscale_coordinates` on
   `t3toolbox.fitting`'s page; predates part R, not fixed (`K5_partR_REVIEW_r1.md` §6). Status: unknown.
10. **Caveat (by design, unscheduled): the G1 precondition** (a bare packed array of other mode sizes at the same `N`
    is accepted and read wrongly; B24). Stated in texts; only the frontend closes it.
11. **Known limitation (unscheduled):** on the uniform layer a probe `y` or full weight with **different size-1 `C`
    patterns per mode** ("mixed edges") cannot be expressed: one packed array cannot hold them; those rows stay ragged
    only (`K5_partR_HANDOVER.md` §2, rows `TestTheUniformEdgeOfOne` 6->4, 8->4, 4->2).
12. **Caveat for any later gate test across `W`:** use `W >= 5` (§3.6). On jax 0.10 the `W` column grows (not gated).
13. **Caveat for later tests (and for the open masking question):** hostile tests that pin selection must run on numpy;
    under jax the old product did not leak store junk (decision 151).
14. **Caveat for K7's hostile default** (note §5.1 "left for K7"; F8): K7 makes hostile junk the default of
    `UniformCase`, `garbage_padded`, `_fits` with an opt-out, adds a coverage meta-test over the public uniform
    sampling surface; `TestKpAtTTSlack`'s negative controls must keep an explicit finite `junk`. Status in K7:
    **unknown** (another agent's).
15. **Optional, unscheduled:** a one-line comment on the probe `TestKpAtTTSlack`'s second control naming the entries
    subclass that drops it (`K5_partT_REVIEW_r1.md` §8 minor 2). Status unknown.
16. **Test gaps found by mutants, status uncertain:** part T's review found two mutants surviving on both trees:
    `utv`'s re-mask dropped (a second layer behind the exit mask) and `pack_batch`'s `N=None` one too wide
    (`K5_partT_REVIEW_r1.md` §5). The second is probably killed now by part R's
    `test_the_width_and_the_packed_members` (a probe batch of `y` at `N=None`), not verified. The first: unknown.
17. **Optional, K7:** a wider layered exit-mask test (each input's entry selection removed in turn, finite junk, every
    output's padding zero); reviewer 3 judged it unnecessary and named K7's meta-test as its home if wanted
    (`K5_partS_REVIEW_r1.md` §8). Status unknown.

**Handed to K6 (scheduled; K6 is built, `e2dbba9b`; not verified here):**

18. `jets.prepare_*_derivative_data`'s and the probe metric's refusals of a `PackedVectors` (K4's C5, raw-backend half);
    `check_coordinate_scales`' exception type (K4's O7); the text scan's kept EITHER lines in `jets.py`. Note §3.9;
    handover §7.

**Handed to K7 or P19 and found resolved in the tree (checked 2026-12-05):**

19. Refusal of a uniform frame's store (or a point's core) given as a sequence, by its container (decisions 154 to
    156): **resolved** (`frame_form`, `t3toolbox/backend/sampling_variables.py:~1880`; test
    `test_ragged_sequences.py::test_F1_to_F4_a_store_in_the_other_layout_s_form`).
20. E7's second ending ("an apply or entries c has no mode axis") told to a probe kind's held `f`: **resolved**
    (now "the held <name> has no mode axis; a PackedVectors holds a per-mode object", `sampling_variables.py:1375`).
21. E8/E9's fixes without the widths (review minor 3): **resolved** (fixes now give `N`, `nD`, `n`, `r`;
    `sampling_variables.py:2008-2012`).
22. Decision 153's minors: a test with unequal padded `rL != rR` (`test_unequal_padded_bond_widths`), the one-hot `'w'`
    dtype (`test_the_uniform_one_hot_w_is_in_the_result_dtype`), 0/1 float masks
    (`test_float_0_1_masks_are_the_boolean_masks`): **resolved** (`tests/test_sampling_uniform.py:766, 790, 809`).

**Pointers outside my set:** the seed-route slice for `c` (decisions 144 to 146, between K7 and P17) was ruled during
K5's design window but is not K5's work.

---

## 6. Story material

- **Duration.** About 19 hours wall clock: reviewer's prenotes from 15:45 CT on 2026-12-03, design approved 17:59,
  part T committed 23:51, part S 04:25 on 2026-12-04, part R 10:34, squash 10:35, CI green 10:57.
- **Agents.** By my count about 12 besides the orchestrator: the design implementer; four reviewers (design; part T;
  part S plus part R's pre-read; part R rounds 1-2); part T's implementer; part S's builder and closer; part R's
  builder, closer (two jobs) and a fresh handover writer; the R10 fixer.
- **Anchoring avoided on purpose:** the design reviewer wrote its own first look and tools before reading the design;
  the implementer and reviewer chose the name `frame_padded_width` independently (decision 142).
- **A released silent wrong answer found while building a table** (`k5/REVIEWER_PRENOTES.md` §4): 2026.5.0's uniform
  backend packed a ragged sample without reading its widths, so `ut3_apply(data, ww)` with widths (7, 7, 7) on a tensor
  of shape (4, 5, 6) padded to 7 ran and silently dropped coordinates. K5 closed it by refusing ragged input.
- **A reason that stopped being true:** D1 justified "select, then cast" by a measurement made with the product. With
  selection the order changes no value; only a warning tells them apart (F-S1). The same happened with mutant M13
  (C-R2). Lesson: an order that does not change values is pinned by warnings-as-errors, not by values.
- **A ruling withdrawn in one minute:** decision 154 (keep a code branch, from a static read) was withdrawn by 155 on
  the closer's trace; the orchestrator's lesson: "a reach claim is settled by a trace before it is ruled on."
- **numpy generations differ:** a list of ragged cores is an object array (then `IndexError`) on numpy 1.22 and a
  `ValueError` from 1.24; caught only on the floor (decision 156).
- **A design item silently dropped by a builder** (test item 5) was caught by the closer comparing against the design
  (C-R1).
- **A surprise:** under jax, the old product masking did not leak store junk; only numpy showed it (decision 151).
- **Context exhaustion:** part R's closer ran out of context; a fresh agent wrote the handover from records and marked
  what it verified itself.
- **Maintainer quotation:** "Let's plan it as a slice after K7 and before P17, as recommended. Also, yes to the name
  frame_padded_width." (Nick, 2026-12-03 18:08 CT, decision 145.)

---

## 7. Doubts

1. **The masking mechanism is now open** (`dev/OPEN_QUESTION_masking_mechanism.md`, 2026-12-05). K5 itself left
   mixed mechanisms (D10's multiply, D15's "cores must be finite", the rest of the uniform library multiplying), so
   "the sampling layer selects, the rest multiplies" is the state, not a settled principle.
2. **Counts in the design note were wrong:** 33 T / 15 R nodes (its own table: 36 / 12); "17 twins" (there are 19);
   §1 says the engine imports `jets` as a module (built otherwise, R-8); §5.1 item 7 places the `frame_padded_width`
   test in `test_sampling_variables.py` (built in `test_ragged_sequences.py`, R-10); §5.2 omitted the
   `assertIs(out[1], given[1])` test F3 turned red (F-S2).
3. **Times:** `K5_DESIGN_REVIEW_r1.md` says the review ran "about 17:40 to 18:40 CT", but the file's mtime is 17:52
   and approval (round 2) was committed at 17:59 (`41645382`). The stated window looks wrong.
4. **Record inconsistencies** (`K5_partR_HANDOVER.md` §10, `K5_partS_REVIEW_r1.md` §7, `K5_partR_REVIEW_r1.md` minor
   7): `partR_progress.md` says 24 new refusal-class nodes (20, 21 after R9); "the three names gone" lists five; part S
   handover says 26 of 26 mutants (25, the reviewer counted); part S tally "14 differ" is 16 by label;
   `K5_partR_BUILD_NOTES.md` C-R1 and `K5_partR_PREREAD.md` §5 say `ut3_full_sum` masks by a product (false, corrected by
   R9 but not in place); `mutants_R_record.txt` stops at 53 rows (M16's kill in prose only);
   `partR_records/any_table.txt`'s header says "K1".
5. **`K5_DESIGN_NOTE.md` §3.10** calls the "released rows" table complete, but R25 (transpose call with `c` first) was
   only found by reviewer 4 (`k5/REVIEWER4_PLAN.md`).
6. **The program-size gate uses `W = (3,)`**, which the prenotes called a poor point; accepted because the bar is in
   `d` only. If anyone reads the absolute counts as meaningful, they are not.
7. **"No library path red"** in the record run (note §2.2) relied on a shim of the tests; the full suite on part S
   later found one red test the light runs missed (F-R1, a positional private call), and part R found another (U6 in
   `test_packed_frontend`). Light runs alone were not enough twice.
8. **Could not determine:** whether the remaining narrative pages (item 3), the K7 hostile default and meta-test (item
   14), and the two survivor mutants of part T's review (item 16) were done later; whether K6 closed item 18.
