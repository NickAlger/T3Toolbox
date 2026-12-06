# Survey 23: how the work was run, and the small pieces of the last day (2026-12-05)

Surveyor: one agent, read-only, 2026-12-05. All assigned documents were read in full, except the machine-generated
`corewise_mask/records/` (heads and listings scanned), the scripts of `adam_investigation/` and `bench/` (listed, not
opened), and the tools, of which the headers were read (`run_gate.sh` also scanned for its comments and paths). To
attribute the last day's decisions I also read entries 122 to 125 and 188 to 222 of
`dev/graded_messages/implementation/K_ARC_DECISIONS.md` (another survey covers that log as a whole), and checked
commit hashes, diff sizes and a few code facts with `git log` / `git show` / `grep`.

Vocabulary used below (defined once):
- **uniform layer**: objects stored as padded arrays ("supercores") plus host-numpy boolean **masks** marking the
  **real slots**; everything else is **padding**. **Junk** is whatever a caller left in the padding (finite, or
  `inf`/`nan` = "hostile junk").
- **product masking** (`x * m`) versus **selection** (`where(m, x, 0)`): the two ways to keep padding out of a result
  (see section 3c).
- **frame**: the orthogonal base point data at which tangents live; a **tangent** bundles a frame with
  **variations** (padded arrays of the same layout). Frames are often compared **by identity** (`is`) first.
- **corewise functions**: `t3toolbox/corewise.py`, leafwise arithmetic and reductions on trees of arrays.
- **made vs carried**: a piece of a function's output that it computed, versus one it only holds or passes along.
- **"junk in, clean out"**: the packing arc's rule G2 ("liberal in, canonical out"), read as "every output's padding is
  zero"; the source of several over-reaches (section 6).
- **the gate**: the battery of test, doctest, example and docs-build steps run before a slice is committed.
- **the registry**: `tests/test_junk_coverage.py`, a table of rows each calling a public function on junk-padded
  input (built in K7); its "known-gap" rows (`KNOWN_G2`) were removed on the last day.
- **light process**: the way the last day's pieces were run (one implementer at medium effort who looks first,
  direct edits, the suite once, a reviewer only where judged useful).
- **P19**: the documentation slice still to come; many "for P19" items below are release-note lines.

---

## 1. Inventory

| path | what it is | dates | status | disposition |
|---|---|---|---|---|
| `dev/PROCESS_HANDOFF.md` | Orchestrator's account of how Part 1 was run, what went wrong, open process questions | 2026-11 to 12-05 | LIVE (input to the new-process session) | KEEP |
| `dev/OPEN_QUESTION_masking_mechanism.md` | Standing question: should the uniform layer mask by multiplying or by selecting | 2026-12-05 | LIVE (unresolved; per `CLAUDE.md` must not be archived until answered) | KEEP |
| `dev/zeroing_validation/PROMPT.md` | Exact prompt given to a context-free agent to validate the zeroing guidelines | 2026-12-05 | RECORD (reusable for a second run) | ARCHIVE (keep findable if a second run is wanted) |
| `dev/zeroing_validation/CASES.md` | Nine plain-word cases for the validation | 2026-12-05 | RECORD (reusable) | ARCHIVE (as above) |
| `dev/zeroing_validation/OUR_ANSWERS.md` | Orchestrator's answers, confirmed by Nick; changes after the run | 2026-12-05 | RECORD | ARCHIVE |
| `dev/zeroing_validation/AGENT_ANSWERS.md` | The validating agent's answers and where the page fell short | 2026-12-05 | RECORD (ran on a pre-final page) | ARCHIVE |
| `dev/zeroing_validation/LIBRARY_SURVEY.md` | Survey of the uniform layer against the guidelines: R1-R6, J1-J10, C1 | 2026-12-05 | REFERENCE (holds the unfixed "lean" and `nan`/`inf` rows) | FOLD |
| `dev/zeroing_validation/AB_LOOK.md` | Look, build and gate record of fixes A and B | 2026-12-05 | RECORD | ARCHIVE (its release-note sentence to the P19 list) |
| `dev/graded_messages/implementation/BRIEF.md` | Brief of implementer and reviewer for the P slices | 2026-11-16 to 11-21 | SUPERSEDED by `K_BRIEF.md` for K arc; by the coming new process | FOLD (workspace and memory rules, traps) |
| `dev/graded_messages/implementation/ORCHESTRATION.md` | What the orchestrator does per slice; cloud-to-laptop move; lessons | 2026-11-16 to 11-20 | SUPERSEDED (§1-§5); REFERENCE (§7 lessons, §6 carried notes) | FOLD |
| `dev/graded_messages/implementation/BASELINE_laptop.md` | Gate baseline on the laptop at `10e680d` (counts, time, memory) | 2026-11-19 | SUPERSEDED (counts); its memory finding still REFERENCE | ARCHIVE (fold the machine limits) |
| `dev/graded_messages/implementation/K_ORCHESTRATOR_HANDOFF.md` | Orchestrator's resume file for the K arc; §0 the closing state | 2026-11-25 to 12-05 22:52 | §0 LIVE (latest state, open questions, standing rules); §1-§7 SUPERSEDED/RECORD | FOLD |
| `dev/graded_messages/implementation/ADAM_MANIFOLD_INVESTIGATION.md` | Why adam on manifold geometries no longer reproduces 2026.5.0 | 2026-12-02 | RECORD (explanation; two small items owed) | FOLD |
| `.../implementation/corewise_mask/` (4 `.md`: PLAN, PLAN_REVIEW, HANDOVER, REVIEW) | Plan, review, build, review of the corewise `mask=` piece | 2026-12-05 | RECORD | ARCHIVE (release-note lines to P19) |
| `.../implementation/corewise_mask/records/` (12 files: gate logs `.gz`, `.tsv`, `tally.txt`, `line_split.txt`, two scripts) | Gate logs and measurements of the same piece | 2026-12-05 | DATA | ARCHIVE |
| `.../implementation/allclose_fix/` (2 `.md`: NOTES, REVIEW) | The doubled-`allclose` fix and its review | 2026-12-05 | RECORD | ARCHIVE |
| `.../implementation/carried_frame/LOOK.md` | Look and build of `local_model(frame=F)` keeping the caller's frame | 2026-12-05 | RECORD | ARCHIVE |
| `.../implementation/padding_gaps/LOOK.md` | Look and build: corewise `retract`/`project`, `to_ut3` zero padding | 2026-12-05 | RECORD | ARCHIVE |
| `.../implementation/padding_gaps/RANDN.md` | `UNIFORM_COREWISE.randn` zero padding | 2026-12-05 | RECORD | ARCHIVE |
| `.../implementation/padding_gaps/RANDN_SURVEY.md` | Survey of uniform randns and tests that took junk from them; keyword proposal | 2026-12-05 | RECORD (one test-quality caveat open) | FOLD |
| `.../implementation/padding_gaps/RANDN_KEYWORD.md` | Build record of the `zero_padding` keyword | 2026-12-05 | RECORD | ARCHIVE |
| `.../implementation/adam_investigation/` (6 scripts: `adam_steps.py`, `bisect.sh`, `compare*.py`, `perturb.py`, `trace_gauge.py`) | Reproduction, bisection and gauge-trace scripts of the adam report | 2026-12-02 | TOOL (not needed for remaining slices) | ARCHIVE |
| `.../implementation/bench/` (6 scripts + `README.md`) | Jet benchmarks old kernels vs engine (11-21); P16 side-by-side scripts | 2026-11-21 | RECORD; the jet scripts cannot run on HEAD (old kernels deleted in K0) | ARCHIVE (fold README findings to Part 2 notes) |
| `.../implementation/run_gate.sh` | The gate: suite, doctests, pages, examples, sphinx, optional slow tier | 2026-11-16 to 12-04 | TOOL, still used (last day ran its doctest/sphinx steps) | KEEP |
| `.../implementation/timed.py` | Runs a command, records wall time, peak tree RSS, lowest MemAvailable | 2026-11-16 | TOOL, used by `run_gate.sh` | KEEP (beside it) |
| `.../implementation/versions.py` | Prints package versions for the gate log | 2026-11-16 | TOOL, used by `run_gate.sh` | KEEP (beside it) |
| `.../implementation/inventory.py` | Static scan of references to names Part 1 changes or removes | 2026-11-16 (P0) | TOOL; possibly useful for P19's sweep of prose | KEEP until P19, then ARCHIVE |
| `.../implementation/inventory_names.json` | The frozen name lists `inventory.py` searches (P0's tree) | 2026-11-16 | DATA for `inventory.py` | as `inventory.py` |
| `docs/contributor/padding_zeroing_guidelines.md` | Contributor guidance: when to zero the padding of returned arrays | 2026-12-05 | LIVE (rendered, CI doctested; outside `dev/`) | KEEP (stays where it is) |

Notes on the tools (asked for by the prompt):
- **`run_gate.sh`** runs, strictly one after another: `suite` (`pytest tests/ -q -rfEs -p no:cacheprovider`, `-n N` if
  N > 1), `doctest-modules`, `doctest-quickstart` (`docs/getting_started.rst`), `doctest-pages` (every `docs/*.md` and
  `docs/contributor/*.md` except `doctest_style.md`, each page separately since 2026-12-01, decision 57), `examples`
  (every `examples/*.py`), `sphinx` (`-W --keep-going`, output under the log dir). `slow` only when named:
  `T3TOOLBOX_SLOW_TESTS=1` on `tests/test_oracle_sweep.py tests/backend/test_uniform_curvature.py
  tests/test_sampling_uniform.py` (the last added in K5). Modes: `--detach`, `wait LOGDIR`, `stop LOGDIR`, `quick
  TARGET`. **Path dependencies:** computes the repository root as three folders above itself
  (`REPO="$HERE/../../.."`, line 57) and finds `timed.py` and `versions.py` beside itself (lines 58, 231): **moving it
  requires editing line 57 or moving all three together to the same depth.** Also needs Linux `/proc` and `setsid`,
  `python3` of the project env first on `PATH`, and the lock file `/tmp/t3toolbox_gate.lock` (one run at a time).
- **`timed.py`**: stand-in for `/usr/bin/time -v`; samples RSS of the process tree and MemAvailable every 0.5 s,
  writes a stats line and a `.trace` file; `--limit` kills at a time limit. Standard library only.
- **`versions.py`**: one line of versions (python, numpy, jax, scipy, optax, pytest, xdist, subtests, sphinx, autoapi,
  theme, myst).
- **`inventory.py`**: static (never imports the library); searches `t3toolbox/`, `tests/`, `docs/`, `examples/`,
  `CLAUDE.md`, `README.md` for the names frozen in `inventory_names.json` (166 sampling names, 51 frontend sampling
  methods, 6 model factories, 7 others), classifying each hit by context and kind. Same three-up `REPO` computation
  (line 93). Its purpose was P20's final "no reference to a deleted name" search (P20 became K0); the K arc noted that
  the pages' prose is P19's to clean (`K_ORCHESTRATOR_HANDOFF.md` §4, row K0), so it may still serve P19. Whether P19
  will use it: unknown.
- Also used by the last day's gates but outside my set: `dev/graded_messages/implementation/k1/tally.py` (compares two
  `-v` suite logs node by node; every last-day piece reported its "tally").

---

## 2. What was done

### Background: how the process documents came to be (2026-11-16 to 11-25)

- **2026-11-16**: `BRIEF.md` written after Nick approved `PART1_PLAN.md` ("Plan approved. Go ahead.", 21:16). Cloud
  workspace (2 cores, 7 GB, Python 3.13, numpy 2.5, jax 0.12); P0 to P4 built there by Fable 5.2 agents on medium
  effort (`ORCHESTRATION.md` §2). History rewritten that day to fix commit authorship (`COMMIT_HASH_MAP_2026-11-16.md`).
- **2026-11-19**: work moved to Claude Code on the laptop; `ORCHESTRATION.md` written; `BASELINE_laptop.md` taken at
  `10e680d` (10:55-11:44): suite at `-n 3` 1,632 passed, 5 skipped (slow tier), 1 xfailed (contraction-order marker
  carried to Part 2), 66,243 subtests, 1,401 s, **peak 9.8 GB RSS, lowest MemAvailable 2.5 GB**; doctest-modules 310;
  pages 48; examples 14 (421 s); sphinx 0 warnings (1,052 s); about 49 minutes in all. Draft PR #26 opened so CI runs
  on the branch (it never had: two floor failures from P1, P2 had sat unseen three days, `ORCHESTRATION.md` §7).
  From here: Opus 5.5 high effort, the same pair kept slice to slice, three planned pauses (after P4d, P11, P15).
- **2026-11-20**: `-n 2` from P9b (P9a's gate at `-n 3` left 1.56 GB); `tests/conftest.py` enforces builtin `subTest`
  labels; the `pgrep -f` self-match trap (a wait loop ran two hours).
- **2026-11-21**: jet benchmarks at the third pause (`bench/README.md`); a fresh pair of agents from P16 (the first
  pair's contexts were near their limit); P16 committed in four reviewed parts on local `p16-wip`, then squashed.
- **2026-11-25**: the packing sub-arc (K0-K7) planned and signed off; `K_ORCHESTRATOR_HANDOFF.md` written; Nick sets the
  K process in his words (section 3a).

### The adam investigation (2026-12-02)

- **Asked by** the orchestrator (decision 122), after K4's second reviewer measured that `adam` on the manifold
  geometries differed from 2026.5.0 by a relative 3e-4 to 8e-4 after 2 to 4 steps (corewise: 2e-11; other optimizers
  about 1e-10), while the log had recorded only "Adam 9e-8 by its eps" at P16. Hypotheses posed: (a) a non-invariant
  optimizer following an equivalent representation a slice changed; (b) a changed constant; (c) a changed draw;
  (d) a genuine error in the manifold path.
- **Found** (`ADAM_MANIFOLD_INVESTIGATION.md`, on `a807835f`; 35 code commits bisected): **not an error.** In 2026.5.0
  itself, perturbing the data by a relative 1e-14 moves the iterate by 3.5e-4 after two steps, and the release's ragged
  and uniform runs differ from each other by 2.3e-4. Mechanism: the T3-SVD retraction returns orthonormal cores, so
  from step 2 every singular value the frame sweep sees is exactly 1; the singular vectors are then fixed only up to a
  rotation that rounding picks (seen: a swap of two rows); gauge-invariant quantities do not move (dense gradient agrees
  to 7.8e-12; `mc_sgd`, `gradient_descent`, `newton_cg` reproduce), but adam's elementwise second moment and its moments
  carried between frames without transport are not invariant. Two change points, both rounding only: P12a `5905b733`
  (apply transpose on the engine; contraction order) and P16 `eb4d5732` (minibatch scale `n/b` moved onto the misfit,
  changing only `eps`'s relative weight). The batteries missed it because every adam row in P16's side-by-side was
  corewise, and P16 compared against `0acf7868`, which already had P12a.
- **Outcome**: Claude's judgement (123), confirmed by Nick (125, his words in section 4): no behaviour change; K4's
  battery does not pin manifold adam at 1e-10 (checked for running and descending; corewise adam pinned at 2e-11, then
  1e-9); **K4's part R reworded the warning, `adam`'s docstring and the fitting page to "ill-advised and unsupported"**
  (verified: `t3toolbox/optimizers.py:469-474`, `docs/fitting_and_optimization.md:102, 230`). Owed: section 5.

### The last day, 2026-12-05 (times CT; all landed on `graded-messages` with green CI per `K_ORCHESTRATOR_HANDOFF.md` §0)

K7 finished at 11:53 (`37415450` code, CI green, decision 188); Nick had asked for a pause after K7. He then ordered
small pieces one at a time. In order:

1. **Corewise `mask=`** (decision 189 at 12:12 to 196 at 14:41; library commit **`8cea63d9`**). Optional `mask=` (a tree
   like `X` of host bool arrays, broadcasting; `None` = today's code exactly, identical jaxpr) on seven functions of
   `t3toolbox/corewise.py`: `corewise_equal`, `corewise_dot`, `corewise_stack_dot`, `corewise_norm`,
   `corewise_stack_norm`, `corewise_err`, `corewise_relerr`; selection on each operand *before* the product (selecting
   the product gives a `nan` gradient). New private helpers `corewise._mask_children`, `corewise._selected`,
   `backend.common._supercore_real_slots` (host elementwise masks via the existing mask functions applied to host
   ones). Wired into `corewise_equal` of `PackedVectors`, `UniformTuckerTensorTrain`, `UT3Weights`, `UT3Frame`,
   `UT3Variations`, `UT3FrameWeights` (and `UT3Tangent` by delegation) and into `allclose` of `UT3Weights`,
   `UT3FrameWeights`, `UT3Variations`. **J1** (Nick: "compare real slots only"): uniform `corewise_equal` now compares
   masks and shape bitwise and supercores on real slots only, a change of 2026.5.0's documented "bitwise incl.
   padding". **J2 option B** (Nick): `utv_corewise_inner` switched from product to selection keeping its reduction
   (bitwise unchanged on finite padding: 286 arrays, 0 differences, incl. `newton_cg` on both uniform geometries).
   Size: library +119/-59 code, +53/-30 doc (git: 13 files, +410/-99 with tests), against a plan estimate of about 70
   lines. Gate: suite `-n 2` **2,083 passed, 7 skipped, 1 xfailed, 96,223 subtests (34 min)**; slow tier three files
   85 passed, 28,831 subtests (29 min); docs on a copy; floor on changed files. Reviews: plan reviewed once ("ready ...
   with four small changes": helper renamed, single masked call for `UT3FrameWeights`, drop per-leaf `None`, one
   assertion rewritten so it still checks padding); build reviewed once (sign off; four mutations each caught; two
   optional trims taken). About three hours, mostly gate time.
2. **Doubled `allclose`** (192, 193 at 12:51-12:53; done 197 at 15:21; commit **`ba58cc4a`**). Found during the mask
   plan: `T3Frame`, `T3Variations`, `UT3Variations` each defined `allclose` twice; the newer definitions of 2026-08-24
   (`707653d8`, symmetric reference `max(||a||,||b||)`, default rtol from `safety.comparison_rtol`) had been added
   above the older ones (fixed `rtol=1e-9`, one-sided reference), so **the old ones were live and the new ones dead
   code since 2026.2.0**, whose changelog described the new semantics. Deleted the three old definitions (-39 lines);
   the surviving `UT3Variations.allclose` selects real slots via the masked `corewise_stack_dot`; `T3Variations.allclose`
   now raises `ValueError` on different stack shapes (+3 lines; a fix beyond the order, judged minimal). New `ast` test:
   no class in `t3toolbox/*.py` or `backend/*.py` defines a method twice. Suite 2,088 / 96,229. One review: sign off
   (also ran the three methods under `jit`). About 40 minutes.
3. **`local_model(frame=F)` keeps the caller's frame** (199 at 16:38, look 201, done 202 at 17:18; commit **`99f0d17a`**).
   Three lines in `fitting.local_model` seed the `cached_property` `frame` through `model.__dict__['frame'] = frame`
   (no new field: P16's review had rejected storing the frame twice). `model.frame is F`, the gradient and Hessian
   products are tangents at `F`; values bitwise unchanged; after a pytree or `jit` round trip the frame is derived
   again. `fitting.py` +8/-4, tests +72 (class `TestTheCallersFrameIsCarried`, 4 tests on both layers). Suite 2,092 /
   96,237 (36 min). Reviewed by the orchestrator reading the diff, no reviewing agent. About 40 minutes. `model.batch`
   (rebuilt wrapper on every access) left (205).
4. **Padding gaps** (191, 200 at 16:40; look 201; done 203 at 18:24; commit **`d8bc281f`**). New private helper
   `backend.common._select_real_slots` (`where` against host real-slot masks). `UNIFORM_COREWISE.retract` (backend
   `_uniform_additive_retraction`, `UniformCorewiseGeometryOps.retract`, `utv_corewise_retract`) returns zero padding;
   `UNIFORM_COREWISE.project` returns a **new tangent at the same frame object** with selected variations (it used to
   return `v` itself), backend too; `utv_to_ut3` (behind `UT3Tangent.to_ut3`) selects before return (it concatenates;
   the brief's "multiplies" was wrong). Registry: `KNOWN_G2` removed, its four rows ordinary, two new rows; 
   `test_project_is_identity` now checks frame identity. Library about 30 code lines (git: 6 files, +80/-31). With clean
   padding, every corewise and manifold optimizer iterate bitwise unchanged (numpy; jax under `jit`). Suite 2,092 /
   96,239; slow tier 85; floor. No reviewing agent. About 1.5 hours. Found in passing: `UNIFORM_COREWISE.randn` leaves
   N(0,1) in the variations' padding; `utv_to_ut3`'s docstring says appended boundary mask slots are "FULL ones"
   where the code appends zeros.
5. **`UNIFORM_COREWISE.randn` zero padding** (204 at 18:39; done 206 at 19:12; commit **`402ee628`**): `randn` now
   returns `self.project(...)` of the raw draw, as the manifold twin does (git: +25/-3 incl. test). The implementer
   found that `test_project_is_identity` had become vacuous (its input padding was now zero) and rebuilt it from the
   raw `_randn_variations_at` draw. Suite 2,093 / 96,243. No reviewer (Nick, 204: "you can use judgement about when to
   use a reviewer").
6. **Process handoff** written (204 at 18:39; committed `f975600e` at 19:12): `dev/PROCESS_HANDOFF.md`.
7. **The `zero_padding` keyword** (207 at 19:18; survey `RANDN_SURVEY.md` at 19:38; scope 212 at 19:57; accepted 221 at
   21:12; library commit **`6ade2284`** at 21:13, together with the guidelines page). Nick asked whether tests relied on
   randn's junk (they did: three groups had silently weakened; none vacuous after the repair above) and for an option
   not to zero. `zero_padding: bool = True` on `UNIFORM_COREWISE.randn`/`randn_like`, `UNIFORM_MANIFOLD.randn`/
   `randn_like`, `SharedGeometry.randn`/`randn_like` (uniform base only; with a ragged base `False` raises
   `TypeError`), and `UT3Variations.randn`/`randn_like`, **whose default changed to zero padding** (a released-behaviour
   change). `False` keeps the raw draw in the padding with the same real slots; a returned tangent's frame is the
   given object. New private helper `uniform_manifold._keep_raw_padding`. The weakened tests pass `False` (the
   loops over both layers branch on the layer). Library +54/-24 code, +17/-8 doc. Suite 2,095 / 96,254; oracle-sweep
   slow tier 7 passed, 12,790 subtests (27 min). No reviewer.
8. **The zeroing guidelines page** (208 at 19:36 to 216 at 20:17; mechanism-neutral 220 at 21:03; landed in
   `6ade2284`). Drafted by the orchestrator from Nick's principles as `dev/ZEROING_GUIDELINES_DRAFT.md` (since moved,
   no longer exists), corrected by him three times (209 cost; 210 a keyword when unsure; 211 the two "unsure" cases
   merged), moved to `docs/contributor/padding_zeroing_guidelines.md` and listed in `docs/contributor_guide.rst` (213).
   **Validated once** (214-216): a context-free agent read only the page and nine cases (`CASES.md`) and agreed with the
   orchestrator's and Nick's answers on seven; it differed on adding two tangents and adding two tensors (it zeroes,
   as a lean). Nick changed his answer on tensors to "zero"; accepted the agent's answer on tangents as fine; the page
   gained a tensor-addition worked case, definitions of made/carried, cost "past the function", and a borderline
   paragraph (`53f22f80` on the side branch). **Then made mechanism-neutral** (220: "never a multiply" and `where`
   removed).
9. **The library survey from the page** (217 at 20:23; report 219 at 20:56; `LIBRARY_SURVEY.md`, on `53f22f80`). Read-only,
   one agent, told not to read `dev/`. Baseline: with clean inputs every made output has zero padding. Findings: 6 reads
   (R1, R2 with finite junk; R3-R6 only with `inf`/`nan`), 10 "returns junk" (5 sure, 5 lean), 1 "carried but new"
   (C1), all 22 frame-identity checks hold; six places where the page fell short. Nick: "Fix A, B"; leans left;
   mechanism "requires further thought" (open question).
10. **Fixes A and B** (219; look and build `AB_LOOK.md`; accepted 222 at 22:24; library commit **`b58752e3`**, records
    `c4ea004c`). Through the existing (product) mask functions, no selection, no helper: `ufv_variations_sum_stack`
    masks its input before summing (R1: one element's padding had landed in a real slot when the stack's masks vary,
    off by 2.1e3 on values of size 7.8); `ut3_squash_tails` returns the masked Tucker supercore it already computed, so
    tensor `+`, `-`, `sum_stack`, `squash_tails` return zero Tucker padding (J1, J3, J4); left/right TT
    orthogonalization likewise (J5); `ut3svd_supercores` and `_ut3svd_shared_supercores` docstrings state "zero padding
    in" for both supercores (R2). Library 4 files +15/-8 (six code lines); tests +46 (72-subtest test, varying-mask
    `sum_stack` test, four registry rows), each failing before and passing after. Clean padding: bitwise unchanged,
    numpy and jax, incl. `newton_cg`. Suite **2,097 passed, 7 skipped, 1 xfailed, 96,330 subtests**; slow tier with the
    release command 52 passed, 13,076 subtests (26.5 min); floor on the three changed files. No reviewer. CI green
    (`4da89c93`, 22:45).
11. **Session closed** at 22:52 by Nick: "that is all for now. I will do the cleanup in another session."
    (`K_ORCHESTRATOR_HANDOFF.md` §0, commit `ae7db51d`).

Side branches left on the remote, all squashed onto `graded-messages`: `k5-wip`, `k6-wip`, `k7-wip`, `corewise-mask`,
`allclose-fix`, `carried-frame`, `padding-gaps`, `randn-padding`, `randn-keyword`, `padding-ab` (verified with
`git branch -a`). No local side branches remain.

---

## 3. The design as it stands

### 3a. The process as it was actually run

**Stage 1: the P slices, cloud then laptop (2026-11-16 to about 11-24)** (`BRIEF.md`, `ORCHESTRATION.md`).
- Roles: an **implementer** writes a slice; a **reviewer** critiques; rounds until `SIGN OFF`; the orchestrator
  (Claude) looks it over, writes the `LOG.md` entry, commits (staging by name, one commit per slice), pushes, reads
  both CI legs. Agents never commit, push or switch branches. Major issues (a departure from a decided row, a public
  name, the slice order) go to Nick; minor ones the orchestrator decides and records.
- Artifacts per slice: `P<n>_HANDOVER.md` (what changed; tests and what each establishes; the gate's commands and
  counts with failures marked baseline/new; departures and choices; things found outside the slice),
  `P<n>_REVIEW_r<k>.md` (verdict on line 1; numbered findings with severity blocking / should fix / minor),
  `P<n>_RESPONSE_r<k>.md`.
- Reviewer duties: judge the diff, not the handover; check against plan, decided rows, `CLAUDE.md`; **test the tests by
  mutation in a scratch copy**; check the mathematics with its own dense computation.
- Agents: cloud Fable 5.2 medium (P0-P4, a new pair per slice); laptop Opus 5.5 high, the **same pair kept** from P4a
  ("Keep the same agents going so they have more context", Nick 2026-11-19); a **fresh pair from P16** (contexts full).
  A full agent that fills writes a carry-over note and a replacement starts from it.
- Three planned pauses for Nick (after P4d, P11, P15).
- Required reading (Nick 2026-11-19, repeated 11-21): pick methods of `TuckerTensorTrain` (e.g. `probe`, `t3svd`, one
  arithmetic method), read them and trace their backend calls all the way down; say in the first report which.
  From P16 also `LOG.md` from P12 and the P12-P15 notes. A "traps found so far" list: a size-1 axis broadcasting where
  a rank was meant; garbage in uniform padding leaking into a reduction; a circular test comparing a function with
  itself; a wrongly claimed "equivalent mutant"; a swapped pair of same-shaped arguments; a float64 `eps` on a float32
  run (`BRIEF.md`, "From P16 on").
- Standing rules: `subTest` labels are builtins (enforced by `tests/conftest.py`); never wait with `pgrep -f` /
  `pkill -f` on a pattern in the shell's own command line; "the same value" means equal within rounding (bitwise
  identity has low weight); do not weaken a test to pass; doctest output pasted from a real run; floor code must run on
  Python 3.9 / numpy 1.x; "Issues: stop and report" when the plan cannot be done as written.

**Stage 2: the K arc (2026-11-25 to 12-05 11:53)** (`K_ORCHESTRATOR_HANDOFF.md` §3, Nick's words in section 4).
- Each slice: a **plan phase** (`K<n>_DESIGN_NOTE.md`, reviewed in rounds to sign-off, then the orchestrator approves)
  and a **build phase** (handover, review rounds, orchestrator approves); large slices (K1, K4, K5) in reviewed
  **parts** on a local side branch, squashed (the branch may be wrong between parts). Two Opus agents at high effort,
  briefed to get familiar with the library first and to use judgement. The orchestrator logs every decision in
  `K_ARC_DECISIONS.md` (222 entries at the end) and pauses for "big decisions" (its reading: a departure from a
  ruling or the plan's design, a public name not in the plan, a change of slice order or scope, a silent wrong answer
  in released behaviour, a new principle). Budget: no agents beyond the pair (plus replacements) without telling Nick.
- What it became (`PROCESS_HANDOFF.md` §3): per part, the suite twice (builder, reviewer), the slow tier twice, an
  old-environment run, mutation runs, value-comparison runs ("witness" records of every test's computed values before
  and after); every test must have a mutant it kills; a library change built as scripts on a scratch copy then
  applied; tests whose call form changes converted first on the unchanged library; every public docstring written in
  full and every error message tabulated with its exact words before code (295 rows in K4, 150 in K5, 151 in K6). A
  part that only changed how tests call a function cost about four hours of machine time.

**Stage 3: the light process of the last day** (`PROCESS_HANDOFF.md` §6; decisions 189, 199, 204).
- The goal in Nick's words; one implementer (Opus, medium effort), **no required reading** (189), told to look first
  and report the smallest change, with a size budget and "if it needs more, stop and tell me"; a plan of a page or two
  shown to Nick only where he asked (only the corewise mask); direct edits on a short side branch (no step scripts, no
  parts); one review, or none for a few lines (from 18:39, at the orchestrator's judgement); the suite once, the slow
  tier only when the optimizer path was touched, doctest pages and sphinx on a copy made from the commit (another
  session drafts untracked pages in `docs/howdoi/`), the floor env on the changed test files, a node-by-node tally
  against the previous run; squash onto `graded-messages`, push, read CI.
- Survey agents (read-only, measured findings) were used four times: the junk-rule survey (194, `JUNK_RULE_SURVEY.md`,
  outside my set), the randn survey, the guidelines validation, the library survey.
- New the same day: Nick began saying how firmly he holds an answer ("tentatively", "medium confidence", "firm"),
  and the log records it (198, 199, 212, 218).

**The gate and the machine limits** (`BRIEF.md` workspace; `BASELINE_laptop.md`; `run_gate.sh`).
- Laptop: 8 cores, **13 GB**, about 19 GB free disk; env `t3toolbox` (py3.11, numpy 2.4.6, jax 0.10.2; the twin of CI's
  current leg); floor env `tttt` (py3.9, numpy 1.22, jax 0.4.30) only to reproduce a floor failure, later used for the
  changed test files.
- **One heavy run at a time**; never sphinx beside a test run (Nick ran the machine out of memory that way); implementer
  and reviewer never test at once; nothing left running at the end of a turn. `-n 3` maximum (peak 9.8 GB), **`-n 2`
  from P9b** and throughout the K arc and the last day.
- Times: the suite about **35 minutes** at `-n 2` (34 and 36 min measured on the last day); the slow tier 26-29 min
  serial; CI 20-35 minutes; the whole gate about 49 minutes at baseline.
- CI: draft PR #26 runs the current leg (py3.11/numpy 2/jax), the floor leg (py3.9, numpy 1.26, jax 0.4.30), the
  examples and the docs build on every push; the orchestrator holds other pushes while CI runs.
- Lessons kept (`ORCHESTRATION.md` §7): stale bytecode after a same-size edit-and-restore (mutate only in a copy, or
  `python -B`); times from the clock, not memory; "a plan agreed by a reviewer can still hold a decision nobody made"
  (the site group `S`; Nick's rule since: a new group in the contraction strings, or any abstraction of that weight,
  is raised with him first); `git add` by name; `jnp.einsum`'s default `optimize` differs (jax 0.10 `'auto'`, 0.4.30
  `'optimal'`, exponential), so many-operand einsums on jax pass `'greedy'`; read both CI legs after every push.

### 3b. The zeroing guidance, current form and firmness

Source: `docs/contributor/padding_zeroing_guidelines.md` (105 lines, committed in `6ade2284`). It replaces "junk in,
clean out" read as a rule ("tried as a rule and over-reached several times").

- **Reading vs returning.** *Reading*: no real value may depend on the padding; a sum, norm, dot, comparison or solve
  that touches padded slots must mask it out first. "Close to absolute"; the one exception is a raw primitive stating
  "zero padding in" as a docstring precondition. Cost never excuses a read. *Returning*: what the padding of a
  returned array holds; a judgement call that never changes a real value.
- **Principle**: "Be generous in what you accept and strict in what you produce." It speaks of what a function makes,
  not of what it was handed and passes along ("Zeroing those is not strictness; it is modifying something that was not
  ours to modify").
- **Questions, per piece of the output**: (1) made or carried? (one input's arrays rearranged = carried, handed back as
  *the same object*; entries of several inputs combined = made; slots real in an input that become padding in a
  smaller result = made); (2) the contract (what the caller expects back as "the same thing"); (3) what breaks
  downstream either way (identity/bitwise comparison, caching by value, reuse; or junk carried step to step, unmasked
  readers, equal results comparing unequal); (4) cost, weighed against the function and against what will be done with
  the result (evidence, not a verdict); (5) still unsure: if a wrong choice costs nothing much, pick the cheaper and
  say it is tentative; if it is a real problem for someone, add the keyword **`zero_padding=`** (same name everywhere)
  with the favoured default. Questions 2 and 3 outweigh 1; cost tips only an open case.
- **Worked cases**: `project` (variations zero, frame the given object); `retract` and optimizer results (zero);
  `ut3_unscale_coordinates` (zero throughout, TT cores included); `to_ut3` (zero); tensor `x + y` (zero); `local_model
  (frame=F)` (`model.frame is F`); a container of caller data (hand back as it came); small reshape/slice/re-bundle
  helpers (leave); uniform `randn` (zero by default, `zero_padding=False` keeps the raw draw); comparisons and measures
  (reading only; "an object with `nan` in its padding equals itself"); a frame-comparing guard (may mask copies, never
  changes the frames); the sampling engine's echo of the sample (carried in principle, today a zeroed copy, left
  tentatively).
- **On change**: say it in the docstring in one clause; look for tests that used the old behaviour as their junk
  source; registry rows can check "padding zero" and "same object". When unclear: list the pieces, answer per piece,
  ask; record how firmly the answer is held ("an answer given tentatively is not a precedent"). Borderline cases
  (adding two tangents is named) may be decided either way.
- **Deliberately mechanism-neutral** (220): says padding must be masked out, not how.
- **Firmness**: the page itself is guidance, not rules. **Firm (Nick, 218):** do not add cases or rules to the page
  and do not quote decided cases as precedent; change it only for a strong reason, stated. The underlying rulings:
  191 (Nick's words: new = zero padding, carried = untouched; not recorded as firm), refined by **198 (firm)**: his two
  tests, the contract and the practical analysis. 199: leaving the echo and a held variable is **tentative**; keeping
  the local model's frame **medium confidence**, "not ... a hard rule". 205 `model.batch` left: a **lean**. 212 the
  keyword's scope: **medium confidence, not precedent**. 216 tensor addition zero: his words, firmness not recorded.
- Validation status: validated once, but **on an earlier version of the page** (section 7).

Related contracts in force (from my documents):
- `docs/uniform_equivalence_contract.md` ("What the padding may hold", line ~118-121): outside the sampling layer the
  uniform library masks by a product, so **the padding of a uniform tensor's cores must be finite**; the packing arc's
  G2 adds that **data** (samples) may hold anything in its padding because the engine selects
  (`K_ORCHESTRATOR_HANDOFF.md` §5).
- Uniform `corewise_equal` compares masks and shape bitwise and the supercores on real slots only (J1); bitwise with
  padding remains `corewise.corewise_equal(a.supercores, b.supercores)` (stated in `docs/numerical_contracts.md`).
- `allclose` on all frame/variation classes: symmetric reference `atol + rtol * max(||a||, ||b||)`, default rtol from
  the array type; structural mismatch raises `ValueError`.
- Private helpers now shared: `backend.common._supercore_real_slots` (host bool elementwise masks of supercores),
  `backend.common._select_real_slots` (`where` against them), `uniform_manifold._keep_raw_padding`.
- Adam on a manifold geometry: allowed, with a `RuntimeWarning` that it is "ill-advised and unsupported"; COREWISE is
  its geometry.

### 3c. The masking-mechanism open question, stated fully

Source: `dev/OPEN_QUESTION_masking_mechanism.md` (opened 2026-12-05; Nick's to decide) and decisions 219, 220.

- **The question.** To keep padding out of a result, uniform code can **multiply** by the mask (`x * m`) or **select**
  with it (`where(m, x, 0)`). The library does both, in different places. Which should it be, and where?
- **Where things stand.**
  - Most of the uniform layer multiplies, through three functions almost everything calls:
    `ut3_masking.ut3_apply_masks`, `ufv_masking.ufv_apply_frame_masks`, `ufv_masking.ufv_apply_variations_masks`. Since
    `0 * nan = nan`, the documented contract is that core padding must be finite.
  - The sampling layer selects since K5 (2026-12-04): the engine, the fitting oracle's own sums,
    `ut3_unscale_coordinates`. Places added since that also select: the masked corewise functions, the uniform
    tangent's inner product (`utv_corewise_inner`, J2), the corewise geometry's `retract`/`project`, `utv_to_ut3`.
  - Masks are host numpy booleans (static structure, a jit cache key by value).
- **History (Nick, 2026-12-05, verbatim):** "This derives from an ancient research version of this code, from years
  ago, where the masks were float arrays. The advantage of that was it provided a unified mechanism for masking and
  weighting, and that it allowed for masks to be traced device arrays so rank changes could happen without
  recompiling, as long as the supercore shapes remained constant. This went back and forth with different approaches.
  Finally this summer or maybe late this spring, as I was taking my old code and turning it into a proper library, we
  went with host boolean masks, for a variety of reasons. We are considering resurrecting the idea of rank changes
  without recompiles in the performance arc Part 2, perhaps in a limited sense. The selection rule from K5 cuts against
  the main way masking has been done for a long time. That said, it does deal with nans correctly."
- **Evidence for selection:** with `nan`/`inf` in core padding, product masking fails: about forty public calls return
  `nan`, raise `LinAlgError` or flip a verdict, including `x.allclose(x)` and the same-frame guards
  (`LIBRARY_SURVEY.md` R3-R6). A ~16-line scratch patch switching the three functions to selection fixed all but two
  measured cases (`ut3_sum_stack`, the tied `utv_to_ut3`, about a line each); **not run against the test suite**.
  Selection does not require host masks (a `where` takes a traced boolean or a float mask), so it does not by itself
  rule out rank changes without recompiling.
- **Evidence for multiplication:** it unifies masking with weighting (both at once would be something like
  `where(m != 0, x * m, 0)`); it is the long-standing mechanism; objects the library makes have zero padding, so the
  failure only concerns hand-built arrays or an upstream bug.
- **Neutral facts:** with finite padding both give the same real values except the sign of a zero (`-3.0 * 0 = -0.0`;
  selection gives `+0.0`; measured in K5). Cost is one elementwise pass either way. Under autodiff, selecting a product
  (`where(m, x * y, 0)`) gives a `nan` gradient when unselected slots hold `nan`; selecting each operand first does not.
- **What it touches:** Part 2 (traced masks; whether masks stay host constants); the weighted layer if masks and
  weights are unified again; the finite-padding contract in `docs/uniform_equivalence_contract.md`; the guidelines page
  is silent on it by design.
- **Frozen until answered:** new code uses the mechanism its module already uses; do not convert product masks to
  selections or the reverse as a side effect; fixes for results that depend on finite junk go through the existing
  mask functions (as fixes A and B did). `CLAUDE.md`'s list of open questions was **not** edited to name it (verified:
  `CLAUDE.md` names only `OPEN_QUESTION_extension_surface.md`).

### 3d. Design rulings summarized in my documents (pointers; other surveys own them)

`K_ORCHESTRATOR_HANDOFF.md` §5 summarizes the packing rulings as of 2026-11-25 (the plan is `PACKING_PLAN.md`): the
container is the form (a sequence of `d` arrays is ragged, one array is packed; no mixing, no guessing); no sampling
function packs or unpacks; **G1** mode sizes checked on the ragged form; **G2** liberal in, canonical out, the engine
selects everything it reads; **G3** one operation per function, one return type, the engine the only exemption; the
weights `M = gamma * block_weight**2 * full_weight**2`; the batch knows its kind; the frontend has its own batch class
of `PackedVectors`. These may have been revised during K1-K7; see the K-slice surveys.

---

## 4. Decisions

| source | decision | who | how firm | purpose and limit | in force? |
|---|---|---|---|---|---|
| `ORCHESTRATION.md` §2; `TARGET_DECISIONS.md` "How Part 1 is implemented" | Implementer + reviewer loop to sign-off; orchestrator commits; majors to Nick | Nick, his own words (2026-11-16 20:51) | not recorded | — | Yes until the new process |
| `BRIEF.md` "How the two agents work" | Keep the same pair slice to slice | Nick, his own words ("Keep the same agents going so they have more context", 2026-11-19) | not recorded | more context | Replaced by fresh pair at P16; **REVISIT**: `PROCESS_HANDOFF` §3 says agents last about one phase |
| `BRIEF.md` "Required reading" | Agents read `TuckerTensorTrain` methods traced to the backend before work | Nick, his own words (2026-11-19, 11-21) | not recorded | prevent style/architecture misfits (list in §2 of PROCESS_HANDOFF) | Dropped for the last day (189). **REVISIT** (c): Nick, 12-05: agents copy the style literally, bloats context |
| `BRIEF.md` rules | "The same value" means equal within rounding; bitwise identity low weight | Nick, his own words (2026-11-20) | not recorded | simplicity and performance decide | Yes |
| `BRIEF.md` workspace | `-n 2` test workers from P9b | orchestrator (Claude), from a measurement | not recorded | memory margin (1.56 GB at `-n 3`) | Yes |
| `BRIEF.md` | P16 committed in parts on local `p16-wip`, squashed | Nick, his own words (2026-11-21) | not recorded | — | Pattern reused in K arc |
| `ORCHESTRATION.md` §7 | A new group in the contraction strings, or any new abstraction of that weight, is raised with Nick first | Nick, his own words (rule after the site group `S`) | firm (stated as his rule) | a reviewer-agreed plan can hold a decision nobody made | Yes |
| `ORCHESTRATION.md` §7; `TARGET_DECISIONS` "Carried to Part 2" item 7 | Many-operand einsums on jax pass `optimize='greedy'`; the general question carried to Part 2 | orchestrator; Nick carried it (2026-11-20) | not recorded | floor jax hangs | Yes |
| `K_ORCHESTRATOR_HANDOFF.md` §3 | K process: plan phase + build phase, each reviewed to sign-off then orchestrator approval; Opus high; familiarization; judgement | Nick, his own words (2026-11-25) | firm (explicit instruction) | — | Ended with K7; **REVISIT** (c): the source of the heavy process Nick criticizes |
| `K_ORCHESTRATOR_HANDOFF.md` §3 | "my instructions here in chat supercede those in BRIEF.md and ORCHESTRATION.md wherever they conflict" | Nick, his own words (2026-11-25) | firm | — | Yes |
| `K_ORCHESTRATOR_HANDOFF.md` §3 | What counts as a "big decision" to pause for (five kinds) | orchestrator ("my reading") | not recorded | — | **REVISIT** (d): defined what reached Nick |
| `K_ORCHESTRATOR_HANDOFF.md` §5, G2 | Liberal in, canonical out; engine selects everything it reads | Nick, agreeing to a recommendation (packing plan) | not recorded here | — | Read as "every output's padding is zero", **REVISIT** (c): nearly zeroed a carried frame; softened by 191, 198 and the page |
| K_ARC 122-123 | Investigate the adam finding; judged not an error; K4 does not pin manifold adam | orchestrator (Claude) | — | — | Confirmed by 125 |
| K_ARC 125 | Adam on a manifold: allowed, warned "ill-advised and unsupported"; no behaviour change; texts changed in K4 part R; a line in P19 | Nick, his own words (2026-12-02 23:10: "I don't think adam actually makes sense on the manifold because the entries of the representation have no meaning there. ... allow the user to use adam on the manifold if they want to ... but warn them that it is ill-advised and un-supported.") | not recorded | — | Yes (texts done; P19 line owed) |
| K_ARC 189 | Mini-arc: optional `mask=` on corewise functions; light; plan shown first; no required reading | Nick, his own words (12:12: "very simple light edits and not require sub-slices or extra machinery. I do not want to see this slice spill over into anything complicated") | firm (instruction) | stay small | Done |
| K_ARC 189 | Padding rule: a returned thing has zero padding; a held thing keeps its junk | Nick, his own words (12:12) | not recorded | — | Refined by 191, 198 |
| K_ARC 190 | J1: uniform `corewise_equal` reads real slots only (changes released behaviour) | Nick, his own words ("J1: Yes, compare real slots only") on a recommendation | not recorded | padding is don't-care under the equivalence contract | Yes; P19 line owed |
| K_ARC 190 | J2 option B: `utv_corewise_inner` selects instead of multiplying | Nick, his own words ("J2: Option B") on a recommendation | not recorded | bitwise unchanged on finite padding | Yes. **REVISIT** (a): a product-to-selection conversion of the kind 220 later froze |
| K_ARC 191 | What is new has zero padding; what is carried is returned untouched; `project` returns the given frame object | Nick, his own words (12:45: "A user who asks for their tangent vector to be projected does not intend to get a new frame") | not recorded | frames compared by identity | Yes (in the page) |
| K_ARC 192-193 | Delete the three old live `allclose` definitions; a no-duplicate-method test | orchestrator recommended; Nick, agreeing ("Yes, do it as a small fix after the mini-arc") | not recorded | 2026.2.0 notes' intent | Done |
| K_ARC 194 | Survey for over-literal readings of the junk rule | Nick, his own words (12:55) | — | — | Done (`JUNK_RULE_SURVEY.md`, outside my set) |
| K_ARC 195 | Process observations recorded; "an entry is not thereby a hard constraint"; nothing changed | Nick's observations; orchestrator's note | — | — | Feeds the new-process session |
| K_ARC 198 | `ut3_unscale_coordinates` rightly zeroes the TT cores; the rule read through the contract and the practical test | Nick, his own words (16:15, quoted in §3b) | **firm** | "carried" is what the contract promises back as the same thing | Yes |
| K_ARC 199 | Engine's `'w'` echo and a held variable left as zeroed copies | Nick, his own words ("the preference is weak, and the decision may be reversed later with little fanfare") | **tentative** | not binding | Yes, revisable |
| K_ARC 199 | Local model keeps the caller's frame | Nick, his own words ("not so confident in it as to make it a hard rule") | **medium** | not precedent | Done |
| K_ARC 201 | Local-model change by seeding `__dict__`, done without returning to Nick | orchestrator (Claude) | — | three lines, no field | Done (Nick told of the idiom) |
| K_ARC 200 | Fix the padding gaps now (`retract`, `project`, `to_ut3`) | Nick, his own words ("Yes, fix the padding gaps now as a small fix") | not recorded | — | Done |
| K_ARC 204 | Zero `UNIFORM_COREWISE.randn`'s padding; orchestrator's judgement on reviewers; process to a new session | Nick, his own words (18:39) | not recorded | — | Done |
| K_ARC 205 | `model.batch` left (a holder) | Nick's lean, orchestrator's determination | **lean** | "not a rule" | Yes |
| K_ARC 207 | Uniform randns get an option not to zero, default zero; survey tests relying on randn's junk | Nick, his own words (19:18) | not recorded | tests that create junk | Done |
| K_ARC 208-211 | Zeroing guidelines: principles + questions + exemplars, not rules; cost as evidence; keyword when a wrong choice is costly; name `zero_padding` | Nick, his own words (19:36-19:54) plus orchestrator additions (reading vs returning; same object; contract outweighs made/carried; what to check on change) | not recorded | guidance for agents and humans | Yes (the page) |
| K_ARC 212 | Keyword scope: on uniform geometry and `UT3Variations` randns; `UT3Variations` default flips to zero; ragged geometries do not take it | Nick ("I agree with both recommendations ... Medium confidence. Not precedent.") | **medium** | not precedent | Yes. **REVISIT** (b): the protocol's `randn` now differs by layer; tests branch; shared-over-ragged with `False` raises `TypeError` (the survey had recommended ragged accept-and-ignore) |
| K_ARC 213-214 | Page moved to `docs/contributor/`; nine validation cases; our answers confirmed | Nick, his own words ("These are the same as my answers ...") | not recorded | — | Done |
| K_ARC 216 | Adding two tensors: zero. Adding two tangents: agent's answer acceptable; do not tune the page to reproduce ours | Nick, his own words (20:17; "trading lower variance for higher bias") | not recorded | bias/variance | Yes; tensors fixed by A |
| K_ARC 218 | No changes to the guidance page and no new precedent without a strong stated reason; survey cases fixed, not added | Nick, his own words (20:28) | **firm** | page length is read by many agents; keeps the validated bias/variance | Yes |
| K_ARC 219 | Fix A (finite-junk reads R1, R2) and B (sure "returns junk" cases); leans left; mechanism open | Nick, his own words ("Fix A, B"; "This requires further thought.") | not recorded | — | Done; leans and mechanism open |
| K_ARC 219 | A and B use the existing product mask functions, no selection | orchestrator (Claude) | — | hold whichever way the mechanism goes | Yes |
| K_ARC 220 | Page mechanism-neutral; masking mechanism an open question in `dev/`; no conversions meanwhile | Nick, his own words ("Update the page to mechanism-neutral words, don't say what mechanisms should be used where, and list this as an open issue in dev") | firm (instruction) | — | Yes |
| K_ARC 221-222 | Keyword and A/B accepted on the orchestrator's reading, no reviewer | orchestrator (Claude), under 204's permission | — | small, read in full, measured both ways | Done |
| `PROCESS_HANDOFF.md` §0; K handoff §0 | Remaining Part 1 slices not started until the new process exists | Nick, his own words ("develop new process there, then test it out on the remaining Part 1 slices") | firm | — | Yes |

---

## 5. Open items

**A. Left for the maintainer by the last session** (`K_ORCHESTRATOR_HANDOFF.md` §0)
1. Whether the **tensor-addition worked case** stays in the guidelines page (added at 216, before 218's "no new
   precedent" discipline). Unscheduled (cleanup).
2. Whether `CLAUDE.md` gets a **pointer to `dev/OPEN_QUESTION_masking_mechanism.md`** now or in the documentation slice.
   Today `CLAUDE.md` names only `OPEN_QUESTION_extension_surface.md` as open. P19 or cleanup.
3. Whether he wants a **second validation run** of the guidelines (offered once; he may not, per his variance/bias
   point). Relevant: the one run was on an earlier version of the page (section 7). Unscheduled.
4. **Deleting the ten side branches** on the remote (listed in section 2): part of the cleanup, his call.
5. **"Some cleanup"**, which he defines (candidates offered: working notes under `dev/graded_messages/`; `CLAUDE.md`'s
   "Current state"; the side branches; code-level simplification, possibly with the new process). In progress via
   this consolidation.

**B. The masking mechanism** (`dev/OPEN_QUESTION_masking_mechanism.md`; section 3c). Nick's decision; unscheduled,
bears on Part 2. Waiting on it, all measured in `LIBRARY_SURVEY.md`:
- **R3**: `nan`/`inf` in core padding through the three product chokepoints: about forty public calls. Raise
  `LinAlgError`: `UT3.norm()`, `inner()`, `allclose(self)`, `t3svd`, `rank_adjustment_sweep`, the four
  `*_orthogonalize_*`, `UT3Frame.from_ut3` / `UNIFORM_MANIFOLD.frame` / `ut3_orthogonal_representations` /
  `ut3svd_orthogonal_representations` / `orthogonalize` / `padded` / `UT3Tangent.align_padded` /
  `ufv_aligned_padded_frame`, `UT3Frame.allclose(self)`, `ut3_weighted_norm`, `UT3Weights.from_ut3svd`,
  `shared(UNIFORM_MANIFOLD).frame` / `project_ambient`. Real result `nan`: `norm(use_orthogonalization=False)`,
  `inner(..., False)`, `to_dense`, `x + y`, `squash_tails`, `orthogonality_residual`, `gauge_residual`, under `unsafe()`
  the manifold `project` / `project_oblique` / `project_ambient` / `transport` and shared `project`,
  `utv_corewise_lift(_transpose)`, `ut3_inner_product`, `ut3_precompute_inner_product_sweep`,
  `ut3_inner_product_corewise_transpose` / `_hessian`. Verdict flips: `is_orthogonal`, `has_numerically_minimal_ranks`,
  `is_gauged` (so in safe mode the geometries refuse an orthogonal frame).
- **R4**: the same-frame guards (`UT3Tangent._check_same_tangent_space`, `stack_tangents`, `fitting._require_at_frame`)
  judge a `nan`-padded copy of a frame "a different tangent space".
- **R5**: `ut3_linalg.ut3_sum_stack` (block diagonal by `einsum` with identities) puts `nan` into real slots; still 45
  with the scratch patch; needs a select on entry.
- **R6**: `utv_to_ut3(shared_data=...)` (behind `shared(UNIFORM_MANIFOLD).retract`): `LinAlgError` with `nan`/`inf`
  variation padding; needs a select before the tied solve.
- **J6**: `apply_masks()` on `UniformTuckerTensorTrain`, `UT3Frame`, `UT3Variations`, and `ufv_compact_frame`, return
  `nan` padding for `nan` input, contrary to their contract to zero it.
- If selection is adopted: update `docs/uniform_equivalence_contract.md` (finite-padding paragraph, ~line 118) and move
  the registry's `cores='finite'` rows to hostile junk. The scratch patch was not run against the suite; jax was not
  covered by the survey.

**C. Library-survey cases left as they are** (decision 219; `LIBRARY_SURVEY.md` §2, §3). Left by decision, unscheduled:
- **J2** tensor scaling `*`, `/`, `-x` (`ut3_linalg.ut3_scale`): Tucker and TT padding passes through (2 lines to fix).
- **J7** `UT3Weights.concatenate`/`kronecker`, `UT3FrameWeights.concatenate`/`kronecker`: junk kept ("garbage padding
  stays in the padding" by their docstrings).
- **J8** `ut3_absorb_weights`: junk kept (docstring argues "garbage-transparent"; right about reading, silent on
  returning).
- **J9** `sharing.ut3_tie_tucker_factors`: Tucker padding holds the group mean of junk; through it
  `shared(UNIFORM_COREWISE).frame(x)` carries junk into all four frame stores.
- **J10** `geometry.ufv_base_point_tangent`: last TT variation slice holds the frame's last left core padding.
- **Borderline (not counted)**: tangent/variation entrywise ops (`UT3Tangent.__add__`, `__sub__`, `__mul__`, `__neg__`,
  `normalized`, `sum_tangents`, `absorb_weights`; `UT3Variations` same, and `sum_stack` over `K`; `ufv_absorb_weights`)
  carry the inputs' junk; the surveyor's lean: leave.
- **C1** `LocalModel.batch` rebuilds its wrapper on every access (arrays are the caller's): left (205).
- The survey's six "where the page was not enough" points (finite-padding contract vs docstring precondition; docstrings
  that argue junk-through; scaling's confidence; tangent scaling/absorb vs the rescaling case; which level of a
  container must be identical; `UT3Frame.to_ut3` vs the worked case `to_ut3`): not acted on, deliberately (218),
  except point 1, which became the open question.
- Not covered by the survey: jax/jit/float32; the sampling engine internals (relied on the registry); `mc_sgd`/`adam`
  on a uniform point; the uniform path of `regularization`; `optimizer_display`; shared geometries with weights or
  `align_padded(sharing=...)`; the ragged layer.

**D. Owed to P19 (documentation slice) from the last day's pieces**
- Release-note / CHANGELOG lines, text drafted in the records:
  - uniform `corewise_equal` reads real slots only (**changed released behaviour**); new `mask=` on seven corewise
    functions; `allclose` on `UT3Variations`/`UT3Weights`/`UT3FrameWeights`/`UT3Tangent` and the tangent's
    `corewise_norm`/`corewise_inner`/geometries' `inner` no longer return `False`/`nan` for `nan`/`inf` padding
    (`corewise_mask/HANDOVER.md` "What a 2026.5.0 user sees change");
  - "Fixed": `T3Frame`/`T3Variations`/`UT3Variations.allclose` now behave as the 2026.2.0 notes said (symmetric,
    rtol by array type); `T3Variations.allclose` raises on different stack shapes (`allclose_fix/NOTES.md`);
  - `local_model(..., frame=F)` keeps `F` (`carried_frame/LOOK.md` "Done");
  - `UNIFORM_COREWISE.retract`/`project` and `UT3Tangent.to_ut3` return zero padding; `UNIFORM_COREWISE.project(v)`
    no longer returns `v` itself (`padding_gaps/LOOK.md`);
  - `UT3Variations.randn`/`randn_like` zero the padding by default (**changed released behaviour**); the uniform
    geometries' `randn`/`randn_like` take `zero_padding=False` (`padding_gaps/RANDN_KEYWORD.md`);
    `UNIFORM_COREWISE.randn` zero padding;
  - `UT3Variations.sum_stack` no longer leaks one element's padding; tensor `+`, `-`, `sum_stack`, `squash_tails`,
    left/right TT orthogonalization return zero Tucker padding (`AB_LOOK.md`);
  - adam upgrade-note line: "`adam` takes the same steps up to its `eps` (relative ~1e-10 on COREWISE); on a manifold
    geometry its iterates were never reproducible to rounding ... and they differ from 2026.5.0 at ~1e-3 after a few
    steps" (`ADAM_MANIFOLD_INVESTIGATION.md` §4 item 3; 125 makes it a P19 line).
- `utv_to_ut3`'s docstring says the appended boundary mask slots are "FULL ones"; the code appends zeros
  (`padding_gaps/LOOK.md`; decision 203).
- The engine's `'w'` echo: its three docstrings to be corrected (decision 199).
- `CLAUDE.md` open-question pointer (A2).
- Older P19 notes in `ORCHESTRATION.md` §6 (2026-11-19; **may already be gathered in the slice log's "Carried"
  paragraphs, not checked**): `docs/api_reference.rst` lists backend modules by hand and lacks the new ones;
  cross-references to functions re-exported from `t3toolbox.fitting` render as plain text; a frontend-only teaching
  example; changelog: `UT3Frame.is_consistent` thresholds against `max(1, ||T||)`, `entries_derivatives` removed
  (use apply with `index_to_one_hot`); the uniform equivalence contract gains "the slots of a jet axis are data"; the
  letters table; the paper-to-code map moves out of `CLAUDE.md` (O-15).

**E. Owed by the adam investigation** (`ADAM_MANIFOLD_INVESTIGATION.md` §4, §5; decisions 123, 125)
- The P19 line (D above).
- "For the ledger of deferred items": a Riemannian Adam with moment transport and a coordinate-free second moment (new
  design work), and, not recommended, a deterministic frame at a degenerate spectrum. **Not found in
  `docs/contributor/deferred_and_rejected.md`** (grepped). Unscheduled (P19 or later).
- Not established: the uniform frame gauge was not traced; jax/float32/`use_jit=True` not run; only one problem
  measured (the amplification is expected to be generic). No action scheduled.

**F. Test-quality caveats and small loose ends** (all unscheduled unless said)
- `RANDN_SURVEY.md` Part C: for tests whose subject is the padding, it recommended **hostile junk** (a helper such as
  `junked(tangent, kind)` in `tests/_hostile.py`, 1e3/`inf`/`nan`) over `zero_padding=False`, because N(0,1) junk is
  the size of real entries and a leak can hide under a tolerance. The keyword was used instead (212, 221); the helper
  was not built.
- `tests/test_equality_semantics.py:91` ("deterministic sweep: bitwise too") now checks only real slots; left
  (`corewise_mask/HANDOVER.md`).
- A `None` leaf inside a `mask=` tree is accepted silently and undocumented; numpy's "invalid value in subtract"
  warning appears for `±inf` padding in `allclose`; both left (corewise-mask review).
- `UNIFORM_MANIFOLD.random_orthogonal` did not get `zero_padding` (not in the brief); `SharedGeometry` over a ragged
  base with `zero_padding=False` raises `TypeError` (`RANDN_KEYWORD.md`).
- No direct junk test of the unshared `ut3svd` (`AB_LOOK.md` "Tests"); the guarantee is covered indirectly.
- `optimizers.py:2491` `x_norm` (a display figure) reads a uniform iterate's padding; the generic optimizer holds no
  masks (`corewise_mask/PLAN.md` §6, "known gap G-2"). The padding gaps fix zeroes the iterates after a corewise
  retraction, so only a junk-padded `x0` may still reach it: **unknown whether still live**.
- A public elementwise-mask builder (e.g. `real_slots()` on each uniform class) was deliberately not added (new
  surface).
- Not run in the pieces: the examples step for the corewise mask; the full floor suite (only changed files); jit of the
  three `allclose` methods was later run by the reviewer; `test_oracle_sweep` not run on the floor for the keyword.

**G. Remaining Part 1** (`PROCESS_HANDOFF.md` §9; K handoff §0). Not to be started before the new process.
- A small slice on `from_t3`.
- The seed-route slice for `c`: 18 backend wrappers pass a `c` in a slot of the wrong type; no released result is
  wrong (`dev/validator/FOR_THE_REFACTOR.md` item 1; decisions 144, 145).
- P17, P18 (T3Polynomial, the consumer, is read-only and its code not run before P18: `BRIEF.md`), P19.

**H. The process questions** (`PROCESS_HANDOFF.md` §8, open, for the new-process session)
1. What decides how much process a change gets (size? numerical kernels? public behaviour?), who decides, when it is
   revisited.
2. How a constraint carries its purpose and limit to an agent that was not there; how a constraint is retired.
3. How to record Nick's answers so tentative ones stay revisable and firm ones firm, without tagging every sentence.
4. The smallest orientation that still prevents the listed failures (untested idea, a proposal: one page of named
   failure modes, each with a short good example, instead of a battery of long functions).
5. Who owns proportion in an implementer/reviewer pair; asking a reviewer "what should come out" as seriously as "what
   is missing" (it worked when asked).
6. How to write questions and reports so Nick can decide from them alone.
7. How drift is cleaned up: a periodic simplification pass, and what it looks for (hand-written validation, repeated
   docstring text, stale documents).
8. What happens to the 1,600 working files and the decision log (203 entries then, 222 now).

**I. Older open items carried in my documents** (status after 11-25 **not checked**; other surveys may resolve)
- `K_ORCHESTRATOR_HANDOFF.md` §1: the sampling audit's decisions 3 (corewise placement) and 4 (the name "Hessian")
  "still pending with the maintainer" on 2026-11-25. Unknown whether answered.
- The `typ.Any` audit of the sampling layer and downstream: moved by Nick (2026-12-03, decision 146) to the start of
  the matcher arc; the K handovers list the `Any`s each slice left (`K_BRIEF.md` §5). Matcher arc.
- `K_ORCHESTRATOR_HANDOFF.md` §5 deferred: the option to skip the entry masking (Part 2); the uniform library's padding
  audit, the upstream G3 cleanups, a `sample_weight` (backlog after Part 2). The padding audit was partly done on
  12-05 by `LIBRARY_SURVEY.md`.
- `ORCHESTRATION.md` §6 "Part 2": contraction order inside one step of `jet_contract` on numpy (the xfail marker, row
  5.5; `bench/README.md` measured that contracting the cheapest pair first makes the engine 2-3x faster than the old
  kernels, while numpy's `optimize='greedy'` made it 5-8x worse; jax not measured); map-type operations on uniform one
  site at a time; the benchmark against 2026.5.0; the scan over several jet axes (O-38; program size given up for two
  or more jet variables until then); the zero slots of an input affine in several variables (`2^m` slots for `m + 1`
  coefficients); the `jnp.einsum` `optimize` default question (item 7). After the refactor: an accurate norm of a
  difference of two T3s. "Left as they are, on purpose": the frontend `rescale_coordinates` gives a poor message for
  a sample of the wrong form; a 0-d float32 `length` does not lower the dtype (P3 review r2, findings 18, 19).
- `ORCHESTRATION.md` §1: Nick was to confirm `error_table=True` (name N42) and its addition to `format_newton_iter`
  at his sign-off of 2026-11-19; probably resolved then, not checked.

---

## 6. Story material

### What Nick said went wrong (`PROCESS_HANDOFF.md` §2, his words of 2026-12-05, verbatim; lightly trimmed there)

> A perennial pattern is that things have been over-complicated in this Part 1 arc, particularly later in the arc,
> and particularly in the K-slices. I don't have a specific diagnosis of exactly what it is, it is just an overall
> feeling that comes from seeing this arc as a whole. Some symptoms:
> 1. The narrowly avoided idea of restructuring the entire way that tests are done in K7 just to catch potential
>    drift problems with padding. The idea of guarding against future drift is good. The proposed approach was way
>    out of proportion.
> 2. The narrowly avoided modification of carried frames based on a blind reading of the junk-in clean-out rule.
>    The idea to be generous in what a function accepts and strict in what it returns is generally good hygiene.
>    But it got codified into a hard rule then taken too far.
> 3. The proliferation of bloated functions; e.g., lots of functions which have, say, 40 lines of comments and 10
>    lines of checking code, just to do a trivial operation, often a one-liner in the return. If I look at any one
>    function in particular I can see the reasoning for why it is the way it is. But scanning over the new code
>    from an eagle eye view, it just seems like something is wrong.
> 4. The huge amount of time and effort it takes to do relatively simple slices and arcs. The task in the K-slices
>    arc is really not that complicated. I was expecting a few slices of a few hours each. It ballooned into an
>    incredibly long and complicated process where slices split into sub slices and took a week of nonstop effort
>    from a team of smart agents working around the clock.
> 5. The huge amount of plan documents and how scattered they are. I am having a very difficult time following
>    your points and making good decisions, because I keep having to look up what terms mean and find the places in
>    the documentation which contain the discussion and definitions. I am absolutely sure that there are many
>    things I have misunderstood, and likely made suboptimal decisions on as a result.
>
> The pattern has been that in the early slices things are going well, but as the length of the arc drags on, the
> complexity explodes so much that it is not possible to keep everything in mind at once and make good decisions.
> Initially, we are thinking through things from first principles. Later, the complexity exceeds our capacity to
> understand as a whole, so we start reaching for rules to follow. It is particularly noticeable after starting up
> with a new agent, or after conversation compactions. It's a problem for me as a human too.
>
> I think the primary issue results from trying too hard to satisfy mis-specified constraints, rather than taking
> a look at the constraints themselves and seeing the bigger picture of what we are trying to do; where the
> constraints came from; their spirit and limitations. The harder someone tries to satisfy constraints, the more
> that minor mis-specification of the constraints matters. And the extensive plan implement and review process and
> the use of smart high effort agents is very "try hard". But using less process and agents with less effort has
> also shown drawbacks in the past, where things entered the codebase without being thought through carefully
> enough. Early on in an arc, the high effort smart agents use their intelligence to understand the goal and make
> wise decisions. Later on, they use their intelligence to find overly complicated solutions to a web of slightly
> mis-specified constraints.
>
> A compounding factor is that sometimes I don't fully understand a question, and tentatively agree to a
> recommendation. Then that becomes a "maintainer's decision" which becomes a hard constraint. At the same time,
> many times I do fully understand a question and my answers should be taken as hard constraints.
>
> Another factor is the decision to make the agents read through a battery of existing functions to get the vibe
> of the library. They seem to be copying the style literally even when it is not appropriate. It also bloats the
> context a lot. This was in response to problems in previous situations where agents without reading started
> introducing approaches and styles into the code which did not fit; [...] Forcing the agents to do some reading has
> reduced these issues noticeably.
>
> I don't have any solutions here. If we come up with a process solution, this can become just another constraint
> that becomes dogma and causes more problems down the road. Maybe the solution is for me to be more watchful, do
> things in smaller chunks, and accept that drift will happen and we need to periodically clean it up.

(The elided list, in the source: classes with mutable state and complicated patterns where immutable data and pure
functions do; misunderstanding backend/frontend; poor or missing signature shape comments; wrong batching and
stacking; plain einsums instead of the contraction engines; code that works only on the layer being worked on.)

### The orchestrator's account (`PROCESS_HANDOFF.md` §4, summarized faithfully)

1. **Requirements only accumulated.** Each addition (reviewer writes its own checks first; call-site lists must be
   scans; every error message names its fix and a test runs the fix; library changes as scripts on a scratch copy;
   tests converted first; a "witness" of every test's values; a killed mutant per test; docstrings and error table
   reviewed before code) answered a real miss; none was removed.
2. **Rules were handed over without their purpose.** Briefs were long lists of musts from a log that records what was
   decided, rarely why or where it stops; a fresh agent satisfies all as hard as it can. Example: "junk in, clean
   out" written as "every output's padding is zero", nearly applied to a merely carried frame; Nick's later statement
   was two questions (contract; what breaks), entries 191 and 198.
3. **Nobody in the loop owned proportion.** Reviewer finds, implementer satisfies, rigor escalates; only Nick asked "is
   this too much?". Example: K7's first design wrapped the library in every test run, justified by a proxy ("only 7%
   of calls see junk") and a number measured with the existing dedicated tests switched off; the orchestrator
   recommended it; re-measured with those tests on, the suite already caught all 18 mutants; the lean replacement is
   one test file.
4. **The orchestrator after a compaction is a rule-follower too**: it resumes from a file of rules and next steps.
5. **Tentative answers were recorded as decisions**: every "sounds good" became a numbered entry quoted to agents as
   binding.
6. **The bloated functions come from specific requirements**: the error table, docstrings in full before code, one
   argument per line with a shape comment, applied to every function touched; much checking code is hand-written
   structural validation, which the planned matcher (`dev/validator/`) is meant to replace.
7. **Reports to Nick used the arc's private vocabulary** and assumed documents he had not read.

What the heavy process did catch (§5, so it is not simply thrown out): released silent wrong answers closed in K3-K5
(a boolean index read as the integer 1; a ragged input wider than declared silently truncated); unreleased helper
code in K6 dividing one mode's data by another's scales when a list was short; in K7 a guard released since 2026.2.0
that wrongly refused and accepted uniform tangents; in reviews, an assertion lost in a test merge and a claim of
unreachable code disproved by a trace (the orchestrator had ruled on it without one); and K5's masking change, which
touched every uniform numerical value: "the one place where the full apparatus ... clearly earned its cost".

Things a new process must live with (§7): finite agent context and no memory; the required reading prevents real
failures but costs about half an agent's life and invites literal imitation; one laptop, one heavy run, other
sessions in the same checkout; the orchestrator is compacted on long runs; Nick returns cold and must be able to
answer without looking things up.

### Numbers

| | K5 | K6 | K7 |
|---|---|---|---|
| Wall time to green CI | about 18 h | about 12 h | about 12 h (one redesign) |
| Agents | about 13 | about 8 | about 8 |
| Parts | 3 | 3 | 2 |
| Design review rounds | 2 | 2 | 3 |

K2-K7 plus the last day: library about +5,200/-2,200 lines in 28 files; tests about +8,000/-1,300 in 50 files. Working
notes about 1,600 files under `dev/graded_messages/`; decision log ~1,900 lines (then 203 entries); slice log ~2,000
lines; agents' brief ~350 lines; `CLAUDE.md` ~570 lines. Orientation used about half an agent's context, so agents
lasted about one phase (`PROCESS_HANDOFF.md` §3).

### The light process of the last day, with numbers

| Piece | Library lines | Agents | Time (word to commit) | Review |
|---|---|---|---|---|
| Corewise `mask=` | about +170/-90 (code +119/-59) vs estimate ~70 | implementer + reviewer (plan and build) | about 3 h | plan once, build once |
| Doubled `allclose` | -39, +few | implementer + reviewer | about 40 min | once |
| `local_model(frame=F)` | 3 (+8/-4 with texts) | implementer | about 40 min | orchestrator read the diff |
| Padding gaps | about 30 | implementer | about 1.5 h | orchestrator read the diff |
| `UNIFORM_COREWISE.randn` zero | 1 (+5/-3) | implementer | about 33 min (18:39-19:12) | orchestrator read |
| `zero_padding` keyword | about +54/-24 code | survey agent + implementer | about 2 h (19:18-21:13, alongside the page) | none |
| Guidelines page | 105-line page | orchestrator drafted; 1 validating agent; 1 library-survey agent | 19:36-21:13 | Nick corrected it 4 times |
| Fixes A and B | +15/-8 (six code lines) | implementer | about 1.5 h (20:56-22:24) | none |

First four rows from `PROCESS_HANDOFF.md` §6 (all green CI); the rest from the decision log and commit times. The
orchestrator's observations there: the first piece still came in at more than twice its estimate (docstrings and
signatures reflowed one argument per line); two of the first four turned up a pre-existing bug nobody was looking for
(which two is not stated; the records show the dead `allclose` found while planning the mask, the missing stack check
of `T3Variations.allclose`, and randn's junk found by the padding gaps); "look first, then tell me the smallest change" produced three-line and thirty-line answers where the
old process would have produced a design note; most elapsed time is the 35-minute suite. Later the same day: the
randn fix silently weakened three test groups (one test became vacuous, found by the implementer), which led to the
survey and the keyword; the page's "never a multiply" ran ahead of a decision Nick had not made, and was removed.

### Turning points and quotations

- Adam (2026-12-02): a 35-commit bisection showed the release itself was unstable under rounding; the batteries had
  missed it because every adam row was corewise. Nick: "I don't think adam actually makes sense on the manifold
  because the entries of the representation have no meaning there."
- The doubled `allclose`: a review commit of 2026-08-24 whose author "did not know the other three existed" left the
  documented definitions dead for three releases.
- Nick (2026-11-19, `BRIEF.md`): "think from first principles about what we are trying to do here, and use judgement
  rather than blindly following rules. Please go slow and do things right rather than cutting corners for
  expediency."
- Nick (2026-12-05 12:12): "This should be very simple light edits and not require sub-slices or extra machinery. I do
  not want to see this slice spill over into anything complicated."
- Nick (16:38, on a tentative ruling): "the preference is weak, and the decision may be reversed later with little
  fanfare if it causes undue complications."
- Nick (20:17): "If we try too hard to make the agents match our decisions in borderline cases, we are trading lower
  variance for higher bias."
- Nick (20:28): "Whatever comes back, it is important that we be disciplined and not change the guidance document or
  create more precedent, unless there is a strong reason to do so."
- Nick (22:52): "that is all for now. I will do the cleanup in another session."

---

## 7. Doubts

1. **The guidelines were validated on an earlier version of the page.** `AGENT_ANSWERS.md` quotes wording no longer in
   the page ("a full selection can cost as much as the function"; "select with `where`, never multiply"). The page was
   changed after the run at 216 (made/carried definitions, cost past the function, tensor-addition case, borderline
   paragraph) and at 220 (mechanism-neutral). The library survey ran on `53f22f80` (post-216, pre-220) and quotes
   "never a multiply". The current page has never been validated as it stands.
2. **Selections added on the same day before the freeze.** J2 (`utv_corewise_inner`, 12:35) converted a product to a
   selection, and the padding gaps (18:24) and the keyword (`_keep_raw_padding`, 21:12) added `where`-based code,
   before or alongside decision 220's "do not convert ... as a side effect". All were approved; the open-question file
   lists them as places that select. Not a contradiction, but the freeze came after the conversions.
3. **Decision 212's "both recommendations"** versus `RANDN_SURVEY.md`: the survey recommended that the ragged
   geometries accept and ignore `zero_padding` (one protocol signature) and that padding-subject tests use hostile junk
   rather than the keyword; 212 as recorded says the ragged geometries do not take it and the weakened tests get their
   junk back through the keyword. What "both recommendations" were (the orchestrator's message, not on file) is
   unclear.
4. **Stale counts**: `PROCESS_HANDOFF.md` says the decision log has 203 entries (written 19:12); it has 222.
   `K_ORCHESTRATOR_HANDOFF.md` §0 says "220 entries so far"; 222 exist. `PROCESS_HANDOFF.md` §6 lists four pieces;
   three more landed after it was written.
5. **Two definitions of "the slow tier".** `CLAUDE.md`'s release command runs `test_oracle_sweep.py` and
   `backend/test_uniform_curvature.py`; `run_gate.sh slow` adds `tests/test_sampling_uniform.py` (since K5). The last
   day's gates ran one or the other (85 passed with three files; 52 with the release command; 7 for the oracle sweep
   alone).
6. `OPEN_QUESTION_masking_mechanism.md` calls host boolean masks "a decision of 2026"; Nick's account says "this
   summer or maybe late this spring". Consistent, but no date or record is cited.
7. `BRIEF.md`'s gate command still shows `-n 3`; the same file says `-n 2` from P9b. `BASELINE_laptop.md`'s counts are
   long superseded (1,632 tests then; 2,097 now).
8. `K_ORCHESTRATOR_HANDOFF.md` §4 (row K7: "hostile fixtures by default; the junk-in coverage meta-test") describes
   the plan before K7's redesign; the built K7 is the lean one-file registry.
9. Whether `optimizers.py`'s `x_norm` still reads junk (G-2) after the padding gaps fix: unknown.
10. Whether `inventory.py` is still wanted for P19: unknown. The `bench/` jet scripts cannot run against HEAD (they
    need the old kernels deleted in K0); their findings live only in `bench/README.md`.
11. The adam investigation recommended a ledger entry (Riemannian Adam); decision 123 says "for the ledger of deferred
    items"; no entry exists in `docs/contributor/deferred_and_rejected.md`. Whether it was meant for P19 or forgotten is
    not recorded.
12. `ORCHESTRATION.md` §6 lists notes carried to slices P4a-P19; most are surely done, but I did not verify which;
    the P19 ones may duplicate the slice log's "Carried" paragraphs.
13. `JUNK_RULE_SURVEY.md` (decision 194) is outside my set but is the source of findings 3 and 5 referred to in my
    documents (the unscaling's TT cores; the local model's frame); another survey should cover its unresolved rows.
