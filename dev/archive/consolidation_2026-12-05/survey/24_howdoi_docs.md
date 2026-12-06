# Survey 24: the "How do I ...?" documentation arc (2026-12-04 / 05)

Surveyed 2026-12-05 by one agent, read-only. Sources: everything under `dev/howdoi/` (96 tracked files),
`docs/howdoi/index.md`, `docs/contributor/howdoi_pages.md`, the first lines of the twenty pages,
`docs/howdoi/check_howdoi.py` (header), and `git log`.

**Note on timing.** While this survey ran, the branch `howdoi-docs` was merged into `graded-messages`
(`8530f679`, 2026-12-05 23:13 CT, "Merge branch 'howdoi-docs' into graded-messages") and the local branch
`howdoi-docs` was deleted; `origin/howdoi-docs` remains at `fab5cce3`. The working-tree copies that were
untracked are now tracked and identical to `fab5cce3` (checked with `diff -r` against `git archive fab5cce3`).
Section 5.8 lists the sentences in `dev/howdoi/` that the merge made untrue.

Vocabulary used below:
- **T3**: a Tucker tensor train. **Ragged** layer: tuples of differently shaped cores (`TuckerTensorTrain`,
  `T3Tangent`). **Uniform** layer: the same objects padded into stacked "supercores" with boolean rank masks
  (`UniformTuckerTensorTrain`, `UT3Tangent`), for jax. **Frontend**: the classes; **backend**: plain
  functions on the raw `.data` tuples (`t3toolbox.backend`).
- **Tangent vector**: a frame (orthogonal cores `D, U, L, R` at a point) plus variations (`V`, `H`).
  **Gauged**: the variations meet the library's gauge conditions (eqs (47)-(48) of T4S); then the
  coordinate inner product equals the Hilbert-Schmidt one. **Mirrored gauge**: the mirror image of those
  conditions (TT variation orthogonal to the right core), which a reversed vector satisfies (section 3.6).
- **Boundary TT ranks**: the first and last TT ranks; **squash tails**: sum the boundary bonds down to 1.
  **Padded sizes** `N`, `n`, `r`: the uniform layer's padded mode size, Tucker rank and TT rank.
- **Stacks**: `C` = frame/core stack (base points), `K` = tangent stack.
- **The two exports**: the agents ran every page against a read-only export of the released library
  (`main`, 2026.5.0) and of the refactor head (`k5-wip` / `graded-messages` of 2026-12-04/05), each under
  the current env (py3.11, numpy 2.x, jax 0.10) and the oldest supported (py3.9, numpy 1.22, jax 0.4.30).
- **Drift guard**: `docs/howdoi/check_howdoi.py` (section 3.3). **Writer/critic pair**: one agent writes a
  page, another critiques it in rounds until "SIGN OFF".
- **Promoted set**: the findings Nick scheduled after Part 1 of the refactor (section 5.1).

---

## 1. Inventory

| Path | What it is | Dates | Status | Disposition |
|---|---|---|---|---|
| `dev/howdoi/README.md` | Map of the arc; what is owed at each refactor milestone; commit recipe | 12-04/05 | LIVE (partly made untrue by the merge, 5.8) | FOLD |
| `dev/howdoi/PAGE_IDEAS.md` | 32 page ideas, Nick's rulings on each, wave status, follow-ups owed | 12-04 | LIVE | FOLD |
| `dev/howdoi/LIBRARY_FINDINGS.md` | ~125 library behaviours found writing pages; severity; schedule | 12-04/05 | LIVE (the work list for the post-Part-1 fixes) | KEEP until worked, then FOLD |
| `dev/howdoi/FEATURE_IDEAS.md` | One feature idea: slab-by-slab compression of a too-large array | 12-04 | LIVE | FOLD |
| `dev/howdoi/IDEA_traced_masks_for_part2.md` | Part 2 idea: no jit recompile when uniform ranks change; padded-size schedule analysis | 12-04 | LIVE (input to Part 2 planning) | KEEP |
| `dev/howdoi/wiring/README.md` | Nine-step plan to put the pages in the navigation, README and CI | 12-05 | LIVE (steps 4-5 done, rest not applied) | FOLD |
| `dev/howdoi/wiring/NOTE_for_refactor_handoff.md` | Four pointers meant for `dev/HANDOFF.md`; never copied there | 12-05 | LIVE (not applied) | FOLD |
| `dev/howdoi/wiring/test_howdoi.py` | Draft pytest wrapper running the guard, one test per page | 12-05 | TOOL (not active) | KEEP (to be copied to `tests/`) |
| `dev/howdoi/drafts/README.md` | Why three drafts are held back | 12-04 | LIVE | FOLD |
| `dev/howdoi/drafts/contractions/` (4 files) | Finished page on `contract` / `jet_contract` + 3 programs; refactor-only API | 12-04 | LIVE (held for after Part 1) | KEEP |
| `dev/howdoi/drafts/weights_singular_values/` (1 file) | weights page before singular-value material was cut | 12-04 | REFERENCE (maths not checked by Nick) | KEEP (for the Grasedyck-Kramer revisit) |
| `dev/howdoi/drafts/slab_compression/` (1 file) | Program for the slab compression idea | 12-04 | DATA for FEATURE_IDEAS item 1 | ARCHIVE with that idea |
| `dev/howdoi/reviews/<page>/` (16 folders, 76 files) | Writer notes, critiques (2-4 rounds), responses, one folder per page | 12-04/05 | RECORD | ARCHIVE (the open bits are folded below) |
| `dev/howdoi/reviews/jit_recompile_scout.md` | When jit recompiles on the uniform layer; trace counts; three page corrections | 12-04 | REFERENCE | FOLD into the traced-masks idea |
| `dev/howdoi/reviews/gauge_requirements_scout.md` | Which tangent operations need no, any, or the library's gauge | 12-04 | REFERENCE | KEEP until items 116-121 are decided |
| `dev/howdoi/reviews/consistency_pass.md` | Cross-page consistency findings (22) and 116 links added | 12-05 | RECORD | ARCHIVE |
| `dev/howdoi/reviews/consistency_fixes.md` | Fixes applied for the consistency findings | 12-05 | RECORD | ARCHIVE |
| `dev/howdoi/reviews/consistency_critique.md` | Verification of the fixes; 10 findings, verdict REVISE | 12-05 | RECORD | ARCHIVE (leftovers in 5.7) |
| `docs/howdoi/index.md` | Landing page: twenty questions in five groups, short toctree names | 12-04/05 | LIVE (marked `orphan`) | KEEP |
| `docs/howdoi/*.md` (20 pages, 15,143 lines) | The pages (list in section 2.4) | 12-04/05 | LIVE | KEEP |
| `docs/howdoi/check_howdoi.py` | The drift guard (standard library only) | 12-04/05 | TOOL, in use (by hand; not in CI) | KEEP |
| `docs/contributor/howdoi_pages.md` | How to write a page; validated by two fresh agents | 12-04/05 | LIVE (marked `orphan`) | KEEP |
| `examples/howdoi/` (145 `.py`) | Standalone programs generated from the pages by the guard | 12-04/05 | DATA (generated; never hand-edited) | KEEP |

---

## 2. What was done

All on 2026-12-04 and the early hours of 2026-12-05, in one session (session id `01HmCnX753SiookRnGByGys9`),
on a separate branch `howdoi-docs` off `main` (`c96b19db`), committed with a separate git index so the
refactor session's working tree, index and `HEAD` were never touched (`README.md` lines 70-76). New files
only: **no library code changed.** Commits are co-authored "Claude Fable 5.2".

### 2.1 Steps 1 to 6 (morning to 17:25, 12-04): the first four pages, the guard, the contributor page

- Four pages: `arithmetic.md` (the exemplar), `rounding.md`, `stacking.md`, `ragged_uniform.md`, plus the
  landing page; 30 generated programs; `check_howdoi.py`; `docs/contributor/howdoi_pages.md`.
- The contributor page was validated by two fresh agents with only that page as instruction (stacking,
  then contractions). The contractions page they produced is held in `drafts/` (refactor-only API).
  The stacking page gained five improvements from the run (commit `339aeb06` message).
- Step 6: three agent surveys (frontend API, backend, users) produced ideas 18-32; ideas 1-17 were the
  first brainstorm. Nick ruled on all (`PAGE_IDEAS.md` lines 50-57, 81-143).
- Commit `f3192798` (17:25). At that point `LIBRARY_FINDINGS.md` was to be looked into "after Part 2".

### 2.2 Wave 1 (step 7, three writer/critic pairs; commit `339aeb06`, 18:50)

`create.md`, `tangent_vectors.md`, `checking.md`; 28 programs (58 in all). The checking writer found two
silent wrong answers on the uniform layer of the released 2026.5.0 (findings A, B), reproduced by the critic
and a third time by hand. Nick then promoted silent wrong answers and four high-priority fixes to "after
Part 1, before the matcher arc". Items 24-29 added. A stopgap passage went into `arithmetic.md` telling
backend users to squash before `ut3_norm` / `ut3_inner`. Nick confirmed the mathematics of passages flagged
to him: project versus project_oblique, the retraction's quadratic error, not expanding a distance into
norms and inner products (`PAGE_IDEAS.md` lines 23-27).

### 2.3 Wave 2 (six pairs; commit `73df8bf9`, 21:52) and wave 3 (seven pairs; commit `de7142dd`, 00:40 12-05)

- Wave 2: `marginals`, `outside_tools`, `ranks`, `numpy_jax`, `orthogonalize`, `tensor_trains`; 42
  programs (100). The **jit scout** (`reviews/jit_recompile_scout.md`) found one page statement false
  (`ragged_uniform.md`: padding "keeps a jitted program from recompiling") and two misleading (`ranks.md`,
  `rounding.md`); all corrected, and `numpy_jax.md` gained trace counts. That led to Nick's traced-masks
  idea. Guard gained: skip programs whose optional package is missing; check `#anchor` links. Items 30-81;
  four more promoted. A separate agent checked the orthogonalize page's claim at non-minimal ranks (7,968
  norm checks, 15,936 singular-value comparisons, no failure; items 80-81).
- Wave 3: `weights`, `safety`, `shared_factors`, `modes`, `errors`, `compress`, `reproducible`; 145
  programs in all. Nick's rulings applied: singular-value weights removed from `weights.md`; slab
  compression removed from `compress.md` (became FEATURE_IDEAS 1, and the contributor page's "No new
  algorithms" rule); the mirrored gauge of a reversed tangent vector written into `modes.md` and
  `tangent_vectors.md` after the **gauge scout** (`reviews/gauge_requirements_scout.md`). Items 82-121 and
  the open question on a reciprocal-weights guard. `README.md` and `wiring/` drafts written.

### 2.4 Consistency pass (commit `fab5cce3`, 02:19 12-05) and the merge

- Three agents: a reader of all twenty pages against each other (`consistency_pass.md`: 6 contradictions,
  6 terminology, 1 spelling, 4 duplications, 5 broken promises; 66 links added, 23 link texts corrected),
  a fixer (`consistency_fixes.md`), and a critic (`consistency_critique.md`, verdict REVISE with 10
  findings). The commit applied the MUST/SHOULD findings (twelve stray "toctree entry" lines removed from
  `index.md`; the `safety.md` link retargeted; marginals' backend programs now build `W` with
  `t3_from_canonical`; the stacking "shows both" sentence fixed; checked by grep). The landing page was
  grouped into five sections; `wiring/README.md` written (test-built in a scratch copy, `-W` clean).
- Every page passed the guard in five runs (released library; the refactor head used all session and a
  fresh export of its current head; old and current environments) and built with `sphinx -W`.
- **Merge into `graded-messages`: `8530f679`, 2026-12-05 23:13**, "New files only. The pages carry orphan
  marks and are not yet wired into the toctree or CI."
- **Not re-checked since:** K7 (`37415450`, 11:22) and the 2026-12-05 small pieces (`8cea63d9`,
  `ba58cc4a`, `d8bc281f`, `402ee628`, `6ade2284`, `b58752e3`) landed after the last guard run (02:19).

The twenty pages (title; lines):

| Page | Question (title) | Lines | Wave |
|---|---|---|---|
| `arithmetic.md` | do arithmetic with Tucker tensor trains? (the exemplar) | 960 | first four |
| `rounding.md` | round a Tucker tensor train with t3svd? | 576 | first four |
| `stacking.md` | work with stacked objects? | 900 | first four |
| `ragged_uniform.md` | convert between ragged and uniform representations? | 628 | first four |
| `create.md` | create a T3, read it back, and save it? | 954 | 1 |
| `tangent_vectors.md` | work with tangent vectors? | 1008 | 1 |
| `checking.md` | check a result against the dense tensor, and compare two objects? | 907 | 1 |
| `marginals.md` | sum, average or marginalize over modes, or integrate against weights? | 538 | 2 |
| `outside_tools.md` | hand a T3 or a tangent vector to an outside tool? (scipy, jax pytrees, optax) | 789 | 2 |
| `ranks.md` | change the ranks of a T3? (pad, truncate, minimal, padded frames) | 782 | 2 |
| `numpy_jax.md` | use NumPy or JAX arrays, and jit-compile my code? | 686 | 2 |
| `orthogonalize.md` | orthogonalize a T3? | 803 | 2 |
| `tensor_trains.md` | move between tensor trains and T3s, or port code from another TT library? | 701 | 2 |
| `weights.md` | weight a T3 or a tangent vector? (hand-made weights only) | 810 | 3 |
| `safety.md` | turn the numerical safety checks on and off? | 688 | 3 |
| `shared_factors.md` | use shared Tucker factors? (no fitting) | 940 | 3 |
| `modes.md` | take some of the modes, reverse their order, or join two T3s? | 651 | 3 |
| `errors.md` | fix a shape or rank error? (a lookup by message) | 962 | 3 |
| `compress.md` | compress a dense tensor or a sampled function to an accuracy? | 388 | 3 |
| `reproducible.md` | make my results reproducible? | 472 | 3 |

### 2.5 Review histories (one line per page; all ended SIGN OFF, then Nick's sign-off per wave)

| Page | Rounds | What the critics caught that mattered |
|---|---|---|
| checking | 3 | Reproduced and narrowed A/B; float32 advice wrong: no fixed `rtol` works (roundoff grows with `d`), compare in float64 |
| create | 3 | `t3svd_dense` reads stack axes as modes; a false "no backend constructor" sentence; uniform `ones` takes no ranks |
| tangent_vectors | 2 | Stacked normalization used the all-axes norm; `MANIFOLD.inner` vs `norm` requirements; `COREWISE.retract` on a manifold vector (29) |
| marginals | 2 | A claim that `nan` padding is harmless (it is not on `main`; item 72); uniform snippet only for unstacked |
| outside_tools | 2 | Gradient of other ranks maps silently (33); scipy `cg` needs a gauged right-hand side |
| ranks | 2 | `align_padded` with stored non-minimal ranks gives a non-orthogonal frame (30); default compaction (62); `continuation_ranks` fallback (66) |
| numpy_jax | 2 | `jax.vmap` over a stacked T3 fails on jax 0.4.30 (51), so the page teaches mapping over `.data` |
| orthogonalize | 2 | Wrong uniform relative-form cells; `assume_orthogonal` with boundary ranks > 1 (32) |
| tensor_trains | 2 | Stacked uniform needs restacking (20); untruncated SVDs keep every rank |
| weights | 4 | Singular-value weights put on cores in the wrong gauge; vacuous uniform checks; reciprocal blow-up (86) -> Nick removed the singular-value material |
| safety | 2 | Shared-geometry rows wrong; the rule for skipping checks under `grad` / `vmap` (52); `numerical_contracts.md` line 171 wrong (96) |
| shared_factors | 2 | Saving formula needed its exact condition; `to_t3` unties a tied vector (99) |
| modes | 2 | Stacked uniform join; a false sentence on boundary ranks; length (687 -> 637) |
| errors | 3 | `randn` with wrong-length ranks (83); `stack` message differs by numpy version (14); `x + ux` late failures (84); `from_t3` truncation (82) |
| compress | 2 | Slab method's error bound false (`K * eps`, not `eps`) -> removed by Nick's ruling |
| reproducible | 3 | BLAS differences stated as fact; numpy stream policy; comparing uniform tangents needs squashing (A) |

CI state: the guard and the `-W` build are run by hand only; neither is in CI (`README.md` line 26). The
pages are `orphan` and not linked from `docs/index.rst`.

---

## 3. The design as it stands

### 3.1 What a page is

A task-oriented page answers one question ("How do I ...?"), organized by what the user wants to do, not
by module, and shows the task **in every cell of the layer grid** {ragged, uniform} × {T3, tangent vector}
× {frontend, backend}, with stacking cutting across (`howdoi_pages.md` "The layers"). Where the task does
not exist in a cell, the table says "none". The backend-only user is "a first-class citizen": every
backend spelling gets a table cell and code that runs it.

Principles, in priority order (`howdoi_pages.md` "Principles"): A helpful to users (outranks all);
B get to the point; C show, don't tell; D copy and paste; E automatic drift guards; F complete programs;
G links; H within reason (spirit over letter).

Anatomy: title `# How do I ...?`; back link; the answer in two or three sentences; tables mapping
operations (rows) to layers (columns), each column heading linking to the section that runs it and each
cell to the API reference; frontend sections from the simplest case up; mirrored backend sections;
"See also"; "API reference". Departures allowed (rows by kind of object on `ragged_uniform.md`; columns by
function for tools off the grid). Headings `##`/`###` only, plain words, unique.

### 3.2 Code, output, programs

The page is the single source of truth. A link to `../../examples/howdoi/<name>.py` starts a program;
every python block up to the next such link belongs to it. Name `<page>_<layer>.py`, about one program per
table column. Each program stands alone (imports, `np.random.seed(0)`, setup repeated). Output goes in a
`text` block under the block that printed it, written only by `--update`, never by hand. Output must be
machine-independent: shapes, ranks, booleans; no raw floats. Dense checks stay (they are the test).
Exceptions are shown with `try`/`except`. Code needing jax, scipy or optax goes in its own program; jax
code must run on the oldest and newest supported jax. Conventions: `import t3toolbox as t3t`, shape
`(10, 11, 12)`, `x`/`X`, `u`/`U`, `ux`, `xs`.

### 3.3 The drift guard (`docs/howdoi/check_howdoi.py`)

Checks, for every page: (1) each program runs in a subprocess as a user would; (2) each block prints
exactly what the page shows (`...` is a wildcard); (3) each file in `examples/howdoi/` equals the page's
code; (4) every API link `[...](#t3toolbox.x.y)` names something importable by its defining name;
(5) every relative link and `#anchor` resolves; (6) with all pages given, no program file is orphaned.
A program importing a missing optional package (jax, scipy, optax) is skipped with a line. `--update`
rewrites outputs and programs from a real run. The Sphinx `-W` build is the second guard. Takes three to
four minutes for all twenty pages on one core (`wiring/README.md` step 8).

**Warts and the guard.** A page shows a wart a user will meet (a raise, a missing layer, a silent wrong
answer) with code and the workaround. When the library is fixed the guard fails at that block, "which is
the prompt to update the page" (`howdoi_pages.md` "Judgment calls"; `LIBRARY_FINDINGS.md` lines 35-36).
This is how the stopgaps (5.6) are to be undone.

### 3.4 Judgment calls and scope rules

- How much to show by code: case by case; behaviour a user relies on or trips over gets code.
- One spelling for all layers (`0.25 * u`, never `u / 4`, since only `T3Tangent` has `/`).
- No function: a short expression in the cell, else "none". Look hard before concluding the backend
  cannot build an input (it can build frames and random gauged variations).
- **No new algorithms** (added wave 3 after the slab ruling): say the library has no function; record a
  feature idea.
- **Areas under change are left out** and reported: sampling (`probe`/`apply`/`entries`, transposes,
  jets), fitting (optimizers, `LocalModel`), packing (`PackedVectors`), and `jax.grad`. Writers call this
  the "session rule" (`SESSION.md`, a session brief not in the repository).
- Length: as short as covers the task. Library vocabulary from the glossary; letters `C`, `K`, `N`, `n`, `r`.
- Report surprising behaviour to the maintainers; never paper over it.

### 3.5 How pages were produced and checked (the process)

Writer agent from `howdoi_pages.md` alone; critic agent in rounds (MUST FIX / SHOULD FIX / CONSIDER;
verdict REVISE or SIGN OFF), each claim re-run on both exports and both environments; candidate silent wrong
answers reproduced by hand before being listed. Nick signs off each wave. Findings go to
`LIBRARY_FINDINGS.md`, feature ideas to `FEATURE_IDEAS.md`, held drafts to `drafts/`. A final consistency
pass reads all pages against each other.

### 3.6 Facts settled by the arc that the library's own docs do not yet state

- **When jit recompiles (uniform layer):** the compile key is shape, stack shape, dtype, padded sizes and
  **mask content** (every element's ranks, in stack order); new values never recompile; new ranks always
  do, even at fixed `N, n, r`. Padding buys shared layouts (stacking, `+`, batching), not fewer compiles
  (`jit_recompile_scout.md` sections 2, 4). The only mask-as-data kernel is `backend/linalg.py::pad_safe_svd`.
- **Gauge classes of tangent operations** (`gauge_requirements_scout.md`): "none" (correct for any
  variations: `to_dense`, `to_t3`, `reverse`, linear arithmetic, sampling, `project_oblique`, `retract`,
  `transport`, the lift), "any" (correct in the library gauge or the mirrored one if all operands share
  it: `MANIFOLD.inner`/`norm`, corewise inner as HS, `normalized`, `allclose`), "specific" (library gauge
  only: `MANIFOLD.project` as a map, `is_gauged`, the weighted metrics, `align_padded`). Tucker variations
  are identical in both gauges; `frame.reverse()` is an orthogonal library frame. The two gauges are the
  ends of a family of "centre-k" gauges, all giving correct inner products (verified at d = 5). Nick
  confirmed the mirrored-gauge explanation (`LIBRARY_FINDINGS.md` lines 765-772).
- The coordinate inner product equals the HS one "for gauged vectors; for vectors in general it does not"
  (the consistency pass's settled wording, A-C1).

### 3.7 Landing page and navigation (target)

Five groups (approved by Nick, `wiring/README.md` step 5): Make and convert; Compute; Tangent vectors and
geometry; NumPy, JAX and jit; Check and troubleshoot. A sixth, "Sample and fit", when those pages exist.
Nick's requirement (2026-12-05): a top-level category near the start of the documentation landing page and
in the top bar ("Getting started", "User guide", "How do I ...?", "Glossary", ...), and a link from the
project `README.md`.

---

## 4. Decisions

Nick's words below are as Claude recorded them in the notes, mostly paraphrased; the quoted fragments are the
notes' wording.

| Source | Decision | Who | Firm | Purpose / limit | In force? |
|---|---|---|---|---|---|
| `PAGE_IDEAS.md` 5-7 | `howdoi_pages.md` is at the right balance; add to it sparingly | Nick, his own words (as recorded, 12-04): "right balance"; more "would reduce variance at the cost of bias, so add sparingly" | not recorded | Keep the guide short | yes; consistent with memory "guidance docs stay short" |
| `PAGE_IDEAS.md` 83, 131 | Nick likes ideas 1-10 and 18-32 | Nick, his own words (as recorded, 12-04): "likes all of" | not recorded | — | yes |
| `PAGE_IDEAS.md` 133-142 | 24 is its own page; 25 grows with Part 2; 30 merges into 7; 10/17/28 (differentiation) backburnered until after Part 2, assessed together; 32 at end of refactor; 14 and 17 need Nick in the loop | Nick, his own words (as recorded, 12-04): "Backburner until after Part 2"; "needs dedicated thought, with Nick in the loop" | not recorded | — | yes |
| `PAGE_IDEAS.md` 141 | 31: merge into 4 or keep separate, undecided | Nick, his own words (as recorded, 12-04): "ambivalent" | tentative | — | **REVISIT**: `reproducible.md` was written as its own page and signed off; the note was not updated |
| `PAGE_IDEAS.md` 52-57 | 26, 27 hold until after Part 2; 29 maybe a contributor document after Part 2; 25 after Part 2; 15 pick up from the draft after Part 1 | Nick, his own words (as recorded, 12-04): "hold until after Part 2, in case that changes them" | not recorded | Part 2 may change them | yes |
| `PAGE_IDEAS.md` 101-111 | Note on 10: derivatives of sampling functions come from the built-in machinery, not a user's `grad`; illustrate where stack axes land under `grad`. Note on 11/16: maybe one page, decide later | Nick, his own words (as recorded, 12-04): "decide when we get there" | tentative (11/16) | — | yes, open |
| `LIBRARY_FINDINGS.md` 3-7 | Silent wrong answers and high-priority fixes after Part 1, before the matcher arc; the rest after Part 2, possibly as Part 3 | Nick, his own words (as recorded as "Nick's rulings", 12-04): "promotes them ahead of the rest" | not recorded | Promotes correctness ahead of the matcher | yes. **REVISIT**: `PAGE_IDEAS.md` 65-66 and commit `f3192798` still say "after Part 2" for all |
| `LIBRARY_FINDINGS.md` 20-23 | High priority: 12a, 2, 14, 22 | Nick, his own words (as recorded, 12-04): "High-priority bug fixes" | not recorded | — | yes |
| `LIBRARY_FINDINGS.md` 13-20, 257, 521-527 | Which findings count as "silent wrong answers" (promoted) and which are "caller's contract / by design / jax's" (46, 72, 86, 87, 95, 102, 103, 115 not promoted) | orchestrator (Claude) | not recorded | — | **REVISIT** (d): a classification that decides the post-Part-1 work list; 103's uniform twin silently averages slices of different real widths, which reads like a library wrong answer |
| `LIBRARY_FINDINGS.md` 29-31 | The `arithmetic.md` squash-before-norm passage is a stopgap, to go after the fix | Nick, his own words (as recorded, 12-04): "a stopgap and should be unnecessary after the fix" | not recorded | — | yes |
| `LIBRARY_FINDINGS.md` 242-244 | 29 (`COREWISE.retract` on a manifold vector): undecided between allow with warning, raise, or other; not promoted "unless Nick says so" | Nick, his own words (12-04): "this is an unusual operation; undecided ... Look into it later" | tentative | — | open |
| `LIBRARY_FINDINGS.md` 751-755 | Reciprocal-weight guard: an open design question "for now"; `SingularValueRegularizer` stays deferred; Nick recalled the intended form as `1 / max(eps, sigma)` (not implemented) | Nick, his own words (as recorded, 12-04): "record it as an open design question for now" | tentative | Singular-value regularizers are open research | yes |
| `PAGE_IDEAS.md` 71-76; `weights/response_r3.md` | Remove singular-value weights from `weights.md`; re-add when the Grasedyck-Kramer ideas are revisited | Nick, his own words (as recorded, 12-04): "an under-developed area he has not thought through" | not recorded | — | yes |
| `FEATURE_IDEAS.md` 5-7 | Slab compression removed from `compress.md`; a page documents what the library does, a new algorithm is a feature idea | Nick, his own words: "a little much for a documentation page ... more like a new feature" (12-04) | not recorded | Produced the "No new algorithms" rule | yes |
| `PAGE_IDEAS.md` 67-70 | `shared_factors.md` gets fitting after Part 2 | Nick, his own words: "fitting is a big reason to do the sharing" (12-04) | not recorded | — | yes |
| `PAGE_IDEAS.md` 61-64 | Add packing of per-mode vectors to `ragged_uniform.md` once that API is stable | Nick, his own words (as recorded, 12-04): "once that API is stable" | not recorded | API differs `main` vs refactor | yes |
| `drafts/README.md` 14-16 | Contractions draft: add examples with unusual group lengths (a multi-axis group, an empty group) | Nick, his own words (as recorded, 12-04): "The page is otherwise good" | not recorded | — | yes |
| `wiring/README.md` 4-7 | Pages a top-level category, in the top bar, linked from `README.md` | Nick, his own words (as recorded, 12-05): "one of the top-level categories" | not recorded | — | yes, not applied |
| `wiring/README.md` 88 | Group the landing page in five sections | Nick, agreeing to a recommendation ("approved by Nick") | not recorded | — | done |
| `PAGE_IDEAS.md` 23-25 | Mathematics of flagged passages confirmed (project vs project_oblique; retraction's quadratic error; no expanding a distance into norms) | Nick, agreeing to a recommendation | not recorded | — | yes |
| `LIBRARY_FINDINGS.md` 770-772 | A reversed vector is in the mirrored gauge; pages say so | Nick, agreeing to a recommendation ("Nick confirmed the explanation") | not recorded | — | yes |
| `howdoi_pages.md` "Areas under change"; writer notes | Leave sampling, jets, fitting, packing and `jax.grad` off the pages | unclear ("session rule", `SESSION.md`, not in repo) | not recorded | Avoid documenting moving API | yes. **REVISIT** (d): cannot be traced to Nick's words; it shaped every page's scope |
| `howdoi_pages.md` 3.2 rules | Machine-independent output, one program per column, jax in its own program, `0.25 * u` | orchestrator (Claude), with agents; the page as a whole signed off by Nick | not recorded | — | yes |
| `consistency_fixes.md` 3-4 | Not applied "by ruling": A-T1 (`n`/`r` used both as padded sizes and rank values), A-T4 (TT bond/edge naming), A-D1 to A-D4 (duplications); A-B5 applied on `compress.md` only | unclear (no ruler named) | not recorded | — | **REVISIT** (d): ruler unrecorded |
| `marginals/critique_r1.md` 95-111 | Keep `ut3_full_sum` (a sampling-module function) on `marginals.md`; recheck after the refactor | agent (critic) | not recorded | Guard will fail if it moves | yes |
| `README.md` 70-76 | Commit to `howdoi-docs` via a separate index | orchestrator (Claude) | not recorded | Not disturb the refactor session | obsolete after the merge |
| `IDEA_traced_masks_for_part2.md` 20-29 | Scope thoughts for traced masks (section 5.4) | Nick, his own words (as recorded, 12-04): "Look for a clean way that does not re-architect" | tentative ("a note, not a plan") | — | yes |

---

## 5. Open items

### 5.1 `LIBRARY_FINDINGS.md`: every finding

**None is confirmed as a bug or as intended by the library's own process** (proposal, critic,
implementation, review, gates): each was observed by running code on the two exports (`LIBRARY_FINDINGS.md`
lines 9-11). **Schedule** (Nick, 12-04): items marked **P** (the promoted set: silent wrong answers A, B, C,
3, 4, 6, 11, 24, 30-33, 82-85; high priority 12a, 2, 14, 22) go **after Part 1, before the matcher arc**;
everything else **after Part 2, possibly as Part 3**.

**Status on `graded-messages`.** None of the howdoi findings was the target of a fix. On 2026-12-05 I
re-ran small repros on the current tree: **A, B, 2, 3, 4, 6, 14, 22, 31, 82, 83, 84, 85 still reproduce**
(A: `norm` 0.0 against 9.77; B: 608.04 against 1630.08). The 2026-12-05 padding fixes (`d8bc281f` zero
padding in `utv_to_ut3`; `b58752e3` "Fixes A and B from the library survey", a *different* survey's A/B
about Tucker padding and `sum_stack`) change padding values, not the mask form that A and B depend on.
**55 is fixed** (`ba58cc4a`, the duplicate `allclose` definitions; an `ast` test now forbids duplicate
methods). 12a, 96, 1, 7, 18, 28, 36 checked by grep: still present. Others: not checked ("unknown").

Severity key: **SW** silent wrong answer; **HP** high priority; **SW-n** silent but classified as caller's
contract, by design or jax's (not promoted); **MSG** misleading or raw error; **GAP** missing function or
layer asymmetry; **DOC** wrong or stale documentation; **FACT** behaviour worth knowing; **Q** needs a
maintainer decision. "Page" = a how-do-I page shows it (its guard fails when fixed).

| # | Finding (enough to act on) | Sev | Sched | Page | Status |
|---|---|---|---|---|---|
| A | `UT3Tangent.to_ut3()` / `utv_to_ut3` returns a uniform T3 whose leading boundary TT mask has its one real slot mid-padding (index `r/2`); default (orthogonalizing) `norm()` is 0, `inner` wrong, `t.allclose(t)` False; `norm(use_orthogonalization=False)`, `to_dense`, and `squash_tails()` first are right. Two uniform tangents of one tensor compare unequal | SW | P | checking, reproducible, marginals | reproduces |
| B | Backend `ut3_norm` / `ut3_inner` (orthogonalizing) wrong on unsquashed `ut3_add` / `utv_to_ut3` output: `ut3_norm` needs a leading boundary mask `[T, F, ...]` (a rank-2 prefix also breaks it); `ut3_inner` wrong when a boundary mask is not a prefix; `ut3_add(x, -x)` gives 662.7. `ut3_full_sum` and `use_orthogonalization=False` are right. Likely one cause with A. Suggested: exact-mask and garbage-padding tests on unsquashed input | SW | P | arithmetic, checking | reproduces |
| C | float32 (jax without x64): `allclose` default `rtol=1e-5` is False on correct `t3svd` results; the compressed-form distance carries roundoff growing with `d` (4.3e-6 at d=3, 1.4e-4 at 4, 1.3e-3 at 5, 3.5e-3 at 6) while the dense error stays < 3e-6, so no fixed rtol works. Checkers keep `atol=1e-9` on jax (`frame.allclose(frame)` can be False; after an optax step `is_gauged()` False at 8.8e-9); `atol=1e-5` would do | SW (false negative) | P | checking (compare in float64) | unknown; `ba58cc4a` changed `T3Frame.allclose`'s default rtol to follow the array type |
| 1 | No `__radd__` / `__rsub__`: `1.5 + x`, `sum([x, y])` raise (`sum([y], x)` works) | GAP | later | arithmetic | present |
| 2 | `x / y` (T3 by T3) raises `TypeError` naming "float and TuckerTensorTrain" (`np.ndim(T3) == 0` lets it reach `1.0 / y`) | HP | P | arithmetic | reproduces |
| 3 | `x + u` / `x * u` with a non-scalar object (e.g. `T3Tangent`) takes the scalar branch, builds object-dtype cores; fails only in `to_dense` | SW | P | — | reproduces |
| 4 | `X * x` (dense on the left) silently returns an object ndarray of T3s; `X + x` raises | SW | P | — | reproduces |
| 5 | Uniform `x + scalar/dense/T3` and `inner(dense)` raise `AttributeError`, not `TypeError`; `ux + x`, `ux.inner(x)`: "no attribute 'N'" (see 109) | MSG | later | errors | — |
| 6 | Uniform `inner` does not check `stack_shape`: stacked `.inner(unstacked)` silently broadcasts (ragged raises) | SW | P | — | reproduces |
| 7 | No `/` on `UT3Tangent`, `T3Variations`, `UT3Variations` (`T3Tangent` has it) | GAP | later | all (use `0.25 * u`) | present |
| 8 | Ragged `+` leaves boundary TT ranks 2; uniform frontend `+` squashes to 1; backend `ut3_add`, `ut3_sum_stack` do not squash | FACT | later | — | — |
| 9 | Stacked `xs * np.array([2., 3.])` (per-element scalars) raises; backend `t3_scale(xs.data, s[:, None, None])` works by broadcasting, undocumented | GAP | later | — | — |
| 10 | `t3svd` docstring: "numerically-zero tail is dropped"; the no-argument call keeps zero singular values (`(x + x).t3svd()` stays doubled), removing only structurally redundant rank; `t3svd_dense(T)` and `dense_ttsvd(T)` with no arguments keep every rank the shapes allow | DOC | later | rounding, arithmetic, create, tensor_trains | — |
| 11 | Uniform `rank_adjustment_sweep('left_to_right')` after `t3svd(max_tucker_ranks=(5, 1, 4))` silently changes the tensor (ragged only leaves rank); documented in the docstring | SW | P | rounding | — |
| 12 | Backend stacked `t3svd(rtol=...)` raises from `linalg.truncated_svd` about a "stacked matrix" | MSG | later | — | — |
| 12a | `docs/t3svd_minimal_ranks.md` lines 46-50 say tolerance results are minimal; false (20 of 180 runs not minimal, e.g. seed 2, `rtol=0.1`); also line ~122 ("Tolerance-based rounding does not exhibit it"); a cap plus a tolerance is not minimal either. `rank_adjustment_sweep('right_to_left')` fixes it losslessly | HP (doc) | P | rounding ("occasionally") | text still present (lines 44-49, 122) |
| 12b | The rounding page states a lower bound (error >= largest discarded tail) and "within `sqrt(2d - 1)` of the best at those ranks" that no library doc or test states (both follow from Eckart-Young plus the tested upper bound; 2160 cases held). Add a test of the lower bound | DOC / test gap | later | rounding | — |
| 13 | No backend helper reads the ranks off raw cores (pages write their own `ranks_of`) | GAP | later | rounding | — |
| 14 | Ragged `TuckerTensorTrain.stack` of different ranks fails inside numpy (numpy 2.4: "inhomogeneous shape"; numpy 1.22: "has less than 3 indices. shape=(2,)" or "could not broadcast input array"), not with a library message; uniform `stack` is clear | HP | P | errors (quotes all three) | reproduces |
| 15 | No indexing, slicing or reshaping of a stack (`xs[1, 2]` raises); rebuild from cores or `unstack()` | GAP | later | stacking | — |
| 16 | Uniform `sum_stack` takes no `axis` (deliberate, deferred per source) | GAP | later | stacking | — |
| 17 | (Original withdrawn.) Remaining: no uniform constructor for random variations (pages fill supercores by hand); no backend constructor for corewise-geometry variations; a uniform zero needs an existing `u`. Note: the consistency pass (A-C4) found uniform corewise variations buildable via `ufv_variation_masks`; `6ade2284` changed uniform `randn` padding | GAP | later | tangent_vectors | partly moot |
| 18 | `backend/t3_operations.py` keeps a commented-out `t3_sum_stack` (live one in `t3_linalg`) | cleanup | later | — | present (line 237) |
| 18a | `UT3Weights`, `UT3FrameWeights` have no `stack` / `unstack` | GAP | later | — | — |
| 19 | `UT3Tangent.from_t3tangent(u)` cannot be added to a tangent at `UNIFORM_MANIFOLD.frame(from_t3(x))`: the frames differ by gauge | FACT | later | ragged_uniform | — |
| 20 | `to_t3()` / `to_t3tangent` on a stacked uniform object return a tuple even when ranks agree; so `.to_tensor_train()`, `.segment()`, `t3_concatenate` of them fail; no uniform segment or join | GAP | later | ragged_uniform, tensor_trains, modes | — |
| 21 | No backend function converts a whole tangent vector ragged <-> uniform (user must read `N, nD, nU, rL, rR` off supercores); the backend/frontend razor may call for one | GAP | later | ragged_uniform | — |
| 22 | `safety.frames_equal(frame_a, frame_b)` raises `TypeError` on frame objects (wants `.data`); on uniform `.data` raises `AttributeError` (the data holds ints and masks); must pass the four supercores via `ufv_apply_frame_masks` | HP | P | checking, safety | reproduces |
| 23 | Uniform backend: no sum, scalar multiple or norm of variations | GAP | later | arithmetic | — |
| 24 | `jet_contract` silently gives wrong coefficients when `order` exceeds a truncated operand's jet length (documented): returns `[1,2,3,4,3,2]` for the series `1,2,3,4,5,6` | SW (branch only) | P | contractions draft | unknown |
| 25 | `jet_contract` accepts only group letters `P, W, K, C`; a term of `P` alone raises | GAP (branch) | later | draft | unknown |
| 26 | `over_orders` has no default; `GroupLengths` needs all four fields | API (branch) | later | draft | unknown |
| 27 | `contract` with a stack transposed between operands raises numpy's broadcast error | MSG | later | draft | — |
| 28 | `docs/glossary.md` defines "jet" as order-stacked derivatives; the branch means Taylor coefficients (P19 presumably) | DOC | P19 | — | present (glossary line 431) |
| 29 | `COREWISE.retract` on a manifold tangent returns a wrong point silently (> 10x the step; ~480x at a minimal frame); `MANIFOLD.retract` on a corewise vector raises only in safe mode | SW-n + Q | later (Nick undecided) | tangent_vectors | — |
| 30 | `T3Tangent.align_padded(x.tucker_ranks, x.tt_ranks)` with non-minimal stored old ranks returns a non-orthogonal frame (exactly when `r_{d-1}` exceeds its minimum and ranks grow); `T3Frame.padded` reduces `x_old` to minimal ranks first, `align_padded` takes old ranks unchecked | SW | P | ranks | unknown |
| 31 | `from_vector` reads only the start of a too-long vector (also a too-small `stack_shape`); same for `T3Tangent.from_vector`, `t3_from_vector`, `fv_variations_from_vector`; too short gives numpy's reshape error | SW | P | outside_tools | reproduces |
| 32 | `t3svd(..., assume_orthogonal=True)` truncates suboptimally on a right-orthogonal input with boundary TT ranks > 1 (it squashes first, undoing right-orthogonality); `squash_tails()` before orthogonalizing fixes | SW | P | orthogonalize | unknown |
| 33 | A gradient of other ranks passes through `jax.tree_util.tree_map` / optax silently when shapes broadcast (Tucker ranks `(1,5,2)` vs `(3,5,2)`); jax compares only tree structure | SW | P | outside_tools | unknown |
| 34 | `x.save('my_t3')` writes `my_t3.npz` but `load('my_t3')` raises `FileNotFoundError`, though the docstring says the extension is appended | DOC/bug | later | create | — |
| 35 | `.npz` records no class or version; loading with the wrong class gives unhelpful errors | MSG | later | — | — |
| 36 | `UT3Tangent` has no `save` / `load` and no `to_vector` / `from_vector` | GAP | later | create (workaround) | present |
| 37 | Rank arguments: `TuckerTensorTrain.randn` docstring says ranks optional (default 1) but they are required; numbers raise; uniform `randn`/`zeros` accept numbers (a TT number sets the boundary ranks too); `ones` takes no ranks (both layers); `stack_shape=4` raises odd messages | DOC/API | later | create, errors | — |
| 38 | `from_canonical` gives boundary TT ranks equal to the CP rank, so `has_minimal_ranks` is False | FACT | later | create | — |
| 39 | Stacked: `size` is one element's, `data_size` the whole stack's | FACT | later | create | — |
| 40 | `UniformTuckerTensorTrain` lacks `size`, `data_size`, `core_shapes`, `to_vector`, `from_vector`, `has_numerically_minimal_ranks` (missing `from_canonical`/`from_tensor_train` deliberate) | GAP | later | — | — |
| 41 | `t3svd_dense(Xs)` reads stack axes as modes unless `stack_shape=` is passed (then `rtol`/`atol` raise); backend `dense_t3svd` the same | FACT/API | later | create, compress | — |
| 42 | `T3Tangent.from_vector` (and `T3Variations`, `fv_variations_from_vector`) return views of a numpy input; `TuckerTensorTrain.from_vector` copies | FACT | later | outside_tools | — |
| 43 | `T3Tangent.data_size` counts the frame (390 vs 152 for `to_vector().size`) | FACT | later | outside_tools | — |
| 44 | Stacked `to_vector` is core-major | FACT | later | outside_tools | — |
| 45 | No flat-vector helper for uniform objects; default padded sizes of `t3variations_to_ut3variations` / `from_t3tangent` shrink and then fail the same-frame check | GAP | later | outside_tools | — |
| 46 | Raw uniform data in `jax.tree_util.tree_map`: shape ints and masks become floats, no error (later `ut3_to_dense` fails); `common.tree_to_jax(uniform_data)` converts shape and masks (a jitted closure then raises); no helper converts supercores only | SW-n (jax's) | later | outside_tools, numpy_jax | — |
| 47 | `tree_map` / optax over a `T3Tangent` updates the frame too (a leaf by design); a later `+` raises same-frame | FACT | later | outside_tools | — |
| 48 | `ravel_pytree` is float32 without x64; includes the frame (tangent) or padding (uniform) | FACT | later | outside_tools | — |
| 49 | `x.to_jax().to_numpy()` stays float32 | FACT | later | numpy_jax | — |
| 50 | Errors under `jit` don't say why: traced rank cap -> "iteration over a 0-d array"; `rtol` -> raw `ConcretizationTypeError`; uniform `t3svd` has no `rtol` | MSG | later | numpy_jax | — |
| 51 | `jax.vmap(lambda x: x.norm())(xs)` on a stacked `TuckerTensorTrain` (also `T3Variations`) fails on jax 0.4.30 (`validate` on `object()` placeholders); works on 0.10.2 | bug (old jax) | later | numpy_jax (`.data` route) | — |
| 52 | `tree_to_jax(u.data)` on a `T3Tangent` raises; no backend `tree_to_numpy`; `common.to_numpy`, `is_jax_ndarray` are lambdas (unlinkable in the API reference); under `grad`/`vmap` a check is skipped if any operand is traced (documented) | GAP/FACT | later | safety | — |
| 53 | Ragged vs uniform `allclose`: `ux.allclose(x)` `AttributeError`; `x.allclose(ux)` numpy `UFuncTypeError` | MSG | later | checking | — |
| 54 | Default comparison tolerance follows jax-ness, not dtype: float32 numpy cores fail `allclose` at 1e-9; `to_dense()` of float32 numpy cores returns float64 | FACT/Q | later | — | — |
| 55 | `T3Frame.allclose`, `T3Variations.allclose` defined twice; the live one had fixed `rtol=1e-9` and a one-sided reference | DOC/bug | — | — | **fixed** `ba58cc4a` (2026-12-05) |
| 56 | Tangent `allclose` compares coordinates: one vector in two gauges is not `allclose`; docstring says "same tangent vector" (see 118) | DOC | later | checking | — |
| 57 | `t3_orthogonal_representations(x)` frame plus variations represent `2d * x` and are not gauged; a user who takes both as "x as a tangent vector" gets `6 X` at d = 3 | DOC trap | later | tangent_vectors, orthogonalize | — |
| 58 | `MANIFOLD.retract` at a non-minimal point returned Tucker ranks `(4, 4, 2)`, neither the frame's nor minimal, while docs say it "drops the numerically redundant rank" (writer's run only) | DOC/unverified | later | — | — |
| 59 | `UNIFORM_MANIFOLD.project_ambient(frame, Y)` rejects a dense `Y` (ragged accepts) | GAP | later | tangent_vectors | — |
| 60 | `T3Frame.is_consistent` differs between released and branch (dense `<= rtol * ||right||` vs cached core-wise with `max(1, ...)`); `consistency_residual` branch-only. Pages avoid both. A release-notes item | FACT | P19 / release | — | — |
| 61 | `T3Frame.padded`'s orthonormal completion ignores `np.random`; only `seed=` changes it | FACT | later | ranks | — |
| 62 | `ufv_aligned_padded_frame` compacts by default to the grown point's own padding, not `x_old`'s; need `level_widths=ufv_frame_widths(N, n_pad, r_pad)` | FACT/trap | later | ranks | — |
| 63 | Frontend `ufv_aligned_padded_frame` signature comment gives `(WU, WD, WL, WR)`; actual `(WD, WU, WL, WR)`; `fv_aligned_padded_frame` and twin are not re-exported nor beside `T3Frame.padded` | DOC | later | — | — |
| 64 | `TuckerTensorTrain.zeros(shape, (0,0,0), (1,0,0,1)).has_minimal_ranks` is False; `minimal_ranks` is `((0,0,0),(1,0,0,0))` (asymmetric); the padded-frame code uses this T3 as the zero tensor | bug? | later | — | — |
| 65 | `resize` to smaller ranks truncates cores (documented): error 0.21 vs 0.06 with `t3svd`; the name gives no hint | FACT/naming | later | ranks | — |
| 66 | `continuation_ranks` grows every edge when none stands out (documented fallback), so a large `tau` grows all; the usual case on random points | FACT/naming | later | ranks | — |
| 67 | `compute_manifold_dim` with a uniform stack's rank arrays raises; one call per element; no uniform `resize` / `continuation_ranks` (deliberate) | GAP | later | ranks | — |
| 68 | `x.sum(axis=3)` on 3 modes: message says "stack axes" though `axis` counts modes | MSG | later | — | — |
| 69 | No uniform partial sum (frontend or backend); tangents have no `sum` | GAP | later | marginals | — |
| 70 | `xs * W` with mismatched stacks: message names `t3m`, which the user did not call | MSG | later | — | — |
| 71 | No function weights a mode's index (scale Tucker core `i` along `N`); suggested `t3_scale_modes(x, ws)` | GAP/feature | later | marginals (by hand) | — |
| 72 | `nan`/`inf` in uniform padding is not "don't care": `nan`-padded weights in `ut3_full_sum` give `nan` on main (right on the branch); `nan` in rank padding makes `ut3_to_dense` all `nan` and `ut3_norm` raise `LinAlgError` (both) | visible, not silent | later | marginals ("pad with zeros") | partly addressed by `8cea63d9`; the rest waits on `dev/OPEN_QUESTION_masking_mechanism.md` (`K_ORCHESTRATOR_HANDOFF.md` line 52) |
| 73 | `is_left_orthogonal()` True with boundary TT ranks > 1 while the centre core does not hold the norm; no orthogonalization squashes tails | FACT/trap | later | orthogonalize | — |
| 74 | Frontend has no one call for left or right form (backend has `t3_left_orthogonalize` / `t3_right_orthogonalize`); `left_orthogonalize_tt_cores()` alone does not give it; uniform has no `orthogonalize_relative_to_*` nor single SVD steps | GAP | later | orthogonalize | — |
| 75 | Docstrings: `T3Frame.orthogonalize` claims "minimal-rank" (false); `down_svd_tucker_core`'s `ii`/`ss` text; `up_svd_tt_core` See Also lists itself | DOC | later | — | — |
| 76 | A transposed square Tucker factor is undetectable; a docstring note suggested | DOC | later | tensor_trains | — |
| 77 | `from_tensor_train` on ring cores gives the open-boundary sum; no ring helper | GAP | later | tensor_trains (recipe) | — |
| 78 | `t3svd` argument order differs: frontend `(max_tucker_ranks, max_tt_ranks)`, backend `(x, max_tt_ranks, max_tucker_ranks)` | API | later | — | — |
| 79 | Stale docstrings: See Also of `dense_tucker_svd`/`dense_ttsvd` name old functions; `tt_change_core_shapes` parameter naming; `tt_right_orthogonalize` has none; `t3_to_ut3` omits that it squashes | DOC | later | — | — |
| 80 | `has_numerically_minimal_ranks()` True on a zero tensor (one agent; not re-run) | bug? | later | — | unverified |
| 81 | For non-minimal input a variation core can be smaller than the orthogonalized core (both valid) | FACT | — | — | — |
| 82 | `UniformTuckerTensorTrain.from_t3(x, n=3)` with a Tucker rank 5 (or `r` too small) truncates silently; backend `t3_to_ut3` same; the `stack` error message even suggests `from_t3(x, n=, r=)` | SW | P | errors | reproduces |
| 83 | `TuckerTensorTrain.randn` with wrong-length rank sequences takes `d` from the Tucker ranks and drops extras silently (`(3,5)` gives a 2-mode T3); other mismatches `IndexError`; `zeros` checks properly | SW | P | errors | reproduces |
| 84 | `x + ux`, `x - ux`, `x * ux` (ragged with uniform) return a broken T3 via the scalar branch (object core); fail later in `to_dense` / `norm`. Same mechanism as 3 | SW | P | errors | reproduces |
| 85 | `MANIFOLD.frame(ux)` returns the frame of `x` zero-padded to the padded shape (12, 12, 12) and runs on; `UNIFORM_MANIFOLD.frame(x)` raises an unpacking `ValueError` | SW | P | errors | reproduces |
| 86 | Reciprocal weights after a lossless `t3svd()` that kept a zero singular value: `LinAlgError`, or 5.2e69 for `0.5 * (x + x)`; `t3svd(rtol=1e-10)` first fixes | SW-n (caller's contract) | with GK revisit | weights draft | — |
| 87 | `from_t3svd(x)` weights absorbed into an unrounded `x`: `is_consistent_with` True, value wrong (gauge); checks compare only widths and stack | SW-n | with GK revisit | — | — |
| 88 | Weight stacks: `T3Weights.from_t3svd(xs).unstack()[1].is_consistent_with(xs)` False while `t3_weighted_norm` accepts and broadcasts it (frontend allows stack `()`, backend wants exact); unstacked `T3FrameWeights` on a `C`-stacked tangent raises; `fv_absorb_weights` accepts a `K + C` metric | inconsistency | later | weights | — |
| 89 | Uniform: `uw.concatenate(uwy).is_consistent_with(ux + uy)` False (frontend `+` squashes); the `+`/`concatenate` duality holds on ragged only | inconsistency | later | weights | — |
| 90 | Hand-divided uniform weights (`inf` in padding) make `ut3_weighted_norm` raise `LinAlgError`; ragged backend has no reciprocal/square-root function for weights (uniform has) | GAP | later | — | — |
| 91 | Docs modelling the pairings 87 warns against: `docs/weighting.md` lines 33-34 and its uniform example; `T3Weights`/`UT3Weights` class docstrings; `T3Tangent.absorb_weights` and `UT3FrameWeights` docstrings (singular-value metric on the default frame); `ragged_uniform.md#weights` (fixed by A-C5). Differences 7-40% | DOC | with GK revisit | — | partly fixed |
| 92 | Gauge-scale surprise: a difference of nearby tangents built in unsafe mode (or under jit, or by `tree_map`) fails `is_gauged()` in safe mode (eps 1e-8: 9/20 seeds; 1e-9: 20/20), so `MANIFOLD.norm` refuses; documented; a false refusal | FACT/Q | later | safety | — |
| 93 | `is_orthogonal`/`is_gauged` keep `atol=1e-9` inside `safe(rtol_numpy=1e-6)` and on jax, while `allclose` and the safe-mode checks follow the ambient tolerance: `MANIFOLD.project` accepts a frame with residual 3.6e-7 and returns a non-`is_gauged` result; `has_shared_tucker_factors` has its own `rtol=1e-9` | inconsistency | later | safety | — |
| 94 | Controls: `safe()` resets to defaults, not to an enclosing `safe(...)`; `safe(None, None)` is not unsafe mode and the first check raises `TypeError`; `set_default_safety` inside `with` is undone on exit; threads start in safe mode (documented) | API/MSG | later | safety | — |
| 95 | Unsafe mode: `u + v` at frames of two different points of equal ranks returns `T3Tangent(u.frame, u_var + v_var)` (by design) | FACT | — | safety | — |
| 96 | `docs/numerical_contracts.md` line 171 lists `resize(..., sharing=...)` as "(ragged and uniform)"; there is no uniform `resize` | DOC | later | — | present |
| 97 | `minimal_ranks` / `has_minimal_ranks` ignore sharing (no `sharing=`), unlike `get_minimal_ranks(..., sharing=)` | GAP | later | shared_factors | — |
| 98 | `tangent_space_dimension` of a shared tangent gives the unshared count (69 vs 55) | DOC | later | shared_factors | — |
| 99 | `u.to_t3()` of a tied vector unties the factors; `T3Tangent.to_t3` has no `shared_data`; backend `tv_to_t3(..., shared_data=...)` ties | GAP | later | shared_factors | — |
| 100 | Silent ties/unties (documented or by design): `shared_manifold(s).frame(y)` ties by group mean; `t3svd()`, `rank_adjustment_sweep()`, `resize()`, `MANIFOLD.retract` untie; `shared_corewise(s).retract` ties unchecked; `has_shared_tucker_factors` raises rather than returning False when group ranks differ | FACT | later | shared_factors | — |
| 101 | `shared_corewise(s).transport` exists as an attribute but raises `AttributeError` | API | later | — | — |
| 102 | Backend grouped `t3svd(y.data, sharing=...)` on an untied `y` returns another tensor, no check (by design; `t3_sharing_residual` is the check) | SW-n | later | shared_factors, safety | — |
| 103 | `fv_share_tucker_variations_corewise` with manifold variations raises numpy's broadcast error; the **uniform twin runs silently and averages slices of different real widths** | SW-n (REVISIT) | later | — | — |
| 104 | No uniform `share`, `resize`, `continuation_ranks`; no frontend tie for uniform T3s (`UniformTuckerTensorTrain(*ut3_tie_tucker_factors(...))` needs `UT3Masks`) | GAP | later | shared_factors | — |
| 105 | `from_t3` / `t3_to_ut3` squash by default: a segment's open bond is summed and no longer joins; `squash_tails=False` keeps it | FACT/trap | later | modes | — |
| 106 | A reversed tangent vector is in the mirrored gauge; `MANIFOLD.norm` refuses it in safe mode though its value is right (see 116) | Q | later | modes | — |
| 107 | `segment(1, 10)` clamps; `segment(5, 10)` raises "Empty TuckerTensorTrain"; frontend `segment` needs both arguments, backend accepts `None`; `t3_concatenate`'s message names pieces `x`, `y` for any count | MSG/API | later | modes | — |
| 108 | No backend reverse for ragged T3 data or variations; no `reverse` on `UT3Weights`/`UT3FrameWeights`; `T3Weights.concatenate` (direct sum) shares its name with mode concatenation; `T3Frame.reverse()` is `allclose` but not `corewise_equal` to `MANIFOLD.frame(x.reverse())`; stale `UT3Tangent.reverse` docstring ("once the doubled-rank conversion lands") | GAP/DOC | later | modes | — |
| 109 | Mixing ragged and uniform gives unrelated messages (`'T3Variations' object has no attribute 'masks'`, `'int' object has no attribute 'shape'`, `'UT3Frame' ... 'variation_shapes'`, ...); `ux * x` reads like a wrong-shape dense array | MSG | later | errors | — |
| 110 | Constructors given wrong things give unhelpful messages; `UT3Masks` (and the frame/variation mask holders) not exported at top level | MSG/API | later | errors, modes | — |
| 111 | The same-frame message lists every core shape of both frames on one very long line; same for a `K`/`C` mix-up | MSG | later | errors | — |
| 112 | The backend validates almost nothing (`t3_from_tensor_train` accepts `(N, rL, rR)` cores; numpy errors on transposed cores); no backend validator | design FACT | later | errors | — |
| 113 | `x == x` is True (identity shortcut, deliberate) while `x == y` raises; `T3Tangent.structure` reports `C`, not `K + C` | API | later | — | — |
| 114 | No frontend dense TT-SVD or Tucker SVD; their rank arguments are `min_ranks`/`max_ranks` vs `max_tucker_ranks`/`max_tt_ranks`; nothing warns when a tolerance below the noise yields a T3 larger than the array | GAP | later | compress | — |
| 115 | No random constructor takes a `seed` or `rng` (global numpy state, also with `use_jax=True`; source comment "should convert this to pure jax"); one seed gives different tensors per layout; `T3Tangent(other_frame, u.variations)` silently another tensor (caller's contract) | GAP/SW-n | later | reproducible | — |
| 116 | `MANIFOLD.inner`/`norm` (and uniform, shared twins) refuse a mirrored-gauge vector though both-mirrored is correct (stricter than needed) | Q | later | — | — |
| 117 | Inner product of a library-gauged with a mirrored-gauged vector is wrong by 8-83%; safe mode refuses (for the wrong stated reason); silent in unsafe mode | Q | later | — | — |
| 118 | Tangent `allclose` checks only frames; False for one vector in two gauges | Q | later | checking | — |
| 119 | Weighted metrics (`weighted_norm`, `weighted_inner`, `absorb_weights`) check nothing about the gauge; the value depends on the representative | Q | later | — | — |
| 120 | `tv_align_padded_frame`'s docstring says "gauged or not" but its result depends on the representative: **Nick's call** whether to fix the docstring or gauge the input (the loop feeds it projected input, so unaffected) | Q | later | — | open |
| 121 | `MANIFOLD.project` changes a mirrored-gauge vector by 22-57% (correct by definition; a trap after `reverse()`) | FACT/trap | later | modes | — |
| Q-rw | **Open design question: a guard on reciprocal weights.** `T3Weights.reciprocal()` is `1/w` on every edge; uniform versions guard only padding. Candidates: `1/max(eps, sigma)`; `1/sqrt(sigma^2 + eps^2)`; Tikhonov `sigma/(sigma^2 + eps^2)` (exists as `linalg.filtered_reciprocal`, but makes a metric singular). Nick: open for now | Q | with GK revisit | weights | open |

Idea attached to 116-121 (not decided): a check accepting both gauges costs the same as `tv_gauge_residual`;
more generally a "centre-k" gauge check (`gauge_requirements_scout.md` section (c)).

### 5.2 `PAGE_IDEAS.md`: pages not yet written

| Item | Page | Waits for |
|---|---|---|
| 10, 17, 28 | Differentiation theme: a Riemannian gradient from `jax.grad` plus projection (10); minimize my own objective over fixed-rank T3s (17; also waits on `dev/OPEN_QUESTION_extension_surface.md`); gradient and Hessian of an inner product w.r.t. the cores without autodiff (28) | After Part 2, assessed together; 17 needs Nick in the loop. Nick's notes on 10 carry over |
| 11 | Sample a T3 (entries, applies, probes); maybe merged with 16 | The sampling API (P17 at the earliest; README: after Part 1) |
| 12 | Fit a T3 to samples | Same |
| 13 | Objective, gradient, Hessian-vector products of the sampling least-squares fits | Same |
| 14 | Tune a fit (residual weights, regularization, validation, rank continuation, exact Hessian, minibatch, verbose, timing); probably several pages | After Part 1; needs Nick in the loop |
| 15 | Grouped and jetted contractions: **drafted** (`drafts/contractions/`); add one or two examples with unusual group lengths | After Part 1 (PAGE_IDEAS says "until P17"); `jet_contract` is refactor-only |
| 16 | Sample derivatives of a T3 (Taylor jets, `order=`) | After Part 1 |
| 9 (half) | Fitting with shared factors, added to `shared_factors.md` | After Part 2 |
| 19 (half) | Where the gradient comes from (with 12, 17) | With 12/17 |
| 25 | Estimate memory and cost before running | After Part 2 |
| 26 | Own jit-compiled function on uniform T3s (turn `docs/uniform_backend_jit_recipe.md` into a task page) | After Part 2 |
| 27 | A backend function for both NumPy and JAX (`get_backend`, `tree_contains_jax`) | After Part 2 |
| 29 | Batched truncated / pad-safe / damped SVDs (`linalg.*`); maybe a contributor document | After Part 2 |
| 32 | Upgrade my code to a new release (index over upgrade notes) | End of the refactor |
| — | `ragged_uniform.md`: packing and unpacking of per-mode vectors (`PackedVectors`, `backend/packing.py`) | After Part 1 (API stable after K6, seed route, P17) |
| — | `weights.md`: re-add singular-value weights (draft in `drafts/weights_singular_values/`, maths unchecked by Nick) | When the Grasedyck-Kramer ideas are revisited |
| — | `checking.md`: spot-checks with `dense_entries` / `dense_apply` / `dense_probe` when the dense tensor is too large | When sampling settles (checking writer notes) |
| — | `stacking.md`: backend tree utilities (`tree_zip`, `apply_func_to_leaf_subtrees`, `trees_have_same_structure`); `arithmetic.md`: `t3_broadcast_to_common_stack` (both checked: not on the pages) | Unscheduled |

### 5.3 `FEATURE_IDEAS.md`

1. **Compress a dense array that does not fit in memory, slab by slab** (from the first `compress.md`
   draft; program `drafts/slab_compression/compress_slabs.py`). Method: slabs along mode 0, each through
   `t3svd_dense`, its mode-0 Tucker core widened with zeros, added to a running total with `+` and rounded
   with `t3svd(rtol=...)`. The critic showed the guarantee is about `K * eps` (`eps = sqrt(2d - 1) * rtol`,
   `K` slabs), not `eps`; the draft's own check failed (2.68 `rtol` at 4 slabs). As a feature it would
   need: a real error analysis, choice of slab axis and size, the intermediate ranks, and a comparison with
   fitting from samples. Not planned, not decided. Unscheduled.

### 5.4 The traced-masks idea for Part 2 (`IDEA_traced_masks_for_part2.md`)

**Problem.** A jitted function of a uniform object recompiles whenever ranks change, even at fixed padded
sizes, because masks are host-numpy static `aux_data` hashed by value; a traced mask is refused
(`require_concrete_masks`). **Idea (Nick, 12-04).** Grow the padded size `r` rarely and in big steps while
ranks grow often and in small steps, with no recompile between big steps: masks become traced data, at
least somewhere. **Nick's scope thoughts.** Find a clean way that does not re-architect the uniform layer;
if one exists, Part 2 is the time. Could be limited to the operations fitting needs. The backend sampling
functions look easy (they mask only on input and output), so Newton-CG's inner CG loop could be jitted on
traced masks and not recompile on rank change. Retraction and orthogonalization are less clear.
**Existing pieces.** `backend/linalg.py::pad_safe_svd` accepts traced masks (one compile for all patterns,
`tests/test_dispatch.py::test_jit_pad_safe_svd`); `PACKING_PLAN.md` ~line 403 notes masking by `where`
"would work with traced masks". Current plans keep recompiling on purpose (`PART1_PLAN.md` ~2451,
`TARGET_DECISIONS.md` ~2826). **When to grow the padded size.** Nick: a fixed chunk schedule is the wrong
shape; compile cost is roughly constant while op cost grows with rank, so recompile more often at high
ranks (`R = 20, 30, 35, 37, 39, 40, 41, ...`), eventually at every rank change; look at ski rental, measure
compile and op times, decide adaptively. Claude's first analysis (unchecked): offline it is lot sizing
(Wagner-Whitin); the continuous approximation gives an EOQ square-root rule `D*(r) = sqrt(2K / (m c'(r)))`
(chunks shrink like `r^-1/2` for quadratic work, `1/r` for cubic); online rule: keep time wasted on padding
about equal to time spent compiling; at the end of a run, recompile at the tight size once accumulated waste
equals one compile (2-competitive). Caveats: `c(R)` may be flat on GPU at small sizes; waste needs a model of
`c`; a persistent compile cache favours a fixed lattice of sizes; memory caps; three padded sizes
(`N, n, r`); prefer a user-settable schedule with a model-based default over a hidden controller. **If done,
update** `numpy_jax.md` ("What recompiles", "Uniform objects under jit", whose printed trace counts will
fail the guard) and the sentences in `ragged_uniform.md`, `ranks.md`, `rounding.md`. Scheduled: **raise when
planning Part 2**.

### 5.5 Owed by milestone (`README.md` lines 28-68) and the wiring plan

**Any time (now possible, since the merge):** run the guard in CI (at least one leg with jax, scipy and
optax); link the landing page from `docs/index.rst` and the contributor page from
`docs/contributor_guide.rst`, drop the `orphan` marks; consider a README list.
**After Part 1, before the matcher arc:** fix the promoted set (5.1), then update the pages whose guard
fails (5.6); adopt the contractions draft (with unusual group lengths); write pages 11, 12, 13, 14, 16; add
per-mode vector packing to `ragged_uniform.md`.
**At P17** (`NOTE_for_refactor_handoff.md` line 12): the pages avoid sampling and fitting on purpose; the
pages that wait for the new sampling API start here. **At/after P19** (documentation slice): re-run the
guard and the `-W` build, since the pages link into `docs/*.md` by section anchor (`wiring/README.md`
step 9); fix glossary "jet" (28).
**When planning Part 2:** raise the traced-masks idea. **After Part 2:** items 10/17/28 together; 25, 26,
27, 29; fitting on `shared_factors.md`; the rest of `LIBRARY_FINDINGS.md` (maybe Part 3).
**Grasedyck-Kramer revisit:** singular-value weights back into `weights.md`; the reciprocal-guard question.
**End of the refactor:** item 32.

Wiring plan (`wiring/README.md`), steps and state:
1. `docs/index.rst` main toctree: insert `howdoi/index` third (after `user_guide`); optional
   `html_theme_options = {'header_links_before_dropdown': 8}` in `docs/conf.py` (not test-built). **Not done.**
2. Remove `orphan: true` front matter from `docs/howdoi/index.md` and `docs/contributor/howdoi_pages.md`.
   **Not done** (both still orphan).
3. `docs/contributor_guide.rst`: add `contributor/howdoi_pages` after `contributor/doctest_style`. **Not done.**
4. Short sidebar names in the landing page's toctree. **Done 12-05.**
5. Group the landing page in five sections. **Done 12-05, approved by Nick.**
6. A "How do I ...?" teaser of six questions in `docs/index.rst` before installation. **Not done.**
7. A "How do I ...?" section in project `README.md` with absolute URLs (it is the PyPI description), and a
   link in its "Documentation" list. Order: only after the pages are on `main` and deployed. **Not done.**
8. Copy `wiring/test_howdoi.py` to `tests/test_howdoi.py` (one test per page plus a stray-program test);
   add a step to the CI examples job running `check_howdoi.py` (that job has scipy and optax; the test legs
   do not). About 3-4 minutes on one core. **Not done.**
9. Housekeeping at the merge: remove untracked copies (**moot, merged**); update `CLAUDE.md` (routing rule:
   task pages in `docs/howdoi/`, guard, contributor page; testing section: the guard) (**not done**: no
   mention in `CLAUDE.md`); re-run guard and `-W` after P19.

Also owed: the four pointers of `wiring/NOTE_for_refactor_handoff.md` were never added to
`dev/HANDOFF.md` (grep finds no "howdoi" there).

### 5.6 "To undo on the pages" (stopgaps)

When A and B are fixed, the guard fails at each of these, which is the prompt (`LIBRARY_FINDINGS.md` lines
25-33):
- `docs/howdoi/arithmetic.md`, "Uniform supercores": remove the passage "Squash a sum before taking its norm
  or an inner product" and its code block, and ", then squash" in the Sum row of the top table (Nick: a
  stopgap).
- `docs/howdoi/checking.md`: the passages showing `to_ut3().norm()` returning zero and `ut3_norm` wrong on
  unsquashed input, and their squash-first advice.

Not on that list but carrying the same workaround (add them): `docs/howdoi/marginals.md` (table row "Any of
these for a tangent vector", the `squash_tails` inner-product blocks in "Tangent vectors" and "Uniform
supercores", added by the consistency pass, A-C3) and `docs/howdoi/reproducible.md` (the squashed spelling
for comparing uniform tangents, item A). More generally every finding marked "(on a page)" in
`LIBRARY_FINDINGS.md` (the "Page" column of 5.1) will need its page updated when fixed.

### 5.7 Smaller leftovers

- **Re-run the guard on `graded-messages` now.** The last run (02:19 12-05) predates K7 and the 12-05
  pieces: `8cea63d9` changed uniform `corewise_equal` to compare real slots only and `allclose` under `nan`
  padding; `ba58cc4a` changed `T3Frame`/`T3Variations`/`UT3Variations.allclose` defaults; `d8bc281f` made
  `UNIFORM_COREWISE.project` return the given frame object and zero padding in `retract`/`to_ut3`;
  `402ee628`/`6ade2284` changed uniform `randn` padding. Any page printing these may now fail. Unknown.
- Consistency critique CONSIDER items not applied: 5 (marginals: link "why" to `checking.md`), 6 (marginals
  cell wording), 7 (shorter `frames_equal` sentence), 8 (long See also lists; duplicate notes on
  `arithmetic.md` 833/837), 9 (index names differ: "Create, read and save" vs toctree "Create, read, save";
  "Marginals and integrals" vs "Sums and marginals"), 10 (`tangent_vectors.md` 842 "the supercores'
  shapes" unclear). Checked 9 and 5: still as before.
- Consistency pass items not applied "by ruling": A-T1 (`n`, `r` mean padded sizes on some pages and rank
  values on others), A-T4 (TT bond vs TT edge), A-D1 to A-D4 (duplicated tables/demos), A-B5 on
  `outside_tools.md` and `tangent_vectors.md` (they promise a `jax.grad` page that does not exist).
- `weights/critique_r4.md` CONSIDERs: cut ", and weights built from singular values" from the See also
  entry; two stale lines in `weights/writer_notes.md` "Left out" (still stale).
- `marginals.md` uses `ut3_full_sum` from a sampling module; recheck after the refactor.
- Delete the remote `origin/howdoi-docs` branch (cleanup; Nick's call).

### 5.8 Sentences in `dev/howdoi/` made untrue by the merge

| File:line | Sentence | Now |
|---|---|---|
| `README.md:3-4` | "They live on the branch `howdoi-docs` (off `main`; new files only)." | On `graded-messages` (`8530f679`); local branch deleted, `origin/howdoi-docs` remains |
| `README.md:23-25` | "Every page passes against the released library and the refactor head ..." | True only of the head as of 02:19 12-05; not re-run since (5.7) |
| `README.md:30` | "Any time the refactor allows edits outside `docs/howdoi/`:" | The condition was the separate session's scope; the wiring is simply owed now |
| `README.md:37-38` | "When `howdoi-docs` is merged into a branch whose working tree holds these files untracked, remove the untracked copies first." | Done / moot |
| `README.md:70-76` | Section "How to commit while the refactor session is active in this checkout" (separate-index recipe onto `howdoi-docs`) | Obsolete: commit on `graded-messages` |
| `PAGE_IDEAS.md:27` | "committed to `howdoi-docs`." | History; now also on `graded-messages` |
| `PAGE_IDEAS.md:77-79` | "Wiring owed once the refactor allows edits outside `docs/howdoi/`" | Owed now |
| `wiring/README.md:3-4` | "A plan, not applied: every step edits a file that the documentation session may not touch while the refactor is in flight." | Reason moot; still not applied |
| `wiring/README.md:85-86` | "This file is ours, so it can be done at any time; ..." | "Ours" (the separate session) no longer applies |
| `wiring/README.md:199-204` | "The documentation session's files sit untracked in the refactor's working tree. Before merging `howdoi-docs` ... remove the untracked copies ..." | Done / moot |
| `wiring/NOTE_for_refactor_handoff.md:3` | "The documentation session cannot edit `dev/HANDOFF.md`." | No longer true |
| `wiring/NOTE_for_refactor_handoff.md:5-7` | "... in `dev/howdoi/LIBRARY_FINDINGS.md`, on the branch `howdoi-docs`." | On `graded-messages` |
| `wiring/NOTE_for_refactor_handoff.md:12-13` | "twenty "How do I ...?" pages exist on `howdoi-docs` (`docs/howdoi/`)" | On `graded-messages` |
| `wiring/NOTE_for_refactor_handoff.md:16-18` | "`docs/howdoi/`, ... and `dev/howdoi/` are untracked files of the documentation session in this checkout. A `-W` Sphinx build of the working tree includes them; build from a copy of the commit to exclude them." | Tracked now; every build includes them (they pass `-W` via `orphan`) |
| `LIBRARY_FINDINGS.md:10` | "the refactor head (`k5-wip`, 2026-12-04)" | Still true as history; `k5-wip` is slated for deletion (label goes stale) |
| `reviews/consistency_critique.md:3-4` | "between the branch `howdoi-docs` and the working tree" | Record; fine as history |

Not merge-related but stale: `PAGE_IDEAS.md:65-66` ("Look into them after Part 2 ...") contradicts the
promotion of the silent wrong answers to after Part 1; `PAGE_IDEAS.md:141` (31 undecided) though the page
exists.

---

## 6. Story material

- **Pace.** Twenty pages (15,143 lines), 145 generated programs and ~125 library findings in about 18 hours
  (12-04 morning to 02:19 on 12-05), five commits, then merged 21 hours later. By my count about 43
  agents: 3 surveys, 2 validation runs, 16 writer/critic pairs (32), 2 scouts, 1 claim checker, 3 for the
  consistency pass (no count is recorded).
- **Turning point: documentation as a bug hunt.** Writing "check a result" made the writer test the
  uniform norm on a uniform tangent: `norm()` returned 0 on the released 2026.5.0 (A), and `ut3_norm` was
  wrong on `ut3_add` output (B). Reproduced three times. Nick then moved silent wrong answers ahead of the
  matcher arc. By the end, 20 promoted findings (16 silent wrong answers, 4 high-priority); on 12-05 I re-ran 13 of them
  on the current branch and all 13 still reproduce.
- **The first lesson, encoded.** The rounding page's first draft repeated a false sentence from
  `docs/t3svd_minimal_ranks.md` (12a). The contributor page now says "Do not trust a docstring, an existing
  docs page, or your own expectation without running it."
- **The jit scout** found a page claiming that padding keeps jit from recompiling, the opposite of the
  truth. Nick's reaction became the traced-masks idea and its ski-rental analysis.
- **The mirrored gauge.** `reverse()` gave a vector that `is_gauged()` rejects yet whose inner products
  are right; the scout explained it (mirror-image gauge conditions, a centre-k family) and Nick confirmed.
- **Knowing what not to document.** Two rulings cut material the critics had shown to be wrong or
  unsettled: slab compression ("a little much for a documentation page ... more like a new feature",
  Nick, 12-04) and singular-value weights (an area Nick "has not thought through"). Hence "No new
  algorithms".
- **Guide stays short.** Nick on the contributor page after two validation runs: at the right balance;
  more would "reduce variance at the cost of bias" (reported). "Fitting is a big reason to do the sharing"
  (Nick, 12-04).
- **Plumbing.** To avoid disturbing the refactor running in the same checkout, the arc committed through a
  separate git index onto its own branch.

---

## 7. Doubts

- **Schedule contradiction.** `PAGE_IDEAS.md` lines 65-66 and commit `f3192798` put all findings after Part
  2; `LIBRARY_FINDINGS.md` lines 3-7, `README.md` and the handoff note promote some to after Part 1. The
  latter is later and is the ruling; the former is stale.
- **Contractions draft timing.** `PAGE_IDEAS.md` item 15: "held ... until the refactor's P17 slice";
  `README.md` and the ruling (line 57): "after Part 1". Also the draft uses `jet_contract`, `GroupLengths`,
  `affine_jet`, `over_orders` and `x.apply(..., order=)` as of 12-04; whether these survived K5-K7 is
  unknown.
- **Who decided the scope rules** (no sampling, fitting, jets, packing, `jax.grad`): writers cite
  `SESSION.md`, which is not in the repository. Likely the orchestrator's brief, possibly from Nick.
- **Who ruled** the consistency-pass items not applied (A-T1, A-T4, A-D1 to A-D4, most of A-B5): not
  recorded.
- **Promotion boundary.** Which silent behaviours count as library wrong answers was decided by the
  orchestrator (items 46, 72, 86, 87, 95, 102, 103, 115 excluded). 103 (uniform twin silently averaging
  slices of different widths) and 115 (a constructor silently combining a frame with variations from
  another frame) are arguable. Item C is a false negative (correct results rejected), not a wrong value,
  yet it is promoted.
- **Item 17** is half-withdrawn, and the consistency pass (A-C4) found the backend can build uniform
  corewise variations; whether anything of 17 remains is unclear.
- **Items 58 and 80** were seen by one agent only and never re-run.
- **Pages after the 12-05 fixes**: unknown whether they still pass (5.7). `allclose_fix/NOTES.md` checked
  only that the howdoi scripts' `frame.allclose` calls are unaffected.
- **`docs/howdoi/index.md` line 2 and `docs/contributor/howdoi_pages.md` line 2** still carry `orphan`;
  intentional until wiring.
- **Local branch `howdoi-docs` vanished during the survey** (my first `git log howdoi-docs` worked; minutes
  later `git rev-parse howdoi-docs` failed). Presumably deleted after the merge by the orchestrator.
- **`CLAUDE.md` and `dev/HANDOFF.md`** have no mention of the pages, the guard or the findings; the
  project's "Current state" does not tell a new session that the promoted findings are owed after Part 1
  (only the user's memory file `howdoi-docs-project.md` does).
