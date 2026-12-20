# 01 · Overview of the refactor

_**Names:** written before the redesign of frames, tangents and geometries (built 2026-12-12 to 12-14). Where this page says "variations", `frame_variations_format`, `uniform_manifold`, `shared_geometry`, `T3Variations`, "carriers" or `project` on a geometry, read it through `../names_after_the_redesign.md`._

## Purpose

Since the release of 2026.5.0 (2026-11-15), the sampling layer of T3Toolbox has been rebuilt on the branch
`graded-messages`, and several further pieces of work grew around that rebuild. The working notes reached about
2,500 files, and nobody, the maintainer included, could hold the whole in mind any more. This document is the map:
in about ten minutes it says why the work exists, what its parts are and how they depend on each other, what is
done, what is left, and where to read more. The other documents of this set are the territory.

## What this covers

The motivation and ground rules; every arc (a run of related slices) with its dates, size and status; a timeline;
the state of the branch; the remaining work in one screen; an honest account of what went well and badly; a reading
order. It does not hold the design (`03_DESIGN_sampling.md`, `04_DESIGN_data_space_and_packing.md`), the
slice-by-slice record (`05_BUILT_part1.md`, `06_BUILT_packing_and_after.md`), or the full lists of open items
(`07_REMAINING_PART1.md`, `08_ROADMAP.md`, `09_DECISIONS.md`).

## Connected documents

- Read first: `README.md` (the entry point of this folder), then this document.
- Keep `02_GLOSSARY.md` at hand for any term or letter.
- After this: `09_DECISIONS.md` Part A (questions waiting for the maintainer), `07_REMAINING_PART1.md`,
  `08_ROADMAP.md`, `10_PROCESS.md`. Section 7 below gives the reading orders.
- The narrative history, with the maintainer's words: `dev/refactor/story/index.html`.

**Status:** 2026-12-05. Facts checked against commit `8530f679` on the branch `graded-messages`.

---

## 1. Why

**The library.** T3Toolbox is a pure-Python (NumPy, optional JAX) library for Tucker tensor trains (T3): a Tucker
decomposition whose central core is a tensor train. It has a *ragged* layer (tuples of differently shaped arrays)
and a *uniform* layer (the same objects padded into single arrays with boolean masks, so that jax can vectorize).

**What was wrong in 2026.5.0.** The *sampling operations* evaluate a T3 without forming the dense tensor:
`entries` (against one-hot vectors, a number), `apply` (against one vector per mode, a number) and `probe` (against
vectors on all modes but one, giving a vector per mode). Each came plain, with derivatives along a direction, as a
tangent (Jacobian) form, and as transposes. In 2026.5.0 they were computed by scattered hand-written kernels:

- 188 `contract` calls with 117 distinct subscript strings in four modules (a reviewer counted 194 by syntax tree);
- 166 public backend names in six sampling modules, 51 frontend sampling methods, and 6 ragged plus 6 uniform
  `SamplingKind` classes;
- about thirty names for intermediate quantities, used inconsistently (the same quantity under two names, one name
  for two quantities, Greek letters that swapped sides, index conventions that disagreed between bonds);
- duplicated machinery (per sample type, per jet, ragged and uniform twins), with performance choices such as
  chunking fixed inside individual kernels.

In a design conversation on 2026-11-13/14, Claude read the kernels and found that every one of them is one of seven
contraction rules on a tree-shaped network, evaluated at one of four *grades* (what has been inserted into the
network: nothing, a tangent direction, a residual, or both). A *message* is the contraction of everything on one
side of an edge of that network, hence "graded messages". The proposal: write the rules once and derive everything
else from them.

**The original intent.** Unify the sampling operations around one engine, and create hooks for systematic
performance tuning (the maintainer wanted "a framework that gives users control over performance options"). The
maintainer accepted the approach as right before it started.

**The ground rules, in the maintainer's words.**

- 2026-11-14, 22:19, after an evening of fast decisions: "I feel like we are cutting corners here for expediency.
  Let's slow things down and plan everything right."
- 2026-11-15, 02:32 (firm): "We are relying on preserving old behavior as a crutch, instead of doing the hard work of
  deciding what stays and what goes from first principles reasoning. This is a major and breaking change with a
  wide blast radius, there is no way around that, we must embrace it." And: "We are focusing too much on the
  sequencing of phases of the refactor (how we will get it done), before we have fully decided on the target (what
  we want to do)."
- 2026-11-15 (firm): "future commits will be on a branch. The reason for using a branch is the fact that this
  refactor will be major and severely breaking."
- 2026-11-19, in the agents' brief: "think from first principles about what we are trying to do here, and use
  judgement rather than blindly following rules. Please go slow and do things right rather than cutting corners for
  expediency."
- No release until Part 1 and Part 2 are both done: recorded 2026-11-16 (decision log entry 95, "No release of Part
  1 alone"); his exact words and its firmness are not recorded, but it has been applied throughout.

**The split into two parts** (2026-11-16, asked for by the maintainer, his mind "running out of metaphorical
context"). *Part 1* is what is computed: the variables, names, conventions, and how the layers talk, carried out the
way the library does it today. *Part 2* is how it is carried out: the execution plan and every performance option;
it changes no number.

**Arcs added along the way, and why.**

- **The jets (P4a to P4d, 2026-11-17).** The design had already replaced derivatives by Taylor coefficients
  everywhere (2026-11-15: "Taylor coefficient is better. It should replace the derivatives"). On 2026-11-17 the
  maintainer proposed jets in several variables and wanted the public interface generalized at once, since this
  release is the time to break things (paraphrased). Result: one *jet group* of any number of axes; the order is a
  tuple.
- **The data metric (M0 to M5, 2026-11-21).** Asking why `t3_probe_corewise_hessian` took no weights, he said
  "almost all fits will involve data-space weights of some kind, so weighting should be first-class" and that a
  silent conversion of a data-space co-vector to a vector without the option of weights "should be viewed as a kind
  of type error". Also: "This refactor is the easiest time to reorganize sampling functions. Let's get it right now
  instead of having to break things again if we do it later." Result: a typed data space with a data metric, and
  the transposes' argument renamed `c`.
- **Packing (K0 to K7, 2026-11-23 to 12-05).** A scouting session asked whether uniform sampling functions should
  accept ragged per-mode vectors and convert them silently, a question decided three different ways since June
  2026, whose current answer hid a silent wrong answer (a vector of the wrong width was zero-padded). His rulings
  (2026-11-24): one form per layer, no guessing, and three library-wide principles (a width that differs from the
  mode size is the user's error, not a request to pad; "liberal in, canonical out"; one mathematical operation per
  function, one return type).
- **The "How do I ...?" pages (2026-12-04/05).** Task-oriented user documentation, written in a separate session
  while the packing arc ran. Writing them turned into a bug hunt: about 125 library behaviours were recorded, 20 of
  them promoted for fixing (16 silent wrong answers).
- **The matcher plan (2026-12-03).** A planning-only investigation, at the maintainer's request, of one tool that
  checks arguments against the shape patterns the signature comments already state. Hand-written structural checks
  are about 19% of the lines of function bodies and a main source of bloated functions; the matcher is meant to
  replace them.

## 2. The arcs

Library sizes are lines inserted / deleted in `t3toolbox/` (from the commit map in survey 27). Test counts are
"passed" in the full suite.

| Arc | Purpose | Slices | Dates | Status | Size | Described in |
|---|---|---|---|---|---|---|
| Design phase | Decide the target from first principles before any code | none (proposal, two reviews, the target decisions in `dev/archive/graded_messages_2026-12-05/TARGET_DECISIONS.md`, the Part 1 plan) | 11-13 to 11-16 | done | no library code; 122 decision-log entries, 57 target rows (the 7 left open went to Part 2) | `03_DESIGN_sampling.md`, `09_DECISIONS.md` |
| Part 1, P0 to P16 | One engine computes every sampling quantity; the fitting layer rebuilt on an *oracle* (the objective object the optimizers query) | P0 to P16 (P9, P12, P13 split a/b; P14b) | 11-16 to 11-21 | done | +14,018 / -4,749; tests 1,407 to 1,897 (jets included) | `05_BUILT_part1.md` |
| Part 1, rest | Old forms removed, consumer port, documentation | P17, P18, P19 (P20 done early as K0) | not started | planned | — | `07_REMAINING_PART1.md` |
| Jets | One jet group of any number of axes | P4a to P4d | 11-17 to 11-19 | done | +1,899 / -1,379; tests 1,632 to 1,662 | `05_BUILT_part1.md` |
| Data metric | Weights, duality and typing of the data space | M0 to M5 | 11-21 to 11-23 | done | +2,858 / -1,961; tests 1,897 to 1,979 | `05_BUILT_part1.md`, `04_DESIGN_data_space_and_packing.md` |
| Packing | How ragged and packed forms cross between the layers; two residual weights | K0 to K7 (K0 = the old P20, deleting the old kernels) | 11-23 to 12-05 | done | +7,642 / -11,129 (K0 alone -7,194); tests 1,979 to 2,073 (1,882 after K0) | `06_BUILT_packing_and_after.md` |
| Small pieces and zeroing guidance | Padding fixes ordered one at a time; a contributor page on when to zero padding | seven pieces | 12-05 | done | +323 / -202; tests 2,073 to 2,097 | `06_BUILT_packing_and_after.md` |
| "How do I ...?" pages | Task-oriented user pages | three waves, 20 pages | 12-04 to 12-05 | written and signed off; not wired into the docs or CI | 15,143 lines, 145 generated programs, no library code | `06_BUILT_packing_and_after.md` |
| Matcher plan | Plan a shape-pattern matcher replacing hand-written checks | five rounds of rulings | 12-03 | plan done; arc not started | `dev/validator/`, no library code | `06_BUILT_packing_and_after.md` |
| `from_t3` slice | Refuse padded sizes below a rank instead of silently truncating | one | 12-07 | built | small: one check function, six converters | `07_REMAINING_PART1.md` |
| Seed route for `c` | Let a transpose's argument `c` enter the engine as its seed, not in a slot of the dual type | one | — | planned (before P17) | 18 wrappers | `07_REMAINING_PART1.md` |
| Bug fixes after Part 1 | The silent wrong answers and high-priority findings from the how-do-I pages | not planned | — | planned | 20 findings | `08_ROADMAP.md` |
| Matcher arc | Build the matcher; starts with the `typ.Any` audit | V0 onward | — | planned | — | `08_ROADMAP.md` |
| Part 2 | Performance: execution plans and policies, defaults, tuning; the traced-masks idea (no recompile when uniform ranks change) | not planned | — | planned | — | `08_ROADMAP.md` |
| Part 3 | The backlog, possibly taken as a part before release | — | — | possible | — | `08_ROADMAP.md` |
| Simplification pass | Clean up the drift of the long arcs (bloated functions, repeated text, stale documents) | — | — | planned | — | `08_ROADMAP.md`, `10_PROCESS.md` |
| Full review | A whole-library review before release, as before 2026.2.0 | — | — | planned | — | `08_ROADMAP.md` |
| Release | Merge into `main`, release gates, tag | — | — | planned | — | `08_ROADMAP.md`, `10_PROCESS.md` |

**How they depend on each other.** Part 1 came first and the other arcs were inserted into it: the jets after P4,
the data metric after P16, packing after M5 (absorbing P20 as K0). The order of what is left was set by the
maintainer step by step; the part after Part 2 is less fixed.

```
design ─> P0..P4 ─> [jets P4a-P4d] ─> P5..P16 ─> [data metric M0-M5] ─> [packing K0-K7] ─> small pieces (12-05)
                                                                                    │
  side arcs (separate sessions, merged 12-05): how-do-I pages ──> bug-fix list, traced-masks idea
                                               matcher plan ────> seed route, P19 notes, typ.Any audit
                                                                                    │
  next:  process questions ─> from_t3 + seed route (either order) ─> P17 ─> P18 ─> P19
         ─> bug fixes ─> matcher arc ─> Part 2 ─> Part 3 (if made) ─> simplification ─> full review ─> release
```

P18 needs P17 (it ports the consumer after the old call form is gone); Part 2's benchmark against 2026.5.0 needs
P18. "Bug fixes after Part 1, before the matcher arc" is the maintainer's order (2026-12-04); the matcher arc
"between Part 1 and Part 2" is his ruling (2026-12-03). Where the simplification pass falls is not fixed. The
simplification pass and the complete review of code and documentation before release were named by the maintainer in
his request for this consolidation (2026-12-05); no earlier note plans either in detail.

## 3. The timeline

Times are US Central. Pauses in bold were ordered by the maintainer.

| Date | What happened |
|---|---|
| 11-13/14 | Design conversation (cloud session): the proposal, a prototype reproducing 34 library outputs, then a performance framework on top. Two reviewer agents: the algebra is sound, "the weak part is the layer added last". Ten groups of decisions in one evening. **Pause** 22:19: "cutting corners here for expediency". |
| 11-15 | 02:32 the diagnosis (ground rules above); `TARGET_DECISIONS.md` begun. 2026.5.0 released and tagged. Notes moved into the repository; work moves to the branch. Notation "four letters and a basis" fixed 23:23. |
| 11-16 | Notation carried through the notes by agents. 16:45 split into Part 1 and Part 2. Part 1 plan written and reviewed in four rounds, approved 21:16. Commits re-authored to the maintainer. P0 (baseline: 1,407 tests). |
| 11-17 | P1 to P4. **Planned pause after P4**, used to generalize the jets: the jet-group plan (P4a to P4d) written and agreed. **Pause of "a couple days"** for his review and his token budget. |
| 11-19 | Work moves to the maintainer's laptop (Claude Code). Draft PR #26 opened: first CI on the branch, which found the floor leg hanging (fixed in P4b). P4a to P4d. **Planned pause** after P4d. |
| 11-20 | Engine slices P5 to P9b overnight. **Pause** mid-P10 (he needed the laptop for a meeting). P10, P11. **Planned pause** after P11 ("the additive phase is closed"); plan updated for the corewise surface. P12a. |
| 11-21 | P12b to P15. **Planned pause** after P15 (names settled; the Part 1 slowdown measured). P14b, P16 (the fitting layer moved onto the oracle). **Pause** after P16, to make data-space weights first-class: sampling audit, data-metric plan drafted. |
| 11-22 | Data-metric plan signed off by its reviewer and completed by his answers to twelve questions. M0, M1. He asks to continue through M without stopping. |
| 11-23 | M2 to M5. **Stop** after M5, for him to review the arc's decisions. Packing scouting session begins. |
| 11-24 | Packing decisions recorded (principles G1 to G3). Process rule: additions to the library go through proposal, critic, implementation, review, gates. |
| 11-25 | Packing plan signed off. K0 deletes the old kernels. K1 begins. |
| 11-26 to 11-30 | K1 stopped at the maintainer's session limit (11-26, 03:00); no work until 11-30, 23:48. |
| 12-01 | K1 (the two weights), K2 (`backend/packing.py`). |
| 12-02 | K3. The adam investigation: `adam` on a manifold differed from 2026.5.0 by about 1e-3 because the release itself is that sensitive to rounding; not a bug. **Pause** 09:45 to 22:44 during K4's design (he needed his machine). |
| 12-03 | K4. Matcher plan (separate session). |
| 12-04 | K5, K6. How-do-I pages (separate session, to 02:19 on 12-05). |
| 12-05 | K7, redesigned at his word (a plan to wrap the library in every test run withdrawn as out of proportion). **Pause** after K7 at his word (reason not recorded). Then small pieces one at a time; the process discussion begins; zeroing guidance written and validated once; a library survey against it, and two fixes from that survey. Session closed 22:52 ("I will do the cleanup in another session"). 23:13 the how-do-I and matcher branches merged. This reorganization begins. |

The full record is in `05_BUILT_part1.md` and `06_BUILT_packing_and_after.md`; the slice log itself moves to
`dev/archive/graded_messages_2026-12-05/implementation/LOG.md`.

## 4. Where the library stands now

**The sampling layer.** One engine, `backend/sampling_variables.sampling_variables`, computes every sampling
quantity (the *sampling variables*: the messages of every grade, the outputs, the tangent products and transposes,
the second-order term of the exact Hessian) from one declared graph, computing each once and only what is asked;
callers may hand back held values (`HeldVariables`). It serves all three kinds, both call types (a manifold frame
plus variations, or a point's raw cores), both layers, and any jet shape (the entries kind has no jets), through
`jet_contract` and `GroupLengths` in `backend/contractions.py`. Each public sampling function is a thin typed
wrapper around it.
A dense, slow reference defines every variable independently (`backend/sampling_definitions.py`) for tests and
users. Jets are Taylor coefficients (`backend/jets.py`: `affine_jet`, per-kind data metrics, conversions to and from
derivatives). Fitting goes through `LeastSquaresOracle` and `LeastSquaresBatch`, with two residual weights,
`block_weight` and `full_weight`. The ragged layer takes tuples of arrays; the uniform layer takes packed objects
only (`PackedVectors` on the frontend) and masks padding by selection, so the padding of data may hold anything.
The old kernels are gone (slice K0 deleted 315 names; the module `backend/sampling_derivatives.py` alone held 57).

**The size of the change** against 2026.5.0 (to `ae7db51d`; the two merges after it touch no library code):

| | 2026.5.0 | now |
|---|---|---|
| Library | 55 modules, 45,935 lines | 60 modules, 53,276 lines (6 added, 1 deleted; +18,914 / -11,573) |
| Tests | 55 files, 39,360 lines | 87 files, 61,580 lines |
| Suite | 1,407 passed, 49,058 subtests | 2,097 passed, 7 skipped, 1 expected failure, 96,330 subtests |
| `dev/` | — | +1,589 files, +252,390 lines (before the merges added 185 more) |

The one expected failure marks the contraction order inside a step, deferred to Part 2.

**What still describes the old interface.** The pages, examples and README were edited only enough to stay green;
none was rewritten. 148 references to removed names remain in the top-level docs and README, 53 in the contributor
guide, 27 in the examples. The old optimizer call form (`newton_cg(geometry, 'apply', ww, b, x0)`) still works only
through a translation in `t3toolbox/optimizers.py` (`_translates`), which P17 deletes. `CHANGELOG.md` and
`docs/release_notes.md` are untouched although released behaviour has changed in many places. `CLAUDE.md`'s "Current
state" still says the packing arc is not built and P17 is next. All of this is P19's work.

**Two known costs.** Part 1 is slower than 2026.5.0 on small problems (one example went from 5.8 s to about 11 s);
the measured cause is the contraction order inside a step on numpy, and a benchmark found that with the cheapest
pair contracted first the engine is 2 to 3 times faster than the old kernels at scale (numpy; jax not measured).
And there is no sample chunking until Part 2 rebuilds it, so the 2026.5.0 memory control for large sample counts
has no replacement on the branch.

**CI.** Green on both test legs (oldest supported and current stacks) and on the docs build at `ae7db51d`
(2026-12-05, 22:52). CI has not run on the two merge commits. The how-do-I pages are marked orphan and are not in
the toctree or in CI.

**Git** (checked 2026-12-05). All work is on one branch, `graded-messages`; `main` has not moved since the release
(`c96b19db`). The side branches on which large slices were built in parts are kept as local tags `archive/<name>`
(15 tags, including `p16-wip` and `m2-wip`, which were never pushed as branches). When checked, the tags were not
yet on `origin`, the side branches still were, and the two merges were local only (`origin/graded-messages` is at
`ae7db51d`). The draft pull request #26 into `main` exists only to run CI and is not to be merged before Parts 1
and 2 are done.

## 5. What is left, in one screen

**Remaining Part 1** (in order; full descriptions and checklist in `07_REMAINING_PART1.md`):

1. **`from_t3`** (built 2026-12-07): `UniformTuckerTensorTrain.from_t3` silently truncated when a padded size was
   below a rank; it and the other converters to uniform now raise, and point to `resize` or `t3svd`.
2. **The seed route for `c`**: 18 backend transpose wrappers hold `c` (type `Y`, the predual of the data space) in
   the engine's `Jp` or `r` slot (type `Y*`); give the engine a seed entry. No released result is wrong.
3. **P17**: move every old-form optimizer call (examples, pages, README) to `(geometry, oracle, batch, x0)`; delete
   the translation; add the bridge to external optimizers (`point_value_and_gradient`, not yet written).
4. **P18**: a dry port of T3Polynomial, the main consumer: a script running its main fit through the new interface
   without changing it.
5. **P19**: documentation: CHANGELOG and upgrade notes, page rewrites, a page on the sampling variables,
   `api_reference.rst`, `CLAUDE.md`, and the resolution of `dev/OPEN_QUESTION_extension_surface.md`.
6. A check-in with the maintainer on `t3_corewise_frame` / `ut3_corewise_frame`, left over from the old P20 and now
   without a slot.

**After Part 1** (`08_ROADMAP.md`): the bug fixes from the how-do-I findings (the two worst, both in 2026.5.0:
`UT3Tangent.to_ut3().norm()` returns 0, and `ut3_norm` is wrong on unsquashed `ut3_add` output); the matcher arc,
beginning with an audit of the `typ.Any` annotations; Part 2 (execution plans, chunking, contraction order,
defaults, sharding, a benchmark against 2026.5.0 on CPU and GPU, the traced-masks idea); a possible Part 3 from the
backlog; the simplification pass; the full review; the release.

**Open questions that block or shape the next steps** (`09_DECISIONS.md` Part A). First, the process: how much
process a change gets and who decides, and how the maintainer's answers are recorded so that tentative ones stay
revisable; the last session put this before any remaining Part 1 slice. Second, two decisions of the sampling audit,
pending since 2026-11-22 and advised before P17: whether corewise sampling belongs to a point's methods or to the
`COREWISE` geometry's tangent operations, and the names (among them whether the corewise second-order transposes
keep the name "Hessian"); P19 and the `t3_corewise_frame` check-in depend on them. (A third, the masking mechanism,
was answered on 2026-12-06: the padding is don't-care junk and there is no rule on how it is masked.)
Beyond these, `09_DECISIONS.md` lists recorded "decisions" that were tentative, made by agents, or in conflict with
a stated principle, to be revisited.

## 6. What went well and what did not

**Well.** A great deal was built and verified. One engine replaced the scattered kernels (K0 deleted about 11,400
lines of old kernels and their tests); every variable has an independent dense definition to test against; the
suite grew from 1,407 to 2,097 tests; CI has run on both legs since 2026-11-19 and every slice ended green. The
early design work produced a coherent mathematical framework (the maintainer, 2026-11-15: "It's nice to see
everything come together in a coherent mathematical framework"). Released bugs were found and fixed along the
way: a same-frame guard on uniform tangents wrong since 2026.2.0, three `allclose` methods whose documented versions
had been dead code since 2026.2.0, a boolean index read as the integer 1, a ragged input wider than declared
silently truncated, a stack sum leaking padding into real values. The how-do-I pages found about twenty more, still
to fix.

**Badly.** Late in the long arcs the work became over-complicated. The packing arc, which the maintainer expected to
be "a few slices of a few hours each", took a week; K5 to K7 took 12 to 18 hours and 8 to 13 agents each.
Functions bloated (long comments and hand-written checks around one-line operations). A rule such as "junk in, clean
out" was followed past its purpose and nearly applied to a frame a function merely passes along; K7's first design
would have restructured the whole test run to guard against padding drift. Requirements only accumulated, and were
handed to fresh agents without their purpose. Tentative agreements of the maintainer, and choices made by the
orchestrator or agents, were recorded as fixed decisions and followed as law. The notes outgrew anyone's ability to
hold them (`dev/` grew by over 250,000 lines against about 19,000 inserted lines of library code), and reports to
the maintainer used private vocabulary he had to look up. His diagnosis (2026-12-05): "the primary issue results
from trying too hard to satisfy mis-specified constraints". The last day tried a lighter process (one implementer
who looks first, a reviewer only where judged useful); asked for "the smallest change", it produced three- and
thirty-line fixes where the old process would have produced a design note.

Full account, lessons and the open process questions: `10_PROCESS.md`. The story, with quotations:
`dev/refactor/story/index.html`.

## 7. How to read the rest

**For the maintainer**, returning cold:

1. This document.
2. `09_DECISIONS.md` Part A: what is waiting for your answer.
3. `10_PROCESS.md`: how the work was run and the process questions, since they come before the next slice.
4. `07_REMAINING_PART1.md`, then `08_ROADMAP.md`.
5. `03_DESIGN_sampling.md` and `04_DESIGN_data_space_and_packing.md` when a decision needs the design.
6. `05_BUILT_part1.md` and `06_BUILT_packing_and_after.md` as reference; the story pages for the narrative.

**For a new agent starting a slice:**

1. `CLAUDE.md` (the first half: what the library is and its conventions), then `README.md` and this document,
   sections 2 and 5.
2. `07_REMAINING_PART1.md`: the description and checklist of your slice.
3. The parts of `03_DESIGN_sampling.md` or `04_DESIGN_data_space_and_packing.md` your slice touches, with
   `02_GLOSSARY.md` at hand.
4. `10_PROCESS.md`: the machine rules (one laptop, one heavy run at a time) and the gate.
5. The entries of `09_DECISIONS.md` that bear on your slice, read with who made each one and how firmly.
