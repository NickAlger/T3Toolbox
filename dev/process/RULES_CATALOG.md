# Catalog: every process and rule a T3Toolbox agent meets

_Written 2026-12-06 by Claude, at Nick's request, as the working list for deciding what to remove. It
describes what exists; nothing has been changed. Sizes are approximate (4 characters per token). This file
covers what is in the repository. The maintainer's personal configuration also reaches every agent on his
machine; that part of the catalog is kept outside the repository._

**How to read it.** The catalog is ordered by how an agent meets a rule, because that decides how much
weight the rule gets: what is loaded automatically reaches every agent whether relevant or not; what sits
behind a pointer reaches only an agent that follows it; what a test enforces reaches an agent as a failure.

**Kinds.** `process` = how work is run (who reviews, what is run, what is written down). `style` = how
code and text are written. `design` = what the library does and why. `fact` = a fact about the machine or
the tools. `talk` = how to work with Nick.

**"My lean"** is a first guess for discussion, not a decision: `keep`, `cut`, `trim` (keep the point,
shorten), `stale` (says something no longer true), `card` (the content belongs on a briefing card).

---

## 1. Loaded automatically into every session

This reaches every agent before it reads anything else.

### 1.1 The repository's `CLAUDE.md` (50 KB, about 12k tokens)

By section. Roughly a third of the file is release history ("Current state").

| Section | What it tells an agent to do | Kind | My lean |
|---|---|---|---|
| What this is | The library is general-purpose; the T4S paper is a reference, not the target | design | keep |
| Where things live | Routing by audience and lifetime (`docs/`, `docs/contributor/`, `dev/`, research repo, personal) | process | keep, trim |
| Handoff ritual | Refresh `dev/HANDOFF.md`, sweep old notes to `dev/archive/`, keep "Current state" accurate; open-question notes are never archived | process | trim to two lines |
| The paper | Notation map; cite arXiv numbering | design | trim |
| Architecture: the razor | What belongs in the backend (the user who bypasses the frontend); two corollaries; parameters are fields | design | card |
| Three representations | "Before touching uniform code, read the design notes": seven pages named (about 60 KB) | process (required reading) | cut the instruction; the uniform card routes instead |
| Batching | "Before touching anything with batch/stack axes, read `batching_and_stacking.md`" (32 KB); the `C`/`W`/`K` blocks | process + design | card; keep the pointer as optional depth |
| Two gotchas | Canonical tuple orderings; `corewise_dot` collapses every axis | design | card |
| Dispatch | Infer numpy/jax from inputs; never thread `use_jax`; masks are always numpy | design | card |
| Code style | "Read `naming_conventions.md` before naming anything new"; signature shape comments; axis-suffix names; `math.prod`; `'...'` einsums; uppercase core names; "do NOT normalize" | style | card |
| House philosophy | Structural problems always raise; numerical preconditions are checked in safe mode only; precondition versus caveat | design | card (short), keep the page |
| Verification and testing | Dense ground truth; verify a property with a script before asserting it; "read `testing_strategy.md` before adding uniform tests"; numpy-only numerics plus `test_dispatch`; doctest conventions | style + process | card |
| Running tests | Full-suite command; the slow tier "REQUIRED release-gate step"; the floor run; which local environment mirrors CI | process + fact | trim; move release steps to one release page |
| Workflow | Incremental slices, propose and confirm; math first; minimal dataclasses; commit per chunk with tests passing; stage only relevant files | process | keep (short already) |
| Workflow: blast radius | After a backend convention change, grep all consumers and "run the full suite" (names four test files) | process | keep the grep; reword the test part to "the consumers' tests" |
| Workflow | "Don't ship a possibly-wrong result with a weak test" | process | keep |
| Current state, first paragraph | "Process rule (Nick, 2026-11-24): additions to the library go through the full review process (proposal, critic, implementation, review, gates)" | process | **cut** (this is the rule your idea removes) |
| Current state, first paragraph | "start at `dev/graded_messages/implementation/K_ORCHESTRATOR_HANDOFF.md`" | process | **stale**: the path is gone; an agent that searches finds the archived K-arc brief and its rules |
| Current state, the rest | Six releases of history, shipped surface, review record | fact | cut from this file; it is in the CHANGELOG and `dev/HANDOFF.md` |
| Open questions / TODO | Deferred items; "No auto-formatter near the nonstandard code style" | process | keep the formatter line; the rest lives in `dev/HANDOFF.md` |

---

## 2. Reached by following a pointer in `dev/`

An agent told "get up to speed on the refactor" follows these. The ten documents of `dev/refactor/` total
750 KB (about 190k tokens); the reading order its README gives a new agent is roughly 50k to 100k tokens.

| Where | What it tells an agent | Kind | My lean |
|---|---|---|---|
| `dev/README.md` | Routing; a slice's notes get their own folder and are archived when it lands | process | keep (short) |
| `dev/HANDOFF.md` | Order of next work; "one heavy run at a time"; "check both CI legs after every push"; stage by name; files to leave alone | process + fact | keep; it is one screen |
| `dev/refactor/README.md` | A reading order for a new agent (five documents before code); decisions carry who and how firmly; "edit, do not append" | process | trim the reading order to "the plan for your task" |
| `dev/refactor/07_REMAINING_PART1.md` (99 KB) | The remaining slices as specification plus checklist; P19's checklist is about 440 lines of carried items, each with a source label | process (a constraint list) | prune with you before P19 runs; most items are small leftovers of the old process |
| `dev/refactor/09_DECISIONS.md` Part C (about 270 lines of tables) | "The decisions in force", twelve topics, labelled by who and how firmly; most are "firmness not recorded" | design + process | keep as reference; do not hand it to agents as rules |
| `dev/refactor/10_PROCESS.md` §5 | The table of about 40 accumulated K-arc rules. Headed "evidence, not a list to follow", but an agent that reads it sees rules | process | keep as history; never on a reading list |
| `dev/refactor/10_PROCESS.md` §8.5 | The seven release gates | process | keep; move to one release page |
| `dev/refactor/10_PROCESS.md` §8.6 | Standing practice: memory (`-n 2`, one heavy job, nothing left running), disk, commits (stage by name; agents never commit, push or switch branches; Nick is the author), other sessions' files, read both CI legs after every push, docs steps on an archive copy, T3Polynomial is read-only | process + fact | card: the memory limit and the git rules are the part worth keeping; the rest was for many agents sharing one tree |
| `dev/refactor/tools/run_gate.sh` | "The gate": suite, three doctest steps, examples, Sphinx, in sequence (about 50 minutes) | process | keep as a tool to call when wanted; not a standing step |
| `dev/validator/DECISIONS.md`, `FOR_THE_REFACTOR.md` | 18 rulings on the matcher; what they ask of the refactor (the seed route, "every public backend function calls the matcher") | design | keep; belongs to that arc's plan |
| `dev/howdoi/README.md` | What is owed at each milestone | process | keep |
| `dev/OPEN_QUESTION_*.md` (two) | Standing questions: do not archive; masking by multiply or select is undecided | design | keep |
| `dev/archive/graded_messages_2026-12-05/implementation/` | `BRIEF.md`, `K_BRIEF.md`, `ORCHESTRATION.md`, the carry-over files: the full K-arc rule set | process | archived already; only reachable through the stale pointer in `CLAUDE.md` |

---

## 3. The contributor pages (`docs/contributor/`, public)

Durable references on how to write code for the library. Mostly knowledge, not process; the rule-bearing
ones are listed. An agent reads them when `CLAUDE.md` or a brief says to.

| Page | Size | What it asks | Kind | My lean |
|---|---|---|---|---|
| `signature_style.md` | 14 KB | One argument per line, aligned shape comments, the micro-grammar; has a "within reason" section | style | keep; card gives the gist and one example |
| `doctest_style.md` | 11 KB | Examples teach; seeded; paste real output; has a "within reason" section | style | keep; card gives three lines |
| `../naming_conventions.md` + `naming_rules.md` | 20 + 2 KB | Prefix grammar, module map, markers that renames must keep, deliberate exceptions | style | keep; card says "check before naming" |
| `testing_strategy.md` | 17 KB | Dense ground truth; exact output masks; garbage-padded inputs; a five-item "checklist for a new uniform op"; "the rule for new uniform code" (a K-arc addition: a case in the junk-coverage test, hostile helpers by default, select never multiply on data); "a quick mutation check" for each structural check | style + process | keep the first three ideas; the K-arc section states as settled a question that is open (multiply or select), and reads as law: trim |
| `padding_zeroing_guidelines.md` | 10 KB | When a function should zero padding it returns: principle, questions, worked cases | design | keep as is (your ruling: it does not grow) |
| `refactoring_methodology.md` | 4.5 KB | A checklist for renames: inventory first, both import forms; never pipe the gate; never edit during a gate; Sphinx `-W` is a gate; one agent per file | process | keep; it is short, earned, and only applies to renames |
| `scan_body_principles.md` | 15 KB | Six principles for `scan`/`map` bodies; has a "within reason" section | design | keep |
| `howdoi_pages.md` | 16 KB | How to write a "How do I" page, with a checklist | style | keep; applies only to those pages |
| `parameters_not_closures.md`, `numerical_contract_catalog.md`, the `uniform_*` pages, the `*_internals.md` pages | 6 to 30 KB each | Design records | design | keep; read on demand |

---

## 4. Enforced by a test or by CI

An agent meets these as a failure. Each is a rule whether or not anything written says so. The older ones
guard real properties; several K-arc ones pin a convention.

| What fails | Where | The rule it enforces | Origin | My lean |
|---|---|---|---|---|
| A `subTest` label that is not a builtin | `tests/conftest.py` | Parallel test runs on the oldest numpy cannot send numpy scalars | P slices (a CI failure) | keep |
| Import-graph tests | `tests/test_import_graph.py` | The backend is acyclic; the optimizer layer imports nothing T3-specific; no backend module imports `safety`; some modules import "downward" only | 2026.2.0 and later | keep the first three; the later ones are worth a look |
| A new uniform sampling name without a junk case | `tests/test_junk_coverage.py` | Every public uniform sampling name is tested with junk in its padding | K7 (the lean version you confirmed) | keep |
| A backend module that names a `check_*` function | `tests/test_packing.py` | "Checkers, not guarantees" | unclear; forced a variable rename in the K arc | question for you; it also conflicts with the matcher plan |
| A public function of `packing` or `jets` without a doctest | `tests/test_packing.py`, `tests/test_jets.py` | Every public function has an example | K arc | your call: a real convention, enforced only for two modules |
| The wording of a refusal changes | `tests/test_jets.py` ("every refusal with its words and its fix") and the refusal tests of the K slices | Error messages are pinned word for word | K arc | question for you: this is what makes small edits to messages expensive |
| The dense reference imports `jets` or `packing` | `tests/test_sampling_definitions.py` | The oracle shares no code with the engine | K arc (a reviewer) | keep (a sound principle) |
| A contraction string not in the frozen list | `tests/test_contractions_interpreter.py` | Every subscript string in the library is registered | July | keep |
| The compiled program grows with `d` | `tests/test_dispatch.py` (program-size check) | No per-mode loops in traced code | K5 | keep |
| Signatures of the sampling functions | `tests/test_sampling_functions.py` | The public signatures are pinned | P slices | keep until release |
| CI, two legs | `.github/workflows/tests.yaml` | Suite, module doctests, quickstart, every doc page, on the oldest and current stacks; examples job | release practice | keep |
| Sphinx `-W` | `.github/workflows/build-sphinx-docs.yaml` | Zero documentation warnings | release practice | keep |

---

## 5. The code as its own instruction

Not a document, but the strongest signal an agent gets: it imitates what it reads. The K-arc modules
(`backend/packing.py`, `data_preparation.py`, `sampling_variables.py`, parts of `jets.py`) carry the heavy
style: long docstrings listing every refusal, hand-written structural checks, error messages naming their
fix. An agent pointed at them as examples will reproduce that. The older modules (`t3_operations.py`,
`t3_linalg.py`, `probing.py` as of 2026.5.0) carry the style the briefing should point to. The planned
simplification pass and the matcher are the cleanup; until then a card should name which modules to copy.

---

## 6. What stands out

1. **`CLAUDE.md` "Current state" states the rule your idea removes** (every addition goes through the full
   review process). It is restated outside the repository; see the personal part.
2. **One stale pointer** would mislead a new agent: `CLAUDE.md` says to start at
   `K_ORCHESTRATOR_HANDOFF.md`, at a path that is gone. More stale statements are in the personal part.
3. **Required reading is asked for in four places in `CLAUDE.md`** ("read ... before touching", "read ...
   before naming", "read ... before adding"), about 130 KB if followed. This is where the cards replace an
   instruction with a short summary and an optional pointer.
4. **"Run the full suite" appears as a standing instruction in two places** (`CLAUDE.md` Workflow, and the
   gate). Everything else about proportionate testing is unwritten.
5. **Most of the K-arc process is already out of an agent's path** (archived), except through the stale
   pointer, the P19 checklist, the K-arc section of `testing_strategy.md`, and the tests of section 4.
6. **What is not process and should survive any cut**: the machine's memory limit (one heavy run at a
   time), staging files by name with other sessions in the tree, and the routing rule for where writing goes.
