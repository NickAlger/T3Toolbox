# The matcher arc: where it stands

_The orchestrator's page: read this first when picking the arc up. Keep it to a screen or two and edit it as
stages land; it is not a log._

## State (2026-12-14)

- **The plan is approved** by the maintainer (2026-12-14), with the six choices that were Claude's (the names
  `match_types`, "type pattern", `backend/base/type_patterns.py`; the result as a frozen record of plain mappings;
  Part A before Part B; a slice is a backend family with its frontend classes; the laws stage starts as a spike
  with a fallback; "uniform" or "packed" as words is left to check-in 1).
- **Nothing is built.** No file in `t3toolbox/`, `tests/` or `docs/` has been changed.
- **The branch is `matcher-arc`**, off `graded-messages` at `74f6bc35`. Its first commit holds these notes and
  nothing else. `main` and `graded-messages` are not touched by the arc.
- **Next: stage A1**, beginning with step 2 below.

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
3. **A1 itself**: `backend/base/type_patterns.py` and its tests, the declaration modules, a case in
   `tests/test_dispatch.py`, the import-graph pins, and a drafted page for the language. One implementer on the
   strongest model, then a reviewer. The prototype (`prototype/shapespec.py`) is a reference for the solver and
   the messages, not a base to patch.
4. **Check-in 1** with the maintainer: the language's page, the names as they read in real signatures, and a short
   script that parses the ten worked examples on real objects and shows a refusal for each. Ask then: one word or
   two for the form ("uniform", "packed").

## Carried to the check-ins

| What | When |
|---|---|
| "uniform" or "packed", or both as one tag value | check-in 1 |
| the two examples that pass a `Y*` where a `Y` is due (`examples/fit_hilbert_from_apply_derivatives.py:145` and its `_flat` twin): change them or not | check-in 2 |
| every input a pattern would refuse although it works today (known: weights of stack `()` on a stacked train; coordinates with `K=(1,)` against `K=(3,)`; an entries index as nested lists) | check-in 2 |
| the cost of the test mode: in CI or a release gate | check-in 2 |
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
