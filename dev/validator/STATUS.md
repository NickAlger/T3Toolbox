# The matcher arc: where it stands

_The orchestrator's page: read this first when picking the arc up. Keep it to a screen or two and edit it as
stages land; it is not a log._

## State (2026-12-14)

- **The plan is approved** by the maintainer (2026-12-14), with the six choices that were Claude's.
- **Stage A1 is built** and committed (`e368fbb4`) on the branch `matcher-arc`, off `graded-messages` at
  `74f6bc35`: `backend/base/type_patterns.py` (the reader, `match_types`, `TypeMatch`, the vocabulary),
  `backend/algebra/algebra_types.py` and `backend/sampling/sampling_types.py` (the named patterns), two test
  files, a dispatch case, an import-graph pin, `docs/type_patterns.md` (a draft), and here
  `demo_worked_examples.py` with its output and `measure_cost.py`. Reviewed once; the review's six defects are
  fixed with tests. Nothing in the library calls `match_types`; no existing comment was changed.
- **Check-in 1 is answered** (2026-12-14; `workshop_2026-12-14/OUTCOMES.md`, last section): one word,
  `uniform` (firm); tags move into the alternative they describe (a lean); the far-leg table is Claude's call and
  is dropped, to revisit with the graded boundary messages; the names stay (firm); the docs page read well. The
  two changes to `type_patterns.py` (tags per alternative; no far-leg table) are made after the A2 implementer has
  finished with the working tree.
- **Stage A2 is built** (`7c6df481`): the reader `tests/_signature_comments.py`, the ratchet
  `tests/test_signature_comment_ratchet.py` (1,124 unreadable comments in 55 files at its start), test mode
  `tests/_comment_test_mode.py` (on with `T3TOOLBOX_TYPE_TEST_MODE=FOLDER`; the suite's results are the same and
  it costs 2 to 8% more time), the command `tools/signature_comments.py`, and the first findings in
  `a2_findings/report.md`. That report is regenerated after the parser changes above (its rows marked "(weak)"
  predate a fix in the tool).
- **Stage A5 is built** (`d8a6b5ab`): `tests/test_sampling_step_typing.py` types 166 of the engine's 274 rows
  against the library's leg tables and lists the 108 whose step is not a contraction; no typing error found.
- **Under way or next:** the parser changes after check-in 1; then A3 (`A3_BRIEF.md`), then A4 (the laws spike),
  then check-in 2.
- Stage A2's brief was `A2_BRIEF.md`. What followed is kept below for the record: **stage A2** (the ratchet, test mode, the list of unpinned splits). `A1_DESIGN.md` is what A1 was built
  to; where the code and that page differ, the code and the implementer's notes below are right.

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
