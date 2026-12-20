# Closing the matcher arc: docs, tools and leftovers

_2026-12-19, by the orchestrator. Every stage of Part B is built (`STATUS.md`, top). Read first: `CLAUDE.md` ("Types in signatures",
"Documentation"); `docs/type_patterns.md`, `docs/reading_signatures.md`, `docs/contributor/signature_style.md`; `STATUS.md` (top section);
`workshop_2026-12-14/OUTCOMES.md` (the maintainer's decisions, in his words)._

## Goal

The library says one thing about how a signature states its types, and what it says is true of every file. Nothing here changes what a
function computes or accepts.

## Pieces

1. **What is still in the comment form.** Establish it: every signature (parameter, return, class field) whose type still stands in a
   trailing comment written in the pattern language, as against an annotation with a `Spec`, or a comment in plain words. The reader's
   counts (`python tools/signature_comments.py counts`, `corpus --class unreadable`) say 146 unreadable comments in 26 files; most are
   expected to be words about things the language does not state. Give the list by file with one line each on what kind of thing it is.
   Convert what is a straggler of a converted file and converts mechanically (read the diff; no behaviour); list the rest with the reason.
   `HeldVariables`' field comments (`sampling_variables.py`) are in the old notation: restate them or say why not.
2. **The docs on the comment form.** Remove or rewrite to the present: `docs/contributor/signature_style.md` (section "Files not yet
   converted"), `docs/reading_signatures.md` (about line 70 and wherever it explains a trailing comment as a type), `docs/type_patterns.md`,
   `docs/contributor/testing_strategy.md` (about line 160), `docs/glossary.md`, the docstring of `tools/check_signature_columns.py` ("In a file
   still on comments"), the self-descriptions of `tests/_signature_comments.py`, `tests/_comment_test_mode.py`, `tools/signature_comments.py`
   (they read annotations too: say what they are now, without renaming files or functions). **Do not edit `CLAUDE.md`**: its line "Files not
   yet converted say the same in a trailing `#` comment" needs the maintainer's word; put the wording you propose in your report.
3. **A sweep for what the arc made stale** in `docs/` (not `dev/`): statements about signatures, checks, messages or names that the arc
   changed. Known: `docs/entries_apply_probe.md` section 4 says `sum_over_probes`; the glossary's "sampling kind" and "sample";
   `docs/contributor/numerical_contract_catalog.md` and `docs/numerical_contracts.md` where they describe a structural check a parse now makes;
   `docs/contributor/uniform_polymorphism.md`. **Leave** `docs/fitting_and_optimization.md` sections 1, 3, 4.3, 4.4 and the glossary's lines on
   `least_squares_problem`, `LeastSquaresSetup`, `SamplingKind`, `Problem`: they are rewritten by the work that follows this arc
   (`dev/fitting_and_optimization_layers_2026-12-19.html`); list what you saw there.
4. **The column checker** (`tools/check_signature_columns.py`): a false alarm on a remark after `]:` (`backend/algebra/fv_operations.py`,
   about line 816); and it requires the comment on the closing bracket of a broken block to start in the column of the comments inside the
   block, which forced a four-line comment in `sampling_variables` (the `frame` parameter). The maintainer's rule is that nothing is aligned
   across a broken block (`CLAUDE.md`, "A table"; his words in `OUTCOMES.md`). Weigh whether the checker's rule follows his; if not, correct
   the checker, its tests, and that one comment.
5. **The seven findings left on test mode's list** (`tests/comment_test_mode_findings.json`): for each, find the call, say whether the
   statement or the call is at fault, and resolve it where that changes no behaviour (correct the annotation; or the test's call); where the
   finding is an input accepted beyond the type with no meaning found, leave it listed and say so (class (iii) of `B3_BRIEF.md` rule 1).
   `UT3Masks.data` with integer masks: the maintainer ruled masks are numpy boolean arrays; find what passes integer masks and report it.

Not in this step: the parser (`backend/base/type_patterns.py`) is not changed. Two extensions of its reading of a `Union` have come up
(pick a stated class by the value's class; tell tuples of parts apart by their number): list where each would help, for the work that
follows.

## Working

As `ANNOTATED_C_BRIEF.md` ("Working"). Checks: the doctests of every docs page touched (`tools/run_gate.sh doctest-pages`), `docs-check`,
`tests/test_comment_checks.py`, `test_signature_comment_ratchet.py`, `test_signature_comment_tools.py`, `test_laws_from_comments.py`, the tests
of the column checker, the nearest tests of any file whose signatures were restated, and test mode with `check-findings` on those. The
orchestrator runs the whole gate.
