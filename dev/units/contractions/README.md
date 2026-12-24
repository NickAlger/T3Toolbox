# U5. The contraction interpreters: speed and layout

> **2026-12-24:** item 1 (the order inside one step) is slice 2 of `dev/units/performance_options/PLAN.md`, with
> measurements: fewest flops is not a safe rule, and the best order differs between numpy and a GPU
> (`dev/units/performance_options/design_session_2026-12/findings.html`, findings B1 to B5). The layout items (2, 3,
> 7) ride with that slice or after it.
> **Done 2026-12-24** (slice 2): item 1 (the order is the library's rule, smallest intermediate, and can be given; the
> expected failure is gone) and item 3 (`_grouped_einsum` removed). Items 2 and 4 to 8 are open.

**Purpose.** Lay out `contract` and `jet_contract` (two of the library's four interpreters, `CLAUDE.md`
"Interpreters") to mirror their specification, and fix the contraction order numpy uses inside one step of
`jet_contract`, measured 2 to 6 times slower than the old hand-written kernels at scale (and 2 to 3 times faster with
the order fixed): possibly the largest single speed win. The interpreters are deliberate designs, so a plan comes
first.

**One chunk of work with U5, U6 and U10** (the maintainer, 2026-12-22): the decisions of U5 inform what U10 can do, and U10 may need work in U5.

**Kind of session.** A planning session with the maintainer, then independent work. **Size:** medium. **Depends on:**
nothing (the order lives inside `jet_contract` and touches no step string of the engine). **Waiting on it:** the
contractions how-do-I page (U21).

The maintainer on the performance work (2026-12-20): "contraction orderings are in-scope for control by the user and
will be tunable." That is U10's interface; this unit fixes the order inside one step and should leave room for it.

## Items

Sources: `08` = `dev/archive/refactor_notes_2026-12-20/08_ROADMAP.md` (§4 is whole in
`dev/units/performance_options/carried_over.md`); `SR` = `dev/archive/simplification_surveys_2026-12-08/README.md`;
`LF` = `dev/archive/howdoi_pages_2026-12-05/LIBRARY_FINDINGS.md`. Checked against the code of 2026-12-20.

| # | What | Came from | Checked | Kind |
|---|---|---|---|---|
| 1 | Inside one step of `jet_contract` on numpy, the carried jet is contracted with the core first; per-term orders. Marked `PART 2 (row 5.5)` in the code; the suite's one expected failure | 08 §4 (row 5.5) | read: markers `contractions.py:587, 1028`; xfail `tests/test_jet_contract.py:1038` | B (+ D) |
| 2 | T12: `contractions.py` laid out to mirror its specification (the language and the exact group-size solver kept: the maintainer, firm); `jet_contract` as two named parts; the dispatch idiom | SR T12 | no | B |
| 3 | `_grouped_einsum` has no caller, and the comment at `contractions.py:70` says every contraction routes through it (T20, part) | SR T20; old HANDOFF | grep | R + Doc |
| 4 | `jet_contract` gives wrong coefficients when `order` exceeds a truncated operand's jet (documented) (LF #24) | LF | ran | F/D |
| 5 | Only the letters P, W, K, C; `lens=` and `over_orders=` required (LF #25, #26) | LF | ran | D |
| 6 | `contract('XaY,XaY->')` refused as underdetermined though every split gives the same value (LF S4) | LF | ran | D/F |
| 7 | An internals section for `jet_contract` (in `docs/contributor/contractions_internals.md`) | old HANDOFF "Not written" | — | Doc |
| 8 | The contractions how-do-I draft (`howdoi_draft_contractions/`, this folder): re-run against the current API and add examples with unusual group lengths, a group of more than one axis and an empty group (the maintainer, 2026-12-04); published in U21 once this unit lands | `carried_over.md` | read | Doc |

## Records not to plan from

- Timings from small CPU runs: the maintainer's rule is that architecture is not settled by small CPU tests; numerical
  stability comes before a saved operation.
- "Withdrawn, do not revive" (simplification arc): replacing `contract`'s solver.

## Read first

`docs/grouped_contractions.md`; `docs/contributor/contractions_internals.md`; `t3toolbox/backend/base/contractions.py`;
`tests/test_jet_contract.py`; 08 §4 in `dev/units/performance_options/carried_over.md`; `carried_over.md`.

## Questions for the maintainer

1. Items 5 and 6: are the restrictions part of the language, or limitations to lift?
