# Archived 2026-12-05

This folder is the working record of the graded-messages refactor from 2026-11-15 to 2026-12-05: the
proposal and its reviews, the decision logs, the plans, the slice log, and every slice's design notes,
handovers, review rounds, scripts and logs. It was `dev/graded_messages/` and was moved here whole and
unchanged when the notes were consolidated.

**It is history.** The living description of the refactor is `dev/refactor/` (start at
`dev/refactor/README.md`). Nothing here is kept up to date, and several documents here were already
overtaken when they were archived: the `README.md` of this folder (the old entry point), the status
blocks at the head of `TARGET_DECISIONS.md` and `REVIEW_DECISIONS.md`, the names in `PART1_PLAN.md`,
`SAMPLE_VARIABLES.md` and `TYPE_CATALOG.md` (the code renamed many of them later; the translation table is
in `dev/refactor/02_GLOSSARY.md`), and most of `DATA_METRIC_PLAN.md` sections 2 to 4 (replaced by the
packing arc).

Reading it:

- Paths written inside these notes as `dev/graded_messages/...` now mean
  `dev/archive/graded_messages_2026-12-05/...`.
- The gate script and a few helpers moved to `dev/refactor/tools/` (`run_gate.sh`, `timed.py`,
  `versions.py`, `inventory.py`, `inventory_names.json`, `BASELINE_laptop.md` from `implementation/`;
  `tally.py`, `any_table.py`, `kept_text_check.py` from `implementation/k1/`). Scripts left here assume
  their old location and are records, not tools.
- A decision recorded here is not thereby in force. Who made each decision and how firmly, and which
  were later reversed, is in `dev/refactor/09_DECISIONS.md`.
- A survey of every document in this folder (what it is, what is still true in it, what it left open) is
  at `dev/archive/consolidation_2026-12-05/survey/`; its section 1 in each report is an inventory.

Where to find the record of one slice: `implementation/<SLICE>_DESIGN_NOTE.md`, `<SLICE>_HANDOVER.md`,
`<SLICE>_REVIEW_r*.md`; the per-slice log is `implementation/LOG.md`; the decision logs are
`REVIEW_DECISIONS.md` and `TARGET_DECISIONS.md` (the design phase), `implementation/M_ARC_DECISIONS.md`
and `implementation/K_ARC_DECISIONS.md` (the two later arcs).
