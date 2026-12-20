# U7. What padding may hold

**Purpose.** One ruling on what uniform code promises about its padding (the entries outside the masks, `CLAUDE.md`
"Ragged and uniform"), nan and inf included; then the code that exists only to clean or compare padding. `CLAUDE.md`
reserves new padding rules for the maintainer: "new rules or guards for padding are a decision for the maintainer".

**Kind of session.** A decision with the maintainer, then independent work. **Size:** medium. **Depends on:**
nothing. **Waiting on it:** U10 (traced masks and the option to skip the engine's input masking need it).

## Items

Sources: `08` = `dev/archive/refactor_notes_2026-12-20/08_ROADMAP.md` (§5 whole in `dev/units/bugs/carried_over.md`);
`SR` = `dev/archive/simplification_surveys_2026-12-08/README.md`.

| # | What | Came from | Checked | Kind |
|---|---|---|---|---|
| 1 | A possible design (2026-12-06): real outputs never depend on padding, nan included; padding selected away from operands | 08 §5g item 56b | — | D |
| 2 | T17: code that only cleans an output's padding (16 uses of `out_mask`). Two rulings owed: keep a gradient's padding zero? drop the checkers' nan guards? (simplification question 3) | SR T17 | grep | D then R |
| 3 | T18: code and tests that exist only for bitwise equality. The maintainer, 2026-12-18: bitwise equivalence is not required of numerical code | SR T18 | no | R |
| 4 | Padding leftovers of the packing arc | 08 §5e | no | I |
| 5 | The Newton display's `x_norm` reads uniform padding (`optimizers.py` near 2402) | 08 §1b | no | F |
| 6 | Known rough edges: some functions fail on nan or inf in padding | `CLAUDE.md` | — | D |

## Records not to plan from

- "Masks may be float 0/1" (09 B.2): masks are numpy booleans now.
- The padding rules of the packing arc and its registry test were withdrawn on 2026-12-06; 09 B.3 ("the padding rule")
  records how they were read too literally.

## Read first

`CLAUDE.md` "Ragged and uniform"; `docs/uniform_equivalence_contract.md`; `docs/contributor/testing_strategy.md`;
`dev/archive/refactor_notes_2026-12-20/04_DESIGN_data_space_and_packing.md` §4-§5.

## Questions for the maintainer

1. What uniform code promises about padding (item 1), and the two rulings of item 2.
