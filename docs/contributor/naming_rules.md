# Naming rules for contributors

Before naming something, search [`../glossary.md`](../glossary.md) for the idea; the grammar, module
map, semantic markers and deliberate exceptions are in [`../naming_conventions.md`](../naming_conventions.md).
This note carries the policy side: what to know when *changing* names.

- **The semantic markers (`corewise`, `numerically_`) carry meaning.** They separate same-looking,
  different-math near-twins (`sum_stack` vs `sum_stack_corewise`; `has_minimal_ranks` vs
  `has_numerically_minimal_ranks`), so a rename that adds or drops one changes what the name claims.
- **The converter names carry the operand types** (`from_t3` vs `from_ut3` vs `from_t3frame`, …); a
  unified name would lose that.
- **`utt_` is reserved and empty** — the ragged `tt_` name is the polymorphic name, so a new chain op
  that serves both layers goes in `tt_operations` unadorned.
- **The cataloged exceptions and intended asymmetries were weighed and chosen.** The catalog in the user
  doc is the registry of record; normalizing one to the grammar undoes a decision.
- Renames have a wide blast radius — see
  [`refactoring_methodology.md`](refactoring_methodology.md) for the mechanics (inventory both
  import forms, `getattr` string refs, substring module names, frontend-method collisions, running
  the tests).
