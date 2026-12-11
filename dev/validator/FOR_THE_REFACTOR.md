# What the matcher planning asks of the graded-messages refactor

Written 2026-12-03 by Claude, for the maintainer to hand on as he sees fit; items 5 and 6 and the doctest point
of item 1 were updated the same day, after it was first handed on (ruling 18). The matcher arc itself is planned in
`PLAN.md`; these are the items that came out of its planning and belong to the graded-messages refactor instead,
because they change the sampling layer or its schedule. Nothing here has been put into `dev/archive/graded_messages_2026-12-05/` or
`dev/HANDOFF.md`: this session wrote only in `dev/validator/`. Each item names its ruling in `DECISIONS.md`.

## Rulings that change the refactor

1. **The seed route** (ruling 17). The 18 backend wrappers that hold a `c` (type `Y`) in the engine's `Jp` or `r`
   slot (type `Y*`) hand it over as the seed instead.
   - The sites: `HeldVariables(Jp=c)` wanting `JtJp` at `probing.py` 171, 355; `apply.py` 216, 313; `entries.py`
     231, 332; `utv_sampling.py` 128, 147, 164; `ut3_sampling.py` 135, 169, 208. `HeldVariables(r=c)` wanting `Kp`
     at `probing.py` 410; `apply.py` 365; `entries.py` 386; `ut3_sampling.py` 265, 287, 307. (Line numbers at
     `b7f54141`.)
   - What exists: the slot `w_tilde`, of type `Y`, turned, with no `K`. Holding the turned `c` there and asking for
     `g` (a transpose) or `Kp` (a two-hole) is bit-identical to today's functions at orders `()` and `(2,)`, probe
     kind (`experiments/c_typed_routes.py`). Not run: apply, entries, the uniform layout.
   - What is missing: a seed entry that carries the stack `K` (the private node `_Jp.w_tilde` is the one that does;
     it is not holdable). A transpose's `c` may carry `[K]`; a two-hole's does not.
   - The maintainer's lean: all 18 together, once that entry exists.
   - What goes with it: the "one contract on a value" paragraph of `HeldVariables`' docstring; a public way to
     turn a forward-order `c` (today `jets._flipped` is private, and `<kind>_jet_to_dual_jet` turns but is typed
     `Y* -> Y`).
   - Following from the same rule, **left open by the maintainer, to be decided with the orchestrator when the
     slice is planned**: six doctests and two examples pass a `Jp` or a `z` (type `Y*`) where a `c` is due. The
     proposal is that they pass it through the data metric with no weights.
   - The hazard it removes: with a weight given, a `c` held as `Jp` returns `J^T M c` (measured, 4 times `J^T c` at
     a full weight of 2).

2. **The reference tier** (ruling 16). `backend/sampling_definitions.py` stays public and moves to a tier of its
   own, "reference", with its own stated rules, where other reference code may be added later. Thirteen test files
   import the module; no library module does. To settle when it is planned: whether `dense_probe`, `dense_apply`
   and `dense_entries` (public "in the same spirit", row 9.7) move with it. The documentation page of the sampling
   variables is P19's: creating the tier before that page is written saves editing it.

3. **Backend checking** (ruling 2). "No checking guarantees about backend functions" (2026-11-16,
   `TARGET_DECISIONS.md`) is revised for structural checks: every public backend function calls the matcher, with
   exceptions case by case. The numerical side of that ruling stands. O-18 and the docstring of `_check_stacks`
   ("a removable check, pending O-18") read differently after it; the matcher arc replaces those checks, so nothing
   needs doing before then.

## Schedule

4. **The matcher arc sits between Part 1 and Part 2** (ruling 3).
5. **The two signature-convention pages** (`docs/contributor/signature_style.md`, `docs/reading_signatures.md`):
   **P19 fixes what is stale in them today and leaves their grammar to the matcher arc** (ruling 18). Stale today:
   both pages' example signature is `compute_mu`, a function no longer in the code (`signature_style.md` 55 to 62,
   `reading_signatures.md` 11 to 17). The grammar (the micro-grammar, the decode table, the order of tags, how a
   kind-dependent shape and a tuple of parts are written) is the arc's, so that it is written once.
6. **The `typ.Any` audit moves out of Part 1, to the beginning of the matcher arc** (ruling 18). It was planned
   after K7. It is a pass over the same signatures (268 `typ.Any` lines outside the dense reference, counted at
   `b7f54141`), and its list of the ones that stay starts the arc's list of exceptions. Part 1 therefore closes
   with that debt open, by decision.

## Found along the way, for whoever is next in those files

- `backend/sampling_steps.py` has three dead nested copies of functions, added in P10 (`fcb20bcd`)
  (`survey/I_duality_lint.md`).
- `dev/archive/graded_messages_2026-12-05/SAMPLE_VARIABLES.md` section 7 states both the older letter-variance rule and the decided
  arrow rule, which disagree (`survey/I_duality_lint.md`).
- The arrow convention (every frame arrow points away from its store, towards the hole; row 9.5) is in no file
  under `t3toolbox/` or `docs/`.
- Complex cores are accepted and `norm` is then silently wrong; an entries index out of range reads a zero column
  under jax where numpy raises; `t3svd(assume_orthogonal=True)` is not checked
  (`survey/C_type_information_taxonomy.md`).
- Four silent wrong answers on raw tuples, all `zip` truncation on unequal lengths: `t3_apply` with a short
  `tt_cores`, `t3_add` and `t3_inner_product` on `d = 3` against `d = 2`, `t3_to_dense` with a short
  `tucker_cores` (`survey/B_validation_census.md`). The matcher arc closes them; they are open until it does.
