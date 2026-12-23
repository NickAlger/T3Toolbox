# Archived 2026-12-23: U8, boundary conventions across the library

This folder is history: the unit's pages, moved here whole from `dev/units/boundary_conventions/`. Nothing here is kept up to date. Designed and built with the maintainer on
2026-12-22, on `matcher-arc` (`f21715527`, `601f51fe5`), and closed on 2026-12-23. Links inside to `dev/units/engine_boundaries/` are now `dev/archive/engine_boundaries_2026-12-23/`.

**Read first:** `START_HERE.md`: what was decided, what was built, what the build taught. The design as built: `defaults_2026-12-22.html`. The reasons: `framework_2026-12-22.html`.
`true_and_cut_ends_2026-12-22.html` was **not adopted**: objects store nothing about their ends.

**The rule:** a function that returns a value closes the legs with ones by default; one that returns an object keeps its legs. Only the squash functions close a leg.

What lives elsewhere now:

| What | Where |
|---|---|
| How legs work, for users | `docs/boundary_legs.md` |
| What the code relies on | `docs/contributor/boundary_internals.md` |

How the items of `README.md` ended:

| Items | Outcome |
|---|---|
| 1, 3, 9, 10 | built. `inner`'s part went to U9 |
| 2 | `t3m` keeps wide legs in two of its methods; `swap` refuses them, an agreed limitation, stated at the function |
| 4 | built, but for: a tangent's `to_dense` takes one closing vector or one per base point (`bda31f5f5`, 2026-12-23); the two meanings of `concatenate`: U19; the cost of an open leg: U10; uniform stacks with legs of different sizes: U14 |
| 5 | as it should be: the center core holds the norm of the tensor with its legs open (`docs/howdoi/orthogonalize.md`), and `is_left_orthogonal` also asks for orthonormal Tucker cores |
| 6 | U19. The ragged layer has the left and right forms, as `orthogonalize_relative_to_tt_core` at the last and first core |
| 7 | fixed 2026-12-21 |
| 8 | settled by the rule above |
| 11 | `inner` with open legs pairs the real slots in order, as it must to agree with the ragged layer |
