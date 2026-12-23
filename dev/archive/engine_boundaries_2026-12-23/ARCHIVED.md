# Archived 2026-12-23: U9, the engine at its boundaries

This folder is history: the unit's pages, moved here whole from `dev/units/engine_boundaries/`. Nothing here is kept up to date. Built with the maintainer on 2026-12-23, on
`matcher-arc`. Links inside to `dev/units/boundary_conventions/` are now `dev/archive/boundary_conventions_2026-12-23/`.

**Read first:** `messages_2026-12-23.html`, the report; then `README.md`, "The basis of the design" and the maintainer's decisions. The message is a class, `BoundaryMessage`, since the
report was written. `START_HERE.md` is the plan of the last day. The scripts in `checks/` were written against the engine before the build.

**What it is:** a piece of a chain can be sampled and differentiated inside a network that moves too. A message at an end is one polynomial, `plain + e1 dot + e2 tilde + e1 e2 tilde_dot`.

What lives elsewhere now:

| What | Where |
|---|---|
| Messages, for users | `docs/boundary_legs.md`, "Pieces that exchange messages"; `docs/sampling_variables.md`, "Boundary data" |
| Messages, for developers; the tests | `docs/contributor/boundary_internals.md`; `tests/test_sampling_messages.py` |
| Where the exact Hessian uses the metric | `docs/contributor/curvature_internals.md` |

How the items of `README.md` ended:

| Items | Outcome |
|---|---|
| 1, 11, 13 | built: the messages, a piece of a base point, `inner` with a matrix |
| 2, 9 | open legs as sample axes or as a letter, and the engine's efficiencies: U10, with `IDEA_open_leg_leaves_for_part2.md` |
| 3, 4 | closed: an environment means the same on a corewise point and a frame, so the reason to change is gone. The engine keeps the short form, and `t3_corewise_frame` stays |
| 5 | built (`aca32dfc0`): a uniform `G_dot` is `max(rL, rR)` wide, as the point's cores are, and `Kp` comes back so. One padded supercore, since `Kp` must hold the last site, whose right leg is in the other basis |
| 6 | closed: both messages name the shapes, or the function to convert with |
| 7 | closed: held values are a class, `HeldVariables` |
| 8 | parked: the exact Hessian on the manifold by pieces |
| 10 | closed. What was still open: jets given without `order` are read as samples (documented, agreed); the backend does not check that the centers are the frame's (it checks no numbers) |
| 12 | closed: `squashed`, a word `match_types` checks |
