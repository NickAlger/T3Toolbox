# U11. Per-site data: the packed layout

**Purpose.** Decide what per-site data is as an object: `PackedVectors` (the frontend's per-mode vectors, padded into
one array with the mode axis last) as a typed object or a plain packed array; and per-site data that carries axes
after the mode axis ("PackedTensors", the maintainer's idea of 2026-12-14, "not thought through"), which an open right
leg on the uniform `probe` needs. The third unit of the graded boundary messages, after the answer on open legs (item 0 below; it was U10's item 11 until that unit closed on 2026-12-25).

**Kind of session.** Interactive design with the maintainer, then independent work. **Size:** medium. **Depends on:**
item 0 (open legs as sample axes or as a letter), which nothing else waits on. U9 is done and left this open.

## Items

Sources: `GBM` = `dev/archive/engine_boundaries_2026-12-23/graded_boundary_messages.md` (the relevant rows also in
`carried_over.md`); `SR` = `dev/archive/simplification_surveys_2026-12-08/README.md`; `04` =
`dev/archive/refactor_notes_2026-12-20/04_DESIGN_data_space_and_packing.md`; old HANDOFF =
`dev/archive/handoff_2026-12-20_pre-reorganisation.md`.

| # | What | Came from | Checked | Kind |
|---|---|---|---|---|
| 0 | Open legs: as extra sample axes (today: the engine widens `W`, so every sweep costs a factor `r0 * rd`) or as a leg letter in each step's string; how the leaves broadcast. It waited for measurements at scale: the performance arc measured closed chains only, so this is still unmeasured. The messages of U9 do not touch the step strings, so it stands alone | U10, item 11 (`dev/archive/performance_2026-12-25/unit_pages/U10_performance_options_README.md`); `IDEA_open_leg_leaves.md` (this folder) | read | D |
| 1 | T5: `PackedVectors`, a typed object or a plain packed array (simplification question 4) | SR T5 | read `uniform_tucker_tensor_train.py:60` | D |
| 2 | "PackedTensors": per-site data with axes after the mode axis. To settle: how the mode axis is located once axes follow it; whether trailing axes are the same for every site; which consumers accept them; the name (`PackedVectors` is in no release) | GBM | — | D |
| 3 | An open right leg on the uniform frontend's `probe`, its transposes and Hessian products raises only because `PackedVectors` keeps the mode axis last (a stated limitation; `_require_right_leg_closed`) | GBM | read | B after D |
| 4 | "packed" against "uniform" as words: `form_of` says `'uniform'`; `PackedVectors`, `pack_vectors`, the module `packing` say "pack". The maintainer, 2026-12-18: "Make a note after this arc to think about the terminology packed vs uniform more; maybe we can unify it at that time" | old HANDOFF "What is next" 7 | read | D (naming) |
| 5 | The soft spots of the data-space design (old 04 §6, in `carried_over.md`). A first sorting, unverified: 4-8 (rulings recorded firmer than given; refusal rules) were largely overtaken by the matcher arc and belong with U2 if anything is left; 10 is U10/U7; 11 (the same-frame guard now partly structural) is U13; 12 answered (`T3Cotangent` exists); 13 is U1; 14 overtaken (the augmented start was rebuilt 2026-12-20) | 04 §6 | no | sort |

U1 settled a `Union` of a sequence of arrays with `PackedVectors`, told apart by the class; this unit may revisit it.

## Read first

`carried_over.md`; `docs/ragged_uniform.md`; `t3toolbox/backend/sampling/packing.py`;
`dev/archive/refactor_notes_2026-12-20/04_DESIGN_data_space_and_packing.md` §2.

## From the signature audit (2026-12-22), one question behind both

With an open right leg the data of a probe is `F+W+C+[(rL[0],)]+(N[i],)+[(rR[d],)]`: the mode axis is not the last.

- `unpack_vectors` cuts the last axis. The docstrings say to move the leg first.
- `probe_flip_jet_axes`, `probe_jet_to_dual_jet`, `probe_dual_jet_to_jet`, `probe_data_metric`, `probe_derivatives_to_taylor`,
  `probe_taylor_to_derivatives` and `prepare_probe_derivative_data` (`jets.py`) act entry by entry, and refuse such data unless all mode
  sizes are equal: their type `F+X+(N[i],)` has one `X` for all modes, which here holds the mode size. The engine's own metric handles
  the leg. A type `F+X[i]+(N[i],)` would do, but a full weight would need `~X[i]`, which the language does not have.

## Questions for the maintainer that belong here

1. `PackedVectors` and "PackedTensors" (items 1, 2); the words (item 4).
