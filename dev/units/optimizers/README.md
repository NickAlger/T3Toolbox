# U12. The optimizers after the fitting mini-arc

**Purpose.** On U1's new layering, make the Newton loop readable and settle which options and defaults stay. No
change of behaviour is intended by the readability part.

**Kind of session.** A planning session with the maintainer, then independent work. **Size:** medium. **Depends on:**
U1 (done 2026-12-21). **Waiting on it:** the "tune a fit" how-do-I page (U21).

## Items

Sources: `SR` = `dev/archive/simplification_surveys_2026-12-08/README.md`; `LF` =
`dev/archive/howdoi_pages_2026-12-05/LIBRARY_FINDINGS.md`; `08`, `09` = files of `dev/archive/refactor_notes_2026-12-20/`;
`M/` = `dev/archive/matcher_arc_2026-12-20/`.

| # | What | Came from | Checked | Kind |
|---|---|---|---|---|
| 1 | T7: the Newton loop readable: the iteration contiguous, instruments wrapping calls, one history-row builder, one reference-norm function, named CG state; all options kept. The sketch must be redone (it uses old names) | SR T7 | read (`'switch'` at `optimizers.py:234`) | B |
| 2 | Which of `hessian='switch'`, `timing` and the reference-norm modes are settled (simplification question 2; partly overtaken by the 2026-12-19 scope) | SR | — | D |
| 3 | The reference norm on a seeded frame (S11, third case) | SR S11 | no | D |
| 4 | The default trust-region radius ties CG's first step (`_initial_radius`, `optimizers.py` near 1827) (09 A16; in `carried_over.md`) | 09 A16; `dev/archive/ci_floor_fix_2026-11-15.md` §4 | read | I then D |
| 5 | Which Newton mode a continuation level starts in (09 A17) | 09 A17 | no | I then D |
| 6 | Newton-CG has no general preconditioner argument. The maintainer's lean (2026-12-13): revisit if a good preconditioner turns up | SR | — | D (waits) |
| 7 | `adam` gives different results on the two layers (moments in coordinates; different gauges) (LF S8) | LF | no | D |
| 8 | Unsafe mode on a non-orthonormal start: the Riesz map is not a projection and the residual grows (LF S9) | LF | no | I |
| 9 | `Kp` with curvature damping above 0 "not examined" | 08 §5d | no | I |
| 10 | Split each optimizer into a blind algorithm and a T3 driver: not decided; to look at again when `fit(...)` (the ladder of ranks) is built | `M/OPEN_QUESTION_extension_surface.md`, last paragraph of its live part; the layers page, "Not proposed" | idea | D (waits) |
| 11 | One objective value per point. Today `newton_cg` and `gradient_descent` score a point from its cores (`point_objective`; what the acceptance compares and the history reports) and the model computes it again at its frame (`model.misfit`; the floor's dtype, the display); the two differ by rounding (up to 5 times `f_resolution`, measured 2026-12-21), so an invariant in the loop keeps them apart. **Agreed 2026-12-21:** evaluate each trial through its own frame and hand an accepted trial's frame and sweep to the next model: one value, one pass over the samples fewer per accepted step, one orthogonalization per rejected trial. To check when built: exact mode's build also wants `g`, so a trial wants `f` alone and passes `held` on; what is held at once | U1 item 12; his agreement | measured (small sizes) | B |
| 12 | The cone reference (the gradient norm at the augmented start from the zero tensor) is about six lines for the user since it left `newton_cg`'s options; whether it deserves a function. **The maintainer, 2026-12-30:** add the option to align the frame at the zero tensor when `‖g0‖` is computed; beyond the arc of U25, so to be built here | U1, the dry port (`dev/archive/fitting_layers_2026-12-21/dry_port/NOTES.md`) | ran | D |
| 13 | Scoring a fit in derivative form takes three calls (`affine_jet`, `probe(order=)`, `probe_taylor_to_derivatives`), where 2026.5.0 had one method | U18, item 15 | ran | D |
| 14 | The validation batch of a derivative fit is built by hand beside the training one, with the block weight repeated and a second `.pack(N=)` | U18, item 16 | ran | D |
| 15 | The regularizer refuses a stacked point with a reason no longer true (LF S12) | U16, item 4 | read | message/D |
| 16 | Trial-point policies (b) and (c), decided in principle and not built (09 A15) | U10, item 4 (`dev/archive/performance_2026-12-25/unit_pages/U10_performance_options_README.md` and `U10_carried_over.md`) | partly read | D |
| 17 | Several MC-SGD steps in one compiled program (the same) | U10, item 4 | no | D then B |
| 18 | Minibatch draws from a batch split over devices: `take` draws by a sample's number in the whole batch, so under `use_jit` a draw gathers samples across devices silently. `Plan(mesh=)` says minibatches are not supported; draws per device would change the stochastic optimizers (the maintainer, 2026-12-24: "Note for work later") | `dev/archive/performance_2026-12-25/PLAN.md`, slice 5 | read | D then B |
| 19 | The frame at the zero tensor is the canonical zero-point frame (Haar-random Tucker factors from the fixed seed, identity-prefix TT cores), as the frame of a zero start and for the reference `‖g0‖`, on the RAGGED layer too. The uniform layer has it since U25 (2026-12-30); until the ragged layer follows, a zero start there is at the completion that the SVD of a zero core gives, which is aligned with the coordinates, and the two layers start differently (`docs/fitting_and_optimization.md`, 4.11) | the maintainer, 2026-12-30: "We are moving to Haar random starts as the convention both for the initial guess and for the scaling |g0|. This is intended [f]or both ragged and uniform eventually" | no | B |

## Records not to plan from

- "Withdrawn, do not revive" (simplification arc): fewer options on `newton_cg` and the alignment.

## Read first

`t3toolbox/backend/optimization/optimizers.py` after U1; `docs/fitting_and_optimization.md`; `carried_over.md`;
`dev/archive/simplification_surveys_2026-12-08/survey2/R1_optimizers.md` (the T7 sketch, old names).

## Questions for the maintainer that belong here

1. Item 2; then items 4 and 5 once investigated; item 12.
