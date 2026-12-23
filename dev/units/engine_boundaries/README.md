# U9. The engine at its boundaries: graded boundary messages and open legs

**Purpose.** Let the sampling engine's entry take every incoming message at its two boundary bonds and return every
outgoing one ("tier 3" of a chain as a segment in an environment, the planned "graded boundary messages"), and settle
how open legs run: as extra sample axes (today) or as a leg letter in each of the ~92 step strings. Both rewrite the
same step strings and sweep starts, so one changes the right answer for the other: one design. The largest unit.

**Words.** The **engine** computes every sampling quantity from a declared graph of rules (`sampling_variables`,
`sampling_steps`). A **message** at a boundary bond is what the environment contributes there: today a vector or an
open leg; in tier 3 also its partners (dot, tilde, tilde-dot), which the engine now starts from zero. Tiers 1 (open
legs) and 2 (vectors) are built; in these notes "tier" is a stage of this boundary work, not the five tiers of
`docs/tiers_and_preconditions.md`.

The maintainer, 2026-12-13: this is "the correct end state, eventually, if there are no unforeseen problems".

**Kind of session.** Interactive design with the maintainer, then independent work in slices. **Size:** large, the
biggest. **Depends on:** U8 (the conventions it must be given), U6 (measurements for the open-leg choice), U2.
**Waiting on it:** U11 (the packed layout), the "sites scanned or vectorized" option of U10, fitting an open tensor
(parked).

T2 and T6 of the simplification candidates were closed as settled on 2026-12-20, "but these are subject to
re-consideration in graded boundary messages units" (the maintainer).

## Built 2026-12-23: the messages, and `inner` with a matrix

Items 1, 11 and 13 below. Report: `messages_2026-12-23.html`. What it is, for users: `docs/boundary_legs.md`, "Pieces that exchange messages"; for developers: `docs/contributor/boundary_internals.md`; the pin:
`tests/test_sampling_messages.py`. Commits `4dfd17a65` (one entry per site, outgoing messages), `0d08213ff` (incoming messages), `98e4072c6` (`inner`).

- **Item 11 needed nothing.** A base point can be read with its center at any site, so a piece with its own centers and the plain `nu` (in the `R` basis) that arrives is the point. The remark on `nu_L` below is true and was not needed.
- **The checks in `checks/` were written against the engine before the build** (they read `mu[d]`, `left_boundary=`); they are the record and do not run on the library as it is.
- **The exact Hessian on the manifold by pieces** (asked by the maintainer, 2026-12-23; not built, no caller). `J^T M J` and the misfit's curvature at a corewise point are done. Missing: the message of the second derivative of
  `<grad f, Phi(theta)>`, a matrix polynomial `M + e1 M_dot`; and the lift treats the chain's last site apart, so a piece must know whether it ends the chain. The lift and the metric need an orthonormal frame, where each center core has the
  norm of the whole tensor, so the damping's `|X|` may be local (reasoned, not run). Shared factors couple the sites of a group.
- **Orthogonality:** the messages need none (`checks/not_orthonormal.py`). `z` and `g` of apply and entries by pieces need centers consistent with the frame, `Hc[i]` read at any site.
- **Left in this unit:** 2 (open legs as sample axes or as a letter: waits for U6), 3 and 4 (only a frame at the engine's entry), 5, 6, 7, 8 (the exact Hessian on the manifold across a cut needs the inner product's matrix messages with
  their dots), 9, 10, 12. Not started: a driver that runs the exchange (the maintainer was offered it and asked for the messages alone).

**The same day, after the build: the tuple became a class.** The maintainer: "Perhaps we can do something similar here like we did for held variables, where we made a dataclass. This is not a pattern for the rest of the library, but I
think it can make sense here in the sampling layer." So a message is a `BoundaryMessage(plain, dot, tilde, tilde_dot)`; the tuple, its `None`s and `Any` in signatures, described below as decided, are gone (700 lines of signatures).

## The basis of the design: a message is one polynomial (agreed in U8)

**Read `../boundary_conventions/framework_2026-12-22.html`, parts 2 and 3, first**, and run `../boundary_conventions/checks/polynomial_message.py`. The maintainer on it: "quite elegant". With `e1` moving the cores along a
tangent and `e2` moving the inputs along the seed `c`, `e1^2 = e2^2 = 0`, a message is `mu + e1 mu_dot + e2 mu_tilde + e1 e2 mu_tilde_dot`; the jets are further variables of the same kind, and every rule of a sweep is the
product rule. So the environment is **one object**, not four settings, and any value of it comes from some environment. Vectors that do not move are the constant polynomial. At a frame the coefficients of `1` and `e1`
stand on the two legs (L and R). Not covered: the exact Hessian on the manifold (an inner product of two chains) and shared Tucker factors.

## Decided by the maintainer, 2026-12-23

- **A message is a plain tuple of arrays, the coefficients of `(1, e1, e2, e1 e2)` in that order, always four places, `None` where a coefficient is zero**, in the engine and in every other function. (A lean: "fixed order, with
  None's required", since `(mu, mu_dot)` in one function and `(mu, mu_tilde)` in another "will confuse people".) A single vector is still the constant polynomial. Which coefficients each quantity reads: `checks/needed_parts.py`.
- **The engine is a public function**: users compute their own sampling variables with it. Do not treat it as internal.
- **`g` and `J^T J p` in one call** (two seeds, so two tildes) may refuse a tilde: "Ok for now". The quadratic model does not need it: `0.5 |Jp|^2` is `Jp_norm_sq`, and one call gives `f`, `g`, `Jp_norm_sq`, across a cut too
  (`checks/quadratic_model.py`).

**More, the same day.** Extra parts pass without an error (his lean): held variables work so, and a caller can fill in the tuple as they compute. Names (**decided**, "let's make it symmetric"):
`incoming_left`, `incoming_right` for the arguments, `outgoing_left`, `outgoing_right` for the results, by the side of the chain; the sampling functions no longer say `left_boundary=`. That they differ from `to_dense` "highlights that these
messages are a different kind of thing than the boundary vectors in to_dense". In a signature, a place a function does not read is written `Any` (**decided**). The outgoing message must not be returned twice, so
**decided: the chains lose their outgoing end** (`mu[d]`, `nu[0]`), and the message is asked for through `want`. Then `mu[i]` is what arrives at site `i` from the left and `nu[i]` what arrives from the right (today's `nu[i+1]`);
the incoming ends stay. `checks/who_reads_the_ends.py`: the outgoing end is read only by `J p` of apply and entries (`mu_R_dot[d]`,
`mu_dot[d]`), never from a variable the library holds; the incoming end is read by almost everything.

## Found 2026-12-22, at the start of the design (`checks/starts_only.py`)

- **Graded messages do not touch the step strings.** The engine run as it is on two pieces, ragged, with only the starts of its sweeps replaced by the end values of the same variables on the other piece, gives the
  whole: `J p` on the frame, the probe transpose, and the exact curvature of probe and apply (jets included). One readout changes: apply's `J p` at an end is `mu_dot . nu + mu . nu_dot`, and the engine has the first
  term only. So the reason given above for one design with the open legs (items 1 and 2 rewrite the same strings) does not hold: item 2 can wait for U6 by itself. Not yet run: the uniform layer.
- **An outgoing message is the end value of variables that already have names** (`mu[d]`, `mu_R_dot[d]`, `mu_tilde[d]`; `nu[0]`, ...), and is the start of the same variables in the next piece.
- **The point in a piece (item 11):** `nu_L` is the dot message of the direction `(0, .., 0, Hc[d-1])`. A piece without the last site gets the point as an incoming `nu_L`, and its point cores are `L` alone.
- **`inner` (item 13) is settled here**, by the maintainer's word ("your call"; U9 follows at once). Its message is a matrix on the pair of legs; a vector for each operand is already `squash_tails` on each, then `inner`.

## In this folder

| File | What |
|---|---|
| `graded_boundary_messages.md` | the plan of the arc as written 2026-12-14 to 12-19 (it was this folder's README): what is planned, what is open, what else belongs, small leftovers, should the engine take only a frame. Its convention items are U8's and its packed-layout items U11's |
| `SEGMENTS_AND_ENVIRONMENTS.md` | the working note: the three tiers; what is known of the third; ten open questions (§4); the assumptions not to build in; how to pin the meaning with tests |
| `SEGMENT_VIEW.html` | the analysis the maintainer read before deciding |
| `S3_check.py` | a numpy check, independent of the library, that two pieces reproduce a whole when called in rounds; runs as is |
| `IDEA_open_leg_leaves_for_part2.md` | open legs as sample axes against a leg letter; the leaves under an open leg; the costs the redesign accepted unmeasured |
| `carried_over.md` | the soft spots of the engine's design (old 03 §8) |

## Items

Sources: `GBM`, `SEG` as above; `M/` = `dev/archive/matcher_arc_2026-12-20/`; `OUTCOMES` =
`M/workshop_2026-12-14/OUTCOMES.md`; `SR` = `dev/archive/simplification_surveys_2026-12-08/README.md`; `07`, `08` = files
of `dev/archive/refactor_notes_2026-12-20/` (08 §4 is whole in `dev/units/performance_options/carried_over.md`).

| # | What | Came from | Checked | Kind |
|---|---|---|---|---|
| 1 | Tier 3 at the engine's entry, with the ten open questions of SEG §4: record form and names; a start that reads an argument for every grade; public names for `_Jp.mu_tilde`, `_Jp.nu_tilde`, `_frame.nu_L_dot`; a piece of a base point without the last site; uniform masks in the other basis; held variables depending on boundary data; general Gram matrices; which side carries the apply seed; the redesign's boundary calls (U8); the default environment (U8) | GBM; SEG §2-§7 | read: `sampling_variables.py:85`; `TestAcrossACut` in `tests/test_sampling_boundary.py:473` | D then B |
| 2 | Open legs as extra sample axes (today the engine widens `W`) or a leg letter in each step; how leaves broadcast; costs accepted unmeasured | `IDEA_open_leg_leaves_for_part2.md` | read | D (needs U6) |
| 3 | Should the engine take only a frame (option B: corewise callers convert `(B, G)` to `(B, G, G, G)`; option C, in place, reads the short form as that frame). The maintainer, 2026-12-19: "Let's do C now and plan to look at B during graded boundary messages"; "we need to think about whether the environments have different meaning between corewise and manifold" | GBM last section | read (`_ARGUMENT_TYPES`) | D |
| 4 | `t3_corewise_frame`: show every use (7 call sites), keep or not; now part of item 3. That no caller would remain is not a reason to cut | 07 §7.1 item 1 | grep | D |
| 5 | A uniform core direction at two padded widths: the engine accepts `G_dot` at the frame's width, or wider on both bonds and then trimmed. The maintainer's lean (2026-12-20): "the padded layout is part of the type". To find: why the uniform lift produces the wider layout, and the smallest change. May go alone and early if the cause is local | `M/AUDIT_kept_looseness_2026-12-20.html` item H; OUTCOMES case 7 | read: `sampling_variables.py` 1280-1295, `_in_the_left_width` 2198 | I then B |
| 6 | Two weaker messages accepted when the entry's rows were merged: a ragged argument at a uniform frame is not told its shape; a `D_dot` / `G_dot` width mismatch is reported without the frame's width. Keep or restore | the matcher arc's report D; `M/STATUS.md` B8b | by design | D |
| 7 | T8: the engine's entry and bookkeeping; held values as a class (41 typed slots) or a checked dict (simplification question 5) | SR T8 | read | D then B |
| 8 | The exact Hessian's curvature query as a T3 call on the base point (deferred by the maintainer's ruling, 2026-12-11); with genuine end cores the `2d` centers follow from the frame and one boundary center | SR "What the redesign left" | — | D |
| 9 | Smaller engine efficiencies, after the design and against U6: Gauss-Newton product fusion for probes; cheaper rules (`nu` via `L`; `nu_tilde` as residual times `nu`); route selection by what is held; exact mode recomputing `nu_L` at each `Kp`; the entries scatter `np.add.at` (`sampling_steps.py:848`); bond arrays of length `d+1`; zero slots of affine jets; a scan over several jet axes (`PART 2 (row 5.4)` markers); the end step of each sweep, which must not be skipped (SEG assumption 2) | 08 §4 | partly read | I then B |
| 10 | The soft spots of the engine's design (old 03 §8, in `carried_over.md`). A first sorting, unverified: 1 (`order=()` default), 2 (frame consistency), 7 (positional order of probe transposes), 8 (unread arguments accepted), 14 (unconfirmed details) are this unit's or U2's; 3 and 4 were answered on 2026-12-07 (09 A1, A2); 5 is built (the seed route); 6 fixed; 9 the code is per kind; 10, 11 are U10 and U6; 12, 13 are U1 | 03 §8 | no | sort |
| 11 | Sampling a piece of a base point: the engine's store `G` and the apply value assume the piece contains the last site | GBM "What else belongs" | — | D |
| 12 | Revisit how the type language writes a boundary leg of size 1: U2 lets a shape write `1`, `C+(1, n[0], r[1])` (the maintainer, 2026-12-21: "we should make a note to revisit this in graded_boundary_messages"). See `dev/archive/annotations_2026-12-22/PRECONDITIONS_proposal.md` | the maintainer | — | D |
| 13 | **`inner` and functions like it: two T3s in different environments.** The maintainer, 2026-12-21: "eventually inner should clearly support different environments for different T3s, and taking this into account will help us shape the graded boundary messages design." To look at when designing: `TuckerTensorTrain.inner`, `MANIFOLD.inner`, the weighted inner products, `pair`. Today one `left_boundary=` and one `right_boundary=` serve both operands. The type language would need an open/closed tag for each operand (`dev/archive/annotations_2026-12-22/PRECONDITIONS_proposal.md`) | the maintainer | read | D |

**Parked, after this unit:** fitting an open tensor. The data space, the batches, the model and the optimizers
carry no legs and work at boundary size 1: a stated limitation, not a precondition (`dev/parked/README.md`).

## Records not to plan from

- GBM's header ("its place among the planned arcs is not set").
- Every line number and many names in the simplification surveys: they predate the redesign and the matcher arc.

## Read first

`docs/boundary_legs.md`; `docs/contributor/boundary_internals.md` (read before touching boundary legs, a frame's end
cores or where the engine's sweeps start); `SEGMENTS_AND_ENVIRONMENTS.md`; `graded_boundary_messages.md`;
`SEGMENT_VIEW.html`; `TestAcrossACut`; the rule table in `t3toolbox/backend/sampling/sampling_variables.py`;
`IDEA_open_leg_leaves_for_part2.md`; U6's results.

## Questions for the maintainer that belong here

1. Do the uniform `G_dot` widths (item 5) wait for this unit, or go alone and early?
2. Held values: a class or a checked dict (item 7)?
3. The ten questions of SEG §4.
