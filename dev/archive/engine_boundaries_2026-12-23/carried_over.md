# Carried over: the live parts of older notes

Copied verbatim on 2026-12-20, when the notes they came from were archived, so that this unit does not depend on
the archive. Headings are demoted; paths and line numbers inside are as they were written, and may name files
that have since moved (`dev/refactor/...` is now `dev/archive/refactor_notes_2026-12-20/...`,
`dev/validator/...` is `dev/archive/matcher_arc_2026-12-20/...`, `dev/howdoi/...` is
`dev/archive/howdoi_pages_2026-12-05/...`, `dev/simplification/...` is `dev/archive/simplification_surveys_2026-12-08/...`,
`dev/graded_boundary_messages/...` is `dev/units/engine_boundaries/...`). The unit's `README.md` says what each
section bears on.

---

## Known soft spots of the sampling engine's design (as of 2026-12-06)

_From `dev/refactor/03_DESIGN_sampling.md`, lines 899 to 953; now at `dev/archive/refactor_notes_2026-12-20/03_DESIGN_sampling.md`._

##### 8. Known soft spots

Places where the design is unsettled, was reversed more than once, or was marked for revisiting. Each in short; the
full entries, with their sources, are in `09_DECISIONS.md`.

1. **The `order=()` default on the sampling methods.** An integer `order` raises because a misread jet shape is silent
   (O-36), yet input jets passed without `order` are read as one more sample axis and the call passes. The trap is
   shown in docstrings, not caught (Nick agreed to recommendation (b), O-44; firmness not recorded).
2. **Frame consistency as a precondition.** First a diagnostic (2026-11-14), then a safe-mode precondition (row 4.2),
   then narrowed to frames the caller supplies (O-5, O-6). Row 4.1 said wrong centers raise in safe mode; the frontend
   does not check centers. The second review of the first proposal (finding F7) says a precondition here conflicts
   with the library's precondition/caveat test. The backend gives a silent wrong answer on inconsistent stores or
   centers.
3. **Where the corewise operations live** (sampling audit decision 3, pending with Nick since 2026-11-21): methods of the
   point taking raw core pairs (today), or tangent operations of `COREWISE`. Both routes exist: a `T3Tangent` at
   `COREWISE.frame(x) = (B, G, G, G)` computes the same `J ẋ` through the four-store frame, sweeping `G` more than
   once; the frontend `LocalModel` on `COREWISE` presents its tangents at that frame (through `t3_corewise_frame`)
   while its queries run on the point. The `t3_corewise_frame` check-in with Nick waits until after P19.
4. **The name "Hessian"** (audit decision 4, pending): `*_corewise_hessian(x, ww, c, ẋ)` is the objective-free second
   derivative of `<c, z(x)>`, not the Hessian of any fit. Candidates include `*_corewise_transpose_tangent`.
5. **`c` held as `Jp` or `r`.** The transposes and Hessians hand `c` (type `Y`) to the engine in a `Y*` slot; with a
   weight passed, the same route would compute `𝒥ᵀ M c`, a latent hazard. The widening of "held" to an arbitrary vector
   was an orchestrator ruling (P12). Nick ruled the fix, "enter at the right type" (`dev/validator/DECISIONS.md` ruling
   17; firm on the route), as its own slice before P17 (`07_REMAINING_PART1.md`).
6. **The zero tilde names** on apply and entries are unknown names rather than zero rows. Nick: "I'm ambivalent ...
   let's go with your recommendation" (2026-11-20; tentative), now fixed in the code and in what P19 will document as
   "the names of a kind".
7. **The probe transposes' positional order.** An old positional call with `ww` and `c` swapped runs silently at
   `d >= 3`. Nick kept the argument rule over a keyword-only `c` and had the trap documented (P13, Finding A).
8. **Unread arguments are accepted.** A `Vc` given to apply or entries is read by nothing and accepted silently (an
   orchestrator ruling), although the post-review triage of 2026-11-14 had adopted "an unread input is an error". The
   engine also has a documented blind spot: an axis moved between `W` and `K` on every operand at once.
9. **The `kind` argument, three rulings.** One function taking `kind` (Nick, 2026-11-17), then one function per kind
   (G3, 2026-11-24), then G3's criterion refined (2026-11-25). The code is per kind; a reader of the older notes meets
   the first form.
10. **Trial points.** Nick decided three policies with default (b), a frame per trial with its variables held (row 4.3,
    "Add all three as options, default to (b)"); Part 1 builds only (a), scoring trials at raw cores. The default rests
    on an unmeasured estimate that an adjoint pass costs about a forward pass. Part 2.
11. **Performance not yet measured where it matters.** Nick's condition for order 0 as the one-coefficient case of jets
    ("only if order 0 loses no performance") was never measured at scale. On 2026-11-21 the engine measured 2 to 6 times
    slower than the old kernels at scale, and 2 to 3 times faster with the contraction order fixed. Part 1 has no
    chunking, so large jetted fits use more memory until Part 2.
12. **Two objective values per point.** The history reports `point_objective`'s value; the model's `f`, the trust-region
    floor and the display read the frame route. The split broke float32 tests twice (an orchestrator choice in P16).
13. **The regularizer is not scaled on a drawn batch** (the misfit is, by `n/b`). The orchestrator settled this from a
    conflict between plan texts; Nick was told, not asked. `CLAUDE.md` still says the regularizer is scaled.
14. **Smaller unconfirmed details**: which stacks `f`, `Jp_norm_sq` and `r_block_sumsq` keep (row 3.7 details, Claude's);
    the fixed hold list `xi, mu, nu, eta, r` ("as today", Part 2), under which exact mode recomputes `nu_L` and its tilde
    at every `Kp` query; frames the library builds are squashed by default (`squash_tails=True`), never discussed; the
    reference module's `optimize='greedy'` exception.

The old agenda that holds most of these decisions in full is
`dev/archive/graded_messages_2026-12-05/TARGET_DECISIONS.md` (its rows were not amended after 2026-11-19; the latest
dated note wins), with the decision log `REVIEW_DECISIONS.md`, the plan `PART1_PLAN.md` and the audit
`SAMPLING_AUDIT.md` in the same folder.
