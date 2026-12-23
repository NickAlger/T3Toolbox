# Carried over: the live parts of older notes

Copied verbatim on 2026-12-20, when the notes they came from were archived, so that this unit does not depend on
the archive. Headings are demoted; paths and line numbers inside are as they were written, and may name files
that have since moved (`dev/refactor/...` is now `dev/archive/refactor_notes_2026-12-20/...`,
`dev/validator/...` is `dev/archive/matcher_arc_2026-12-20/...`, `dev/howdoi/...` is
`dev/archive/howdoi_pages_2026-12-05/...`, `dev/simplification/...` is `dev/archive/simplification_surveys_2026-12-08/...`,
`dev/graded_boundary_messages/...` is `dev/archive/engine_boundaries_2026-12-23/...`). The unit's `README.md` says what each
section bears on.

---

## The default trust-region radius ties CG's first step (2026-11-15)

_From `dev/ci_floor_fix_2026-11-15.md`, lines 133 to 150; now at `dev/archive/ci_floor_fix_2026-11-15.md`._

##### 4. The library side: the tie is a property of the default radius

Every Gauss-Newton trust-region run with the default `tr_radius0`, and every `hessian='switch'` run, starts on this tie
(exact mode does not: its CG uses `H`, not `H_GN`, so its first iterate's length differs from the GN Cauchy length).
Consequence: from row 1 on, such runs differ between machines and between eager and jit by more than rounding (the
radius is doubled or not). Not wrong -- but it is a reproducibility wart, and any test that reads a default-radius GN
trajectory is exposed to it. Options, for after the tag:

1. Leave it; document that GN-TR runs are machine-dependent from row 1, and keep trajectory-reading tests off the
   default radius (what this fix does).
2. Change the default to a multiple of the Cauchy length (2× is the natural one: CG continues past the Cauchy point and
   the boundary is reached only by a genuinely longer step). Principled, but it changes every default GN-TR trajectory
   and step count, so it needs the Darcy ladders before it ships.
3. A tolerance on the boundary test. Rejected in advance: it moves the tie rather than removing it, and it is the
   ε-content kind of fix the project avoids.

Recommendation: 1 now (tag on this fix), 2 as a post-tag decision with a benchmark.

---

## Questions A16 and A17

_From `dev/refactor/09_DECISIONS.md`, lines 462 to 478; now at `dev/archive/refactor_notes_2026-12-20/09_DECISIONS.md`._

###### A16. The default trust-region radius ties with CG's first step

The default Gauss-Newton trust-region radius equals, bitwise, the length of CG's first step, so the first row's
boundary verdict, and with it the whole trajectory, depends on the BLAS library and on eager versus jit. Option 1 was
done (tests moved off the tie). Option 2, a default that cannot tie (for example twice the Cauchy length), changes
every default Gauss-Newton trust-region run and needs its own slice, benchmarks on the Darcy ladders and a changelog
line; an agent recommended it as a decision after the release, with a benchmark. Option 3 (a tolerance) was rejected
by the agent. Your answer is not recorded. If unanswered: as is. (Survey 26 O-1; HO 19-22.)

###### A17. Which Newton mode a continuation level starts in

Should a level of rank continuation start in Gauss-Newton or exact-Hessian mode by default? You lean exact with the
warm start. Data: from the library's start the switch beat both pure modes (223 Newton steps against exact 267 and
Gauss-Newton 1,625); from the aligned start exact took 231 against the switch's 303, mostly at level 4; at 20 x 1000
they were even. The fitting layer has been rewritten since, so the experiments need re-running. If unanswered: as is.
(Survey 26 O-8.)
