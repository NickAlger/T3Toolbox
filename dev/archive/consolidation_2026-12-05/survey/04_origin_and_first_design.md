# Survey 04: the origin and first design of the graded-messages refactor (2026-11-13 to 2026-11-16)

Surveyed documents: `dev/graded_messages/` README, PROPOSAL, DESIGN_AFTER_REVIEW, EVALUATOR, EXECUTION_PLANS,
WORKED_EXAMPLE, API_IMPACT, T3POLYNOMIAL_JET_USE, T3POLYNOMIAL_SCALING_SURVEY, COMMIT_HASH_MAP_2026-11-16, and
`reviews/review_1_design.md` and `reviews/review_2_library_fit.md`, all read in full. The folders `scripts/`,
`scripts/review/`, `scripts/parked/` and `reviews/review_1_scratch/` and the four picture files are listed, not
read file by file. To fix who decided what, I also read entries 1 to 13 of `REVIEW_DECISIONS.md` (outside my set)
and checked a few statuses in the code and in `git log`. All paths below are relative to `dev/graded_messages/`
unless they start with `t3toolbox/`, `tests/`, `docs/` or `dev/`.

Vocabulary used throughout (defined once here):

- **T3**: a Tucker tensor train. Tucker cores `B[i]` (one per mode) hang off a chain of TT cores `G[i]`.
- **Frame**: the four core stores `(D, U, L, R)` of an orthogonal representation of a base point. `D` holds the
  Tucker factors, `L` the left-orthogonal TT cores, `R` the right-orthogonal ones, `U` the "up" cores. A
  **manifold frame** is such a frame. The **corewise frame** is the degenerate frame `(B, G, G, G)`, where every
  store is the point's own cores. **Carriers** (called "center cores" or "centers" in PROPOSAL) are the
  non-orthogonal end cores `L[d-1]` and `R[0]`, which hold the base point.
- **Sampling operations**: `entries`, `apply` and `probe`. They evaluate the tensor against one-hot vectors, against
  a vector per mode (a scalar result), or against a vector on every mode but one (a vector per mode). Each comes plain,
  with jets (`*_derivatives`), as a tangent (Jacobian) form, and in transposed forms.
- **Edge variable** or **message**: the contraction of everything on one side of an edge of the sampled network.
  Later called a **sampling variable** (DESIGN_AFTER_REVIEW 3.1).
- **Grade**: what has been put into the network on the side a message comes from (section 3).
- **Seed**: the residual (or `Jp`) put into the network to run a transpose.
- **Two-hole**: the library's name for the second-order (curvature) term of the exact Hessian. **Lift**: the map
  from a tangent direction to raw core directions.
- **Target decisions**: the agenda `TARGET_DECISIONS.md`, begun 2026-11-15, numbered rows such as 2.5 or 9.6.
  **Part 1**: what is computed (built as slices P0 to P20). **Part 2**: how it is carried out (performance, plans).

## 1. Inventory

| Path | What it is | Dates | Status | Disposition |
| --- | --- | --- | --- | --- |
| `README.md` | Folder entry point: status timeline, contents table, pinned commits, maintainer's requirements, lessons | 2026-11-13 to 2026-11-19; one note 2026-11-25 | SUPERSEDED by `dev/HANDOFF.md` and `implementation/ORCHESTRATION.md` as the entry point. Its status bullets stop at 2026-11-19; "How to resume" and "Where things are in the current code" describe code deleted in K0. Its two lists "Requirements and preferences stated by the maintainer" (l.346-417) and "Things learned that are easy to get wrong" (l.446-492) are still REFERENCE | FOLD (the two lists), then ARCHIVE |
| `PROPOSAL.md` | The original proposal: network, names, seven rules, frame, Taylor jets, code layers, risks | 2026-11-13/14 (commit `89ac203f`); status note to 2026-11-16 | SUPERSEDED by DESIGN_AFTER_REVIEW, then `TARGET_DECISIONS.md` / `SAMPLE_VARIABLES.md` / `PART1_PLAN.md`. Still accurate: the network, bond numbering, the product rule over grades, the Taylor-jet mathematics, the frame-family analysis, the evidence table | FOLD (the mathematics, sections "The network" to "Taylor jets"), then ARCHIVE |
| `DESIGN_AFTER_REVIEW.md` | The design by topic after the two reviews, with the fate of every finding | 2026-11-14 evening; header notes to 2026-11-16 | SUPERSEDED by `TARGET_DECISIONS.md` (its own header names four overtakings). Section 3 (names of outputs, `_dot` / `_tilde`, why no direction words) still largely holds; sections 5 and 6 (plan, stages) were set aside | ARCHIVE (its open items are in section 5 below) |
| `EVALUATOR.md` | Pre-review design: components, dependency graphs, want/have, keep vs recompute, a mockup | 2026-11-14 (`3dc15d9`) | SUPERSEDED by DESIGN_AFTER_REVIEW for the interface. Still standing (its status note, l.16): the grid of which variables each case needs, the reuse identities between frames, the sharing analysis, the parked idea | FOLD (reuse facts, algebraic fusion, parked idea, into the Part 2 material), then ARCHIVE |
| `EXECUTION_PLANS.md` | Pre-review performance framework: a `Plan`, two blocking levels, keep vs block, sizing policies, timings | 2026-11-14 (`3dc15d9`) | SUPERSEDED by DESIGN_AFTER_REVIEW section 5 and then the Part 2 rows (5.3, 5.5, 7.x). Still standing: the design constraints, the keep-against-chunk reasoning, the small-scale measurements with their limits | FOLD (open questions and constraints into Part 2 planning), then ARCHIVE |
| `WORKED_EXAMPLE.md` | One probe fit step (objective, gradient, Gauss-Newton product) in about 30 lines | 2026-11-13/14 (`89ac203f`) | RECORD (stands in substance, old names; replaced by `scripts/review/jet_steps_check.py` and then the engine) | ARCHIVE |
| `API_IMPACT.md` | Survey of the public API: counts, an adapter case and a removal case, the losses | 2026-11-13 (`89ac203f`) | SUPERSEDED: ground rule 0.1 (breaking accepted) and target decision 6.3 (no old name has to remain) chose removal. Its "four losses" (l.136-141) still matter | FOLD (the four losses and "not covered"), then ARCHIVE |
| `T3POLYNOMIAL_SCALING_SURVEY.md` | How T3Polynomial scales, weights and normalizes, and its history; evidence for decision 2.5 | 2026-11-15 | REFERENCE (evidence; quotes the maintainer's three guiding ideas) | KEEP |
| `T3POLYNOMIAL_JET_USE.md` | Read-only study of T3Polynomial's jetted fitting; recommends Taylor coordinates everywhere | 2026-11-22 (made for `DATA_METRIC_PLAN.md` Q7) | REFERENCE (recommendation (i) adopted: see `t3toolbox/backend/jets.py` l.1470-1490). Its list of what breaks downstream is live | FOLD (the downstream migration list) |
| `COMMIT_HASH_MAP_2026-11-16.md` | Old to new hashes for 81 commits after the author rewrite | 2026-11-16 | DATA | KEEP (needed to resolve old hashes cited in four commit messages and outside notes) |
| `reviews/review_1_design.md` | Reviewer 1: findings D1 to D23 on the design's internal consistency | 2026-11-14 | RECORD | ARCHIVE |
| `reviews/review_2_library_fit.md` | Reviewer 2: findings F1 to F22 on fit with the library, a coverage table | 2026-11-14 | RECORD (F17's backlog list and F3/F10/F19 still bear on open work) | ARCHIVE |
| `scripts/` (top level) | 24 files: 18 Python prototypes, checks and timing experiments, `run_all.sh`, `run_timings.sh`, 3 recorded outputs, `variable_diagrams_gen.py` | 2026-11-13 to 2026-11-19 | TOOL, historical. They run against `v2026.5.0` only: most read `backend/sampling_derivatives.py` and the `SamplingKind` classes, deleted in K0 on 2026-11-25 (README l.119-122, O-26). `graded_messages_prototype.py` is the ancestor of `tests/_generic_twin.py`, which shares no code with it | ARCHIVE |
| `scripts/review/` | 25 files: 23 check scripts run by `run_review_checks.sh`, the runner, a recorded output; plus `__pycache__` (2 `.pyc`, Python 3.11, dated 2026-12-03) | 2026-11-14 to 2026-11-19 | TOOL / RECORD. **Still used:** `arrow_type_check.py` (with the two files it imports, `jet_steps_check.py` and `type_catalog_check.py`) still runs on the current tree and is cited by the validator surveys (`dev/validator/survey/H_refactor_plans.md` §3.4, `I_duality_lint.md` §1.5). The library-dependent entries (e.g. `jet_steps_check.py`'s own `main`) no longer run | ARCHIVE, but keep the arrow-checker trio findable for the matcher arc |
| `scripts/parked/` | 4 files: a README, the mockup with per-group `xi`, its diff, a check | 2026-11-14 | RECORD of a parked idea (target 8.5, parked) | ARCHIVE |
| `reviews/review_1_scratch/` | 11 scratch scripts of reviewer 1 cited as evidence (centers, tails, pairing, mockup memory) | 2026-11-14 | RECORD; no runner | ARCHIVE |
| `network_diagram.png` | The sampled network, `d = 3`, bonds 0..3, the messages around site 1 | 2026-11-14 | RECORD; bond numbering matches `SAMPLE_VARIABLES.md` l.37 and l.91 | ARCHIVE (usable as a figure) |
| `dependency_pattern.png`, `dependency_graph.png`, `dependency_graph.dot` | Dependency graphs of the components; names before the review (`_t`, `_z`) | 2026-11-14 | RECORD; known wrong for the exact term (D4); never redrawn (DESIGN_AFTER_REVIEW 10.4) | ARCHIVE |

Outside my set but referred to: `REVIEW_DECISIONS.md` (the decision log behind DESIGN_AFTER_REVIEW),
`TARGET_DECISIONS.md`, `SAMPLE_VARIABLES.md`, `NOTATION_HISTORY.md`, `TYPE_CATALOG.md`, `PART1_PLAN.md`,
`reviews/notation_2026-11-15/`, `reviews/part1_plan/`, and a Claude doc with twelve tabs
(<https://claude.ai/artifact/PvTCvDZBKaPKqRTnntH42s>), "far behind the files" as of 2026-11-19 (README l.200).

## 2. What was done

No library code changed in this phase. The library was at release 2026.5.0 (tag `v2026.5.0` on `4463231f`).

- **2026-11-13 to 14: the design conversation** (a Claude session in a cloud workspace, the "handoff package" at
  `/home/claude/graded_messages_handoff`). Wrote PROPOSAL, API_IMPACT and WORKED_EXAMPLE against `89ac203f`
  (2026-11-13), then EXECUTION_PLANS and EVALUATOR against `3dc15d9` (2026-11-14). The six commits between them did
  not touch the sampling modules (README l.211-213). Evidence: a 300-line numpy prototype
  (`scripts/graded_messages_prototype.py`) reproduced 34 library outputs to 1.2e-15. These covered value, Jacobian,
  tangent transpose and corewise Hessian term, for entries, apply and probe, at orders 0 and 3. A worked fit step
  matched to 7e-16. The mockup `plan_mockup.py` reproduced objective, gradient, Gauss-Newton product and residual to
  4e-15 under five plan/keep combinations. Fifteen scripts were recorded (`expected_output_3dc15d9.txt`).
- **2026-11-14: two reviewer agents.** Review 1 (D1 to D23) found the algebra sound and the performance layer
  weak. Review 2 (F1 to F22) found clashes with library rules. Both re-ran all scripts with identical output. That
  evening the maintainer went through both reports and took ten groups of decisions (`REVIEW_DECISIONS.md` entries
  1 to 10). He paused at 22:19.
- **2026-11-15, 02:32: the redirection** (REVIEW_DECISIONS 12). At 02:51 came the first target decisions on jets
  (entry 13) and `TARGET_DECISIONS.md` was begun. The session paused at 05:53, resumed at 15:34. At 16:19 the
  maintainer asked for the T3Polynomial scaling survey. At 17:10 both check suites were verified against the 2026.5.0
  release. At 17:55 commit `baa3090` moved the folder into the repository on `main`. At 18:05 commit `c96b19d` added
  the handoff note. From then on all work is on the branch `graded-messages`. At 23:23 the notation was decided
  (target 9.6: "four letters and a basis"; reference `SAMPLE_VARIABLES.md`).
- **2026-11-16.** The folder was brought into line with the notation by editor and reviewer agents (commits
  `78b4016`, `f478555`, `f67b1dc`). The status notes at the heads of PROPOSAL, EVALUATOR, EXECUTION_PLANS,
  WORKED_EXAMPLE and API_IMPACT were added or amended then. The session paused at 04:46 with 41 of 56 rows decided,
  and resumed at 13:03. At 16:45 the work was split into two parts (`652b975`). At 16:57 came the brief for the Part
  1 plan (`4d38df7`), and at 17:14 the plan's draft r1 (`9f42cab`). At 17:07 to 17:17 the maintainer asked for the
  authorship to be rewritten: 79 branch commits and 2 commits on `main` were rewritten twice and force-pushed
  (COMMIT_HASH_MAP; `be0248a`, `4aebc1c`). At 21:16 the plan was approved (`ad8c1c79`) and at 23:36 P0 was committed
  (`8b57bc1f`).
- **Later edits to these documents.** On 2026-11-17 and 2026-11-19 the README status was updated (P0 to P4 built;
  jets generalized; `10e680d8` made it ready for another machine). On 2026-11-22 T3POLYNOMIAL_JET_USE was written
  (`b52de045`). On 2026-11-25, with K0 (`282b46a9`), the README gained the note that `scripts/` runs against
  `v2026.5.0` only.
- **Test counts.** None for this phase. API_IMPACT (l.98) counts exact-equality assertions at `89ac203f`: 37 in
  `tests/backend/test_curvature.py`, 17 in `tests/test_fitting.py`, 9 in `tests/test_uniform_probing.py`. Review 2
  (F14) adds 36 in `test_uniform_curvature.py`, 24 in `test_sharing.py` and 10 in `test_optimizers_frontend.py`.

## 3. The design as it stands

### 3.1 Why the refactor was started: the sampling layer of 2026.5.0

From PROPOSAL "Summary" and "Correspondence with current names", API_IMPACT "Surface surveyed", README "Things
learned", and review 2 F14:

- **Many hand-written kernels for one computation.** `entries.py`, `apply.py`, `probing.py` and
  `sampling_derivatives.py` held 188 `contract` calls with 117 distinct subscript strings. Review 2 counted 194 calls
  by AST, 21 of them with a non-literal first argument. Stripped of stack and order letters, every kernel is **one of
  seven site rules evaluated at one of four grades**.
- **A large public surface.** There were 166 public backend names in six sampling modules: 46 edge-variable kernels,
  48 sweep-split functions (`*precompute*sweep*`, `*_from_sweep`), and 72 whole operations, validators, dense
  oracles and chunk estimators. There were also 51 frontend sampling methods and 6 ragged plus 6 uniform
  `SamplingKind` classes.
- **About thirty names for intermediate variables, with inconsistencies.** The names used tilde, hat, `d` and dot
  forms, and the letters `sigma` and `tau`.
  - The Greek letters swap sides: `sigma` comes from the left, `sigma_tilde` from the right, and likewise `tau`.
  - `dxis` means two things: `V` applied to `w` in the tangent code, and `B` applied to `p` in
    `t3_probe_derivatives`.
  - One variable has two names (`sigmas` and `mus_dot`), and hats and tildes are the same variable with a different
    seed.
  - Index conventions disagree: `mus[i]` sits on bond `i` but `nus[i]` on bond `i+1`. The maintainer had meant the
    indices to match their edges (README l.355).
  - The boundaries were handled three separate ways: ones or zeros hard-coded as initial carries, a sum over the
    terminal bond as closure, and a broadcast seed in `compute_sigma_hat`.
- **Duplicated machinery.**
  - Separate kernel families per sample type and per jet. Jets were stored as derivatives with binomial weights, so
    the adjoint (reverse) recurrences differ from the forward ones and need their own kernels (`_adj_prop`).
  - Ragged and uniform twin strings, summed and unsummed twin bodies, mirroring through `tt_reverse`, and `len_C` /
    `len_W` threading.
  - Chunking existed in one kernel family only, and `chunk_size` was a field of the sampling kind. The maintainer
    called that "an uncomfortable compromise" (README l.412).
- **Two readers of the base point disagree.** `T3Frame.to_t3()` reads `(D, R)`; the backend geometry's
  `base_point` reads `(D, L)`. The carriers were described as padding. `is_consistent` formed dense tensors.
- **Performance choices fixed inside each kernel** (scan or vectorize, chunk or not). The maintainer wanted "a
  framework that gives users control over performance options" (README l.393).

### 3.2 What "graded messages" means

The **sampled network** (PROPOSAL "The network"). A sampled T3 is a tree: a chain of `d` TT cores, a Tucker core
under each, a sample vector on each Tucker core, and a boundary vector closing each end:

    Phi(theta, w) = b_L^T G_0(xi_0) G_1(xi_1) ... G_{d-1}(xi_{d-1}) b_R,     xi_i = B_i w_i

`G_i(xi_i)` is TT core `i` with its mode leg contracted against `xi_i`. This scalar is `apply`. **Every other
sampling operation is a derivative of it**: a probe is its gradient in the sample vectors, a tangent operation is its
derivative in the cores, and a transpose is a core gradient with a residual inserted.

**Messages.** Because the network is a tree, cutting any edge splits it in two. A message on a directed edge is the
contraction of everything on the side it comes from. Each edge carries one message each way:

- `xi` up and `eta` down on the mode (Tucker) edge;
- `mu` from the left and `nu` from the right on bond `i`;
- `w` in and `z` out on the sample edge.

Bonds are numbered `0..d`, and core `i` sits between bonds `i` and `i+1`. Messages on the same edge **pair to
`apply`**: `<mu[i], nu[i]>` on every bond, and likewise for `xi`/`eta` and `w`/`z`.

**Grades.** A grade records what has been put into the network on the side a message comes from:

- plain: nothing;
- tangent (`_t`, later `_dot`): one core replaced by its variation along a direction;
- residual (`_z`, later `_tilde`): one residual inserted at a leaf;
- both (`_tz`, later `_tilde_dot`).

Each site rule is multilinear, so its value at a grade follows from the product rule: one term for each way of
spreading the grade over the factors. Two examples are today's `sigma` and `tau_tilde` recursions:

    mu^t_{i+1} = mu^t_i R_i(xi_i) + mu_i H_i(xi_i) + mu_i U_i(xi^t_i)      (tangent: R, H, U frame cores)
    mu^z_{i+1} = mu^z_i L_i(xi_i) + mu_i L_i(xi^z_i)                       (residual)

**Seven site rules plus one closure** are the whole tensor-network content (PROPOSAL "Building blocks"): UP
`io,o->i`, RIGHT `a,aib,i->b`, LEFT `aib,i,b->a`, DOWN `a,aib,b->i`, OUT `i,io->o`, GRAD_G `a,i,b->aib`, GRAD_B
`i,o->io`, and CLOSE `a,a->`. There are two drivers: a sweep that threads a carry along the chain, and a per-site map.

**The pointing rule picks the frame core** (PROPOSAL "Pointed cores"). If a tangent message arrives on a leg, use
the frame core pointed towards that leg. If the core itself carries the tangent, use the variation core (`H` or `V`).
Otherwise use the core pointed at the output leg.

**Taylor jets** (PROPOSAL "Taylor jets"). Store Taylor coefficients `mu_hat_t = mu^(t)/t!` and residual jets
reversed, `rho_k = (p-k)! sigma_hat^(p-k)`. Then the forward and the adjoint step are the same weight-free
truncated product by `A(s) = A_0 + s A_1`:

    mu_hat_{i+1,t} = mu_hat_{i,t} A_0 + mu_hat_{i,t-1} A_1,      rho_{i,k} = A_0 rho_{i+1,k} + A_1 rho_{i+1,k-1}

The pairing is one top coefficient, `sum_t c^(t) y^(t) = [s^p] rho(s) y_hat(s)`, under which multiplication by
`A(s)` is self-adjoint. Factorials appear only where data enter and leave. The numerics:

- float32 rounding is the same in both forms (about 1e-6 up to order 20).
- The Taylor form has more headroom before overflow: at `d = 16`, order 12, the largest derivative was 2e15 and the
  largest Taylor coefficient 4e6.
- Probe derivatives vanish above order `d-1`.

### 3.3 What the first proposal promised (2026-11-14)

- One generating function; four letters and four grades in place of about thirty names; bond-indexed messages on
  every bond `0..d`; boundary vectors as operands, so tails above 1 work.
- Each frame family is a canonical form of the base point, with `d` real cores and no padding. Every family keeps
  `d` cores, as the maintainer had designed for code reuse and off-by-one safety (README l.357).
- Taylor jets with reversed residuals.
- Code in three layers:
  1. operands that know their stacks;
  2. explicit term lists (`sweep(RIGHT, start, terms=[...])`);
  3. terms generated from grades by the product rule (`gmul`, `PointedCore`).
- A cheap frame-consistency check, wired as a safe-mode precondition.
- Every hand optimization recast as a generic mechanism (PROPOSAL "Performance" table). The main risk named was
  performance parity, "not yet measured".
- Then EXECUTION_PLANS and EVALUATOR added an evaluator, `evaluate(frame, centers, w, plan, want=..., have=dict)`,
  over a declared dependency graph. It was paired with an immutable `Plan(samples, assembly, path, orders, sites,
  executor)` and sizing policies (`current`, `balance`, `fill`, `measure`).
- "Why not automatic differentiation": the structure is what forward-over-reverse would compute, but the rules keep
  cached frame sweeps, a chosen stack per component, memory-lean scans and a numpy path (PROPOSAL l.601-603).

### 3.4 What the reviews said

- **Review 1, internal consistency.** "The algebra holds up." The weak part was "the layer added last".
  - The documents disagreed on whether a manifold frame has a plain probe output (D1).
  - `Plan()` could not express today's behaviour (D2).
  - A plan sized by `fill` broke its own budget on the example's other calls (D9), and `fill` underpredicted (D10).
  - The executors were not interchangeable (D11), and component identity is more than letter plus grade (D13).
  - Pairing fails in a manifold frame at the plain and residual grades (D6).
  - "Tails are not gauged" holds only for unsquashed frames (D7).
  - The mockup kept the reference cycle it warned about (D14).
  - Suggestions: nested loop levels (D17), the generated graph as the only third layer (D18), the loss kept out of
    the sampling layer (D22).
- **Review 2, fit with the library.** The proposal "cut against three things the library treats as settled":
  - plain-tuple backend data (F2);
  - literal grouped subscript strings, which three test suites scan for (F1);
  - a CG solve compiled whole with the Hessian product inside it (F3).
  - Several proposed savings "were already measured and deliberately not built" (F15, F21).
  - Tails above 1 already worked (F12).
  - The names collided with the glossary (F4).
  - Most of the outer-block benefit was reachable through existing hooks (F20).

### 3.5 How the design changed after the review (DESIGN_AFTER_REVIEW section 2)

- **No graded container.** Every variable is its own array; every function takes exactly the arrays it reads. The
  generic graded program is kept only as the derivation and test twin (it became `tests/_generic_twin.py`).
- `evaluate` became `sampling_variables(kind, frame, sample, plan, want=(names), name=array, ...)`. It returns a
  tuple aligned with `want`, and held variables are passed as keyword arguments, one per variable.
- The `Plan` became `SamplePlan(hold, scans, scan_sites, vectorize_sites)`: an ordered tuple of `SampleScan(axes,
  hold)` over axes of the sample stack, inside the compiled program. The user pads and reshapes, so chunk sizes are
  array shapes and the compile keys are structural. There is no executor and no orders or association option.
  `LocalModel` carries the plan, with a default. `chunk_size` leaves the kind.
- The value is computed through the base point's own cores; the route through the frame's carriers was parked.
  Frame consistency became a diagnostic, with `(D, L)` the authoritative base point.
- Weighted least squares is built into `sampling_variables` (against D22).
- New names: grades `_dot` and `_tilde` (see 3.6); terms `xi_term`, `mu_term`, ...; per-site functions `*_step`;
  drivers `left_to_right` and `right_to_left`; outputs `z`, `r`, `f`, `g`, `Jp`, `JtJp`, `Kp`, `Hp`,
  `r_block_sumsq`, `Jp_norm_sq`.
- The consumer requirement (T3Polynomial) was made binding.
- Two stages: stage 1 is scans around today's kernels through an adapter; stage 2 is the kernel refactor.

**Then the redirection of 2026-11-15** overturned the parts resting on compatibility or staging:

- Taylor coefficients replace derivatives everywhere.
- The two stages were set aside.
- A plan setting for how a product of two full jets is taken over the orders came back (target 2.9).
- The contraction order went into the plan (target 5.5).
- Centers and consistency were redecided (4.1, 4.2).
- The notation changed again on 2026-11-15, 23:23.
- On 2026-11-17 jets were generalized to one jet group `J` of any number of axes, with no `pp` argument. This
  overtakes the form `probe(ww, pp=None, order=0)` (README l.87-93).

### 3.6 Concepts from these documents that are still current

The latest statement wins. The current authorities are `SAMPLE_VARIABLES.md`, `TARGET_DECISIONS.md` and the code.

- **The network, bond numbering `0..d`, and the four letters `xi`, `mu`, `nu`, `eta`.** Kept (`SAMPLE_VARIABLES.md`
  l.37, l.91: `mu[i]`, `nu[i]` sit on bond `i`, `i = 0..d`).
- **Grade marks `_dot` (varied in the cores along a direction) and `_tilde` (varied in the samples along the
  seed).** Kept. **The letter under the tilde moved**: `xi_tilde` is the old `deta_tilde`, the multiplier of the
  `eta` constraint; `eta_tilde` is `dxi_tilde`/`dxi_hat`; `mu_tilde` is `tau_tilde`; `nu_tilde` is
  `sigma_tilde`/`sigma_hat`. The maintainer's condition was that this be spelled out wherever the names are
  introduced (DESIGN_AFTER_REVIEW 3.2). Since 9.6 a dot in the frame's form carries a basis: `xi_U_dot`, `mu_R_dot`,
  `nu_L_dot`, `eta_D_dot`. The old auxiliary `gamma` is `nu_L`.
- **Output names.** `z` is the output for every kind; `r` is the unweighted residual; `f` is half the weighted sum of
  squares; `g` is `J^T r`, the blocks `(V_tilde, H_tilde)` seeded by `omega^2 r`; `Jp`; `JtJp` (Gauss-Newton);
  `Kp` (the curvature part of the exact product); `r_block_sumsq`; `Jp_norm_sq`. **`Hp` never means
  Gauss-Newton**, and it is assembled by `LocalModel` from `JtJp` and `Kp`.
  - The blocks are those before the gauge projection: the projection, the lift and the tangential curvature stay in
    the geometry (DESIGN_AFTER_REVIEW 4.9).
  - The code has `sampling_variables` and steps `xi_step`, `mu_step`, ..., `Jp_norm_sq_step`, `r_block_sumsq_step`,
    `V_scatter_step` (`t3toolbox/backend/sampling_steps.py`, `sampling_variables.py`).
- **Explicit functions, static readability.** "This is not for the compiler; it is for the reader of the code"
  (README l.405). This became ground rule 0.5. The term functions are not separate functions in the code: each step
  is a `contractions.jet_contract` call with a literal grouped string (target 5.4; e.g. `mu_step`,
  `sampling_steps.py` l.91-102). So the strings stay visible to the test suites that scan for them (F1).
- **Why no direction words.** "Leftward" can be read as the side or as the direction of travel. In prose write
  "`mu`, the left edge variables, swept left to right" (DESIGN_AFTER_REVIEW 3.3).
- **Start values** (DESIGN_AFTER_REVIEW 4.5): plain sweeps start from ones, dot sweeps from zeros, probe tilde
  sweeps from zeros, apply/entries tilde sweeps from the seed times ones at the right boundary, and tilde-dot sweeps
  from zeros. Each start takes the dtype of the sweep's operands. The carriers are read against a zero carry and must
  be finite.
- **Kinds share steps.** Apply and entries use the probe kind's step functions. Entries alone gathers `xi`; the
  output is the last `mu`; the seed is one scalar per sample at the right boundary (DESIGN_AFTER_REVIEW 4.6;
  `kind_readout_check.py`, 8e-16).
- **Pairing holds** at all four grades in the corewise frame, at the dot grade in a manifold frame, and at the tails
  only for plain and tilde (D6).
- **Reuse identities** (EVALUATOR "Frames and reuse").
  - `nu` through `L` equals a bond-sized gauge matrix (library's `T`, proposal's `S`) times `nu` through `R`, and
    likewise for the tilde grade.
  - For apply/entries, `nu_tilde` equals the scalar residual times plain `nu`.
  - The probe value can be read off the frame's components and the Tucker carriers (1.7e-15). This route came back
    as an option in 4.1.
- **Taylor coordinates everywhere, converted once at the boundary, data and weight together.** This is what
  T3POLYNOMIAL_JET_USE recommended (its option (i)). The library now says so in the docstring of
  `prepare_probe_derivative_data` (`t3toolbox/backend/jets.py` l.1470-1490), including the recipe "convert the data
  first, then compute the weight" and the warning about the equalizing weight's floor.
- **The maintainer's standing requirements and preferences** (README l.346-417; most became ground rules 0.1 to 0.8
  of `TARGET_DECISIONS.md`):
  - no loss of performance, including memory at large sample counts;
  - tails above 1 must work naturally;
  - simplicity, mathematical elegance, no special cases, "not biased by the existing code";
  - a framework for performance choices, with "no decisions from small-scale tests", because the target is "far
    larger problems, sharded across large numbers of GPUs";
  - tolerance tests for numerical operations, bitwise tests for structural ones;
  - keep it simple and avoid state ("a design principle, not a hard rule");
  - "fill the available memory" is not the preferred sizing rule;
  - a lean (not a decision) towards larger outer chunks over more caching;
  - per-sample residuals returned only on request;
  - names must not be generic;
  - tuples of axis indices, not counts of leading axes;
  - help the user choose what to hold, with a table in the docstring.

## 4. Decisions

Sources: `REVIEW_DECISIONS.md` is abbreviated RD (entry number), `DESIGN_AFTER_REVIEW.md` DAR, `TARGET_DECISIONS.md`
TD. "In force" reflects what I could see; TD rows are cited for later changes and are covered by another survey.

| Source | Decision | Who | Firm | Purpose / limit | In force? |
| --- | --- | --- | --- | --- | --- |
| README Status l.25 | The graded-messages approach is right; the library should eventually take this form | Nick, agreeing to a recommendation | firm | none stated | yes |
| README l.27 | Not to start until the maintainer says so, so as not to interrupt other features | Nick, agreeing (paraphrased) | firm | until he says | no: started 2026-11-16 |
| EVALUATOR "Decisions" (2026-11-14, before the review) | The plan is passed to every call; held components are a separate argument `have`; `want`/`have` are call arguments and the plan has no `keep` field; per-sample residuals only on request, folded into `want` | Nick, agreeing to a recommendation (README l.379-389, "Decided") | firm at the time | residuals: "they can be very large, and sometimes only the objective is wanted" | partly: amended by RD 3 (plan carried by `LocalModel`) and RD 6 (keyword arguments); where the plan lives is Part 2 (TD 7.3) |
| EVALUATOR "Parked ideas"; README l.390 | `xi` computed once per sharing group when the group's modes get the same sample vector: parked | Nick, his own words (paraphrased in README: "low priority and not worth it at this time") | tentative ("may or may not be revisited") | gain small; the uniform layout is the real work | parked (TD 8.5) |
| RD 1; DAR 5.1 | No executor concept; the loop over chunks is a scan over a sample-stack axis inside the compiled program; the user pads and reshapes; axes named as a tuple of indices | Nick: "a user of this feature can handle the generality, and this kind of generality tends to pay off later" | firm ("LOCKED IN", RD 2) | a host loop remains only for numpy and streamed data | carried to Part 2 (TD 7.x); not built |
| RD 1 "Consequences accepted" | Block sizes leave the plan; entries padding uses a 0/1 mask; the pad helper belongs to the kind; sharding is the user placing the chunk axis | orchestrator (Claude), "not objected to" | not recorded | none | **REVISIT** (d): agent proposals recorded as accepted by silence; Part 2 |
| RD 2 | One mechanism for outer chunking, inner chunking and holding: an ordered tuple of levels (later `SampleScan`) | Nick, agreeing to a recommendation | firm ("LOCKED IN") | evidence: `levels_jax_check.py`, virtual CPUs only | Part 2 |
| RD 2; DAR 4.6 | Entries padding: a 0/1 mask (moved from the seeds to the readout, RD 9) | Nick, agreeing, with a reservation: the mask "gives me pause"; "accepted for now" | tentative | revisit "if a cleaner way ... turns up (for example an index value that gathers a zero column)" | **REVISIT** (c): reservation on record; the readout form "has not been rerun" (DAR 10.1 #3); padding is TD 7.5, Part 2 |
| RD 3; DAR 2 | `LocalModel` carries the plan, with a default | Nick, deciding against his own reservation that the plan "is a solver parameter, not part of the local model" | firm at the time | threading it through about 25 optimizer functions was "too much" | **REVISIT** (a): conflicts with his stated view of what the plan is; TD 7.3 still open |
| RD 4 | A per-variable site option (scan or vectorize over sites), defaulting to each kernel's present choice | Nick, agreeing to a recommendation | not recorded | decidable from scratch-per-sample figures; hardware constants not measured | Part 2 (TD 5.3) |
| RD 4 | No option for jet orders; association order stays out of the plan (F5) | Nick, agreeing to a recommendation | firm at the time | "vectorized over orders" is the dense `trs` form the library removed in 2026.3.0 | **REVISIT** (c): both reversed, orders by TD 2.9 (2026-11-15) and contraction order by TD 5.5 (2026-11-16) |
| RD 5; DAR 6 | `chunk_size` removed from the sampling kind; two stages (adapter first, kernels second) | Nick: removal decided ("when is not important"); stages "ambivalent ... accepted on trust" | removal firm; stages tentative | none | removal done (kinds deleted in K0; only a P16 translation stub remains in `t3toolbox/optimizers.py` l.150-175, "removed in P17"); stages set aside 2026-11-15 |
| RD 6; DAR 4.1 | No graded container anywhere: no dicts, and no fixed-slot tuples with `None` slots; every variable is its own array; the generic program is the test twin only | Nick, his own words (2026-11-14): "This is not for the compiler; it is for the reader of the code" | firm | static readability | yes (ground rule 0.5) |
| RD 7; DAR 4.4 | The value is computed through the point's own cores; the route through the carriers is parked; consistency is a diagnostic; `(D, L)` is authoritative; `to_t3` noted, unchanged | Nick, agreeing to a recommendation ("all four points") | firm at the time | carriers are unguarded and have no channel in the geometry protocol | **REVISIT** (a)(c): reversed by TD 4.1 (optional carriers `Vc`, `Hc` give the value; wrong carriers raise in safe mode) and TD 4.2 (consistency is a safe-mode precondition), which conflicts with the contract catalog's precondition/caveat test (F7). `to_t3` still reads `(D, R)` (`t3toolbox/frame_variations_format.py` l.721-731) |
| RD 8; DAR 3 | Names: `sampling_variables`; `_dot`/`_tilde`; `_term`/`_step`; `left_to_right`/`right_to_left`; outputs `f r z g Jp JtJp Kp Hp`; `Hp` never Gauss-Newton; kind as a plain string; `SamplePlan`/`SampleScan`; "chunk", "scan", "hold" | Nick, settling names "one at a time"; `Hp`: his own concern; `_tilde`: his condition | firm | `JtJp` preferred to `HGNp` (no `H`, composes with `Jp`) | mostly; the variable names were revised by TD 9.6 |
| RD 8 | `gamma` is an auxiliary variable with its own letter; `nu` means only the frame's | Nick's view | firm at the time | none | superseded: `gamma` is `nu_L` (TD 9.6) |
| RD 8; DAR 3 | The name table becomes an enumerated token map, checked by script against the glossary's symbol table | orchestrator (Claude), following the store-rename ruling of 2026-11-11 | not recorded | — | unknown (DAR 10.4 "work not done"); see section 5 |
| RD 9; DAR 4.8 | Weighted least squares built into the sampling layer, against review 1's D22 | unclear (DAR 10.1 #5: "decided against a reviewer's finding in one exchange") | not recorded | fusing `f` and `g` needs the residual inside the chunk scan | **REVISIT** (b)(d): fixes the loss at this layer; reaffirmed in a new form by TD 3.6 (the engine takes `y` and an optional weight) |
| RD 9; DAR 5.2 | A top-level `hold` with a lean default (the frame sweep, plus `r` only in exact mode) | Nick ("chosen by the maintainer") on a late proposal | tentative per DAR 10.1 #4 | answers F9 | **REVISIT** (c): flagged by Claude as a behaviour change introduced late; Part 2 (TD 7.2) |
| RD 9 | Tails: boundary vectors are ones sized by the tails of the cores passed; "must not regress" | Nick, agreeing ("adopted as the library does it") | firm at the time | — | widened by TD 4.4 (arbitrary tails, unchecked); an audit of functions requiring squashed tails was left for later |
| RD 9; DAR 5.6 | Sizing: an estimator is told which calls it serves, sizes for the worst, confirms from the compiled memory analysis | Nick, agreeing | tentative ("Not designed") | caveat: T3Polynomial avoids `chunk_size='auto'` for its ~4 compiles per Newton solve | **REVISIT** (c): the caveat was found afterwards; Part 2 (TD 7.6) |
| RD 10; DAR 7 | The end state must let a consumer (T3Polynomial first) use every addition without rewriting the optimizers or changing T3Toolbox | Nick, his own words (2026-11-14, paraphrased in DAR 7) | firm | profiling T3Polynomial straight after the refactor | yes (ground rule 0.4) |
| RD 10; DAR 4.7 | Taylor coefficients inside only; derivative conventions kept at the boundary | orchestrator (Claude), adopted that evening | firm at the time | "no user-visible convention has to change" | overturned 2026-11-15 (RD 12, 13) |
| RD 11 | Pause: "I feel like we are cutting corners here for expediency. Let's slow things down and plan everything right." | Nick, his own words (2026-11-14, 22:19) | firm | — | became the working method |
| RD 12 | Compatibility is not a criterion; the target is decided before the sequencing | Nick, his own words (2026-11-15, 02:32; quoted in 6 below) | firm | "a major and breaking change ... we must embrace it" | yes (ground rules 0.1, 0.2) |
| RD 12, 13 | Taylor coefficients replace derivatives everywhere; derivative mode is one adapter at the outer level of fitting | Nick, his own words: "Taylor coefficient is better. It should replace the derivatives" (2026-11-15) | firm | "The user can ask for the old derivative mode ... we make it happen by scaling and weighting" | yes; the adapter later moved out of the fitting layer (TD 8.4, per COMMIT_HASH_MAP row 67) |
| RD 13 | Order 0 is the one-coefficient case of the jet functions, on a condition | Nick, his own words: "If we can make this work without sacrificing performance for order-0, then we should do it" | conditional | no extra order axis created and squeezed | adopted; whether the order-0 performance condition was ever measured: Part 2 benchmark (TD "Carried to Part 2" #3) |
| COMMIT_HASH_MAP | Commits authored by NickAlger with Claude as co-author; history rewritten and force-pushed | Nick, his own words (instructions of 2026-11-16, 17:07 to 17:17) | firm | — | yes |
| T3POLYNOMIAL_JET_USE §3 | Option (i): Taylor coordinates everywhere, conversion once at the consumer's seam, data and weight together | agent (recommendation) | not recorded here | the decision itself is in `DATA_METRIC_PLAN.md` Q7 (another survey) | adopted (library docstring, `jets.py` l.1470) |
| PROPOSAL "Each family is a canonical form" | Keep `d` cores per frame family; reject the minimal `d-1` | orchestrator (Claude), matching Nick's earlier design (README l.357) | firm | rectangular storage, no special site | yes (TD 1.2: frame stores off limits) |

Routine post-review triage, not one row each (RD 9; DAR 11): D3, D4, D5, D6, D8, D14, D16, D19, D20, D21, D23 and
F12 to F16, F18, F19, F22 were "fixes needing no decision". D12 was adopted: validate `want` against the graph, and an
unread input is an error. D15 was adopted: carriers are read against a zero carry. F10 was left open.

**Claude's own list of decisions taken too fast** (DAR 10.1, "the list is Claude's, not the maintainer's"). Ten
items: the stage-2 wiring; the Taylor convention inside; the entries mask; the top-level `hold`; weighted least
squares inside; automatic sizing; `nu_L` as public; the kind as a string; the site option; dropping
`Plan.orders`. All are covered by REVISIT rows above or were reopened in TARGET_DECISIONS.

## 5. Open items

Each item names its source and when it is scheduled. "Status unknown" means I could not tell from my documents or a
quick look whether it was picked up later.

### 5.1 Performance and execution (most belong to Part 2)

1. **Performance parity with 2026.5.0 is unproven.** The kernels "were derived by hand for efficiency, including
   memory at large sample counts. The refactor must match them" (README l.348). The proposal's main risk (PROPOSAL
   "Risks"). The fused GEMMs, the memory-lean order scans and the chunked assemblies must survive; this needs
   benchmarks on the uniform jax path at realistic sizes. Partly picked up: Part 2 benchmarks against 2026.5.0 on CPU
   and a GPU pod (TD "Carried to Part 2" #3, measured slowdown note). **Part 2.**
2. **No sample chunking exists on the branch now.** `estimate_chunk_size`, `max_chunk_size_within`,
   `_wchunked_sum` and `docs/chunking.md` are gone from the code. `chunk_size` survives only in the P16 translation
   stub, to be removed in P17. Until Part 2 builds `SamplePlan` scans, the 2026.5.0 memory control for large `W`
   (the probe-derivative transpose and two-hole chunking) has no replacement. Source: my check of the code against
   DAR 5 and 6. **Part 2; flag for the orchestrator.**
3. **Where the plan lives and how it reaches the jitted CG** (`hvp(p)` takes one argument; F3, RD 1 "still to
   settle", RD 3). Also: reconcile with decisions 1 to 3 of `dev/sharded_fitting_plan.md` (`shard_map` around the
   whole step, `psum` at the reductions). Does that design still stand (review 2 Q2)? **Part 2 (TD 7.3, 7.7).**
4. **Sizing the outer chunk.** "Predict, then confirm at the chosen size" (D10). Confirming by compiling costs
   about 4 compiles per Newton solve, which T3Polynomial already avoids, so it "should be opt-in and reusable across
   levels. Not designed" (DAR 5.6). **Part 2 (TD 7.6).**
5. **The site option.** Which variables can be scanned over sites was "not enumerated or tried" (DAR 9); its
   representation and scope are not worked out (DAR 10.1 #9). **Part 2 (TD 5.3).**
6. **The default held set.** The lean default (frame sweep, plus `r` in exact mode) is a behaviour change (DAR
   10.1 #4). EVALUATOR l.288 suggests that in exact mode the residual grade is worth taking from the gradient pass.
   F15 gives the library's own numbers: holding residual-dependent state costs about +60% of the jet sweep resident,
   for about 10 to 15% of the two-hole; the `nu` re-sweep is 1 to 3%. **Part 2 (TD 7.2).**
7. **Algebraic fusion of the Gauss-Newton product for probes.** With an orthogonal frame and a gauged tangent,
   `xi_tilde` (seeded by `Jp`) equals the frame's `eta_D_dot`. The Tucker term then reduces to two `n x n` Gram
   matrices, with no intermediate of ambient size: 5e-16 (EVALUATOR "Two kinds of fusion"; `scripts/gn_fusion_check.py`).
   It needs a composed product hook. It is unchecked with weights, jets or a tangent stack, and it does not apply to
   the corewise frame (F11). **Not found in TARGET_DECISIONS or PART1_PLAN: possibly lost. Unscheduled (Part 2
   candidate).**
8. **Cheaper alternative rules in the graph** (EVALUATOR "Open questions"): `nu` through `L` as the gauge matrix
   applied to `nu`; and for apply/entries, `nu_tilde` as the residual times held plain `nu` (a multiplication in
   place of a sweep). Should the engine choose between rules? D20 suggests resolving such choices before the walk.
   **Status unknown; Part 2 candidate.**
9. **Compilation per `(want, held)` pair under jit** (EVALUATOR "Open questions"). **Status unknown; Part 2.**
10. **The EXECUTION_PLANS open questions** (l.231-238):
    - the priority for spending memory (the lean: outer chunk before holding);
    - whether a timed `measure` policy is wanted at all;
    - which executors come first, and how streamed data enter;
    - reduction order and accumulator precision over very many chunks;
    - measurements on target hardware: `eta_axes.py` and `sweep_blocks.py` "need a GPU run before any default beyond
      `current` is chosen";
    - a size-aware numpy contraction path (now known to cause Part 1's measured slowdown, TD "Carried" #1).

    Further choices named there (l.59-65): padding the last chunk so one trace serves any count; several sweeps in one
    scan; float precision. Also: held variables kept in host memory and fed a chunk at a time ("not tested",
    l.155); and record the chosen plan with each run so a result can be reproduced (l.168). **Part 2.**
11. **Tests the plan design called for** (DAR 8; D23):
    - plan invariance, including a sample count not divisible by the chunk;
    - no reference cycles after a call;
    - peak memory within budget for every call a sizing function claims to serve;
    - memory affine in the chunk size;
    - plan validation at construction. **Part 2.**
12. **Bond arrays of length `d+1`**: per-site maps read `mu[:-1]` and `nu[1:]`, which are copies on jax (PROPOSAL
    "Performance"). Whether storage is `d+1` arrays or `d` core inputs plus a terminal behind a view was README open
    question 2. `SAMPLE_VARIABLES.md` fixes the naming (bonds `0..d`); the storage and its cost: **status unknown.**
13. **Generated or memoized scan bodies must be keyed on a hashable structural specification**, or eager jax
    recompiles every call (README l.489; F6: quantize any policy-produced sizes). **Status unknown; Part 2.**

### 5.2 Frame, tails, consistency

14. **`T3Frame.to_t3` reads `(D, R)` while the backend reads `(D, L)`.** RD 7 recorded `(D, L)` as authoritative,
    noted `to_t3` for the maintainer, and proposed no change. The code is unchanged today. Was the authoritative family
    settled by TD 4.1? **Status unknown; unscheduled.**
15. **Which functions require frame consistency** (TD 4.2 made it a safe-mode precondition "checked only where
    needed"; the list is an "open detail" in the TD header). Per F7 this needs an amendment to
    `docs/contributor/numerical_contract_catalog.md`, because under the catalog's own test consistency is a caveat. The
    non-dense check exists (`T3Frame.consistency_residual`). **Status unknown; likely P19 docs or later.**
16. **An audit of functions that require squashed tails**, left for later on 2026-11-16, 02:16 (TD l.1061-1063;
    COMMIT_HASH_MAP row 41). Background: D7 (default frames squash tails to 1, so a point and its frame need boundary
    vectors of different sizes); review 1 Q6; review 2 Q8. **Unscheduled.**
17. **Default boundary vector on the padded uniform path**: ones (relying on masked cores) or the tail's rank mask
    (README open question 4; PROPOSAL "Open questions"). **Status unknown** (the packing arc may have settled it).

### 5.3 Tests and verification

18. **Exact-equality assertions to sort** into structural (keep exact) and numerical (move to a tolerance), per the
    maintainer's testing rule: 37 + 17 + 9 (README l.458) plus 36 + 24 + 10 (F14). **Status unknown** (mentioned in
    `dev/HANDOFF.md` and `PART1_PLAN.md`; not checked).
19. **The pairing identity as a test**, with D6's corrected scope (all grades corewise; dot grade on a manifold
    frame; tails for plain and tilde only). PROPOSAL "Order of work" step 1. Tests mentioning pairing exist
    (`tests/test_jet_contract.py` and others); whether this identity is among them: **status unknown.**
20. **F1 follow-ups**: keep the literal strings inside `contract(...)` calls so the call-site check sees them, and pin
    them in `HISTORICAL` of `tests/test_contractions_interpreter.py`. "Implementation-time items" (RD 6).
    `implementation/LOG.md` mentions `HISTORICAL`. **Probably done; verify.**
21. **F19's list**:
    - tests indexing the sweep tuple (`tests/test_dispatch.py` l.1179; `tests/backend/test_uniform_curvature.py`
      l.581);
    - the closed-form floors `_jet_floor_bytes` and `_two_hole_jet_floor_bytes`;
    - dispatch rows for each new public backend function (a recorded rule in `dev/HANDOFF.md`);
    - a run on the jax 0.4.30 / numpy 1.26 floor.

    **Status unknown** (most likely handled slice by slice).
22. **The name token map** checked by script against the glossary's symbol table (RD 8; DAR 10.4). **Status
    unknown; P19 (docs) at the latest.**
23. **High-order tests need many modes**: probe derivatives vanish above order `d-1` (PROPOSAL l.368; README l.488).
    A standing caveat for P17 to P19 tests.
24. **Not verified in this phase** (DAR 9), most since built in Part 1: the explicit form on the uniform layout,
    `K`/`C` stacks, jit. **Still unknown to me:** `Kp` for apply and entries; apply with jets (entries became order 0
    only on 2026-11-17); eager jax and compile time of nested scans (**Part 2**).

### 5.4 API, documentation, paper

25. **The four real losses of the removal case** (API_IMPACT l.136-141):
    - the paper correspondence (Algorithm 7 to `compute_sigma` becomes a table; TD's branch list has "the
      paper-to-code notation map rewritten");
    - independent oracles (generated or shared terms cannot check themselves, so the dense oracles carry more weight;
      partly answered by `tests/_generic_twin.py` and the reference module);
    - derivative-valued outputs (answered by `probe_taylor_to_derivatives`);
    - inspectable sweeps.

    **Paper map: P19 or later; others answered in part.**
26. **The two TeX notes** (`docs/symmetric_probe_derivatives.tex`, in binomial form, "a core source" of the toolbox
    paper; `docs/exact_hessian_two_hole.tex`), and the 7 example scripts that fit derivative data and need a one-time
    `t!` rescale (API_IMPACT l.118-125). `PART1_PLAN.md` l.2496 and l.2517 plan both TeX notes for P19
    (`symmetric_probe_derivatives.tex` archived). **Examples: status unknown; P19.**
27. **API_IMPACT "Not covered"** (l.158-163): downstream code calling backend kernels by name; how
    `padded_frames.py` and `uniform_padded_frames.py` treat the carriers (not read); `dev/` tooling such as the rename
    scripts. **Status unknown; unscheduled.**
28. **The Claude doc** (`PvTCvDZBKaPKqRTnntH42s`) is "far behind the files" and must not be read for the state
    (README l.200). Retire or mark it. **Unscheduled (consolidation).**

### 5.5 Backlog items that change the premises (F17, "never discussed")

TD lists F17 under "After the target", on purpose (TD l.3144-3146). Each item:

29. **float32 end to end.** A ready patch exists
    (`dev/archive/curvature_impl_review_2026-10-29/slices/float32_end_to_end_followup.patch`) and still sits in the
    `dev/HANDOFF.md` backlog. It touches the plain scan starts, which became the engine's start nodes. The rule: each
    start takes the dtype of all its scan's operands (DAR 4.5 adopts it). Is the patch still applicable on the
    branch? **Status unknown; after Part 1.**
30. **The data-shaped (per-sample) residual weight.** Wanted by T3Polynomial since 2026-09 (SCALING_SURVEY §2,
    open-issue 29). Picked up by the data-metric arc's "full weight" `(J+1, W, 1)` per mode (T3POLYNOMIAL_JET_USE §4,
    "Served"). **Probably resolved (M arc).**
31. **Sharded fitting** (F3; `dev/sharded_fitting_plan.md`). **Part 2 (TD 7.7).**
32. **The toolbox reference paper** (`dev/paper_scope.md`): the Taylor decision had to precede it (review 2 Q9). It is
    now taken; the paper must be written in Taylor form. **Unscheduled.**
33. **The codebase-wide style audit** announced in the 2026-11-02 handoff ("Nick's own read first; breaking
    release"). Not found in the later plans I checked. **Status unknown; unscheduled.**
34. **The leftover-chunk overshoot** (a remainder chunk allocated on top of the full one; `max_chunk_size_within`
    overshoots ~2x). Still in `dev/HANDOFF.md`'s backlog, but the machinery it names was deleted on the branch.
    **Probably moot; it bears on padding the last chunk in Part 2.**

### 5.6 Ideas parked or left off this arc

35. **`xi` once per sharing group for shared sample vectors** (EVALUATOR "Parked ideas"; `scripts/parked/`).
    About fifteen lines on ragged cores. The real work is the uniform layout (a gather), a safe-mode check of equal
    sample vectors and equal `D`, and the group map in the compile key. The larger version (tied `xi_dot`, the
    Tucker assembly per group) needs core-sized maps from the geometry inside the engine. It applies to
    T3Polynomial's main fit (`ww = [xh]*degree + [omegas]`). **Parked (TD 8.5).**
36. **Forward-only probing** (the probe kind with only some outputs; "not hypothetical" per
    `dev/OPEN_QUESTION_extension_surface.md`) would be one more declared graph (DAR 6). Left off this arc on
    2026-11-16, 02:28 (TD l.1062, l.1620). **Unscheduled.**
37. **Iterate-dependent weights** force a recompile in 2026.5.0, because the weight was a static field of the kind.
    In the engine the weight is an input array; "Not tested" (DAR 6). **Status unknown** (the M arc made weights
    data; whether a changing weight avoids recompiles was not checked here).
38. **`dev/OPEN_QUESTION_extension_surface.md`** is to be "given its resolution" (TD header, "For the branch"). The
    `gn_product` hook and `want`/`held` widen that surface (F11). Also on that list: amend
    `docs/contributor/precompute_and_caching.md` where it says a held object costs no memory. **Status unknown;
    likely P19.**

### 5.7 Downstream: T3Polynomial (from T3POLYNOMIAL_JET_USE and SCALING_SURVEY)

39. **What breaks, loudly, in T3Polynomial** (JET_USE §4):
    - the bare `(J+1,)` weight vector (`s05`, `s00`, `tests/test_fitting_recovery.py:51`), rejected since target
      2.5;
    - `tests/test_jets_identities.py`, which uses `sd.dense_probe_derivatives` as the oracle;
    - scripts on private backend API (`topt._geometry_ops`, `bfit.probe_derivatives_kind`, `kind.transpose` with
      `omega^2` inside);
    - `docs/offset_orders.tex` and `jets.py:28-37`, which need their Taylor forms.

    Also from my checks: its call `newton_cg(geometry, 'probe_derivatives', (ww, pp), data, x0, order=, weight=)`
    and its `{'chunk_size': None}` in `newton_kwargs` (RD 10) go when the old call form is removed in P17. **After
    Part 1; T3Polynomial's to do.**
40. **What breaks silently in T3Polynomial.**
    - If T3Polynomial converted to Taylor only at the `newton_cg` call, its ~20 comparisons of model outputs against
      stored derivative `fit.data` would be wrong by `j!` per slot. So would `x06`/`x07`'s hand residual, and a
      derivative-data weight beside Taylor data (24x too low at slot 4, 576x in the objective).
    - `kappa_auto` grows by `(J!)^(1/J)` (2.21 at `J = 4`) if `ProbeFitData` moves to Taylor coordinates, and `kappa`
      is not loss-neutral. "T3Polynomial's to pin, not the library's."

    **After Part 1; downstream.**
41. **Terminology hazard at the source.** The `implicit_probing` README calls its outputs "a Taylor coefficient",
    though they carry no `1/k!`. That is exactly where a user is told their data are already Taylor coefficients. I
    found no mention in the library's docs. **Status unknown; P19 docs candidate.**
42. **Test case worth keeping.** T3Polynomial's input edges (`n+1`) differ from its output edge (`m`), so its
    production `uniform_jax` runs exercise the packing path (`pack_batch`, `t3toolbox/backend/uniform_fitting.py`
    l.39). Its per-component e0/z balance is served only by size-1 sample axes in the full weight (JET_USE §4).
    **Status unknown.**
43. **Requirements on the weight** (SCALING_SURVEY §4):
    - a weight of exactly zero must remove a block entirely (how dead cells are masked);
    - per-sample weights (item 30);
    - "the loss and the score are different objects", which bears on what the display and diagnostics read (TD 8.4,
      decided).

    **Probably resolved; verify the zero-weight behaviour.**
44. **Consumer acceptance list** (DAR 7, "draft, not yet agreed in detail"):
    - a `plan=` keyword on the frontend `newton_cg` reaching `Problem` and `LocalModel`;
    - chunking of the sample, the data and the validation pair from that call;
    - all three backends with jit, a sharing geometry, `padded_from`, the exact Hessian and the verbose display.

    `newton_cg`'s signature has since changed (TD 8.1 to 8.4: `newton_cg(geom, oracle, batch, x0, ...)`).
    **Not agreed; Part 2 (and re-derive against the new signature).**

### 5.8 Raised here and resolved later (listed so nothing is lost)

- README open question 6, adapters or removal: removal (ground rule 0.1; TD 6.3). Question 7, which Hessian first:
  both are built in Part 1.
- Question 1 (grade suffix) was decided 2026-11-14 (`_dot`, `_tilde`). Question 3 (the authoritative family) was
  decided in RD 7 and reopened by TD 4.1 (item 14). Question 5 (the public jet convention) was decided as Taylor
  everywhere.
- D13 / have-validity: TD 6.5 "held variables are trusted, shapes are checked".
- F9: `r_block_sumsq` and `Jp_norm_sq` exist.
- Entries as a scatter-add in place of one-hot vectors (PROPOSAL l.222): `V_scatter_step` exists; the saving was
  never measured (Part 2).
- The docstring table of what to hold: TD 6.4 (`sampling_variables.py` l.74 onward carries it).
- The `K` and `C` stacks: TD 3.7.
- `chunk_size` off the kind: done.

## 6. Story material

- **Origin.** In a design conversation on 2026-11-13/14, Claude read the sampling kernels and found that every one of
  them is "one of seven site rules, evaluated at one of four grades". From that came the proposal "to write those
  rules once and derive everything else from them" (PROPOSAL "Summary"). The maintainer judged the explicit term-list
  layer "very clean" (README l.362) and decided "this is the right approach", but not to start yet.
- **Overreach and the reviews.** Within a day a whole performance framework was added on top (`Plan`, executors,
  policies, `evaluate(want, have)`). Two reviewer agents agreed that the algebra was sound and that "the weak part is
  the layer added last" (review 1). Review 2 found that "several of the proposed reuse savings were already measured
  and deliberately not built". Claude, on `Plan.orders`, admitted: "I had not read that record when I put the field
  in" (RD 4). The resume instructions afterwards said to "read the library's own records before proposing anything"
  (README l.257).
- **One fast evening, then a stop.** On 2026-11-14 the maintainer took ten groups of decisions in one evening, then
  stopped: "I feel like we are cutting corners here for expediency. Let's slow things down and plan everything right."
  (22:19).
- **The diagnosis** (2026-11-15, 02:32): "We are relying on preserving old behavior as a crutch, instead of doing the
  hard work of deciding what stays and what goes from first principles reasoning. This is a major and breaking change
  with a wide blast radius, there is no way around that, we must embrace it." And: "We are focusing too much on the
  sequencing of phases of the refactor (how we will get it done), before we have fully decided on the target (what we
  want to do)." On jets: "Taylor coefficient is better. It should replace the derivatives, and the associated edge
  variables should be first class citizens ... If we designed the library from first principles knowing what we knew
  now, this is what we would have done."
- **The slower pace worked.** Of the session ending 2026-11-15, 05:53: going slowly "has really clarified things", and
  it was good "to see everything come together in a coherent mathematical framework" (README l.50-51).
- **The maintainer's guiding ideas on scaling** (2026-11-15, 16:19): "The first is what we are trying to do:
  approximate a function with a polynomial. The second is that the different terms in the polynomial depend on the
  length-scale in the problem; there is no a-priori way to say which is more important unless a length scale is
  given, and a natural choice of length scale is 1.0. The third is the empirical observation that normalizing to try
  to equalize the influence of each term in the objective seems to help the fit a lot." And "The current approach
  there should not be taken as an edict, but it can be a piece of evidence."
- **Lessons recorded** (README "Things learned").
  - A demand-driven evaluator held every component to the end of its chunk; declaring the graph lets each be
    dropped at its last read.
  - A self-referencing closure kept each chunk's arrays alive. Peaks were about double, and an earlier draft wrongly
    blamed probe size.
  - Two runs of the same timings differed by up to 70% per cell on a small busy machine.
  - `fill` underpredicted its own budget (D10).
- **The tilde puzzle.** Choosing `_tilde` meant the letter under the tilde changes meaning (today: adjoint of the
  named variable; proposed: variation of it, the multiplier of its partner). The maintainer accepted it on condition
  that this "must be spelled out for the reader" (DAR 3.2).
- **Pace and people.** About two days of design (2026-11-13 to 14), two reviewer agents (2026-11-14), one evening of
  decisions, about 1.5 days of target decisions (2026-11-15 02:32 to 2026-11-16 16:45). Editor and reviewer agents
  handled the notation change. A writer and a critic took four rounds on the Part 1 plan. The plan went from brief to
  approval in about 4.5 hours (16:57 to 21:16 on 2026-11-16). 81 commits were re-authored the same afternoon.

## 7. Doubts

- **Call counts disagree.** PROPOSAL counts 188 `contract` calls (117 strings) in the four files; review 2 counts
  194 by AST, 21 non-literal (F14).
- **README is stale as an entry point.**
  - Its status section ends at 2026-11-19, and its "How to resume" steps predate the implementation.
  - Its "Where things are in the current code" table names deleted modules.
  - Its contents table omits `PART1_PLAN.md`, the data-metric and packing documents, `SAMPLING_AUDIT.md`,
    `T3POLYNOMIAL_JET_USE.md`, `COMMIT_HASH_MAP_2026-11-16.md`, `implementation/`, `packing_audit/` and three
    `reviews/` subfolders.
  - Its open questions 2 and 4 were never marked resolved.
- **Frame consistency flipped twice**: a precondition (PROPOSAL), then a diagnostic (RD 7), then a precondition again
  (TD 4.2). The last conflicts with the contract catalog's rule that a property governing only what a result means
  is a caveat, never enforced (F7). Not adjudicated here.
- **`(D, L)` "authoritative" but `to_t3` reads `(D, R)`** in the code today. I could not tell whether TD 4.1 changed
  the authoritative family.
- **DAR's header** says sections 3.5 and 4.3 were trimmed to `NOTATION_HISTORY.md`. Its section 4.3 tables are
  "hand-derived ... a draft", and its sections 5 and 6 (the plan, the stages) are overtaken without a section-level
  marker. A reader could take them as current.
- **README l.379 and l.414 disagree** on whether the plan is passed to every call; RD 3 explains the amendment.
- **"Value through the frame"**: EVALUATOR presents it as free, DAR parks it, TD 4.1 brings it back as an option.
  Which form the engine has today, I did not check.
- **The leftover-chunk overshoot** stays in `dev/HANDOFF.md`'s backlog but refers to machinery the branch deleted.
- **`__pycache__` in `scripts/review/`** (dated 2026-12-03) shows the scripts were imported recently, by the
  validator survey. Its `.pyc` files should not be archived as content.
- **I could not determine**:
  - whether the algebraic Gauss-Newton fusion (item 7) was ever considered after 2026-11-14;
  - whether the token map (item 22) or the exact-equality sort (item 18) were done;
  - whether the default boundary vector on the padded uniform path (item 17) was decided.
