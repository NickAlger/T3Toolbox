# Survey 26: the living handoff, the pre-refactor backlog, and the top level of `dev/`

Surveyed 2026-12-05 (read-only). Documents: `dev/HANDOFF.md` (read in full), `dev/README.md`, every other file at the
top of `dev/` (including two that were not on the assignment list because they appeared today:
`PROCESS_HANDOFF.md` and `OPEN_QUESTION_masking_mechanism.md`), the sections "Current state" and "Open questions /
TODO" of `CLAUDE.md`, and one row for `dev/archive/`.

**Vocabulary used below** (defined once):
- **The refactor / graded messages / Part 1**: the rewrite of the sampling layer (`probe`, `apply`, `entries`, their
  derivatives and transposes) on the branch `graded-messages`, in slices P0 to P20. **Part 2** is the planned
  performance work; **"Part 3"** is the maintainer's name for a possible slice of backlog work after Part 2 and
  before a release.
- **M arc** (M0 to M5): the data-metric sub-arc (weights, duality and typing of the data space). **K arc** (K0 to
  K7): the packing sub-arc (how ragged and packed/uniform per-mode objects cross the layers). **Jets** (P4a to P4d):
  Taylor-coefficient inputs and outputs of any number of axes, one jet group (its letter was `J`, renamed `P` in M0).
- **Ragged / uniform**: tuples of arrays of different shapes / the same padded into single arrays plus boolean
  masks. **Padding**: the uniform slots whose mask is `False`.
- **`block_weight` / `full_weight`**: the refactor's two residual weights (K1); the data metric is
  `M = gamma * block_weight**2 * full_weight**2`. The block weight is one number per block (probe `(d,)+F`, apply
  `F`, entries `()`); the full weight has the data's shape, with size 1 allowed only on stack axes.
- **Oracle**: the refactor's objective object (`LeastSquaresOracle`); the frontend optimizers now take
  `(geometry, oracle, batch, x0)` (`t3toolbox/optimizers.py:7`).
- **Floor leg / current leg**: CI's two test jobs (py3.9 / numpy 1.26.4 / jax 0.4.30, and py3.11 / numpy 2.4 /
  jax 0.10.2).
- **I-36, D-42, G-4, S7b, S9, E2, O2, R2-12 ...**: finding or decision codes of earlier arcs' review ledgers, all
  in `dev/archive/` (and the ledger `docs/contributor/deferred_and_rejected.md`).

---

## 1. Inventory

| path | what it is | dates | status | disposition |
|---|---|---|---|---|
| `dev/HANDOFF.md` | Living handoff: 2026.5.0 release, refactor resume blocks, backlog, gates, machine rules | 2026-11-15 to 2026-12-03 (last commit `d46c3c47`) | Head (l.29-257): `SUPERSEDED by` `graded_messages/implementation/K_ORCHESTRATOR_HANDOFF.md` and `dev/PROCESS_HANDOFF.md`. Lower half (l.259-503): `LIVE` | `FOLD`: backlog (§5 here), release gates, machine rules, standing constraints go to the consolidated documents; the head and "Where we are" are archived |
| `dev/README.md` | What `dev/` is for: top level vs `archive/`, the routing rule | 2026-06-21 | `REFERENCE` (its "one living HANDOFF.md" default no longer matches reality) | `KEEP` (refresh after the reorganization) |
| `dev/OPEN_QUESTION_extension_surface.md` | Standing question: what extension the fitting layer is meant to support | 2026-08-21, amended 2026-10-28 | `SUPERSEDED by` refactor decision 3.4 (`graded_messages/TARGET_DECISIONS.md:1604-1625`; `REVIEW_DECISIONS.md` entry 70): kinds closed in sampling, open extension point = the oracle. The file itself does not say so | `KEEP` until P19, which writes its resolution in and archives it (`PART1_PLAN.md:2526`); then `ARCHIVE` |
| `dev/OPEN_QUESTION_masking_mechanism.md` | Standing question: mask padding by multiplying or by selecting (`where`) | 2026-12-05 | `LIVE` (not on my list; appeared today) | `KEEP` |
| `dev/PROCESS_HANDOFF.md` | Orchestrator's account of how Part 1 was run, what went wrong, open process questions | 2026-12-05 | `LIVE` (not on my list; appeared today; read because it states the current state) | `KEEP` until the new process session has used it |
| `dev/paper_scope.md` | Scope of the toolbox reference paper (ACM TOMS), 11 groups, checklist | 2026-07-09 to 2026-10-28 | `REFERENCE`, partly stale (one checklist item done; group 6 describes the pre-refactor sampling layer) | `KEEP` (CLAUDE.md points to it) |
| `dev/glossary_naming_decisions.md` | Record behind `docs/glossary.md` (canonical names) plus the 599-row docs work list | 2026-11-10 to 2026-11-13 | `RECORD`; its naming decisions are `REFERENCE` | `FOLD` (the naming rule and the decisions table into `docs/contributor/`; one backlog row), then `ARCHIVE` |
| `dev/glossary_naming_decisions_status.md` | Per-row status of that work list (505 done, 25 earlier, 69 deferred) | 2026-11-15 | `RECORD`; 69 deferred rows open | `FOLD` (the open rows into the backlog), then `ARCHIVE` |
| `dev/data_shaped_residual_weight_plan.md` | v1 plan for a residual weight shaped like the data; marked DEFERRED | 2026-09-03 | `SUPERSEDED by` K1's `block_weight` x `full_weight` (`6229d101`, 2026-12-01) | `ARCHIVE` |
| `dev/data_shaped_residual_weight_reviews.md` | Two reviews of that plan; revised recommendation "separate kwarg + product" | 2026-09-03 | `SUPERSEDED by` K1 (which ships exactly a product of two weights) | `ARCHIVE` |
| `dev/newton_display_plan.md` | Newton-CG per-iteration display plan, D1-D6, marked DONE | 2026-07-13 | `RECORD` (the display was reworked by M3 and the jets) | `ARCHIVE` (HANDOFF l.487 already lists it as a sweep candidate) |
| `dev/per_mode_weighting_plan.md` | The `omega[mode, order]` residual-weight matrix plan, marked DONE | 2026-07-13 | `SUPERSEDED by` K1's block weight | `ARCHIVE` (HANDOFF l.488 sweep candidate) |
| `dev/sharded_fitting_plan.md` | Postponed design: shard the probe stack `W` over devices with `shard_map` + `psum` | 2026-07-16 | `LIVE` as an idea; footing changed (written for `SamplingKind.sumsq/transpose`, replaced by the engine and oracle) | `FOLD` into the Part 2 notes (TARGET_DECISIONS row 7.7, sharding, is open there), then `ARCHIVE` |
| `dev/uniform_cpu_cost_attribution_2026-08-26.md` | Where the uniform layer's CPU cost sits, measured on a Darcy fit | 2026-08-26 | `DATA` (measures code deleted in K0) | `FOLD` its three lessons into Part 2 notes (§5, O-44), then `ARCHIVE` |
| `dev/ci_floor_fix_2026-11-15.md` | The 2026.5.0 CI floor-leg fix; the trust-region radius tie; CI-like env pins | 2026-11-15 | `RECORD`, holding one live question and one recipe | `FOLD` (tie to backlog, pins to release gates), then `ARCHIVE` |
| `dev/bench_uniform_vs_ragged.py` | Wall-clock benchmark, ragged vs uniform eager vs uniform jit | 2026-07-07 to 07-11 | `TOOL`, broken on the branch (calls `bopt.least_squares_problem`, `bfit.APPLY`, `uf.uniform_least_squares_problem`, all gone) | `ARCHIVE` (Part 2 needs a new benchmark) |
| `dev/check_t3svd_retraction_second_order.py` | Untracked standalone numpy check: is the T3-SVD retraction second order? | 2026-10-25 | `TOOL` (research; does not import the library) | Move to the research repo; meanwhile on HANDOFF's never-stage list (l.366) |
| `dev/__pycache__/` (5 files) | `.pyc` of the archived store-rename tools | 2026-11-13 | junk | delete |
| `dev/archive/` (78 entries: 69 files, 9 folders; 698 files in all) | Dated superseded notes and arc build records up to the 2026.5.0 release | 2026-06 to 2026-11-15 | `RECORD` | `ARCHIVE` (as is). Pointers into it from HANDOFF and CLAUDE.md were checked and resolve |
| `CLAUDE.md` §"Current state" (l.408-547), §"Open questions / TODO" (l.549-568) | Project guide | to 2026-11-25 | `REFERENCE`, partly stale (§7) | `KEEP` (brought in line at P19, by its own statement l.418-420) |

**Pointers in CLAUDE.md's two sections that break if `dev/graded_messages/` is archived:**
`dev/graded_messages/PACKING_REFACTOR.md`, `PACKING_INVESTIGATION.md` (l.414-415), `dev/graded_messages/PACKING_PLAN.md`,
`dev/graded_messages/implementation/K_ORCHESTRATOR_HANDOFF.md` (l.416), and the instruction "Earlier state:
`dev/HANDOFF.md`, the block 'RESUME HERE (2026-11-24)', then `PACKING_REFACTOR.md`" (l.416-417), which breaks if
HANDOFF's head is archived. Pointers to `dev/HANDOFF.md` (l.429-430, l.551) break if HANDOFF is folded. All
`dev/archive/...` pointers resolve. Outside these two sections, the routing section (l.44-48) names only
`dev/OPEN_QUESTION_extension_surface.md` as open.

---

## 2. What was done

From my documents, in order of time. The K arc and the pieces after it are recorded elsewhere; the commit list is
given here only because HANDOFF's head stops before it.

- **2026-06-21**: `dev/README.md` written in the "knowledge-architecture reorg" (`055c5744`, `2e4962b2`).
- **2026-07-07 to 07-11**: `bench_uniform_vs_ragged.py` (uniform slice U6, `89393b90`; renamed calls `02c4c25a`).
- **2026-07-09 to 07-12**: `paper_scope.md` written; its archive scan found one misfiled document
  (`t3svd_verification.md`, since restored to `docs/contributor/t3svd_verification.md`) and about 30 dead links.
- **2026-07-13**: per-mode residual weighting, slices S1-S6 (`02972a86` ... `1dcd84ce`): `omega[mode, order]` matrix,
  example `examples/fit_per_mode_weight_probes.py`. Newton-CG display, D1-D6 (`53aab004` ... `545653ce`):
  `verbose=`, `callback=`, `stats['history']`, `backend/optimizer_display.make_newton_display`.
- **2026-07-16**: sharded fitting postponed by Nick; design notes landed (`c6a0b666`).
- **2026-08-21**: `OPEN_QUESTION_extension_surface.md` opened during the optimization-layer restructuring
  (`61ae0bed`); amended 2026-10-28 (`f7390859`) for the sixth `SamplingKind` operation `corewise_hessian`.
- **2026-08-26**: uniform CPU cost attribution (`13de8d6c`): uniform 2-3x slower than ragged on CPU at working ranks,
  almost all in `gn_hessian`, from padding the TT boundary bonds.
- **2026-09-03**: data-shaped residual weight planned (`60605fbb`), reviewed by two independent agents, deferred
  (`9533e129`). The reviews found two blockers (a shipped example broken; a silent positional mis-bind downstream)
  and a much larger breaking surface than the plan assumed.
- **2026-10-25**: `check_t3svd_retraction_second_order.py` written (untracked) during the exact-Hessian arc.
- **2026-11-10 to 11-15** (release 2026.5.0, HANDOFF l.280-308): the store rename R1-R6 (BREAKING: frame stores `up`
  and `down` swap names; letters D/U/L/R, V/H, B/G; numbers bit-identical); phase timing P1-P3
  (`newton_cg(timing=True)`); the Gauss-Newton-to-exact switch W1-W4 (`hessian='switch'`; benchmark in
  T3Polynomial `90dbd17`, `dbda0de`); the glossary (`3fc91855`, 241 entries) and docs-consistency pass (`8ad6dea3`:
  8 new glossary entries, 505 of 599 work-list rows) and 29 hand fixes (`51782061`).
- **2026-11-15, release**: release commit `52843bfc`; tag `v2026.5.0` on `4463231f`, a tests-only follow-up fixing
  the floor leg, red unnoticed since `c1a42c24` (`ci_floor_fix_2026-11-15.md`). Four failures, three causes: an
  `np.bool_` subtest label that xdist cannot serialize on numpy 1.x (deterministic, floor only), and two flaky
  groups on both legs caused by the trust-region tie (§3). Fix: tests only; mutations 11/11 caught. PyPI the same
  day. Verification at the release commit (HANDOFF l.273-278): 1,407 tests (5 skipped) / 49,058 subtests at `-n 3`;
  slow tier 66 / 13,173; floor 1,406 (6 skipped) single process; 241 module doctests, `getting_started.rst`
  81/81, 48 doc pages on both envs; `docs/chunking.md` by hand 29/29; sphinx `-W` clean; 14 examples; wheel smoke
  (55 modules).
- **2026-11-15, evening**: the graded-messages design moved into `dev/graded_messages/` (tracked 18:04); work moved to
  the branch `graded-messages`; `main` frozen at `c96b19db` (still true).
- **2026-11-16**: target split into Part 1 (what is computed) and Part 2 (performance); `PART1_PLAN.md` approved
  21:16 (slices P0-P20).
- **2026-11-16 to 11-17**: P0 to P4 built (P0 baseline and `implementation/run_gate.sh`; P1 `jet_contract`,
  `GroupLengths`; P2 `backend/sampling_definitions.py`; P3 `backend/jets.py`, `backend/data_preparation.py`; P4 the
  frame consistency checkers). Suite 1,632 passed, 5 skipped, 1 xfailed. Agents Fable 5.2, medium effort.
- **2026-11-17 to 11-19**: the jets generalized (plan in three writer/critic rounds, `48a1af4`), signed off 11-19;
  work moved to Claude Code on Nick's laptop (11-19). P4a-P4d built (review rounds: P4a 2, P4b 2, P4c 1, P4d 1),
  agents now two Opus 5.5 high effort kept across slices. CI on draft PR #26 found two floor bugs from P1/P2 (jax
  0.4.30's `jnp.einsum` default `optimize='optimal'` exponential in operand count; numpy subtest labels); green
  from `3ccff5da`.
- **To 2026-11-21**: P5 to P16 built; P16 `eb4d5732` (the fitting layer on the oracle). Gate moved to `-n 2` at P9b;
  suite about 1,800 tests, 31 minutes. Pause after P16 on the data-space design; `SAMPLING_AUDIT.md`; CI green at
  `7035eaab`.
- **2026-11-22 to 11-23**: M arc: M0 `64465d8b` (`J -> P`), M1 `c16aa640` (`data_metric`, `blocks_to_weight`), M2
  `68c10621`, M3, M4 (`residual -> c` in 42 functions), M5 (type comments). CI green at `fa72e22a`.
- **2026-11-23/24**: packing investigation (`PACKING_REFACTOR.md`, `3375d213`).
- **2026-11-24/25**: M-arc decisions ruled; `PACKING_PLAN.md` revision 5 (critic 4 rounds), signed off 11-25
  (`1eda7fc8`). This is the last state HANDOFF's head records.
- **After HANDOFF's head (from `git log`, not from my documents)**: K0 `282b46a9` (11-25, old kernels deleted), K1
  `6229d101` (12-01, the two weights), K2 `8771fe33` (12-01, `backend/packing.py`), K3 `13439805` (12-02, ragged layer
  takes sequences only), K4 `614676f9` (12-03, `PackedVectors`), K5 `9bf45937` (12-04, uniform backend packed only),
  K6 `e2dbba9b` (12-04), K7 `37415450` (12-05, guards against junk in padding); then on 12-05 the corewise `mask=`
  (`8cea63d9`), the doubled `allclose` (`ba58cc4a`), `local_model(frame=F)` (`99f0d17a`), padding gaps (`d8bc281f`,
  `402ee628`), the `zero_padding` keyword (`6ade2284`), fixes A and B from the library survey (`b58752e3`). Latest
  suite (`implementation/LOG.md:2061`): 2,097 passed, 7 skipped, 1 xfailed, 96,330 subtests. HANDOFF's only edit in
  this period was the vmap backlog entry (`d46c3c47`, 12-03). PR #26 is an open draft.

---

## 3. The design as it stands (standing knowledge that lives only in these documents)

### 3.1 Release gates (HANDOFF l.338-357; run all before a tag)

1. Full suite: `PYTHONPATH=$PWD <env-python> -m pytest tests/ -q -n 3` (per-test seeded, order-independent).
2. Slow tier, required, serial: `T3TOOLBOX_SLOW_TESTS=1 PYTHONPATH=$PWD <env-python> -m pytest
   tests/test_oracle_sweep.py tests/backend/test_uniform_curvature.py -q -p no:cacheprovider`.
3. Floor suite, single process, on the floor env.
4. Doctests and docs on both envs: `pytest --doctest-modules t3toolbox`; `python -m doctest docs/getting_started.rst`;
   every `docs/*.md` and `docs/contributor/*.md` page except `doctest_style.md`; `docs/chunking.md` by hand on the
   floor env; `python -m sphinx -W --keep-going -b html docs <out>` (about 18 min; zero warnings; check the rendered
   version string).
5. All examples (`examples/*.py`; need optax and scipy); 14 at 2026.5.0.
6. Two local envs: `t3toolbox` (py3.11 / numpy 2.4.6 / jax 0.10.2, the CI current-leg twin) and `tttt` (py3.9 /
   numpy 1.22.4 / jax 0.4.30, the floor). Note CI's floor is numpy 1.26.4; `tttt` lacks xdist and pytest-subtests,
   so it cannot reproduce xdist serialization failures (`ci_floor_fix_2026-11-15.md` §5). A CI-like floor env is a
   recipe, not a permanent env: `python3.9 -m venv`, `pip install --only-binary=:all:` of `numpy==1.26.4 jax==0.4.30
   jaxlib==0.4.30 scipy==1.13.1 ml-dtypes==0.5.4 opt-einsum==3.4.0 pytest==8.4.2 pytest-subtests==0.15.0
   pytest-xdist==3.8.0 execnet==2.1.2` (565 MB, about a minute; §2, §6).
7. Wheel smoke (`dev/archive/release_plan_2026-07-13.md` REL-2): build, `twine check`, the wheel's file list (the
   package modules and nothing else; 55 at 2026.5.0, will differ after the refactor), a fresh numpy-only py3.11 venv
   (version, a fit, the jax-absent warning, the release's new paths). Read the version from the fresh venv:
   `__version__` reads installed metadata first, so an old editable install reports a stale version.
8. A release is: bump the four version sites (`pyproject.toml`, `CITATION.cff`, the `__init__` fallback, the
   CHANGELOG heading), stamp the CHANGELOG, re-cut `release_notes_<version>.md` (untracked, in the repo root; cut by
   the command in `dev/archive/release_2026.5.0_prep_2026-11-15.md` §3), smoke, gates, commit, CI green, tag (Nick),
   approve the `pypi` environment, clean-venv check against real PyPI, GitHub Release (Nick).
9. Branch rule (HANDOFF l.135, l.158): no release until Part 1 and Part 2 are both done; never merge PR #26 before then.

### 3.2 Machine rules (HANDOFF l.359-368, l.126, l.139-140)

- The maintainer's laptop has 13 GB. pytest-xdist at `-n 3` at most (`-n 8` swapped; jax workers reach 3-4 GB each),
  `-n 2` if anything else runs; the refactor's gate has run at `-n 2` since P9b. The suite at `-n 3` peaks near 10 GB.
  Never two heavy jobs at once (suite, docs build, floor suite, examples, batteries one after another; on 2026-11-13 a
  suite beside sphinx hit 0 GB available). Binds the session and every agent.
- Disk hygiene: clear the session scratch after each slice; review agents delete their repo copies (18 GB of review
  copies filled the 64 GB root on 2026-11-15).
- Commits: stage by name, never `-a`. Never stage `release_notes_*.md`, `*.npz`,
  `dev/check_t3svd_retraction_second_order.py`, or a leftover `dev/graded_messages_handoff/`. End each message with the
  `Co-Authored-By:` line of the model that did the work and the `Claude-Session:` line (recent commits carry both).
- CI discipline: check both CI legs after every push (`gh run list`); a local env does not reproduce the floor leg.
  Structural tests drive their events deterministically (stub, script, or parameters away from any rounding tie);
  subtest parameters are builtins (xdist cannot serialize `np.bool_` on numpy 1.x, or `np.int64` on either).

### 3.3 Standing constraints (HANDOFF l.496-503)

Docs build at zero warnings (`sphinx -W` in CI); doctest outputs are run and pasted, never hand-written; CI runs every
`docs/*.md` and `docs/contributor/*.md` page; a markdown doctest needs a blank line before the closing fence; a
doctest must not pin a stop reason or step count at the resolution floor (BLAS-dependent: assert a fact with a wide
margin); subTest params are primitives under xdist.

### 3.4 Nick's standing rules for the refactor (HANDOFF l.31-33, l.152-158)

Design from first principles; compatibility with today's behaviour is never a reason (today's behaviour is one
candidate, never the default); decide the target before sequencing; go slowly; keep it simple and avoid state;
code statically readable, with literal contraction strings; the backend gives checkers and no guarantees, the
frontend enforces; each of the two users (frontend, backend) can do everything in their own layer; a new group or
abstraction of weight is raised with him before it enters a plan; no reliance on small CPU timings; tolerance
tests for numerical things, exact tests for structural ones; read the library's own records before proposing.
Process rule of 2026-11-24 (CLAUDE.md l.417-418): library additions go through proposal, critic, implementation,
review, gates; prototypes and drafts go in `dev/`. That process is now under reconsideration (`PROCESS_HANDOFF.md`).

### 3.5 The trust-region default radius and its tie (`ci_floor_fix_2026-11-15.md` §3-4)

Under Gauss-Newton with `step_control='trust_region'`, the default `tr_radius0` is the Gauss-Newton Cauchy length
`||g||^3 / <g, H_GN g>` (`_initial_radius`, `t3toolbox/backend/optimizers.py:1886`, unchanged on the branch). Steihaug
CG's first iterate is the Cauchy point, whose length equals that radius bitwise, so the boundary test `||p + a d|| >
Delta` compares two roundings of one number; the BLAS kernel and eager vs jit decide whether row 0 is a boundary
stop and whether the radius doubles. Every default-radius GN-TR run and every `hessian='switch'` run starts on this
tie (exact mode does not). Tests avoid it with `_untied_radius` (half the default, `tests/backend/test_optimizers.py:2280`).

### 3.6 Canonical names from the glossary record (`glossary_naming_decisions.md` l.9-12, 38-129)

Naming rule: the public API's spelling, then the most-used spelling in the rendered docs, then the math notes.
Decided: **Tucker core** for the `(n_i, N_i)` matrices `B_i` ("Tucker factor" an alias; the Tucker decomposition's
core tensor is the **central core**); **padding** for mask-`False` uniform slots (Nick 2026-11-10; "garbage" the
word for the values in it; "junk slot" kept as the padded-frame code's word); **edge mask** over "rank mask"
(alias kept); **frame**; **frame-variations format**; **probe stack** `W`; derivative order spelled `order`, never
`K` (`K` is the tangent stack); same-frame label `FRAMES`; **old block / new block**; **bare Jacobian** `𝒥`
(Riemannian `J = 𝒥∘Π`); **warm start**; **hint-free start**; **probe vectors**; data symbol `y`; forward operator
`S(x)`; **store transport**; **new slots** (real slots of a zero-padded point); store names by the side the cores
occupy (up `U`, down `D`), orthogonality adjectives by the method convention (N17). **Matricization** cuts a
Tucker-TT edge (one mode as rows); **unfolding** cuts a TT-TT edge (Nick's definitions, consistent with T4S).
Several of these (probe vectors, `pp`, `order` as an integer) are being renamed by the refactor; P19 updates the
glossary.

### 3.7 The extension surface: purpose and answer

Nick, 2026-08-21: "the point of the open surface is to allow the user to use our machinery to fit tensors with
their custom objective function" (`OPEN_QUESTION_extension_surface.md` l.43-46). The file's evidence: the released
frontend optimizers accepted only the six kind strings, so the open `SamplingKind` subclass surface cost ten abstract
stubs, a mixin lattice and identity hazards without delivering user objectives. The refactor's answer (3.4,
2026-11-16): a kind is closed in the sampling layer (a new sampling operator is a library addition); the open
extension point is an objective protocol, the oracle, in the fitting layer. Its four wanted extensions land as:
several data sources, above the engine (results add); weights changing every iteration, solved by the weight being
an argument; a general linear functional, above the engine; a new sampling operator (forward-only probing,
contraction with another T3), inside the engine. On the branch the frontend optimizers do take an oracle.

### 3.8 How the uniform layer masks today (`OPEN_QUESTION_masking_mechanism.md`)

Most of the uniform layer multiplies by masks through three functions (`ut3_masking.ut3_apply_masks`,
`ufv_masking.ufv_apply_frame_masks`, `ufv_masking.ufv_apply_variations_masks`), with the documented contract that a
uniform tensor's core padding is finite (`docs/uniform_equivalence_contract.md`). The sampling layer selects
(`where`) since K5, so data padding may hold anything; a few later places also select. Masks are host numpy
booleans. Interim rule until Nick decides: new code uses its module's mechanism; nothing is converted as a side
effect.

---

## 4. Decisions

| source | decision | who | how firm | purpose and limit | still in force? |
|---|---|---|---|---|---|
| HANDOFF l.31-33 | The refactor is designed from first principles; existing behaviour is never preserved as a crutch | Nick, his own words (2026-11-15: "design from FIRST PRINCIPLES") | firm | Purpose: avoid leaning on old behaviour, which the review of 2026-11-14 did | yes |
| HANDOFF l.37-41 | All refactor work on the branch `graded-messages`; merged when done | Nick, his own words (2026-11-15: "this refactor will be major and severely breaking") | firm | Keeps `main` releasable | yes |
| HANDOFF l.135, l.158, l.174 | No release until Parts 1 and 2 are done; never merge PR #26 before then | unclear (the split into two parts was 2026-11-16) | not recorded | PR #26 exists only to run CI | yes |
| HANDOFF l.217-219, l.372-379 | `(x - y).norm()` losing accuracy across gauges is for after the refactor | Nick, his own words (2026-11-17 15:18: "Note for consideration later, after this refactor") | firm on timing | | yes (open, §5 O-10) |
| HANDOFF l.381-390 | The oracle does not ask for unsummed per-sample blocks; wait for a use case, then maybe hooks another way | Nick, his own words (2026-11-20: "worth filing away"; "wait for a use case") | tentative (his "lean") | | yes |
| HANDOFF l.391-392 | Consider the backlog after Parts 1 and 2, possibly as a Part 3 before release | Nick, his own words (2026-11-20: "We may make another Part 3 from the backlog before release") | tentative ("may") | | yes |
| HANDOFF l.393-416 | Ragged `vmap` may need newer jax; built-in stacks are the recommended way to batch; nothing repaired in K; P19 adds a sentence | Nick (2026-12-03: "make a note of this in the list of things to consider for Part 3"; the ruling itself is paraphrased) | "ruled for now" | `vmap` "nice to have, not worth bending over backwards for" | yes |
| HANDOFF l.417-427 | Re-gauging option for corewise optimizers, two modes (`'orthogonalize'`, `'balance'`) | Nick, agreeing to a recommendation (2026-11-20) | not recorded | Defaults to be chosen on Darcy ladders, not CPU microbenchmarks | backlog only; **REVISIT**: a whole design recorded as "agreed" in a backlog entry; treat as a proposal |
| HANDOFF l.428-444 | Keep the four-site half of `TestJetsTwoWays::test_every_variable` | Nick, his own words (2026-11-20: "leave the tests in for now") | tentative ("for now") | Only full-degree check of the 22 edge variables | yes |
| HANDOFF l.323-327 | Jitted tracking product: future option only | Nick, his own words (2026-11-13: "no need for more elaborate options at this time") | firm for now | At most 3.3 % of a switch run's net wall | yes |
| HANDOFF l.335-336 | Do not rerun the laptop Newton comparison on the aligned start unless Nick asks | orchestrator (Claude) | not recorded | | yes |
| HANDOFF l.19-22; `ci_floor_fix` §4 | TR tie: option 1 now (tests off the tie), option 2 (default radius 2x Cauchy) as a post-tag decision with a benchmark; option 3 (tolerance) rejected | agent recommendation; Nick's answer not recorded | not recorded | Option 2 changes every default GN-TR trajectory | open; **REVISIT** (d): a library behaviour question still without his ruling |
| HANDOFF l.23-27 | CI discipline and disk hygiene rules | orchestrator (Claude), after the 2026-11-15 incidents | not recorded | Purpose stated (the red floor leg; the full disk) | yes |
| HANDOFF l.361-364 | `-n 3` max, never two heavy jobs | unclear (after the 2026-11-13 incident) | firm in wording ("binds the session and every agent") | 13 GB laptop | yes |
| HANDOFF l.252-257 | Plan pipeline: re-run checks, scouts, writer/critic plan, token map and gates reusing the rename machinery, an exact-equality test cleanup pre-slice, a Darcy performance gate before any kernel is deleted | Nick, agreeing (2026-11-15 18:32, "confirmed") | not recorded | | **superseded**: the benchmark gate moved to Part 2 by Nick (O-1/O-2, `TARGET_DECISIONS.md:236-237`); K0 deleted the kernels on 11-25 with no gate |
| `data_shaped_residual_weight_plan.md` l.3-17 | Defer the data-shaped weight; do not implement v1; pick up from the reviews' "separate kwarg + product" | Nick (2026-09-03), status line written by Claude | firm (deferral) | | overtaken: K1 ships `block_weight` x `full_weight` |
| `sharded_fitting_plan.md` | Sharded fitting postponed; three leanings (newton_cg first; a `mesh=` parameter; thread an `axis_name` into the two reductions) | Nick postponed (2026-07-16, "wants to think about the scope more"); leanings are Claude's | tentative | Only `sumsq`/`transpose` reduce over `W` | postponement yes; leanings written for deleted code |
| `per_mode_weighting_plan.md`, `newton_display_plan.md` | `omega[mode, order]` matrix; backend-owned display ("Anti-drift is a first-class goal (Nick)") | Nick, agreeing (2026-07-13) | firm (built) | | weight matrix replaced by K1; display principle (backend-owned) still holds |
| `OPEN_QUESTION_extension_surface.md` l.14-17 | Defer the extension-surface question until a real downstream need | Nick, agreeing to the reasoning (2026-08-21) | firm | | answered by refactor 3.4 (Nick, 2026-11-16: "Agree with split. I have been wanting to do something like this for some time.") |
| `OPEN_QUESTION_masking_mechanism.md` l.64-69 | Until Nick answers, convert nothing between product and selection masking | orchestrator (Claude), following Nick's "This requires further thought" (`K_ARC_DECISIONS.md` 219-220) | interim | Keeps fixes valid whichever way it goes | yes |
| `glossary_naming_decisions.md` l.38-58, N12, N17, E6, C1 | Tucker core; "padding" (no bulk rename of "junk"); store names flip, adjectives stay; review codes dropped from shipped text; `'cone'` display label | Nick (2026-11-10, rulings recorded as his) | firm | Naming rule (a)>(b)>(c) | yes, until P19 renames |
| `ci_floor_fix` §6 | Keep a CI-like env as a recipe, not an env; optionally add xdist and subtests to `tttt` | agent | not recorded | | recipe yes; the `tttt` addition was not done (memory: xdist not in `tttt`) |

---

## 5. Open items

Grouped by origin. Each: what, source, whether the refactor changed its footing, when scheduled. "Unscheduled" means
in the backlog Nick said he would consider after Part 2 (a possible Part 3) unless stated.

### 5.1 Backlog added at the 2026.5.0 release (HANDOFF l.18-27)

- **O-1. Trust-region radius tie.** The default GN-TR radius ties bitwise with CG's first step, so row 0's boundary
  verdict and the whole trajectory depend on BLAS and eager vs jit (§3.5). Proposed fix: a default that cannot tie
  (e.g. 2x the Cauchy length). A behaviour change: its own slice, Darcy benchmarks, CHANGELOG. Source: HANDOFF l.19-22;
  `ci_floor_fix_2026-11-15.md` §4. Footing: unchanged (`_initial_radius` as before). Unscheduled; Nick's answer not
  recorded.
- **O-2. CI discipline** (a standing practice, §3.2). Plus the unacted suggestion: add `pytest-xdist` and
  `pytest-subtests` to `tttt` so floor checks run with `-n 3` (`ci_floor_fix` §6). Unscheduled.
- **O-3. Disk hygiene** (standing practice, §3.2).

### 5.2 Open items from the 2026.5.0 arcs (HANDOFF l.310-336)

- **O-4. Deferred docs rows.** 69 deferred rows in `glossary_naming_decisions_status.md`: 7 were fixed by the hand
  fixes (`51782061`) but are still marked deferred (status file lines 74, 746-748, 750, 752, 757; 6 in
  `t3toolbox/frame_variations_format.py`, 1 in `docs/frame_variations.md`): re-mark them. 62 are math-note rows,
  each waiting for its note's rebuild (`.tex` + PDF): `docs/exact_hessian_two_hole.tex` 37, `padded_frame_cone.tex`
  12, `pad_safe_svd.tex` 8, `symmetric_probe_derivatives.tex` 4, `shared_t3_math.tex` 1. Also
  `docs/padded_frame_cone.tex:51` still has `\author{T3Toolbox 2026.4.0}`. Footing: the refactor renames sampling
  vocabulary, so the notes may need more than these rows. Unscheduled (each note's next rebuild).
- **O-5. Audit items from 2026.4.0 and the rename.** (a) Canonical bases / sign canonicalization at the representation
  level (D-42/D-49: representations of one point in different bases, e.g. at singular-value ties, give different
  hint-free starts). (b) The code's own `H` for companion centers (sharing / alignment) collides with the
  frame-variations `H`; the refactor added frame centers `(Vc, Hc)`, which may bear on this (unknown). (c) The shared
  note's `\dot V_i`, `\dot W_i` are D-shaped but are not store letters. (d) A `functools.partial`-free uniform loop
  (D-47; the binding was accepted once and sets no precedent). (e) The `ranks`-depends-on-sharing smell (the packing
  plan's §10 also lists the `ranks` functions, O-35). Unscheduled.
- **O-6. A jitted tracking product** for the switch: future option only (G-4). On the A100 the eager product is
  dispatch-bound (about 80 ms) but at most 3.3 % of a switch run's net wall; the candidate if a problem tracks much
  longer. Unscheduled.
- **O-7. The switch's other deferred items**, kept in `docs/contributor/deferred_and_rejected.md`: switching back, a
  delayed tracking start, a product-free trigger, a secant `S`, carrying the state across calls, public helpers, the
  lift diagnostics on Gauss-Newton-phase rows. Unscheduled.
- **O-8. I-36: which Newton mode a continuation level should start in** (Gauss-Newton vs exact as the default; Nick
  leans exact with the warm start). From the library start the switch beat both pure modes (223 Newton steps vs
  exact 267, GN 1,625; 177 s vs 275 and 427). From the aligned start (`padded_from`) exact took 231 vs the switch's 303,
  mostly at level 4. At 20 x 1000 they were even. W3 §5.1's hypothesis (forced GN rows move the iterate and the
  carried trust radius off the exact path) is untested; one ladder does not show whether level 4 is systematic; the
  20 x 1000 GN-TR and `tracking` arms never finished. Inputs: `dev/archive/curvature_impl_review_2026-10-29/shared_exp/`
  (`shared_vs_unshared_exact.md`, `nonlinearity_vs_tied_factors.md`), `docs/contributor/verification_records.md`.
  Per-call override hooks exist (and T3Polynomial's per-level `newton_kwargs`). Source: HANDOFF l.328-334, l.454-458.
  Footing: the fitting layer was rewritten (P16, oracle); the experiments must be re-run on the new code. Unscheduled.
- **O-9. Rerun the laptop Newton comparison on the shipped aligned start** (2026.4.0 leftover): only if Nick asks;
  the pre-release g06 measurements stand. HANDOFF l.335-336.

### 5.3 From the graded-messages arc, for after it (HANDOFF l.372-444)

- **O-10. An accurate norm of a difference.** `(x - y).norm()` loses accuracy when `x` and `y` are in different
  gauges (error about `eps ||T||^2`; measured in P4: a frame of norm 3.7e6 read 3.9e-10 through subtraction, 4e-15
  through the new route). The frame checkers avoid it by bringing each term to left-orthogonal form first
  (`_tt_difference_norm` and helpers, private, `t3toolbox/backend/fv_operations.py`, still present). To decide: a
  public function for the norm of a difference of two T3s by that route, and whether `-` then `norm` should use it.
  Record: `graded_messages/implementation/P4_HANDOVER.md` §4.1, `P4_REVIEW_r1.md`. After the refactor (Nick 2026-11-17).
- **O-11. Low-rank structure of per-sample blocks.** With `sum_over_samples=False` the engine materializes each
  sample's `g`/`JtJp`/`Kp` block dense (`W x |core|`), though each is low rank (no jets: `V_tilde` rank-1, `H_tilde`
  three rank-1 three-way terms; jets: short sums). Per-sample statistics can come from `r`, `Jp` and the edge
  variables instead. The oracle does not ask for unsummed blocks; wait for a use case. HANDOFF l.381-390. Unscheduled.
- **O-12. Consider this backlog before release, after Parts 1 and 2** (Nick 2026-11-20; a possible Part 3). HANDOFF
  l.391-392.
- **O-13. Pytree classes rebuilt from jax's placeholder leaves.** `jax.vmap` rebuilds an argument's pytree with bare
  `object()` leaves to read its structure (jax 0.4.30 on every `vmap`, current jax only on its error path). The
  validating constructors then ask a leaf for `.shape`: on the floor, `jax.vmap(lambda y: y.norm())(x)` over a stacked
  `TuckerTensorTrain` raises `AttributeError`; on current jax a user's `in_axes` mistake shows that error instead of
  jax's. Ruled for now: nothing repaired; **P19 adds a sentence to `docs/batching_and_stacking.md` §7** (where it says
  "Ragged objects `vmap` fine with default axes", l.372).
  Repair if Part 3 takes it (about a day): one shared private helper used by each validating class's unflatten,
  skipping validation only when `type(leaf) is object`, looking through nested objects (a `T3Tangent` holds a frame
  and variations); about a dozen of the 21 registered classes; needs tests (the suite has no `vmap` test outside
  `tests/test_packed_frontend.py`); other jax transformations not surveyed. K4's `PackedVectors` and frontend
  `LeastSquaresBatch` already tolerate placeholders with their own helper (`K_ARC_DECISIONS.md` 127, 128). Scheduled:
  the doc sentence at P19; the repair Part 3.
- **O-14. Re-gauging for corewise optimization.** Gauge drift degrades conditioning in long corewise runs. Proposed:
  an option on the corewise optimizers (or retraction) with a period and two modes: `'orthogonalize'` (canonical form,
  optionally spreading the norm evenly; reset Adam's moments; L-BFGS pairs transform exactly, `s' = A s`,
  `y' = A^-T y`) and `'balance'` (a positive scalar per core equalizing norms; carries Adam and L-BFGS state exactly;
  fixes scale drift, not ill-conditioned bonds). One orthogonalization costs about `max(n, r) / (c W)` gradients
  (`c` 3-6). Defaults from Darcy ladders. HANDOFF l.417-427. Unscheduled.
- **O-15. A test cut in reserve**: the four-site half of `TestJetsTwoWays::test_every_variable`
  (`tests/test_sampling_definitions.py:1217`); saves about 74 s on the floor, 35 s on the current env, single
  process; loses the only full-degree check of the 22 edge variables against an independent route. "Leave the tests
  in for now." HANDOFF l.428-444. Unscheduled (a candidate for Part 2's test-time work or the simplification pass).

### 5.4 From the exact-Hessian arc (HANDOFF l.446-471; each also in `docs/contributor/deferred_and_rejected.md`)

- **O-16. float32 end to end.** A float32 fit comes back float64: 38 default-dtype constructors in eight backend
  modules sat upstream of the jet kernels. A patch exists
  (`dev/archive/curvature_impl_review_2026-10-29/slices/float32_end_to_end_followup.patch`, checked 2026-10-29) but
  targets pre-refactor code; the kernels were rewritten and the refactor's absorbing dtype rule (TARGET_DECISIONS
  5.6: jax over numpy, lower precision over higher) now governs the engine. Needs re-deriving: each scan init takes
  the dtype of all its scan's operands; a mixed-dtype jax test per site. Unscheduled.
- **O-17. Legacy RNG.** Move the random constructors off the global `np.random` stream to explicit `Generator` /
  jax-key arguments (the E2 and O2 flakes). Unscheduled.
- **O-18.** I-36: see O-8.
- **O-19. The S9 tied-projection clip.** The uniform tied projection (`ufv_share_tucker_variations`) clips at the
  padded dims and does not mask padded `s_g` levels: 17 % off ragged at a near-singular point the equivalence
  contract exempts; not robust to garbage in a hand-built companion. Needs its own bit-identity run. Footing: the
  2026-12-05 zeroing guidelines (`docs/contributor/padding_zeroing_guidelines.md`) now bear on it. Unscheduled.
- **O-20. The leftover-chunk overshoot.** On current XLA a remainder chunk is allocated on top of the full one, so
  `max_chunk_size_within` could overshoot ~2x, `_wchunked_sum` doubled the peak. **Overtaken**: that code was deleted
  with the old kernels (K0, `282b46a9`); `chunk_size` is now accepted and dropped (`t3toolbox/optimizers.py:373`).
  The lesson applies when Part 2 brings chunking back.
- **O-21. S7b follow-ups.** Carry the operand scale through `normalized` / `sum_tangents` / `unstack_tangents`; a
  `UT3Tangent.__truediv__` (still absent from `uniform_manifold.py`); a faster `corewise_stack_norm` (safe-mode `±`
  4-6x slower since S7b). Unscheduled.
- **O-22. Smaller ones.** (a) `fv_share_tucker_variations`'s mixed-backend inference. (b) Optional `_blm.hvp` routing
  for the frontend exact `hessian(p)`: **overtaken** (`_blm` removed at P16, `eb4d5732`). (c) A `docs/conf.py` xref
  variant for the dead `:py:func:` links. (d) The six `u_*_corewise_transpose_vs_ragged` oracle-harness checks
  excluded since Phase D (repairable); the corewise transposes were rewritten, so these may be moot (unknown).
  (e) `docs/pad_safe_svd.tex` lines 29 and 336 still cite `dev/review_2026-08-22/` (now `dev/archive/review_2026-08-22/`):
  fix and rebuild the PDF. (f) Downstream, not ours: T3Polynomial's `x01` script has a `NameError` (`K`).
  Unscheduled.

### 5.5 Carried forward (HANDOFF l.473-488; CLAUDE.md l.553-568)

- **O-23. The Goal-1 `fit(...)` facade**: auto geometry / optimizer / ranks / `x0`, rank continuation and validation
  ("standard user, no fiddling"); the largest single item. The Newton-schedule hooks are its seam. CLAUDE.md still
  says "Deferred to 1.1" (old version naming). Unscheduled.
- **O-24. The Grasedyck-Kramer `SingularValueRegularizer`**, and weighted `+` / `-` / scale / Hadamard (plus an optional
  thin container). Both layers have the primitives. Unscheduled.
- **O-25. Base point as a tangent, as a public op** (promote the regularizer's private `_manifold_point_tangent`).
  Status unclear: `_manifold_point_tangent` no longer exists; `point_tangent` is now a geometry primitive used by
  `t3toolbox/backend/regularization.py:13,91`. Whether that is the promotion intended: unknown.
- **O-26. Sharded fitting** (`dev/sharded_fitting_plan.md`): shard `W` across devices with `shard_map`, `psum` at the
  only two `W`-reductions, everything else per-probe or replicated; one all-reduce per matvec; tests on a fake CPU
  mesh (`XLA_FLAGS=--xla_force_host_platform_device_count=N`) and no operand all-gather in the HLO. Three decisions
  open (scope: `newton_cg` only?; API: `mesh=` + `w_axis`?; plumbing: an `axis_name` threaded into the reductions?).
  A smaller first step: a sharded-transpose building block plus a docs recipe. Footing: written for
  `SamplingKind.sumsq/transpose`, now replaced by the engine and the oracle; the refactor lists sharding and device
  placement as open in Part 2 (TARGET_DECISIONS row 7.7). Scheduled: Part 2.
- **O-27. Data-shaped residual weighting**: **overtaken** by K1 (`full_weight` has the data's shape, size 1 allowed
  on stack axes; the product with `block_weight`, as the 2026-09-03 reviews recommended). What remains is O-33.
  HANDOFF l.478-479 still lists it as open.
- **O-28. The 2026.2 recon backlog** (re-verify each before starting; detail in the archived handoff):
  frontend access to `edge_condition_numbers` / `t3_tie_tucker_factors`; uniform `share`; `UT3Weights` /
  `UT3FrameWeights` `reverse` / `stack`; `make_newton_display`'s backend uniform validation packing (footing changed
  by the K arc's packing; possibly moot); the frontend-only `chunk_size='auto'` derivation (**overtaken**: chunking
  gone until Part 2); the `shared_geometry.py` signature pass; mechanical signature items: `regularizer: typ.Any`
  (17 then, 13 now, in `fitting.py`, `optimizers.py`, `backend/optimizers.py`; the matcher arc's `typ.Any` audit may
  absorb it), the `(order+1)+W` tuple comma (order is now a tuple: probably moot), `T3Weights`' `len=d+1`;
  `t3_stack`'s docstring; `core_shapes` vs `get_core_shapes` (both still in `tucker_tensor_train.py`); the R2-12 /
  R2-13 review leftovers; a default-path doctest pass; trimming `test_dispatch` jit time. Unscheduled.
- **O-29. The toolbox reference paper** (`dev/paper_scope.md`, independent of releases). Open checklist (l.318-329):
  walk the 11 groups (numbered algorithm box, prose, or omit); decide the "design principles" thread (standalone or
  distributed); cosmetic doc cleanups; move the two verification scripts to the research repo; the
  `method_porting_plan.md` deletion (Nick's call); the paper skeleton; extract three nuggets during writing (geometry
  §2/§3/§5.1; the contraction-projection proof; bidiagonal-`trs` perf). The "live-file cleanup" item looks done
  (`docs/contributor/t3svd_verification.md` exists). Group 6 (sampling) and the notation map need rewriting after the
  refactor. Unscheduled.
- **O-30.** The standalone grouped-contractions library: PARKED.
- **O-31.** Zenodo DOI (Nick, later); the dead `gh-pages` branch (optional).
- **O-32.** Sweep `dev/newton_display_plan.md` and `dev/per_mode_weighting_plan.md` to the archive (this
  reorganization).

### 5.6 Sent by the refactor's handoff blocks to "after Part 2" / Part 3 / Part 2

- **O-33. A `sample_weight` factor** (shape `W`): a named factor of one fixed shape, earned by the outlier weighting
  Nick envisions (varies along samples, constant along slots and the edge). Until then a per-sample weight is a full
  weight, costing `y`'s memory on the probe kind (also T3Polynomial's per-sample-and-slot weight, today reached by
  scaling its directions). Source: HANDOFF l.58-60; `graded_messages/PACKING_PLAN.md` §2 (l.235-243);
  `TARGET_DECISIONS.md:924-925`. Scheduled: after Part 2.
- **O-34. Audit of the rest of the uniform library for canonical padding** (rule "G2": liberal in, canonical out), with
  the plugin of `packing_audit/`. Footing changed: the 2026-12-05 library survey from the zeroing guidelines
  (`dev/zeroing_validation/LIBRARY_SURVEY.md`) found six reads depending on padding and ten results returning junk;
  fixes A and B landed (`b58752e3`); five "leans" were left; four `inf`/`nan` findings wait on O-41. The plugin may
  have been withdrawn in K7 (`K_ARC_DECISIONS.md` 177). What remains of the audit: unknown; other surveys cover it.
  Source: HANDOFF l.57-59; `PACKING_PLAN.md` §10. Scheduled: after Part 2.
- **O-35. The investigation's rulings upstream of sampling** (`PACKING_PLAN.md` §10, l.912-918) and the "upstream G3
  cleanups" (G3: one mathematical operation per function, one return type): `tt_left/right_orthogonalize` always
  returning both, and the pad-safe sweep's move (a move, checked bitwise); `t3_orthogonal_representations` ragged
  only; `fv_to_t3` ragged only; masks required on the supercore orthogonalizations, `content` on
  `ut3svd_supercores`; the `ranks` functions (`TypeVar`, mixed forms, `use_jax` removed); annotations and
  preconditions of `tt_reverse`, `tt_squash_tails`, `t3_absorb_tucker_into_tt`; the `ut3_to_t3` tree types. Scheduled:
  after Part 2.
- **O-36. To Part 2**: the option to skip the engine's input masking; all sites at once on the uniform layout (O-19 of
  the packing plan). `PACKING_PLAN.md` §10.
- **O-37. Carried to Part 2** (HANDOFF l.220-221): the contraction order inside one step of `jet_contract` on numpy
  (the suite's one xfail marks it); map-type operations on uniform one site at a time; the benchmark against the
  released 2026.5.0 (moved out of Part 1 by Nick, O-1/O-2).
- **O-38. The sampling audit's decisions 3 and 4**, pending with Nick since 2026-11-22 (HANDOFF l.56-57, l.96, l.117;
  still pending per `K_ORCHESTRATOR_HANDOFF.md:82-84`): (3) corewise: point methods with raw pairs, or tangent
  operations of `COREWISE` (P19 and the `t3_corewise_frame` check-in depend on it); (4) names: the transposes' data
  argument, the Hessians (and `inner_product_corewise_hessian`, released in 2026.3.0), whether `jet_to_dual_jet` /
  `dual_jet_to_jet` stay public (`graded_messages/SAMPLING_AUDIT.md` §5). The audit advised deciding before P17.
  Scheduled: before P17 (not yet asked again).
- **O-39. P19 items named in HANDOFF's head** (the full list is in `LOG.md`'s "Carried" paragraphs, covered
  elsewhere): the upgrade note "remove the fourth argument" of `format_newton_iter`; the sentence at
  `docs/fitting_and_optimization.md:114` (the weighted ratio equals the plain one for a weight constant per block);
  prose naming removed factories and `uniform_least_squares_problem`; `frame_stack_shape` (made public by the packing
  rulings); the `vmap` sentence (O-13); `OPEN_QUESTION_extension_surface.md` given its resolution and archived;
  CLAUDE.md brought in line. Scheduled: P19.
- **O-40. Confirmations owed from the jets plan** (HANDOFF l.207-209): the display's error table (one column per
  multi-index, can be turned off, `error_table=True`) and its third place, `format_newton_iter`, were "TO BE
  CONFIRMED at his review". Whether he confirmed: unknown (check `PART1_PLAN.md` §11.4 and the log). Also the doctest
  added to `t3toolbox/backend/jets.py` (`data_metric`'s mode-axis limit) outside the process, "for him to verify"
  (HANDOFF l.73-75): verified or not, unknown.
- **O-41. The masking mechanism** (`OPEN_QUESTION_masking_mechanism.md`): multiply or select, and where. Known: same
  real values on finite padding (except the sign of a zero); with `nan`/`inf` in a core's padding about forty public
  calls fail under multiplication (a 16-line scratch patch to selection fixed all but two measured cases, not run on
  the suite); selection does not need host masks; multiplication unifies masking with weighting; selecting a product
  gives `nan` gradients (select each operand first). Touches Part 2 (traced masks, rank changes without recompiling),
  the weighted layer, and the finite-padding contract. Nick's to decide; unscheduled (bears on Part 2).
- **O-42. Forward-only probing** (probe output for some modes only; T3Polynomial would use it to fix its 4:1
  reverse:forward multiplicity): left off the arc (Nick 2026-11-16: "Nice to have not need to have";
  `TARGET_DECISIONS.md` 3.4). Would be a new step function inside the engine. Unscheduled.
- **O-43. Process questions** (`PROCESS_HANDOFF.md` §8): how much process a change gets and who decides; how a
  constraint carries its purpose and limit, and is retired; how tentative vs firm answers are recorded; the
  smallest orientation for agents; who owns proportion; how reports to Nick are written; how drift is cleaned up;
  what happens to the 1,600 working files and the decision log. Scheduled: the new-process session, before the
  remaining Part 1 slices (`from_t3`, the seed route for `c`, P17, P18, P19).

### 5.7 From the other top-level files

- **O-44. Part 2 inputs from `uniform_cpu_cost_attribution_2026-08-26.md`** (measured on deleted code; the lessons
  stand): (1) padding every TT bond to the uniform maximum costs a factor `r` on the boundary modes, whose true
  rank is 1 (predicted 11.1x, measured 10.1x on the dominant contraction); (2) batching over `d` on CPU turns many
  small BLAS-friendly einsums into fewer, much dearer batched ones; (3) a memory estimate that compiles XLA
  (`jax.jit(f).lower(...).compile().memory_analysis()`) cost about 0.8 s per call on the numpy path, paid at every
  continuation level. Also: machine contention once inflated a gap 15x; time only on a quiet machine. Scheduled:
  Part 2.
- **O-45. `TuckerTensorTrain.__mul__` carries an unused `use_jax=None`** (`glossary_naming_decisions.md` l.120;
  still at `t3toolbox/tucker_tensor_train.py:2066`). Unscheduled.
- **O-46. Two non-public identifiers use the wrong word** (matricization vs unfolding), reported with no rename
  proposed: `backend/padded_frames._unfold` / `_fold`, and the test
  `test_compute_minimal_ranks_matches_matricization` (cited in `docs/t3svd_minimal_ranks.md:27,135`,
  `tests/test_sharing.py:1382`). `glossary_naming_decisions.md` l.122-129. Unscheduled.
- **O-47. Display out of scope** (`newton_display_plan.md` §8): a display for the other optimizers (via `callback=`)
  and per-`C` tables for batched fits. Unscheduled; low.
- **O-48. `bench_uniform_vs_ragged.py` is broken on the branch** (its API calls are gone). Part 2 needs a benchmark
  anyway (O-37). Scheduled: Part 2.
- **O-49. `check_t3svd_retraction_second_order.py`**: untracked research script; move it to the research repo
  (CLAUDE.md routing rule). Unscheduled.
- **O-50. The store-rename tools** (`store_rename_apply.py`, `_check.py`, `_diagram_check.py`, the slice scanners)
  hard-code `dev/store_rename_slices` and do not run from `dev/archive/store_rename_2026-11-15/`; anyone reusing
  them must re-point or copy them (HANDOFF l.286-289). A caveat, not work.
- **O-51. Stale paths in the glossary records**: `glossary_naming_decisions_status.md` l.3 links
  `glossary_docs_pass_2026-11-15.md` (now in `dev/archive/glossary_docs_pass_2026-11-15/`); the decisions file l.5
  names `dev/glossary_candidates_*` and l.31 `dev/store_rename_plan_2026-11-10.md` (both archived). Moot if both files
  are archived.

---

## 6. Story material

- **The release that nobody watched** (2026-11-15). CI's floor leg had been red since `c1a42c24` and nobody looked;
  the fix found that half the "flaky" failures were a bitwise tie between the default trust-region radius and CG's
  first step, decided by the runner's CPU. Lessons recorded: check both legs after every push; tests drive their
  events instead of relying on a trajectory. The same day, 18 GB of review copies filled the 64 GB disk; two days
  earlier a test suite beside a docs build left 0 GB of memory on the 13 GB laptop.
- **Branching** (2026-11-15): "future commits will be on a branch. The reason for using a branch is the fact that this
  refactor will be major and severely breaking" (Nick). `main` has not moved since.
- **The pause that widened the jets** (2026-11-17): Nick asked for a pause after P4 and decided to generalize the
  jets first: one jet group of any number of axes, `pp` and the integer `order` gone. Paused "for a couple of days"
  for his review and his token budget.
- **Agents**: Fable 5.2 at medium effort in the cloud session (P0-P4), then two Opus 5.5 agents at high effort on the
  laptop, kept across slices (Nick's choice), then fresh implementers per large slice. By K5-K7 a slice used 8 to 13
  agents and 12 to 18 hours (`PROCESS_HANDOFF.md` §3).
- **The backlog kept growing, gently**: "Note for consideration later, after this refactor" (2026-11-17); "worth
  filing away" (2026-11-20); "let's make sure we take a moment to consider the backlog. We may make another Part 3 from
  the backlog before release" (2026-11-20); "make a note of this in the list of things to consider for Part 3"
  (2026-12-03).
- **An old unease, answered by the refactor**: "it feels like there is something off with the architecture here.
  Like, we have reached for generic tools rather than carefully considering what we are trying to do" (Nick,
  2026-08-21). Three months later: "Agree with split. I have been wanting to do something like this for some time."
  (2026-11-16).
- **A design that kept being deferred until it was simply built**: the data-shaped residual weight, deferred on
  2026-09-03 after two reviewers found its single-mechanism design broke a shipped example, came back as K1's two
  weights, a product, exactly the shape the reviewers recommended.
- **Masks, from history** (Nick, 2026-12-05): "This derives from an ancient research version of this code, from
  years ago, where the masks were float arrays ... The selection rule from K5 cuts against the main way masking has
  been done for a long time. That said, it does deal with nans correctly."
- **The diagnosis** (Nick, 2026-12-05, `PROCESS_HANDOFF.md` §2): "The task in the K-slices arc is really not that
  complicated. I was expecting a few slices of a few hours each. It ballooned into an incredibly long and complicated
  process"; "the primary issue results from trying too hard to satisfy mis-specified constraints".

---

## 7. Doubts

### 7.1 Statements in HANDOFF's head that are now false or stale

- l.3-4: "Updated 2026-11-15 ... and on 2026-11-19": the file was edited on 11-24, 11-25 and 12-03 after that.
- l.41: "Library code has been changed on the branch since 2026-11-16 (slices P0 to P4 of Part 1)": now P0-P16, M0-M5,
  K0-K7 and the pieces of 12-05.
- l.43: "the packing sub-arc (K0 to K7) is planned ... nothing is built": all eight slices are built and CI-green
  (K0 11-25 to K7 12-05). The head says nothing of K0-K7, the light pieces of 12-05, the zeroing guidelines and their
  validation, the `zero_padding` keyword, the library survey and fixes A/B, the "How do I" pages (`dev/howdoi/`), the
  matcher plan (`dev/validator/`), the new open question on masking, or `PROCESS_HANDOFF.md`.
- l.43, l.51-52: "Next: the maintainer's sign-off of the plan as a whole, and of its §14": done 11-25.
- l.57: "All of this is uncommitted": committed (`1eda7fc8`, `3375d213`).
- l.62-76 (the 11-24 block) and l.78-97 (the 11-23 block): the M-arc stop "for the maintainer to discuss
  `M_ARC_DECISIONS.md`" happened (ruled 11-24/25); `PACKING_REFACTOR.md` §5's open rulings were overtaken by the plan.
- l.94-97, l.117: "then the `from_t3` slice, then P17": the order is now `from_t3`, the seed-route slice for `c`
  (added 12-03), P17, P18, P19 (`PROCESS_HANDOFF.md` §9); P20 became K0.
- l.99-158 (START HERE, 11-19): "P16 is COMMITTED ... at a PAUSE AFTER P16" and "Next: an agent does one combined
  audit": long past. l.132-134 "two Opus 5.5 agents ... kept from slice to slice" contradicts l.176 "Fable 5.2,
  medium effort" (different periods; neither describes the K arc's fresh-per-part agents). l.126 "-n 2 ... about
  1,800 tests and 31 minutes" vs l.134 "the full gate at -n 3" vs machine rules l.361 "-n 3 at most"; today 2,097
  tests, about 35 minutes.
- l.141-151 "Read, in this order": points to "the end of the block STATE AT THE PAUSE OF 2026-11-17" as current and
  to `PART1_PLAN.md` "section 5 (P5 is next)": stale.
- l.128, l.191, l.200: the jet group letter `J` and `GroupLengths(J, W, K, C)`: renamed `P` in M0.
- l.170-221: "P5 is NOT started" and "the plan ... awaits Nick's review": past. l.211-214 "Claude amends the decision
  records ... NOT yet done": done 11-19 (TARGET_DECISIONS banner).
- l.223-229 (state of 11-16): "11 remain", "HELD ... group E", "OWED: a prototype for 5.4", "NEXT: 8.3, 8.4, 9.3":
  all decided later; "A Claude doc mirrors the folder": status unknown.
- l.231-250 ("Settled so far"): `probe(ww, pp=None, order=0)`, "an optional axis `T`", "weight shaped `(d,) + T`"
  were replaced by the jets generalization (no `pp`, `order` a tuple, `affine_jet`) and by K1's two weights.
- l.252-257: "a performance gate on the Darcy ladders before any hand kernel is deleted": moved to Part 2 by Nick;
  K0 deleted the kernels without it. "Open with Nick: stage 1 ... as its own release?": overtaken by "no release
  until Parts 1 and 2". "An exact-equality test cleanup as a pre-slice": whether done, unknown.
- l.261: "2026.5.0 -- tag pending; the session flips this line after the tag": the tag and PyPI happened (l.11 says
  so); the line was never flipped.
- l.478-479: data-shaped residual weighting listed as open: overtaken by K1.
- l.463, l.467: the chunk overshoot and `_blm.hvp` items refer to deleted code.

### 7.2 CLAUDE.md "Current state" and "Open questions / TODO"

- l.411-412 "P0 to P16 are built ... M0 to M5 complete; P17 is next": K0-K7 and more since; next is `from_t3`.
- l.414-416 "not yet planned or built" (packing decisions) and "planned and signed off ..., not built: start at
  `K_ORCHESTRATOR_HANDOFF.md`": built. The resume pointer should now be `PROCESS_HANDOFF.md` / the newest
  orchestrator handoff.
- l.417-418 the 2026-11-24 process rule: under reconsideration since 12-05 (the light process used for the last
  four pieces; `PROCESS_HANDOFF.md` §6).
- l.435 "1,407 tests / 49,058 subtests; ~7 min with `-n auto` on 4+ cores": true of the release; the branch has
  2,097 tests and takes about 35 minutes on the laptop.
- l.554 "Deferred to 1.1; 1.0 ships as an honest mid-level toolkit": old version naming (releases are 2026.x).
- l.567 "Smaller niceties (per-test seeding -> `pytest -n auto`; ...)": per-test seeding is done (Phase D, l.436).
- Routing section l.44-48: names one open question; there are now two, and the one it names was answered by the
  refactor's 3.4 (the file does not say so yet).
- The two sections describe the released library on purpose (l.418-420); P19 is to bring them in line.

### 7.3 Other contradictions and unknowns

- `dev/README.md` says one living `HANDOFF.md` by default; in practice the live state is in
  `graded_messages/implementation/K_ORCHESTRATOR_HANDOFF.md`, `dev/PROCESS_HANDOFF.md` and `LOG.md`, while
  `HANDOFF.md`'s head is ten days stale. CLAUDE.md's "handoff ritual" (refresh HANDOFF, archive superseded notes) was
  not followed during the K arc.
- The floor env: the release gates name `tttt` (numpy 1.22.4) as the floor; CI's floor is numpy 1.26.4, and
  `ci_floor_fix` §5 shows `tttt` cannot reproduce xdist failures. CLAUDE.md asks for "the numpy-1.26 floor" at a
  release. Which local env is the floor gate is unclear.
- `OPEN_QUESTION_extension_surface.md`: CLAUDE.md forbids archiving a standing question until resolved; the
  refactor resolved it in a decision, and its archiving is planned at P19. Until then the file reads as open.
- `paper_scope.md`'s checklist still shows the "live-file cleanup" unchecked though `t3svd_verification.md` was
  restored (to `docs/contributor/`, not `docs/` as planned); whether the ~30 dead links were all fixed: not checked.
- O-25 (`_manifold_point_tangent` gone, `point_tangent` a geometry member): whether the backlog item is done is
  unknown.
- O-40: whether Nick confirmed `error_table=True` and the `jets.py` doctest: unknown from my documents.
- Not on my assignment list but at the top level: `PROCESS_HANDOFF.md` and `OPEN_QUESTION_masking_mechanism.md`
  (both 2026-12-05). I read and inventoried them; another agent may also cover them.
