# The packing sub-arc (K0 to K7): handoff to the orchestrator

Written by Claude on 2026-11-25, at the end of the planning session, for the same session after a compaction (or for
a new one). **You are the orchestrator of this arc** (the maintainer, Nick, asked for it). Nothing of the arc is
built. Everything you need is in files; this page says what they are, what the maintainer asked, and what to watch.

## 0. RESUME HERE (written 2026-12-05 21:04 CT, just before a compaction)

**Read this section, then act. Everything below it in this file is older background.**

### State in one paragraph

The packing sub-arc (slices K0 to K7) is DONE and on `graded-messages`, CI green. After it the maintainer (Nick)
ordered small pieces one at a time, run LIGHT (one Opus implementer at medium effort who looks first and reports
the smallest change, direct edits, the suite once, a reviewer only at my judgement). Landed with green CI: the
corewise `mask=`; the doubled `allclose`; `local_model(frame=F)` keeps the caller's frame; the padding gaps
(`retract`, `project`, `to_ut3`); `UNIFORM_COREWISE.randn` zero padding. **The remaining Part 1 slices
(`from_t3`, the seed route for `c`, P17, P18, P19) are NOT to be started in this session**: he is developing a new
process in another session (handoff for it: `dev/PROCESS_HANDOFF.md`) and will test it on them.

### In progress right now (branch `randn-keyword`, checked out; pushed)

1. **The `zero_padding` keyword** (entries 207, 211, 212): `zero_padding: bool = True` on the uniform random
   constructors of tangents and variations (corewise, manifold, shared uniform geometries' `randn` / `randn_like`;
   `UT3Variations.randn` / `randn_like`); not on ragged geometries; tests that took junk from `randn` get it back
   (`padding_gaps/RANDN_SURVEY.md`). **Its implementer has uncommitted edits in the working tree
   (`t3toolbox/shared_geometry.py`, `uniform_frame_variations_format.py`, `uniform_manifold.py`, five test files)
   and was on its full suite run.** When it reports: read the diff, check its note
   (`padding_gaps/RANDN_KEYWORD.md`), commit those files BY NAME, squash `randn-keyword` onto `graded-messages`
   (`git switch graded-messages; git merge --squash randn-keyword; git reset -q -- dev`; commit the code; then
   `git add dev/graded_messages dev/HANDOFF.md dev/PROCESS_HANDOFF.md dev/zeroing_validation
   dev/OPEN_QUESTION_masking_mechanism.md` and commit the records; check `git diff randn-keyword --stat` on those
   paths is empty), push, watch CI through the harness's background mode, add a line to `LOG.md`. **This squash
   also carries the new docs page and its table-of-contents entry** (below). If the implementer never reports,
   check `git status` and the scratch logs before doing anything; do not discard its edits.
2. **Fixes A and B from the library survey** (entry 219; plan accepted: `dev/zeroing_validation/AB_LOOK.md`, about
   seven library lines): `ufv_variations_sum_stack` masks before summing; `ut3_squash_tails` returns the masked
   Tucker supercore (fixes tensor `+`, `-`, `sum_stack`, `squash_tails`); the uniform left/right TT
   orthogonalization returns the masked Tucker supercore; `ut3svd_supercores` (and the private shared twin) gets
   its precondition stated in the docstring, no code. **They use the existing PRODUCT mask functions; no
   selection is introduced.** Its implementer has made no edits and waits for my word: give it AFTER item 1 has
   landed, on a fresh short branch off `graded-messages` (e.g. `padding-ab`), with the last recorded suite counts
   (from item 1's note). Its gate: changed modules' doctests, changed test files alone, the suite once, the slow
   tier serially, the floor. Then read the diff, commit by name, squash, push, CI, a line in `LOG.md`.

### Decided today, to respect (each with how firmly the maintainer holds it)

- **The zeroing guidelines:** `docs/contributor/padding_zeroing_guidelines.md` (on `randn-keyword`, lands with
  item 1). Guidance, not rules; validated once (`dev/zeroing_validation/`). **FIRM (entry 218): do not add cases
  or rules to that page and do not quote decided cases as precedent; change it only for a strong reason, stated.**
  It is deliberately silent on the masking mechanism (entry 220).
- **The masking mechanism (multiply or select) is an OPEN question and his:**
  `dev/OPEN_QUESTION_masking_mechanism.md`. Do not convert product masks to selections or the reverse; new code
  uses its module's existing mechanism. (`CLAUDE.md`'s list of open questions was not edited; he was told.)
- FIRM (198): `ut3_unscale_coordinates` rightly zeroes the TT cores. TENTATIVE (199): the engine's `'w'` echo and a
  held variable are left as they are. LEAN (205): `model.batch` left. MEDIUM, not precedent (199, 212): the local
  model's frame; the keyword's scope. Adding two uniform tensors should zero (216): being fixed in item 2.
- The survey's "lean" cases (scaling a tensor, the weights' `concatenate` / `kronecker`, `ut3_absorb_weights`,
  tying Tucker factors, one tangent helper) are LEFT. `nan` / `inf` in core padding (about forty calls) waits on the
  open question.
- Process (195 and my memory files): weigh a design against the size of its goal; state a size budget; a rule
  carries its purpose and its limit; questions to him are self-contained in plain words with a default; record how
  firmly he answers; a number measured with existing guards switched off is not evidence.

### After items 1 and 2

Report to him. He said the next step in this session is **"some cleanup": he defines it: ask, do not guess**
(candidates I offered: the working notes under `dev/graded_messages/`; `CLAUDE.md`'s "Current state"; the side
branches on the remote; code-level simplification, which may belong with the new process). Offer once whether he
wants a second validation run of the guidelines (he may not: his point about variance and bias).

### Standing rules (unchanged)

Never edit `t3toolbox/`, `tests/`, `examples/` myself: agents do (the docs page was moved at his explicit word).
Stage files by name; never `git add docs` or `git add dev` as folders (another session drafts untracked pages
under `docs/howdoi/`, `examples/howdoi/`, `dev/howdoi/`, `dev/validator/`: leave them alone). Docs steps of a gate
run on a copy made from the commit. One heavy run at a time (13 GB); long runs through the harness's background
mode. Hold other pushes to `graded-messages` while CI runs. Read `date` before writing a time. Commit messages end
with the two trailer lines. Never quote agent ids to him. Decisions go in `K_ARC_DECISIONS.md` (220 entries so
far); live agent ids are in the scratch note `ORCHESTRATOR_AGENTS.md` (scratchpad) if it survives.

## 1. Where things stand (at the arc's start, 2026-11-25)

- Branch `graded-messages`; the plan and its records were committed on 2026-11-25 (`git log -1` shows the commit, "dev:
  the packing sub-arc planned"). Not pushed at the time of writing: ask the maintainer before the first push, or push
  with K0 as the process below does.
- **The plan is signed off** by its critic (four rounds) and by the maintainer ("I sign off on the design"):
  `dev/graded_messages/PACKING_PLAN.md`, revision 5, 972 lines. Eight slices, K0 to K7, before P17.
- The M arc's logged decisions were ruled in the same session (`M_ARC_DECISIONS.md`, last section). Still pending with
  the maintainer, and not this arc's: the sampling audit's decisions 3 (corewise placement) and 4 (the name
  "Hessian"). After K7: the small `from_t3` slice and **the seed-route slice for `c`** (added 2026-12-03; `K_ARC_DECISIONS.md` 144, 145; `PACKING_PLAN.md` §9), then P17, P18, P19 (P20 is K0 now).
- **The audit of every `typ.Any` in the sampling layer and what is downstream** (the maintainer's request,
  2026-11-25: case by case, why it is there and whether it can be made strict; `sampling_definitions` exempt) **was
  planned after K7 and was moved by him on 2026-12-03 to the beginning of the matcher arc, between Part 1 and Part
  2** (`K_ARC_DECISIONS.md` 146; `dev/validator/FOR_THE_REFACTOR.md` item 6): Part 1 closes with that debt open, by
  decision. The handovers of K1 to K7 go on listing the ones each slice leaves (`K_BRIEF.md` §5): that list is what
  the audit starts from; the count before K1 is in `K_ARC_DECISIONS.md`.
- Untracked files to leave alone: `release_notes_2026.*.md`, `dev/check_t3svd_retraction_second_order.py`.

## 2. Read these on resuming, in this order

1. This file.
2. `dev/graded_messages/PACKING_PLAN.md`, whole. It is the specification. §7 has the slices; §12 to §14 the decisions.
3. `dev/graded_messages/PACKING_PLAN_NOTES.md` §7 to §9 (the maintainer's review, with his words). The earlier
   sections are the planning session's rulings in order; the plan already carries them.
4. `implementation/BRIEF.md` and `implementation/ORCHESTRATION.md`: the process documents of the P and M slices (the
   agents' brief; what the orchestrating session does per slice; the gate; lessons learned the hard way). **In the
   planning session these were read by a sub-agent, not firsthand: read them yourself.** `run_gate.sh` is the gate.
5. As models: `implementation/M2_DESIGN_NOTE.md` and `M2_DESIGN_REVIEW.md` (a slice's plan and its critique),
   `M2_part4_HANDOVER.md` (a handover), `M_ARC_DECISIONS.md` (the decision log the maintainer discusses afterwards),
   the tail of `LOG.md` (the M arc's entries).
6. `reviews/packing_plan/REVIEW_r4.md` (the critic's last notes for the builders) and `REVIEW_r1.md` §1 (its
   experiments; the scripts are kept in `packing_audit/critic_experiments/`).
7. For K0: `packing_audit/K_MEASUREMENTS.md`, section M1.

Also re-read the root `CLAUDE.md` (house rules) and the memory index. Two memories bind this arc: no direct library
edits outside the process (the process is now authorized: the agents implement, you do not), and "comments are
content".

## 3. The process the maintainer set (2026-11-25, his words)

"The implementation will take the normal approach: an orchestrator oversees two Opus 5.5 agents on high effort, an
implementer and a reviewer, both of which are instructed to get familiar with the library before starting, and to use
judgement and first principles thinking rather than blindly following rules. Each slice includes a plan phase and an
implementation phase. In the plan phase the implementer writes a more detailed plan about the specific slice, the
reviewer critiques it, and they go back and forth until the reviewer signs off. Then they send it to the
orchestrator, who can approve or send it back. Once approved, the implementer implements the slice, the reviewer
reviews their implementation, and they go back and forth. Once the reviewer signs off, they send it to the
orchestrator who either approves and initiates the next slice, or sends it back for more work. The orchestrator is
advised to use their judgement for decisions along the way, except for big decisions or major unforseen problems
which they can pause and talk to me about. The orchestrator logs all decisions, and then after the entire arc is
complete, discusses it with me. I would like you to be the orchestrator."

**Precedence (the maintainer, 2026-11-25): "my instructions here in chat supercede those in BRIEF.md and
ORCHESTRATION.md wherever they conflict."** The quotation above is the process. `BRIEF.md` and `ORCHESTRATION.md`
are the older practice: use them for what the quotation does not say (the gate, the artifacts, the lessons), and
where they differ from it (for example a rule to be followed where he asks for judgement, or a different sequence
of approvals), the quotation wins. Tell the agents the same in their brief.

How that maps onto the existing practice (to be checked against `ORCHESTRATION.md` when you read it; the mapping
below is Claude's, and yields to the quotation too):

- **Per slice:** `K<n>_DESIGN_NOTE.md` (the implementer) -> `K<n>_DESIGN_REVIEW_r<k>.md` (the reviewer), rounds until
  the reviewer signs off -> **you approve or send back** -> the build -> `K<n>_HANDOVER.md` -> `K<n>_REVIEW_r<k>.md`
  and `K<n>_RESPONSE_r<k>.md`, rounds until the reviewer signs off -> **you approve or send back** -> you write the
  `LOG.md` entry, commit (staging files by name, one commit per slice), push, and read both CI legs (draft PR #26;
  `gh run list --branch graded-messages`). Large slices (K1, K4, K5) in reviewed parts on a local side branch,
  squashed; the branch may be wrong between parts if the squash is right (the maintainer, 2026-11-24).
- **The agents:** two, started with the Agent tool, `model: opus`, `effort: high` (the maintainer's explicit
  instruction), kept from slice to slice with SendMessage while their context holds; when one fills, it writes a
  carry-over note and you start a replacement on it, and log it. Their brief must say: read `BRIEF.md`; get familiar
  with the library first (methods of `TuckerTensorTrain` traced into the backend, the engine
  `backend/sampling_variables.py`, and the modules their slice touches); use judgement and first-principles thinking,
  not rules followed blindly; stop and report when the plan cannot be done as written.
- **Agents never commit, push or switch branches. The implementer and the reviewer never run tests at the same time.**
  The gate runs at `-n 2` (a 13 GB laptop; the suite peaks near 10 GB): one heavy run at a time, never Sphinx beside
  tests. Expected-red lists are recorded by a run, never predicted.
- **Your log:** create `implementation/K_ARC_DECISIONS.md` with the first decision you make, one numbered entry each
  (the decision, the reason, where it is recorded), as `M_ARC_DECISIONS.md` does; larger rulings also in `LOG.md`. The
  maintainer discusses it after the arc.
- **When to pause for the maintainer** (my reading of "big decisions or major unforeseen problems"): a departure from
  a ruling in `PACKING_PLAN_NOTES.md` or from the design of the plan; a public name the plan does not have; a change
  of the slice order or of the scope (sampling and what is downstream of it); a silent wrong answer found in released
  behaviour; anything that would need a new principle. Small or clear things: decide, log, go on.
- **Budget.** The maintainer is on a Max plan and watches token use (memory: agent budget rules). He has authorized
  this arc's two agents. Do not add agents beyond the pair (and a replacement when one fills) without telling him;
  measure what K0 costs and tell him, so he can judge the rest.

## 4. The slices, with what to watch in each

The plan's §7 is the specification; these are the points the critic's four rounds raised that a builder can miss.

| Slice | Content | Watch |
|---|---|---|
| **K0** | Delete the old kernels, the old kinds, the bridge (the plan's P20, moved) | Begin with a fresh inventory. The orphan scan of `K_MEASUREMENTS.md` M1(a2) reads top-level definitions only: it lists `_BATCH_FIELDS` as unreferenced, which the batch's pytree registration uses. Tests that stay but use an old kernel as their oracle must be re-based on an independent one, or deleted with a reason. The gate is the full gate, the slow tier, both CI legs, and no code reference to a deleted name; not P20's grep as written (the pages' prose is P19's, `chunk_size` in the translation is P17's). |
| **K1** | The weights (`block_weight`, `full_weight`), `y` exact, the metric split by kind, the kind and the order into the batch | **Part 0 first:** the move of `kind` and `order` and the batch's methods, a refactor with a bitwise battery, reviewed apart. Its sites outside `backend/fitting.py` are listed in the plan (the display reads `oracle.order` and would print positional labels silently; the default draw; the `Oracle` protocol's text; the translation). The oracle's constructor checks (O-44, O-46) move to the batch's. Then bottom-up: the dense reference first, so its errors cannot correlate with the engine's. Optimizer runs are compared on gauge-invariant quantities. The largest slice. |
| **K2** | `backend/packing.py`, additive; `frame_stack_shape` public; the `PerSite` `TypeVar` | CI's Sphinx build is where a constrained `TypeVar` is first rendered; the fallback is in the plan. The old checkers stay until K3. |
| **K3** | The ragged layer takes sequences only (the sample, the data, the entries index as a tuple) | The ragged `entries` methods must stop calling `_as_index` here (it turns `(1, 2, 3)` into one array); `index_to_one_hot` takes the tuple; `pack_batch` gains its `pack_index` branch; the ragged functions refuse a uniform object. |
| **K4** | The frontend: `PackedVectors` (field `mode_sizes`), the uniform methods, the frontend batch class | Before the backend refuses anything. The refusal of the backend's batch at a frontend entry starts here. The design note must measure the tests that mix the tiers (`tests/_fits.py:232`, `tests/test_dispatch.py`, `tests/test_jax_absent.py`, `tests/test_least_squares_oracle.py`, `tests/oracle_sweeps/*`) and the short cross-references to `LeastSquaresBatch` in the docs. The translation builds the frontend batch from here and packs at `N = x0.N`, its validation data too. |
| **K5** | The uniform backend takes packed only; masking by selection; the data-space steps and the shape reads as single operations; the program-size gate | Selection: the zero has the array's dtype; comparisons with the tree before are on values, not bytes (signed zeros). The gate measures the optimized program (`jax.jit(f).lower(...).compile().as_text()`) at `d = 3` and `5`, never `1` or `2`. `ut3_unscale_coordinates` masks its output. |
| **K6** | The remaining `kind`-switched helpers, ragged only; `aligned_padded_frame` | Small. Each new function against the one it replaces, bitwise. |
| **K7** | The guards: hostile fixtures by default; the junk-in coverage meta-test | The surface it enumerates is sampling and what is downstream, not every uniform `__all__`. |

## 5. The rulings, in one screen (the notes have the words)

- **The definition:** the container is the form (a tuple or a list of `d` arrays is ragged; one array is packed).
  **No mixing. No guessing** (the function's name or an explicit argument says what the container cannot).
- No sampling function packs or unpacks. The ragged layer takes sequences only, the entries index included (a tuple
  of `d` integer arrays; lists accepted; no broadcasting between them).
- **G1:** the mode sizes are checked on the ragged form (backend checkers, plain arguments `shape`, `stack_shape`);
  automatic in the frontend, where a `PackedVectors` carries its `mode_sizes`.
- **G2:** liberal in, canonical out, for sampling and what is downstream. The engine masks everything it reads by
  selection (`where`), the sample included. Contract: data may hold anything in its padding; cores must be finite.
- **G3:** one operation per function, one return type; the engine (and `computed_names`) the only exemption; a `kind`
  argument is split when the computation or the structural check of its arguments depends on the kind; each typed
  face fixes its layer.
- **The weights:** `M = gamma * block_weight**2 * full_weight**2`. A size of 1 only on stack axes (`W`, `C`), never on
  structural ones (the mode, the jet slots, the edge); `y` exact on `W`; the modes of a probe object of the type of
  `z` agree in everything but the edge. No `sample_weight` yet.
- **The batch knows its kind** (`kind`, `order` static fields; `check`, `take`, `n_measurements`, `data_metric` its
  methods); `LeastSquaresOracle()` keeps `query`. **The frontend has its own batch class** of the same name, of
  `PackedVectors`, handing the backend `.data`; messages and `repr` name the module.
- **Helpers:** `probe_data_metric` and `affine_jet` are parametric over the forms; every other probe helper is ragged
  only (prepare ragged, pack last). Names are kind first.
- **The per-mode loops:** on the uniform layer a map over the modes is one array operation; the conversions and the
  dense reference are exempt.
- **Deferred:** the option to skip the entry masking, to Part 2; the uniform library's padding audit, the upstream
  G3 cleanups and a `sample_weight`, to the backlog after Part 2.
- From the M arc's rulings, binding here too: bitwise agreement of optimizer paths is welcome, not required; a side
  branch may be wrong between parts; comments are content (a scripted edit of comments is checked for ASCII diagrams
  and aligned signature columns; when in doubt, review).

## 6. What the planning session taught

- **A design made in one pass in conversation has seams.** Each round of the critic found real ones: a slice order
  that would have turned the frontend red; a wrapper class that broke the shared batch; a kind-free metric that could
  not check its block weight; consumers of fields that had moved. Expect the same of a slice's design note, and have
  the reviewer run small experiments against its claims, as the critic did.
- **Claims about the code are checked in the code,** with `file:line` at a stated commit and counts with their
  method. The plan's are at `3375d213`; every slice re-measures on its own tree.
- **The maintainer** leads with principles and wants the reasoning and a recommendation before a question; brief,
  plain prose; pros and cons on both sides when he is undecided. He does not want to micromanage the order of work.
- **Environment:** `/home/nick/miniconda3/envs/t3toolbox/bin/python` (py3.11, numpy 2.4, jax 0.10) with
  `PYTHONPATH=/home/nick/repos/T3Toolbox`; the floor env `tttt` (py3.9, numpy 1.22, jax 0.4.30) for reproducing floor
  failures; `gh` is authenticated. The gate: `dev/graded_messages/implementation/run_gate.sh` (see its header and
  `ORCHESTRATION.md`).

## 7. The first steps after reading

1. Tell the maintainer you are back up to speed, in a few lines, and what you will do first.
2. Start the pair on K0: the orientation (read-only), then K0's design note and its review.
3. Open `K_ARC_DECISIONS.md` and the `LOG.md` entry for the arc's start.
