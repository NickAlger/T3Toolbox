# The packing sub-arc (K0 to K7): handoff to the orchestrator

Written by Claude on 2026-11-25, at the end of the planning session, for the same session after a compaction (or for
a new one). **You are the orchestrator of this arc** (the maintainer, Nick, asked for it). Nothing of the arc is
built. Everything you need is in files; this page says what they are, what the maintainer asked, and what to watch.

## 0. RESUME HERE (written 2026-12-05, 19:58 CT: K0 to K7 and five small pieces done; the randn keyword in progress; the zeroing guidelines draft with the maintainer)

The rest of this page was written before the arc started and is still the background (sections 2 to 6). **What has
happened since, and where to pick up:**

- **K0** (`282b46a9`), **K1** (`6229d101`), **K2** (`8771fe33`), **K3** (`13439805`) and **K4** (`614676f9`, "K4: the
  frontend takes one form per layer; PackedVectors") **are done** and on `graded-messages` on the remote. The side
  branches `k1-wip`, `k3-wip` and `k4-wip` are kept (local and remote) as the record of the parts; nothing is built
  on them. K4's CI is green on both legs (`LOG.md`).
- **K5, the uniform backend takes packed only: DONE** (2026-12-04, 10:35 CT; `LOG.md`, "K5 complete"; entries
  141 to 158; the side branch `k5-wip` kept local and on the remote as the record of the parts). **If `LOG.md`
  has no line on K5's CI: read CI on both legs for the squash commit on `graded-messages` first**, and add the
  line. (Done: green on both legs, the examples and the docs.)
- **K6, the remaining helpers: DONE** (2026-12-04, 23:16 CT; `LOG.md`, "K6 complete"; entries 160 to 174; the
  side branch `k6-wip` kept local and on the remote as the record of the parts). **If `LOG.md` has no line on K6's
  CI: read CI on both legs for the squash commit on `graded-messages` first** (hold other pushes while it runs),
  and add the line.
- **K7, the guards: DONE** (2026-12-05, 11:22 CT; `LOG.md`, "K7 complete"; entries 175 to 187; the side branch
  `k7-wip` kept local and on the remote as the record of the parts). **The packing sub-arc, slices K0 to K7, is
  complete.**
- **The pause of entry 183 holds for the arc's slices** (no `from_t3` slice, no seed-route slice, no P17 until
  the maintainer says so). **He lifted it for one mini-arc (entry 189, 2026-12-05, 12:12 CT): an optional `mask=`
  argument on the corewise functions** ("very simple light edits ... I do not want to see this slice spill over
  into anything complicated"): (a) survey `t3toolbox/corewise.py`; (b) `mask=` on the functions that compare or
  reduce, `None` meaning today's behaviour; (c) wire it in where a uniform object calls them. One implementer and
  one reviewer, Opus, **medium effort**, no required reading of the tensor class. **DONE (entry 196): squashed onto `graded-messages` (`8cea63d9` code, `19d19955` records) and pushed
  2026-12-05; its CI run is watched (if `LOG.md` has no line on it, read CI and add one).** **The doubled `allclose` is fixed (entries 192, 193, 197): squashed onto `graded-messages` (`ba58cc4a`
  code, `20c76446` records) and pushed 2026-12-05, 15:21 CT; its CI run is watched (if `LOG.md` has no line on its
  CI, read CI and add one; hold other pushes to `graded-messages` while it runs).** **The local model keeps the caller's frame: DONE (entry 202; `99f0d17a` on `graded-messages`, pushed; its CI
  run is watched: if `LOG.md` has no line on its CI, read it and add one).** **The padding gaps are fixed (entry 203; `d8bc281f` on `graded-messages`, pushed 2026-12-05, 18:24 CT; its CI
  run is watched: if `LOG.md` has no line on its CI, read it and add one; the handoff commit after it is local
  until then).** **Nothing is in progress and no agent is running.** **`UNIFORM_COREWISE.randn` returns zero padding (entries 204, 206): landed with this page's commit; if
  `LOG.md` has no line on its CI, read CI and add one.** **The maintainer's answers of 2026-12-05 (entries 198,
  199, 204, 205):** the unscaling's TT cores rightly zeroed (firm); the engine's `'w'` echo and the held variable
  left (tentative); `model.batch` left (a lean); a reviewer is used at the orchestrator's judgement for the rest
  of this session. **In progress (19:58 CT), on the short branch `randn-keyword` (checked out): the keyword `zero_padding: bool =
  True` on the uniform random constructors of tangents and variations (entries 207, 211, 212: his decision, medium
  confidence, not a precedent), and the tests that took their junk from `randn` given it back
  (`padding_gaps/RANDN_SURVEY.md`): one implementer (Opus, medium), the suite once; then read the diff, commit,
  squash, push, CI, a line in `LOG.md`.** **The zeroing guidelines are a page of the contributor guide (`docs/contributor/padding_zeroing_guidelines.md`;
  entries 208 to 216: guidance, not rules; validated once by an agent without context:
  `dev/zeroing_validation/`: it agreed on seven of nine cases, the two others borderline; the maintainer: do not
  tune the page until an agent reproduces our borderline answers). It lands with the `randn` keyword's branch.
  In progress (20:23 CT, entry 217): an Opus agent surveys the library from that page alone for places where it
  would decide differently (`dev/zeroing_validation/LIBRARY_SURVEY.md`); THEN show the cases to the maintainer;
  for those he agrees with, a mini-slice (light). **His firm instruction (entry 218): the cases are fixed, NOT added to
  the page as worked cases or rules, and not quoted later as precedent; the page changes only for a strong
  reason, stated.** Known: `x + y` on uniform tensors does not zero (he decided it
  should).** Every other piece he ordered after K7 is done. What he said comes next in this session: "finish our
  current slices, then do some cleanup": the cleanup is to be defined by him: ask, do not guess.** **The process discussion has moved to another session** (his decision; a handoff for it:
  `dev/PROCESS_HANDOFF.md`); the new process is to be tried on the remaining Part 1 slices, so do not start those
  here. Then report to the maintainer; the pause of entry 183 holds for everything else. **The padding gaps
  (entry 191: what is new has zero padding; a carried frame is returned untouched: `project` selects the
  variations only): no fix ordered.** After his word: direct edits on a short side branch (no
  step scripts, no parts), one review, the gate (docs steps on a copy), squash, CI. **Also open with him:** the
  list of known padding gaps (given to him 2026-12-05; his rule: what a function returns has zero padding; what an
  object merely holds keeps its junk; no fix ordered yet), and a talk about process, after these two items.
- **What would come next, only on his word, before P17:** the small `from_t3` slice and **the seed-route slice for
  `c`** (entries 144, 145; `dev/validator/FOR_THE_REFACTOR.md` item 1), each with plan and implementation phases;
  then P17, P18, P19 (P19's accumulated list is in the `LOG.md` entries "K2 complete" to "K7 complete", under
  "Carried", and in each slice's last handover). After the whole arc: the discussion of `K_ARC_DECISIONS.md` with
  him (items marked "for the discussion after the arc" in the log).
- **A lesson for the orchestrator (entry 177): weigh a design against the size of its goal before taking it to the
  maintainer; a number measured with the existing guards switched off is not evidence for a new guard.**
- **After K5:** K6 (the remaining helpers), K7 (the guards), then the small `from_t3` slice and **the seed-route
  slice for `c`** (entries 144, 145), then P17, P18, P19.
- **How the orchestrator waits:** a long run it starts itself goes through the harness's background mode (which
  notifies), never `nohup` (entry 140); times written into records are read from `date` first.
- **Ruled by the maintainer during K5:** the name `sampling_variables.frame_padded_width(frame)` (part R's);
  **a slice after K7 and before P17 for the seed route of `c`** (entries 144, 145: plan it when K7 is done).
- **Another session of the maintainer's** reads the library and writes its own documents under `dev/` (entry 138:
  `dev/validator/` is its): stage files by name; leave its files alone.
- **A third session of the maintainer's writes documentation (since 2026-12-04, 10:50 CT): new pages under `docs/`
  (today `docs/howdoi/`) and working files under `dev/howdoi/`; additive only, no existing page changed.** They are
  untracked files in this same working tree. What follows for this arc (entry 159): **never `git add docs` or
  `git add dev` as a folder, in a commit or in a backup through a temporary index: name each file** (the squash's
  records commit names `dev/graded_messages` and `dev/HANDOFF.md` only, as before); a `diff -r` of a remade tree
  against the working tree's `docs/` will show its pages: they are not a finding; **the gate's page doctests and
  the Sphinx build read every page under `docs/`, its untracked ones too: a failure or a warning in a page of
  `docs/howdoi/` is not this arc's and is not fixed by an agent of this arc**; **since entry 172 the gate's docs
  steps (page doctests, Sphinx `-W`) are always run on a copy made from the commit plus the part's steps, never on
  the working tree** (its pages are drafts in progress; it also writes under `examples/howdoi/` and
  `docs/contributor/`); its files ride along untracked when this session switches branches.
- **How a slice is run** (what K0 to K3 settled; `K_ARC_DECISIONS.md`): `K_BRIEF.md` is the agents' brief. **An agent
  lasts about one phase, and a full orientation costs half its context**: the designer and the first reviewer orient
  fully; a builder, a closer or a fixer gets a bounded orientation (the brief, the paths it changes, the
  predecessor's carry-over) and reports its context every time; each hands over in `K_IMPLEMENTER_CARRYOVER.md` or
  `K_REVIEWER_CARRYOVER.md`. The reviewer orients while the implementer works and writes its own checks before it
  sees the work; every fresh reader of a design has found something the others had not, so a builder reads the
  design before building and a second reviewer prepares before the build. Public docstrings and the table of every
  refusal (exception and exact message) are written in full and reviewed before the code. Lists of sites are scans.
  **A library change is built as step scripts** that take the tree's root and assert each replacement exactly once
  (`k3/steps/` is the model), so that it is proven on a scratch copy while a reviewer has the machine and rerun on
  the tree, and so that a part is reproducible from its base commit. **Where tests must change with a call form,
  convert them first, alone, on the unchanged library** (K3's part T), reviewed by the values each test computes
  node by node and by mutants on the identical library. One heavy run at a time (13 GB). The unreviewed tree is
  backed up on the remote through a temporary index and `git commit-tree`. A squash goes through
  `git merge --squash` on `graded-messages`, the code committed first and the records after. `.gitignore` ignores
  folders named `build/`. **Read `date` before writing a time.**
- **Read first:** `LOG.md` from "The packing sub-arc (K0 to K7) starts" to the end; `K_ARC_DECISIONS.md` whole (115
  entries and the maintainer's instructions during the arc); then this page's sections 3 to 6.
- **Ruled by the maintainer during the arc:** the name `RaggedOrPacked`; no alias for the plain union (the exact
  type written out: entries 92, 103, 109: the long annotation of the ragged entries index stays); examples of every
  main way of asking for entries (entry 109: done for the ragged layer in K3; K4 owes the uniform ones). Nothing
  waits for him now. After the arc: the discussion of the decision log (the audit of `typ.Any` has moved to the
  matcher arc: entry 146).
- **The working tree** is on `graded-messages`; the untracked files at the repository root
  (`release_notes_2026.*.md`, `dev/check_t3svd_retraction_second_order.py`) are the maintainer's and are left alone.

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
