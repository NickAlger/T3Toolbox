# Carried over: the live parts of older notes

Copied verbatim on 2026-12-20, when the notes they came from were archived, so that this unit does not depend on
the archive. Headings are demoted; paths and line numbers inside are as they were written, and may name files
that have since moved (`dev/refactor/...` is now `dev/archive/refactor_notes_2026-12-20/...`,
`dev/validator/...` is `dev/archive/matcher_arc_2026-12-20/...`, `dev/howdoi/...` is
`dev/archive/howdoi_pages_2026-12-05/...`, `dev/simplification/...` is `dev/archive/simplification_surveys_2026-12-08/...`,
`dev/graded_boundary_messages/...` is `dev/archive/engine_boundaries_2026-12-23/...`). The unit's `README.md` says what each
section bears on.

---

## Before release (08 §7)

_From `dev/refactor/08_ROADMAP.md`, lines 1340 to 1398; now at `dev/archive/refactor_notes_2026-12-20/08_ROADMAP.md`._

##### 7. Before release

###### Purpose

A release ships Parts 1 and 2 (and whatever of §1, §2, §5 and §6 is done) to users, as one large and breaking change
from 2026.5.0. Before it: a complete review, the gates, and the notes that tell a 2026.5.0 user what changed.

###### What is already decided

- **No release of Part 1 alone**; the work stays on the branch until both parts are done (2026-11-16,
  `REVIEW_DECISIONS.md` entry 95, among the small items settled with the maintainer; restated in the old handoff's
  "standing rules" as "No release until Part 1 and Part 2 are both done"; his own words not quoted; firmness not
  recorded).
- **The backlog is considered after Parts 1 and 2, before the release**, and a Part 3 may be made from it (Nick,
  2026-11-20, tentative).
- **The draft pull request #26** (`graded-messages` into `main`, opened 2026-11-19) exists so that both CI legs, the
  examples and the docs build run on every push to the branch. It is not to be merged before Parts 1 and 2 are done
  (`dev/archive/graded_messages_2026-12-05/PART1_PLAN.md` line 2811 and the old handoff; who set this is not recorded).
- Nothing in the notes says when, in calendar terms, a release can happen, or what its version number is.

###### Inputs

- `10_PROCESS.md` for the release gates (as run for 2026.5.0: full suite; the slow tier, serially; the floor suite;
  doctests and the `-W` docs build on both environments; all examples; a wheel smoke test in a fresh venv) and the
  release steps (bump the version sites, stamp the CHANGELOG, re-cut the untracked `release_notes_<version>.md`, gates,
  CI green, tag, approve `pypi`, clean-venv check, GitHub Release).
- The precedent for a complete review: the whole-library pre-release review of 2026-08-22 (19 lanes, 186 findings;
  `dev/archive/review_2026-08-22/`), done before 2026.2.0.
- `07_REMAINING_PART1.md` for the upgrade notes and CHANGELOG lines that P19 writes.

###### The items

1. **A complete review of code and documentation** before the release: planned (as relayed for this consolidation);
   no note gives its scope or form yet. It is the natural place to show the maintainer the public names the
   orchestrator decided alone (for example `check_coordinate_scales`, recorded "for the maintainer" in P3 with no
   record that he saw it; survey 09, items 31, 32).
2. **The release gates** (`10_PROCESS.md`). Two notes bear on them: the slow-tier command in `CLAUDE.md` lacks
   `tests/test_sampling_uniform.py`, whose slow rows `run_gate.sh` already runs (P19's fix, `07_REMAINING_PART1.md`);
   and which local environment is the floor gate is unclear (`10_PROCESS.md`).
3. **Upgrade notes and CHANGELOG.** `CHANGELOG.md` and `docs/release_notes.md` are untouched on the branch, though much
   released behaviour has changed. P19 writes Part 1's notes (`07_REMAINING_PART1.md` holds the list). Each later arc
   adds its own: §1's fixes change released results (A, B, 82 and others); the matcher arc turns silent and opaque
   failures into refusals and changes frontend messages (V4, V5); Part 2 adds options and restores chunking. Whether
   users are told that Part 1 is slower on small problems is not recorded (4c item 14).
4. **The how-do-I page on upgrading** (item 32) and the wiring of the pages into the docs and README (§3); the README's
   how-do-I section only after the pages are on `main` and deployed.
5. **PR #26**: merge it, or replace it, once Parts 1 and 2 are done.
6. **Branch clean-up** (Nick's call, `09_DECISIONS.md`): the side branches on `origin` (`k1-wip`, `k3-wip` to
   `k7-wip`, `corewise-mask`, `allclose-fix`, `carried-frame`, `padding-gaps`, `randn-padding`, `randn-keyword`,
   `padding-ab`, `howdoi-docs`, `validator-plan`) can be deleted once `graded-messages` and the tags `archive/<name>`
   are pushed: every one is either merged or kept under a tag. `p16-wip` and `m2-wip` were never pushed; they exist
   only as the local tags `archive/p16-wip` and `archive/m2-wip` until the tags are pushed. The commands are in
   `dev/HANDOFF.md`.
7. **Zenodo DOI and the `gh-pages` branch** (5c item 24), if wanted with this release.

###### What it waits on

Parts 1 and 2 (and the matcher arc between them); the maintainer's choice on a Part 3 and on the simplification pass;
the complete review; green gates.

---

## Practical facts: the machine, environments, CI, the gate, the release gates (10 §8)

_From `dev/refactor/10_PROCESS.md`, lines 563 to 698; now at `dev/archive/refactor_notes_2026-12-20/10_PROCESS.md`._

**Note, 2026-12-20:** The machine facts are outdated in places: the laptop has 4 physical cores and the suite runs at `-n 4`; the gate script is `tools/run_gate.sh`.

##### 8. Practical facts

###### 8.1 The machine

The maintainer's laptop: 8 cores, 13 GB of memory, a 64 GB root disk with about 19 GB free (measured 2026-11-30; 8 GB
on 11-25; 18 GB of review copies once filled it, 2026-11-15). Memory is the limit. The suite peaks near 10 GB at
`-n 2`; jax workers reach 3 to 4 GB each (`-n 8` swapped). At `-n 3` the lowest free memory fell to 1.56 GB at P9a, so
the gate has run at `-n 2` since P9b, through the K arc and the last day. A suite beside a Sphinx build once left 0 GB
available (2026-11-13). So: one heavy run at a time.

Other sessions of the maintainer's work share this checkout and write untracked files (noted 2026-12-04): one writes
"How do I" pages (`docs/howdoi/`, `examples/howdoi/`, `dev/howdoi/`), one plans the matcher arc (`dev/validator/`).

###### 8.2 The environments

- **Current**: the conda env `t3toolbox`, Python 3.11, numpy 2.4.6, jax 0.10.2, scipy 1.17.1, optax 0.2.8, pytest
  9.1.1, pytest-xdist 3.8.0 (pytest-subtests absent; pytest 9 reports subtests itself). The twin of CI's current leg.
  Run as `PYTHONPATH=/home/nick/repos/T3Toolbox /home/nick/miniconda3/envs/t3toolbox/bin/python ...`; the gate calls
  `python3`, so put the env first on `PATH`.
- **Floor**: the conda env `tttt`, Python 3.9, numpy 1.22.4, jax 0.4.30; no xdist, no pytest-subtests, no optax.
  CI's floor is numpy 1.26.4, so `tttt` cannot reproduce xdist serialization failures and shows numpy-1.22 artefacts
  CI does not. A CI-like floor env is kept as a recipe, not an env: `python3.9 -m venv`, then
  `pip install --only-binary=:all: numpy==1.26.4 jax==0.4.30 jaxlib==0.4.30 scipy==1.13.1 ml-dtypes==0.5.4
  opt-einsum==3.4.0 pytest==8.4.2 pytest-subtests==0.15.0 pytest-xdist==3.8.0 execnet==2.1.2` (565 MB, a minute).
  A newer Python (3.13, numpy 2.5, jax 0.12) runs ahead of anything CI sees.

###### 8.3 CI

- The workflows (`.github/workflows/`) run on pushes and pull requests to `main` only. The draft pull request #26
  (`graded-messages` into `main`, opened 2026-11-19) makes them run on every push to `graded-messages`; it is not to be
  merged before Parts 1 and 2 are both done, and there is no release until then.
- `tests.yaml`, two legs: Python 3.9 / `numpy<2` / `jax==0.4.30` and Python 3.11 / `numpy>=2` / current `jax`; each
  runs the suite (`pytest tests/ -q -n auto`), the module doctests, the quickstart doctest, and every doc page except
  `doctest_style.md` in one `python -m doctest` command. An `examples` job (Python 3.11) runs every example.
  `build-sphinx-docs.yaml` runs `sphinx -W --keep-going`; `release.yaml` builds and publishes to PyPI.
- A run takes 20 to 35 minutes. Both legs are read after every push (`gh run list --branch graded-messages`; `gh` is
  authenticated); other pushes are held while CI runs (a records push cancelled a run in K3).

###### 8.4 The gate script and the helper tools

They are in `dev/refactor/tools/` (moved from the old notes folder `dev/graded_messages/implementation/`).

- **`run_gate.sh`**: the gate, run before every commit of a slice. Steps, strictly one after another: `suite` (`pytest
  tests/ -q -rfEs -p no:cacheprovider`, `-n N` when N > 1), `doctest-modules`, `doctest-quickstart`, `doctest-pages`
  (each page on its own since 2026-12-01), `examples`, `sphinx` (`-W --keep-going`, built under the log dir). `slow`
  only when named: `T3TOOLBOX_SLOW_TESTS=1` on `tests/test_oracle_sweep.py`, `tests/backend/test_uniform_curvature.py`
  and (since K5) `tests/test_sampling_uniform.py`, serial. Modes: `--detach`, `wait LOGDIR [SECONDS]`, `stop LOGDIR`,
  `quick TARGET...`. A lock (`/tmp/t3toolbox_gate.lock`) allows one run at a time; each step's wall time, peak memory
  and lowest free memory are recorded; it needs Linux `/proc` and `setsid`. It finds the repository three folders
  above itself (`dev/refactor/tools/` is also three deep, so it works there unchanged) and `timed.py`, `versions.py`
  beside itself; for docs steps on an archive copy, copy the three scripts into the copy at the same place. The suite
  step uses `-q`; a tally needs a `-v` log, so in the K arc one `-v` run served both (decision 16).
- **`timed.py`**: runs a command, sampling its process tree's RSS and the machine's MemAvailable twice a second; writes
  a stats line and a `.trace` file; `--limit` ends a run at a time limit. Used by `run_gate.sh`.
- **`versions.py`**: one line of package versions for the gate's log.
- **`tally.py`** (from `k1/`; earlier copies in `m0/`, `k0/`): compares two `pytest -v` logs node by node (outcome and
  subtest counts), printing every node that differs or is in one log only. Its `--part` option maps K1's test renames;
  otherwise not needed. Every last-day piece reported its tally against the previous run.
- **`inventory.py`** with **`inventory_names.json`**: a static scan (never imports the library) of `t3toolbox/`,
  `tests/`, `docs/`, `examples/`, `CLAUDE.md` and `README.md` for the names Part 1 changes or removes, frozen at P0
  (166 sampling names, 51 frontend methods, 6 model factories, 7 others), classifying each hit by context and kind.
  Same three-up repository computation. Built for the old P20's "no reference to a deleted name" search; K0 used its own
  scan instead. It may serve P19's sweep of prose; whether it will is not decided.

Many K-arc tools and baselines (batteries, witness plugins, scan scripts, `remake.sh` chains) stay in the per-slice
folders, which go to the archive; several records named scratchpad paths, which the notes say "may be cleared".

###### 8.5 The release gates (as run for 2026.5.0)

From the old `dev/HANDOFF.md`, carried over in full:

1. **Full suite**: `PYTHONPATH=$PWD <env-python> -m pytest tests/ -q -n 3` (tests are per-test seeded and
   order-independent).
2. **Slow tier**, required, serial: `T3TOOLBOX_SLOW_TESTS=1 PYTHONPATH=$PWD <env-python> -m pytest
   tests/test_oracle_sweep.py tests/backend/test_uniform_curvature.py -q -p no:cacheprovider`.
3. **Floor suite**, single process, on the floor env.
4. **Doctests and docs on both envs**: `pytest --doctest-modules t3toolbox`; `python -m doctest
   docs/getting_started.rst`; every `docs/*.md` and `docs/contributor/*.md` page except `doctest_style.md`;
   `docs/chunking.md` by hand on the floor env (CI's floor leg skips the page doctests when its test step fails);
   `python -m sphinx -W --keep-going -b html docs <out>` (about 18 minutes; zero warnings; check the rendered version).
5. **Examples**: all of `examples/*.py` (they need optax and scipy); 14 at 2026.5.0.
6. **Wheel smoke** (`dev/archive/release_plan_2026-07-13.md`, REL-2): build, `twine check`, the wheel's file list (the
   package modules and nothing else; 55 at 2026.5.0, different after the refactor), a fresh numpy-only Python 3.11 venv
   (the version, a fit, the jax-absent warning, the release's new paths). `__version__` reads installed metadata first,
   so an old editable install reports a stale version: read it from the fresh venv.
7. **A release**: bump the four version sites (`pyproject.toml`, `CITATION.cff`, the `__init__` fallback, the
   CHANGELOG heading), stamp the CHANGELOG, re-cut `release_notes_<version>.md` (untracked, repository root; the command
   is in `dev/archive/release_2026.5.0_prep_2026-11-15.md` §3), smoke, gates, commit, CI green, tag (Nick), approve
   the `pypi` environment, clean-venv check against PyPI, GitHub Release (Nick).

Two inconsistencies are open (section 9): the release command's slow tier has two files, the gate's three; and which
local env is the floor gate is unclear.

###### 8.6 Standing machine and repository practice

Carried from the old handoff and the briefs, with their reasons. The old handoff words the memory rule as one that
"binds the session and every agent"; who first set it is not recorded beyond the incidents.

- **Memory**: at most `-n 3`, and `-n 2` if anything else runs (`-n 2` since P9b). If the lowest free memory of
  a run falls below 1.5 GB, the gate goes to `-n 1` (the slice log, line 986). Heavy jobs one after another: the
  suite, the docs build, the floor suite, the examples, any battery; implementer and reviewer take turns at testing;
  nothing left running at the end of a turn. Reason: the incidents of section 8.1.
- **Disk**: clear the session scratch after each slice; review agents delete their copies. A copy for mutation testing
  needs only `t3toolbox/` and `tests/` (about 35 MB; the repository is 377 MB, mostly `docs/`). Delete a gate's
  `sphinx_html` and `sphinx_doctrees` once read; gzip kept `-v` logs.
- **Commits**: stage files by name, not `-a` or a whole folder (a directory-wide `git add` once swept an agent's draft
  into a commit, and other sessions' untracked files are in the tree). Not staged: `release_notes_*.md`, `*.npz`,
  `dev/check_t3svd_retraction_second_order.py`, a leftover `dev/graded_messages_handoff/`. Each message ends with the
  `Co-Authored-By:` line of the model that did the work and the session's `Claude-Session:` line. Commits are authored
  by NickAlger (his rule of 2026-11-16, when the branch's history was rewritten to fix it). Agents do not commit, push,
  switch branches or rewrite history; the orchestrator commits.
- **Other sessions' files** (`docs/howdoi/`, `examples/howdoi/`, `dev/howdoi/`, `dev/validator/`) are left alone; a
  `diff` showing them is not a finding. The docs steps of a gate run on a copy made from the commit (`git archive
  <commit> t3toolbox tests examples docs pyproject.toml README.md CHANGELOG.md | tar -x -C DIR`), since their draft
  pages can be broken (the maintainer's relay, 2026-12-04).
- **CI discipline**: both legs read after every push; structural tests drive their events deterministically (a stub, a
  script, or parameters away from a rounding tie: the trust-region default radius ties CG's first step bitwise, which
  tests avoid with `_untied_radius` in `tests/backend/test_optimizers.py`).
- **Docs and tests** (`CLAUDE.md`): zero Sphinx warnings; doctest output run and pasted, not written by hand; a blank
  line before a markdown doctest's closing fence; no doctest pinning a stop reason or step count at the resolution
  floor (BLAS-dependent). Tolerance tests for numerical things, exact tests for structural ones; a test is not weakened
  to pass.
- **T3Polynomial** (`/home/nick/repos/T3Polynomial`) is the consumer: read, not changed, its code not run before P18.
  Reports to the maintainer carry no agent ids.

###### 8.7 Where the old records are

The process handoff is `dev/archive/consolidation_2026-12-05/PROCESS_HANDOFF.md`; the old handoff
`dev/archive/handoff_2026-12-05_pre-consolidation.md`. In `dev/archive/graded_messages_2026-12-05/implementation/`: the
briefs (`BRIEF.md`, `K_BRIEF.md`), `ORCHESTRATION.md`, `K_ORCHESTRATOR_HANDOFF.md`, the logs (`LOG.md`,
`M_ARC_DECISIONS.md`, `K_ARC_DECISIONS.md`) and the carry-over files. The zeroing-guidelines validation, reusable for a
second run: `dev/archive/consolidation_2026-12-05/zeroing_validation/`. The surveys this draws on most:
`dev/archive/consolidation_2026-12-05/survey/22_K_carryover_notes.md` and `23_process_and_last_day.md`.


---

## Question A5: the side branches

_From `dev/refactor/09_DECISIONS.md`, lines 248 to 263; now at `dev/archive/refactor_notes_2026-12-20/09_DECISIONS.md`._

###### A5. The side branches, and two that were never pushed

**Background.** Every side branch has been squashed into `graded-messages`. Still on the remote: `k1-wip`, `k3-wip` to
`k7-wip`, `corewise-mask`, `allclose-fix`, `carried-frame`, `padding-gaps`, `randn-padding`, `randn-keyword`,
`padding-ab`, `howdoi-docs`, `validator-plan`; and two older unrelated ones, `optimization-layer-value-typed` and
`origin/review-2026-08-22`. Two branches, `p16-wip` and `m2-wip`, were never pushed. During this consolidation all
fifteen side branches, those two included, were kept under local tags `archive/<name>` (for example
`archive/p16-wip`), so no part-by-part history is lost locally (survey 27 §5 feared otherwise; the tags settle it).

**The question.** Delete the remote side branches, now that the local tags hold them? Push the `archive/*` tags to
the remote, so that the history is not only on the laptop?

**If unanswered.** Nothing is deleted; the tags stay local.

**Cost.** Deleting a remote branch loses only a remote copy of what the local tags and the squash commits hold.

---

## Question A21

_From `dev/refactor/09_DECISIONS.md`, lines 499 to 506; now at `dev/archive/refactor_notes_2026-12-20/09_DECISIONS.md`._

###### A21. The Claude document that mirrored the design folder

A Claude Docs document mirrored the design notes (tabs such as "Target decisions" and "Sample variables", and 28
variable diagrams that exist nowhere else but in `scripts/variable_diagrams_gen.py`). It was abandoned on 2026-11-19
("far behind ... do not read it for the state") and never reconciled. Retire it (with a note saying so), or rebuild
it? And should P19 reuse the diagram generator? Recommended (this writer): retire it; keep the generator for P19. If
unanswered: it stays, stale. (Survey 08 §5 items 9, 10.)

---

## The commands for the tags and side branches (as written in the handoff of 2026-12-14)

_From `dev/HANDOFF.md`, lines 243 to 253; now at `dev/archive/handoff_2026-12-20_pre-reorganisation.md`._

- **GitHub.** The branch `graded-messages` is pushed (it is pushed after every slice now). Still to do, when you
  have looked:

  ```
  git push origin 'refs/tags/archive/*'
  git push origin --delete k1-wip k3-wip k4-wip k5-wip k6-wip k7-wip corewise-mask allclose-fix \
      carried-frame padding-gaps randn-padding randn-keyword padding-ab howdoi-docs validator-plan
  ```

  The first puts the fifteen archive tags on GitHub; two of them (`archive/p16-wip`, `archive/m2-wip`) exist
  nowhere else. The second deletes the side branches there: all fifteen are either merged or kept under a tag.
