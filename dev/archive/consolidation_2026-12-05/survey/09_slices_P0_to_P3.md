# Survey 09: slices P0 to P3 of Part 1 (2026-11-16/17)

Surveyed 2026-12-05. Sources: the 19 files `dev/graded_messages/implementation/P0_*`, `P1_*`, `P2_*`, `P3_*`.
Handovers, the baseline and the inventory head were read in full. P0's review rounds were read in full. Under the
maintainer's change of depth, the P1 to P3 review rounds were read for their verdicts and headings, and closely
only where something was deferred, disputed, left open or decided in passing. The inventory's generated tables
were scanned, not read. Status claims about later work were checked briefly against the code and `git log`;
these checks are marked "(checked)".

**Vocabulary used below** (the refactor's own words, defined once):

- **slice**: one reviewable unit of `dev/graded_messages/PART1_PLAN.md` (P0 to P20). Each slice has an
  implementer's **handover**, a reviewer's **rounds** (`REVIEW_rN`, verdict `NOT YET` or `SIGN OFF`) and the
  implementer's **responses**. The **coordinator** (also "Claude" in the records) is the orchestrating AI session.
- **gate**: the checks a slice must pass, run strictly one after another: the suite (`pytest tests/`),
  `doctest-modules`, `doctest-quickstart` (`docs/getting_started.rst`), `doctest-pages` (the `docs/*.md` and
  `docs/contributor/*.md` pages), `examples`, `sphinx -W`. The **slow tier** (`T3TOOLBOX_SLOW_TESTS=1`) is an
  extra step for P16, P17 and P20.
- **row N.M**: a numbered decision in `dev/graded_messages/TARGET_DECISIONS.md`; **O-NN**: a numbered open point
  of the plan, answered before building. Rows met here: 2.9 (how a term is computed over the orders), 5.4
  (literal strings at the call sites, through `jet_contract`), 5.5 (the contraction order inside a term), 5.6 (the
  "absorbing" dtype rule: the lowest floating precision wins), 2.5 (the default weight), 4.4 (where the seed of
  apply/entries sits).
- **jet**: a variable stacked over its Taylor coefficients in a scalar `s` (the sample moved along a direction,
  `ww + s pp`). Slot `t` is the coefficient of `s^t`, **not** the `t`-th derivative (no `t!`). At P1 to P3 a jet
  had one leading **order axis** of length `order + 1`; later (P4a to P4d, outside this set) it became a box of
  several jet axes.
- **order groups** (P1 only, since replaced): `T`, the order axis of a **full jet**; `A`, the two-slot axis of an
  **affine** variable (degree at most one in `s`). **ride**: the order axis passes through a term with no
  multiplication over orders; **product**: two jets multiplied as truncated polynomials, the result keeps the order
  axis; **top** or **readout**: no order axis in the output, only the top coefficient is kept. In a product the
  **carrier** keeps its order axis and the **partner** is taken one coefficient at a time.
- **`over_orders`**: `'scan'` (one `lax.scan` over the partner's coefficients: a jit program whose size does not
  grow with the order) or `'loop'` (a Python loop: the program grows with the order).
- **kind**: one of the three sampling operations, `probe`, `apply`, `entries`. **frame**: the four core stores
  `(D, U, L, R)`. **sampling variables**: the intermediate arrays of a sampling sweep (`xi`, `mu`, `nu`, `eta`, with
  basis subscripts `L`, `D`, `U`, `R`, and the grades plain, **dot** (a tangent direction), **tilde** (the adjoint
  sweep of the residual) and **tilde-dot**), defined in `dev/graded_messages/SAMPLE_VARIABLES.md`. **seed**
  (`w_tilde`): the weighted residual that starts the adjoint sweep, stored **turned** (order axis reversed).
- **dual jet**: `weight**2 * jet` with its order axis turned, so that a slot-by-slot pairing gives the top
  coefficient of the weighted product.
- **reference**: the module `backend/sampling_definitions.py` (P2). **engine**: the single sampling machinery that
  later slices build and test against it.

---

## 1. Inventory

| Path | What it is | Dates | Status | Disposition |
| --- | --- | --- | --- | --- |
| `implementation/P0_HANDOVER.md` | P0 handover: the gate script, inventory tools, baseline, plan gaps found | 2026-11-16 | RECORD | FOLD (open items: README for P17, slow test outside the command) |
| `implementation/P0_BASELINE.md` | Measured gate on the unchanged tree, cloud workspace (2 cores, 8 GB) | 2026-11-16 | SUPERSEDED by `BASELINE_laptop.md` (2026-11-19, for P4a on; it says P0's "is kept as history") | FOLD (the gate script's known limits and the slow-tier notes), then ARCHIVE |
| `implementation/P0_INVENTORY.md` | Generated count of every use of the 200 names Part 1 removes | 2026-11-16 | DATA (re-run by later slices; P20's final search) | KEEP while Part 1 runs, then ARCHIVE |
| `implementation/P0_REVIEW_r1.md` | P0 review round 1: lock/run-identity and inventory findings | 2026-11-16 | RECORD | ARCHIVE |
| `implementation/P0_RESPONSE_r1.md` | P0 response: all eight findings accepted and fixed | 2026-11-16 | RECORD | ARCHIVE |
| `implementation/P0_REVIEW_r2.md` | P0 review round 2: SIGN OFF; two minor gate-script findings | 2026-11-16 | RECORD | ARCHIVE |
| `implementation/P1_HANDOVER.md` | P1 handover: `jet_contract`, `GroupLengths`, the Part 2 contraction-order marker | 2026-11-17 | RECORD (the `T`/`A` design is superseded by P4a's one jet group `P`) | FOLD (section 5 "Carried to Part 2", section 6) |
| `implementation/P1_REVIEW_r1.md` | P1 review round 1: NOT YET; decisions A to D routed onward | 2026-11-17 | RECORD | ARCHIVE |
| `implementation/P1_RESPONSE_r1.md` | P1 response: "S should go", C2 (scanned readout), the 5.5 marker | 2026-11-17 | RECORD | ARCHIVE |
| `implementation/P1_REVIEW_r2.md` | P1 review round 2: SIGN OFF; two minor test findings | 2026-11-17 | RECORD | ARCHIVE |
| `implementation/P1_RESPONSE_r2.md` | P1 response round 2: both test findings fixed | 2026-11-17 | RECORD | ARCHIVE |
| `implementation/P2_HANDOVER.md` | P2 handover: the reference module (37 functions), the three dense functions | 2026-11-17 | RECORD (signatures since changed by P4d and the M arc) | FOLD (what the reference is, its limits, items for P8/P9/P19) |
| `implementation/P2_REVIEW_r1.md` | P2 review round 1: NOT YET; the zeros of apply/entries, corewise names | 2026-11-17 | RECORD | ARCHIVE |
| `implementation/P2_RESPONSE_r1.md` | P2 response: roots-of-unity jets, `Kp` route read off arrays | 2026-11-17 | RECORD | ARCHIVE |
| `implementation/P2_REVIEW_r2.md` | P2 review round 2: SIGN OFF; four minor findings (9 to 12) | 2026-11-17 | RECORD | ARCHIVE |
| `implementation/P3_HANDOVER.md` | P3 handover: `jets.py`, `data_preparation.py`, the checkers, frontend reach | 2026-11-17 | RECORD (the `kind`-taking surface since split per kind; checkers moved, K3) | FOLD (the two-tier checking design, items for P11/P14/P19) |
| `implementation/P3_REVIEW_r1.md` | P3 review round 1: NOT YET; four should-fix findings, the packed probe array | 2026-11-17 | RECORD | ARCHIVE |
| `implementation/P3_RESPONSE_r1.md` | P3 response, with addenda: `rescale_coordinates`, `kind` (Nick, 12:02) | 2026-11-17 | RECORD | ARCHIVE |
| `implementation/P3_REVIEW_r2.md` | P3 review round 2: NOT YET on one line (`__all__`); four minor findings | 2026-11-17 | RECORD | ARCHIVE |
| P0's tools in `implementation/` (not assigned, listed because P0 made them): `run_gate.sh`, `timed.py`, `versions.py`, `inventory.py`, `inventory_names.json` (5 files) | The gate script and its helpers; the inventory script and its frozen name list | 2026-11-16 on | TOOL. **`run_gate.sh` is still used** (named in the K1 to K7 build notes and handovers; checked). `inventory.py` is P0-specific (the K arc wrote its own `k0_inventory.py`); P20's final search is meant to re-run it | KEEP `run_gate.sh`, `timed.py`, `versions.py`; KEEP `inventory.py` + `inventory_names.json` until P20 |

---

## 2. What was done

**Commits** (from `git log`; none of the 19 files changed after its slice's commit):

| Slice | Commit | Date (local, -0600) | Gate at sign-off |
| --- | --- | --- | --- |
| P0 | `8b57bc1f` | 2026-11-16 23:36 | baseline: 1,407 passed, 5 skipped, 49,058 subtests |
| P1 | `3fcfbe72` | 2026-11-17 03:24 | 1,442 passed + 1 xfailed (1,443 after round 2), 60,982 subtests |
| P2 | `a38d1a3a` | 2026-11-17 09:57 | 1,501 passed, 1 xfailed, 65,157 subtests |
| P3 | `625d3ba3` | 2026-11-17 12:51 | 1,580 passed, 1 xfailed, 65,875 subtests |

All four commits are co-authored "Claude Fable 5.2". Each slice had an implementer agent, a reviewer agent and the
coordinator.

### P0, the baseline (2026-11-16; branch at `ad8c1c7`, library as at `4d38df7`)

- **No change to the library, tests, docs or examples.** The plan's P0 is the inventory; the task added a gate
  script and a measured baseline (`P0_HANDOVER.md` section 1, section 4).
- **`run_gate.sh`**: the six gate steps (CI's commands from `tests.yaml` and `build-sphinx-docs.yaml`) strictly in
  sequence, each with a log, wall time and peak memory (through `timed.py`, a stand-in for the missing
  `/usr/bin/time`); modes: the whole gate, named steps, `quick FILES`, `--detach` with `wait`/`stop` (for runs over
  ten minutes), `-n N` workers, `-t SECONDS` per-step limit, `slow` (off unless named); a lock so two runs cannot
  overlap. After review round 1 a run is identified by pid + process start time + boot id (`P0_RESPONSE_r1.md`
  items 1, 2, 7). **`inventory.py`** + **`inventory_names.json`**: a static, syntax-tree count of every occurrence
  of the 200 names Part 1 removes or changes (166 backend sampling names, 51 frontend sampling methods with 21
  distinct names, 6 model factories, 7 others), frozen at P0 so later runs mean the same thing
  (`P0_INVENTORY.md` "The names").
- **Baseline** (`P0_BASELINE.md`, "The gate, step by step"): every step passes. Suite 1,407 passed, 5 skipped (the
  slow tier), 49,058 subtests, 1 intended warning (Adam on the manifold geometry); 1,412 s with one worker, 1,149 s
  with two; peak 2.3 GB / 3.2 GB. Module doctests 241; 48 doc pages; 14 examples; sphinx 0 warnings. Whole gate
  about 27 to 31 minutes. Machine: 2 cores, 8 GB, Python 3.13 / numpy 2.5 / jax 0.12 (ahead of CI). The folder's
  check suites (`dev/graded_messages/scripts/run_all.sh`, `scripts/review/run_review_checks.sh`) showed no drift
  but one last-digit rounding difference.
- **Inventory**: 189 files, 7,390 occurrences; 26 of 29 statements of the plan's counts agree; three differed
  slightly and the plan was corrected (`_wchunked_sum` has four callers, not two; `docs/glossary.md` has two links
  to `chunking.md`, not three; `t3toolbox/fitting.py` doctests have seven factory calls, not six)
  (`P0_INVENTORY.md` "Checked against the plan"; `P0_REVIEW_r2.md` "The tree").
- **Review history.** Round 1 NOT YET: four should-fix findings (`stop` removed any run's lock; a bare pid is wrong
  after a restart; star patterns in backticks not listed; the root `README.md` not searched) and four minor; all
  accepted and fixed, except finding 6 (an empty glob in `doctest-pages` passes), left as CI's behaviour and
  documented. Round 2 SIGN OFF with two minor findings: 9 (an option without a value hung the script) fixed
  (checked: `run_gate.sh` line 159); 10 (a SIGTERM-ignoring descendant outlives a time-limited step) not fixed,
  documented.

### P1, `jet_contract` and `GroupLengths` (2026-11-17)

- **Added to `t3toolbox/backend/contractions.py`, additions only** (`contract` untouched): `GroupLengths(T, W, K,
  C)`, a frozen dataclass of nonnegative Python ints, `T` in {0, 1}; `jet_contract(subscripts, *operands, lens,
  over_orders)`, `contract` with the order groups `T` and `A` multiplying as truncated polynomials, both keyword
  arguments required with no default; private helpers `_JetStringCase`/`_jet_string_case` (renamed from
  `_JetPlan` in round 1, since "plan" is Part 2's word), `_jet_group_lens`, `_jet_scan_body` (memoized on
  `(subscripts, lens)`), `_jet_scan` (`P1_HANDOVER.md` section 1).
- **Tests**: new `tests/test_jet_contract.py` (32 tests: 31 pass, 1 expected failure, the Part 2 marker),
  `tests/_jet_contract_cases.py` (the 41 strings of the sampling terms and an independent reference); additions to
  `test_contractions_interpreter.py`, `test_contractions_sharding.py` (every `W` sub-axis shards with zero
  all-gathers, 164 compiles) and `test_dispatch.py` (jit; one `lax.scan` and a constant program size under
  `'scan'`). Suite +36 tests, +11,924 subtests; module doctests 243 (`P1_HANDOVER.md` section 3).
- **Review history.** Round 1 NOT YET: one should-fix (the dispatch tests did not notice jax-ness inferred from a
  subset of the operands) and eight minor, all accepted; four decisions routed onward (A: readouts of three full
  jets under `'scan'`, to the maintainer before P6; B: the `HISTORICAL` table, to Claude before P5; C: `S` before
  `T`, for Part 2; D: `W`/`K` trade, no decision). Between rounds the site group `S` was added (Claude's C1), held,
  reverted and then removed by the maintainer. Round 2 SIGN OFF with two minor test findings, both fixed
  (`P1_RESPONSE_r2.md`). Reviewer mutations: 42 in round 1, 24 in round 2.

### P2, the reference module and the dense functions (2026-11-17)

- **New `t3toolbox/backend/sampling_definitions.py`** (3,129 lines, about 600 of code): 37 public functions, one per
  name of the plan's table (section 2.3), all with one signature `name(kind, frame, sample, i=None, order=0, *,
  variations, core_directions, y, weight, w_tilde)`.
- **Dense functions**: `dense_probe(T, ww, pp=None, order=0)` (tensor first, replacing `dense_probe(vectors, T)`,
  with jets); new `dense_apply` in `backend/apply.py` and `dense_entries` in `backend/entries.py`. The 12 callers of
  `dense_probe` were updated (doctests in `probing.py`, `manifold.py`, `uniform_manifold.py`; two tests).
- **Tests**: new `tests/test_sampling_definitions.py` (56 tests, 4,107 subtests, five problems: `small`, `tails`,
  `long`, `two sites, W = ()`, `one site`); one jit test in `test_dispatch.py`; one jax-absent test. Suite +58
  collected, module doctests 282 (+39) (`P2_HANDOVER.md` section 2, 3).
- **Review history.** Round 1 NOT YET: two should-fix (the module-independence guard could be walked around;
  `mu_tilde`'s docstring false for apply/entries) and six minor (interpolation lost digits with order; `dense_entries`
  should index at order 0; negative order accepted; `Kp`'s route taken from what is installed; missing small
  problems; form); all accepted. Two questions went to Claude (zeros for apply/entries; four-store frame), both kept.
  Round 2 SIGN OFF with four minor findings: 10 and 11 fixed (docstring says the imaginary part is dropped; a test
  bounds it; checked); 9 (three contrived ways around the guard) and 12 (mixed-precision dtype, for P10) not acted
  on. Reviewer mutations: 53 (51 caught in round 1; both misses then fixed).

### P3, jets, the checkers and the preparation of data (2026-11-17)

- **New `t3toolbox/backend/jets.py`** (11 public functions): `jet_to_dual_jet`, `dual_jet_to_jet`,
  `derivatives_to_taylor`, `taylor_to_derivatives` (all four `(kind, order, ...)` after the maintainer's 12:02
  decision), `derivative_weight_to_taylor_weight(weight, order)`, `prepare_derivative_data(kind, order, y,
  weight=None, validation=None)`, the copied validators `check_perturbation_vectors`, `check_perturbation_index`,
  and the checkers `check_sample`, `check_data`, `check_weight`.
- **New `t3toolbox/backend/data_preparation.py`** (7 public): `data_block_norms`, `equalizing_weight(block_norms,
  floor=1e-6)`, `rescale_direction`, `rescale_coordinates`, `t3_unscale_coordinates`, `ut3_unscale_coordinates`,
  `check_coordinate_scales` (the last added in round 1, not in the plan).
- **Frontend**: `t3toolbox.fitting` re-exports nine backend functions and has two of its own,
  `dual_jet_to_jet` (safe-mode check of the divisor) and `rescale_coordinates` (structural check of `scales`);
  `TuckerTensorTrain.unscale_coordinates` and `UniformTuckerTensorTrain.unscale_coordinates`.
- **Tests**: new `test_jets.py` (42) and `test_data_preparation.py` (27); six in `test_dispatch.py`; three in
  `test_import_graph.py` (no backend module imports `safety`; the two new modules import downward); one jax-absent.
  Suite 1,580 passed (+79), module doctests 304 (`P3_HANDOVER.md` section 2, 3).
- **Nothing was removed**: the old validators, `_canonical_weight`, `_check_ragged_sample` and the derivative-mode
  code stayed (removal is P16/P20).
- **Review history.** Round 1 NOT YET: four should-fix (`check_sample` accepted `(ww, None)` above order 0; the
  frontend checked `scales` with no backend checker; `rescale_direction` failed on a traced `length`; an uncaught
  mutation of the exact-zero check) and twelve minor; all accepted, 12 and 13 deferred to P19. Then the
  coordinator's addendum (`fitting.rescale_coordinates` is fitting's own) and the maintainer's `kind` decision.
  Round 2 NOT YET on one line (`ut3_unscale_coordinates` had dropped out of `__all__`), with "no new round of
  review" needed; there is no round 3 file. The fix and a test pinning the seven names are in the commit (checked:
  `git show 625d3ba3`). Minor findings 18 and 19 left as they are. Reviewer mutations: 86 in round 1, 81 in round
  2 (79 caught; the two misses were finding 17).

**CI**: none of these records mentions a CI run; the branch had no PR yet (draft PR #26 came later, per
`CLAUDE.md`). P2 notes that neither the floor leg nor CI's current leg was run locally (`P2_HANDOVER.md` section 5).

---

## 3. The design as it stands

What these records establish that is still true, with what later work replaced (checked against the code where
marked).

### The gate and its tooling

- **The gate is CI's commands, run in sequence, one at a time, with nothing else heavy running** (the memory rule
  of the cloud workspace). `run_gate.sh` adds only `-rfEs -p no:cacheprovider` and a worker count; results come
  from exit codes, not from parsing logs; sphinx builds under the log directory and removes `docs/autoapi`
  (`P0_HANDOVER.md` section 4; `P0_REVIEW_r1.md` "What I ran myself").
- **A slice must not add a failure to the baseline.** The baseline P0 recorded is all green, so any failure is new
  (`P0_BASELINE.md` top). From P4a the reference is `BASELINE_laptop.md` (8 cores, 13 GB, Python 3.11 / numpy
  2.4 / jax 0.10.2, the twin of CI's current leg; `-n 3`).
- **The one `xfailed` in every gate since P1 is deliberate**: the Part 2 (row 5.5) marker (below). Still present
  at K7 (checked: `K7_partD_HANDOVER.md` line 150).
- **The inventory's unit is the call site in the syntax tree**; every occurrence of a name is in exactly one
  context and kind, so columns add up. The names are frozen; `--freeze` must not be run again. `CHANGELOG.md` and
  `docs/release_notes.md` are left out on purpose (they name removed names deliberately; P20's final search
  excludes them); the root `README.md` is searched (`P0_INVENTORY.md` "The names", "How to read the counts").

### `jet_contract` (P1; partly superseded by P4a)

Still true (checked in `contractions.py`):
- **`jet_contract` is `contract` with a jet group multiplying as truncated polynomials.** At order 0 it is exactly
  one `contract` call on the string as written. No reshape ever happens; numpy/jax is inferred from the operands.
- **The record `GroupLengths` is passed whole to every call** (keyword `lens`, no default), so every group of every
  string is pinned and an operand of the wrong rank raises, with the same message at every order (the strictness
  of row 5.4). It is a plain frozen dataclass of Python ints: equal records hash alike, so a record keys the
  memoized scan body and rides as jax static data.
- **`over_orders` is required, `'scan'` or `'loop'`, and validated at every order.** Under `'scan'`, the
  partner's coefficient 0 is one `contract` call, then one `lax.scan` over the rest; the jit program has the same
  size at every order. The first step outside the scan gives the carry its shape and dtype; every operand but the
  partner rides the carry, so the body closes over no array.
- **Literal subscript strings at the call sites** (row 5.4); `jet_contract` is told the form over the orders, not
  the layout.
- **No site group**: a term is written for one site's arrays, which is what a step sees on both the ragged and
  the uniform layout (the maintainer, 2026-11-17 02:23).
- **The jet group leads its term** (inputs and output); still in the current signature comment ("P (the jet axes)
  leads every term that has it").
- The scanned readout's algebra (`P1_HANDOVER.md` section 1): with pair `a`, `b` and scanned `c`, step `k` contracts
  `a` shifted up `k` slots against `b` turned and `c[k]`; the zeros brought in by the shift remove the terms with
  `t < k`.

Replaced since (P4a, outside this set; checked): the groups `T` and `A` and the field `T` in {0, 1} are gone.
`GroupLengths` is now `(P, W, K, C)` with `P` the number of jet variables, `jet_contract` takes `order`, the
output's jet shape (a tuple), and accepts the groups `P W K C` only. The case file now lists 29 literal strings,
not 41.

### The reference module `backend/sampling_definitions.py` (P2)

- **What it is for.** It says what each sampling variable *is*: one slow, dense function per variable and per
  output, named exactly as the variable, each computed from its definition as one dense `einsum` over a part of the
  network. It is what the engine of the later slices is tested against, and a user can check a modification of
  their own against it (`P2_HANDOVER.md` section 1; the module docstring, checked).
- **Why it is deliberately dense and simple.** Independence is the point: no sweep along the chain, no reuse of
  one variable by another, no `contract`, no `jet_contract`, no `safety`. It imports only `backend.common` and the
  three dense functions; a test reads its syntax tree and fails on any other reach into the library (23 ways tried).
  So a bug in the engine cannot also be in the reference. The price is accepted: slow, small problems only, at
  most 16 sites (einsum letters), ragged layout only, real arrays only, no `K` or `C` stack (later slices compare
  element by element), not written for `jit`, and it checks nothing numerical.
- **How it computes.** An edge variable is one dense contraction, summed over the places where the direction
  can sit (`_frame_form`, `_raw_form`) and where the seed can sit (`_seeded`). Jets: the same contraction at
  `d + order + 1` complex roots of unity, then a discrete Fourier transform divided by the count; exact for the
  polynomial, with no loss of digits as the order grows (1e-14 at orders 16 and 32; the earlier Chebyshev +
  Vandermonde scheme lost digits, 2e-8 at order 16). The real part is taken at the end; complex cores are not
  supported. `g`, `JtJp`, `V_tilde`, `H_tilde` come from the dense Jacobian transposed; `Kp`, `V_tilde_dot`,
  `H_tilde_dot` from the second derivative of `<seed, z(B, G)>`: by central finite differences on `2d` points
  (exact for the polynomial of degree at most `2d - 1`) when every array is numpy, by `jax.jvp` of `jax.grad` when
  any array is jax. **The route is read off the arrays**, not off what is installed.
- **The 37 names** (unchanged today, checked): inputs and seed `w`, `w_tilde`; plain `xi`, `mu`, `nu`, `eta`,
  `nu_L`, `eta_D`; dot frame form `xi_U_dot`, `mu_R_dot`, `nu_L_dot`, `eta_D_dot`; dot raw form `xi_dot`, `mu_dot`;
  tilde `xi_tilde`, `mu_tilde`, `nu_tilde`, `eta_tilde`, `nu_L_tilde`, `eta_D_tilde`; tilde-dot `xi_tilde_dot`,
  `mu_tilde_dot`, `nu_L_tilde_dot`, `eta_D_tilde_dot`; outputs `z`, `r`, `Jp`, `g`, `JtJp`, `Kp`, `V_tilde`,
  `H_tilde`, `V_tilde_dot`, `H_tilde_dot`; sums `f`, `r_block_sumsq`, `Jp_norm_sq`. Index `i` is a site for `xi`,
  `eta` and the blocks, a bond (`0 .. d`) for `mu`, `nu`; `i=None` returns the whole variable.
- **Frame**: always the four stores `(D, U, L, R)`; a corewise point is passed as `(B, G, G, G)` under the manifold
  names (on it `nu` is `nu_L`, `eta` is `eta_D`); a two-store frame raises. Where both `variations` and
  `core_directions` are given, `nu_L_dot` and `eta_D_dot` are the raw form (O-12).
- **Apply and entries**: the seed is one number per sample at bond `d`, multiplying the ones that close the right
  end (row 4.4). Hence `xi_tilde`, `mu_tilde`, `xi_tilde_dot`, `mu_tilde_dot` are exactly zero for those kinds (the
  only value consistent with the readouts; the alternative counts the seed twice in `H_tilde`), and two of the
  four multiplier pairings of `SAMPLE_VARIABLES.md` section 8 hold for the probe kind only.
- Changed since (checked): `order` is now a jet-shape tuple; `sample` holds input jets (no `pp`); `weight` became
  `block_weight` and `full_weight` (the M arc). The type of each variable is the last column of the table in
  `backend/sampling_variables.py`.

### The dense functions (P2; signature changed by P4d)

- `dense_probe`, `dense_apply`, `dense_entries` are the dense ground truth of the three kinds, with jets: Taylor
  coefficients, the jet axes leading, the tensor argument first (named `T`). Stacks: `W` on the vectors, `C` on the
  tensor, result `W + C`. `dense_entries` at order 0 indexes the tensor with no arithmetic. One code path for the
  jets of a dense tensor (`probing._dense_jet`, over `probing._dense_contract`).
- Current form (checked): `dense_probe(T, ww, order=())`, `ww` being input jets; `pp` is gone.

### Jets, data preparation and checking in two tiers (P3; surface since split per kind)

- **Conventions**: a jet's slot `t` is the Taylor coefficient; `derivatives_to_taylor` divides slot `t` by `t!`;
  a derivative-form weight converts by multiplying slot `t` by `t!`; with no weight, `prepare_derivative_data`
  returns the weight `t!`. The dual jet is `weight**2 * jet` turned; the pairing identity (the top coefficient of
  the weighted product is a slot-by-slot pairing) is tested.
- **Equalizing weight** `1 / max(x, floor * max(x))`, floor relative (default `1e-6`), so a zero block gets the
  floor weight and weighted blocks have norm one. **Rescalings**: `rescale_direction` multiplies `pp` by `length`
  and slot `t` of `y` by `length**t`; `rescale_coordinates` multiplies the vectors by `scales` and divides probe
  data `y[i]` by `scales[i]`; `t3_unscale_coordinates` multiplies column `j` of Tucker core `i` by `scales[i][j]`;
  the uniform twin zeroes the mode padding.
- **Two tiers of checking** (`TARGET_DECISIONS.md` "Checking in the two tiers", applied here): the backend checks
  nothing numerical and never imports `safety` (pinned by `tests/test_import_graph.py`); for each thing the frontend
  checks, the backend offers a **checker**, a public function that raises on a wrong form. **Checkers, not
  guarantees**: no backend function calls a checker, its own module's included (pinned by a syntax-tree test).
  The frontend enforces: `fitting.dual_jet_to_jet` refuses, in safe mode only, a divisor `weight**2` that is
  exactly zero as the backend computes it (so an underflowing square is refused, a small weight passes);
  `fitting.rescale_coordinates` and both `unscale_coordinates` methods check `scales` structurally in every mode
  and under `jit`.
- **Dispatch once per call over all inputs** (`tree_contains_jax` over every array the call gets); one jax array
  makes every computed array jax.
- **Lowest floating precision wins where two user arrays meet** (row 5.6 extended to public helpers), capped on
  jax at jax's own float dtype (so numpy float64 is never requested from jax with x64 off).
- **The backend's division is silent** on numpy too (`np.errstate`), as on jax.
- Changed since (checked): the four `kind`-taking functions are now per-kind functions (`probe_jet_to_dual_jet`,
  `apply_jet_to_dual_jet`, `probe_derivatives_to_taylor`, ...; likewise `probe_data_block_norms`,
  `apply_rescale_direction`, `probe_rescale_coordinates`, ...), consistent with principle G3 ("one mathematical
  operation per function", `CLAUDE.md` Current state). `check_sample`/`check_data`/`check_weight` are gone from
  `jets.py` (removed in K3, `13439805`); kind-named checkers now live in `backend/packing.py`
  (`check_probe_data`, `check_probe_full_weight`, ...). `check_coordinate_scales` and both `unscale_coordinates`
  methods remain.

---

## 4. Decisions

| Source | Decision | Who | How firm | Purpose and limit | Still in force? |
| --- | --- | --- | --- | --- | --- |
| `P0_HANDOVER.md` §4 | Long runs are detached and awaited, not cut into pieces; the suite is one `pytest tests/` call as in CI | agent | not recorded | same invocation as CI; memory was not a reason to split | yes (gate script) |
| `P0_HANDOVER.md` §4; `P0_BASELINE.md` "How many workers" | `-n 1` is plain pytest; `-n 2` recommended for the suite on the cloud machine; one gate step at a time | agent | not recorded | 2 cores, 8 GB, no swap | SUPERSEDED for the laptop (`-n 3`, `BASELINE_laptop.md`) |
| `P0_HANDOVER.md` §5 item 2b; `P0_RESPONSE_r1.md` item 4 | The root `README.md` is searched by the inventory and the plan names it in P17 | orchestrator (Claude) | not recorded | it holds old call forms no CI step runs | yes (P17 not built) |
| `P0_RESPONSE_r1.md` item 4 | `CHANGELOG.md` and `docs/release_notes.md` are left out of the inventory | orchestrator (Claude), following plan §10 | not recorded | they name removed names on purpose | yes |
| `P0_RESPONSE_r1.md` item 6 | `doctest-pages` passing on an empty glob is left as CI's behaviour; the expected page count is stated instead | orchestrator (Claude) ("as instructed") | not recorded | not to differ from CI | yes |
| `P0_HANDOVER.md` §4 | The slow tier is a gate step run only when named, running only the documented `CLAUDE.md` command | agent | not recorded | longer than ten minutes | yes; see open item 1 |
| `P1_HANDOVER.md` §4 choice 4; `P1_RESPONSE_r1.md` C1 | No site group `S` in `jet_contract` strings or `GroupLengths` | Nick, his own words: "S should go" (2026-11-17, 02:23) | firm | a term is written for one site's arrays on both layouts. Replaced Claude's C1, which had been built, held and reverted | yes (checked: groups `P W K C`) |
| `P1_HANDOVER.md` §5 | The contraction order inside one `jet_contract` step is not fixed in Part 1; deferred to Part 2 (row 5.5) and marked by comments and an expected-failure test | Nick (2026-11-17, 01:51; his words not quoted in these records) | firm | memory/flops on numpy; numbers identical either way | yes (markers present, checked) |
| `P1_HANDOVER.md` §4 choice 11; `P1_RESPONSE_r1.md` C2 | A readout that takes a third full jet one coefficient at a time follows `over_orders` (a real scan under `'scan'`), correcting the plan's sentence "readouts are the same under both forms" | orchestrator (Claude) | not recorded | program size independent of order. **REVISIT** (d): the reviewer routed this "to the maintainer, before P6" (`P1_REVIEW_r1.md` decision A); the records show Claude deciding it | unknown after P4a's rewrite |
| `P1_HANDOVER.md` §4 choices 1, 2, 5 | `GroupLengths` is a plain frozen dataclass, validated (nonnegative Python ints, `T` in {0,1}); only the groups `T A W K C` | agent | not recorded | value hash for the memo key | SUPERSEDED by P4a (`P` field, groups `P W K C`) |
| `P1_HANDOVER.md` §4 choice 3 | The order group leads its term, checked from the string | agent; reviewer: "record for Part 2" | not recorded | the scan and slices take axis 0 | yes (now "P leads every term") |
| `P1_HANDOVER.md` §4 choice 8 | In a product the first operand with an order group carries; in a readout the first two full jets are the pair; not pinned by a test | agent | not recorded | value is the same; per-term choice belongs to row 5.5 | yes until Part 2 |
| `P1_REVIEW_r1.md` decision B; `tests/test_contractions_interpreter.py` lines 443 to 446 | `jet_contract` literals are kept out of the `contract` vocabulary (`HISTORICAL` table); option (b) of the P1 handover | orchestrator (Claude), 2026-11-20 at P5 (outside this set) | not recorded | they never reach `contract` without every length | yes |
| `P2_HANDOVER.md` §4 item 1 | The reference's common signature adds `y` and `weight`; `i` is optional (`None` = whole variable); index-free variables take `i` and refuse a non-`None` | agent, accepted by reviewer | not recorded | `r`, `f`, the seed need data and weight | yes (`weight` later split into `block_weight`/`full_weight`) |
| `P2_HANDOVER.md` §4 item 2 | Tilde edge variables are built as subnetworks; `g`, `JtJp` and the blocks from the dense Jacobian; tests tie the two | agent | not recorded | the plan said both | yes |
| `P2_HANDOVER.md` §4 item 3; `P2_REVIEW_r1.md` (a) | For apply/entries, `xi_tilde`, `mu_tilde`, `xi_tilde_dot`, `mu_tilde_dot` are exact zeros, not errors | orchestrator (Claude) | not recorded | zero is the only value consistent with the readouts; which names the engine accepts is P9's. **REVISIT** (d): the reviewer called the accepted-names question user-visible and suggested telling the maintainer at P9 | yes in the reference |
| `P2_HANDOVER.md` §4 item 4; `P2_RESPONSE_r1.md` "Claude's decisions" | The reference takes a manifold frame only; a corewise point is `(B, G, G, G)`; no functions for the corewise-only spellings | orchestrator (Claude) | not recorded | the corewise names were not decided names; LOG (P3 section) says the maintainer later confirmed the corewise call's names | yes |
| `P2_HANDOVER.md` §1, choice 9; `P2_RESPONSE_r1.md` item 3 | Jets of the reference by roots of unity and a DFT (replacing Chebyshev nodes) | agent, after reviewer finding 3 | not recorded | no loss of digits; costs complex inputs, so no complex cores | yes |
| `P2_RESPONSE_r1.md` item 6 | `Kp`'s route is read off the arrays (numpy: finite differences; jax: autodiff), departing from the plan's "jax where present" | orchestrator (Claude) | not recorded | library dispatch convention; numpy result independent of jax installed | yes |
| `P2_HANDOVER.md` choice 6 | No `K` or `C` stack in the reference; `W` any number of axes | agent | not recorded | later slices compare element by element | yes |
| `P2_HANDOVER.md` choice 14 | `dense_entries` indexes at order 0 (no arithmetic), unit vectors with jets | agent, after reviewer finding 4 | not recorded | an entry comes back as stored | yes |
| `P3_RESPONSE_r1.md` Addendum 2 | `jet_to_dual_jet`, `dual_jet_to_jet`, `derivatives_to_taylor`, `taylor_to_derivatives` take `(kind, order, ...)`; `kind`, never the object's type, decides the type of `z` | Nick, his own words: "A kind argument is acceptable and sometimes even desirable for functions whose output differs based on kind." (2026-11-17, 12:02) | firm at the time | removes a silent wrong answer on a packed probe array. **REVISIT** (c): later overruled by G3, one operation per function; the functions are now split per kind (checked). LOG's P3 section paraphrases him: such a function is "three functions in one" (the log's words, not a quotation) | SUPERSEDED |
| `P3_HANDOVER.md` §1, §4 departure (a) | New public backend checker `check_coordinate_scales(scales, shape)`, not in the plan; called by both `unscale_coordinates` methods | orchestrator (Claude), "to be recorded for the maintainer" | not recorded | the rule that the backend offers a checker for each frontend check. **REVISIT** (d): the reviewer said a new public name is the maintainer's (`P3_REVIEW_r1.md` finding 2); no record here that he was told | yes (in `__all__`, checked) |
| `P3_RESPONSE_r1.md` Addendum 1 | `fitting.rescale_coordinates` is fitting's own function that checks `scales` structurally, always (also unsafe and under jit); the checker is not re-exported | orchestrator (Claude) | not recorded | error where the scales first come in | unknown after the per-kind split |
| `P3_HANDOVER.md` choice 3; `P3_RESPONSE_r1.md` item 5 | The frontend zero check in `dual_jet_to_jet` is exact, with no tolerance, on the divisor `weight**2` as the backend computes it (one private helper serves both) | orchestrator (Claude) (item 5), agent (exactness) | not recorded | a small weight is legitimate; an underflowing square is a zero divisor | unknown after split |
| `P3_HANDOVER.md` §1 "How the code is built" | Backend checks nothing, never imports `safety`; no backend function calls a checker | plan / `TARGET_DECISIONS.md` "Checking in the two tiers" | firm (plan) | the frontend enforces | yes (tests pin it) |
| `P3_HANDOVER.md` choice 4 | Lowest floating precision wins where two user arrays meet, capped at jax's float dtype; helper `jets._lowest_precision_dtype` (may move to `common` at P10) | agent, accepted | not recorded | row 5.6 applied to helpers it does not name | unknown |
| `P3_HANDOVER.md` choices 2, 5, 6, 7, 9, 10, 13 | Backend division silent (`errstate`); `prepare_derivative_data` accepts order 0; `rescale_direction` at order 0 and `rescale_coordinates` for entries raise; inputs returned as given; 0-d results are arrays; uniform unscale accepts packed scales and zeroes beyond `Ni`; uniform method takes ragged scales | agent, accepted by reviewer/coordinator | not recorded | routine | mostly; per-kind split since |
| `P3_HANDOVER.md` choice 11 | The checkers take the ragged form only; a packed array is refused ("check before packing") | agent; consequence routed to Claude for P14 | not recorded | ragged is the checked form | SUPERSEDED in form by K3 (checkers moved to `packing.py`) |
| `P3_REVIEW_r2.md` 18, 19; LOG P3 section | Left as they are: a poor message for a wrong-form sample in `fitting.rescale_coordinates`; a 0-d float32 `length` does not lower the dtype | orchestrator (Claude) | not recorded | finding 19 hinges on whether a length is "a number" | yes |

---

## 5. Open items

Each item: what, source, schedule. "Status" notes what a brief check found; where none was possible, "unknown".

**From P0**

1. **A slow-tier test lies outside the documented slow command.** `tests/backend/test_optimizers.py:1758` ("the
   remainder bound", `test_the_remainder_is_small`) is switched on by `T3TOOLBOX_SLOW_TESTS` but `CLAUDE.md`'s
   command names only `tests/test_oracle_sweep.py` and `tests/backend/test_uniform_curvature.py`;
   `run_gate.sh slow` runs only that command. The slices whose gate includes the slow tier must say whether it
   runs too. Source: `P0_HANDOVER.md` §5 item 3; `P0_BASELINE.md` "The slow tier". Schedule: P17, P20 (and the
   release checklist). Status: `CLAUDE.md` still names only the two files (checked).
2. **The root `README.md` holds the old call forms** (`x.probe(ww)`, `x.apply(ww)`, `x.entries(...)`,
   `A.apply(ww)` at lines 72 to 74 and 84, and at line 87 `t3t.newton_cg(t3t.MANIFOLD, 'apply', ww, b, x0,
   max_newton=30)`); no CI step runs it. The plan puts it in P17 and P17's final search. Source:
   `P0_HANDOVER.md` §5 item 2b; `P0_REVIEW_r2.md` "The tree". Schedule: P17.
3. **Gate script: a descendant that ignores SIGTERM outlives a time-limited step**; the lock is then released and
   a new run can start beside it. Not fixed. After a step stopped at its `-t` limit, check `pgrep -f pytest` before
   another run. Optional fix: SIGKILL what is left of the tree, or check the group for leftovers after each step.
   Source: `P0_REVIEW_r2.md` finding 10; `P0_BASELINE.md` "Known limits". Schedule: unscheduled.
4. **Gate script caveats** (documented, not bugs): a gate process killed with `kill -9` leaves its step running
   until `run_gate.sh stop LOGDIR`; no step has a time limit unless `-t` is given (`-t 2400` suggested for the
   cloud suite); `doctest-pages` passes on whatever the globs match, so a page count below **48** (47 once P13
   removes `docs/chunking.md`) is a finding; a detached run can vanish in a machine restart (`wait` exits 2; start
   again). Source: `P0_BASELINE.md` "Known limits", "One thing that went wrong". Schedule: caveat for every gate.
5. **The `slow` step of `run_gate.sh` was not exercised in P0, and the slow tier's time and memory on that machine
   were not measured** (estimated 15 to 30 minutes; must run detached). Source: `P0_BASELINE.md` "The slow tier".
   Schedule: P16/P17/P20. Status: unknown whether later slices ran it through the script.
6. **The old kind strings** (`'probe'`, `'apply_derivatives'`, ...; 616 strings that are exactly a kind name)
   are spelled like the removed methods; a name search for the methods finds them. They belong to P16 and P17, not
   P13. Source: `P0_HANDOVER.md` §5 item 4. Schedule: P16/P17. Status: unknown (P16 is built).
7. **Inventory limits a later re-run must respect**: two test files import with `*`
   (`tests/oracle_sweeps/o1_ragged.py`, `o1_uniform.py`, from `o1_common`), so their bindings are undetermined; on
   a non-ASCII line the extent of a string literal inside a doctest is measured in bytes (affects only kind `str`
   in doctests); do not run `--freeze` again. Source: `P0_HANDOVER.md` §5 item 5; `P0_RESPONSE_r1.md` item 5;
   `P0_INVENTORY.md` header. Schedule: P20's final search.

**From P1**

8. **Part 2 (row 5.5): the contraction order inside one `jet_contract` step on numpy.** `contract` forces
   `_pairwise_path`, which breaks a three-way tie toward the first pair, so 16 of the 20 product strings of P1
   contract the carried jet (all its `order+1` slots) with the core first, the expensive order, at every step. jax's
   default `optimize='auto'` picks the cheap order on full-slot steps. Example cost per step (W = 2000, bonds 24,
   Tucker rank 12, order 4): 7.2e7 against 2.0e7 flops; the gap grows with the order. Numbers are identical either
   way; nothing was timed. **Markers**: comments `PART 2 (row 5.5)` in `backend/contractions.py` (checked: lines
   490 and 906) and in `tests/test_jet_contract.py` class `TestOrderInsideAStep`: the
   `@unittest.expectedFailure` test `test_on_numpy_no_product_step_pairs_the_carried_jet_with_the_core_first` (the
   `1 xfailed` of every gate), and `test_on_numpy_what_a_product_step_pairs_first_today` (pinned 16 against 4 at
   P1; counts may have changed with P4a). When the order is fixed the marker becomes an unexpected success
   (a failure): remove the decorator and the notes, update the counts. Source: `P1_HANDOVER.md` §5. Schedule:
   Part 2.
9. **Which jet carries** (the first operand with an order group) and which two jets form a readout's pair is a free
   choice, untested; a per-term choice belongs to row 5.5. Source: `P1_HANDOVER.md` §4 choice 8. Schedule: Part 2.
10. **A readout holds all order slots of its pair at once** (one `contract` call along the order axis), not one
    coefficient at a time; for Part 2's memory work. Source: `P1_HANDOVER.md` §6 item 3; `P1_REVIEW_r1.md`
    decision A. Schedule: Part 2.
11. **Strings beyond P1's 41 still grow with the order under `'scan'`**: with more than three full jets, or an
    affine operand beside a third full jet, only the first jet beyond the pair is scanned and the rest are a Python
    loop. None existed in Part 1. Source: `P1_HANDOVER.md` §4 choice 11. Schedule: unscheduled. Status after P4a's
    rewrite: unknown.
12. **Strictness cannot catch a `W`/`K` trade** where `W` and `K` stand together on every operand that has either
    (e.g. `'TWKCo,Cio->TWKCi'`): a record with one axis moved between them has the same ranks and gives the same
    contraction. Inherent; pinned in a test. Source: `P1_HANDOVER.md` §6 item 2; `P1_REVIEW_r1.md` D. Schedule:
    caveat.
13. **"`S` before `T`" for Part 2**: if Part 2's strings put a site axis before the jet group, `jet_contract`'s
    slicing and scan would need the jet axes off axis 0. With the site group removed this may be moot; the rule
    "the jet group leads its term" stands. Source: `P1_REVIEW_r1.md` decision C. Schedule: Part 2. Status:
    possibly moot; not confirmed in these records.
14. **The maintainer was to hear about the readout of three full jets** (`P1_REVIEW_r1.md` decision A, "to the
    maintainer, before P6"); Claude decided it (C2). No record here that he was told. Schedule: unscheduled.
15. **Documentation of `jet_contract`**: `docs/grouped_contractions.md`, `docs/api_reference.rst` and the changelog
    do not mention it. Source: `P1_HANDOVER.md` §6 item 4. Schedule: P19.
16. Minor: the gate's pytest flags `-rfEs` count the expected failure but do not name it in the log (`-rx` would).
    Source: `P1_HANDOVER.md` §5 "How it shows in the gate". Schedule: unscheduled.
17. *(Resolved, listed as a check on the log)*: the `HISTORICAL` table of `tests/test_contractions_interpreter.py`
    could not record 12 of the 41 strings; resolved at P5 by option (b), keeping `jet_contract` literals out of the
    `contract` vocabulary (orchestrator, 2026-11-20; checked in the test file's docstring). Source:
    `P1_HANDOVER.md` §6 item 1.

**From P2**

18. **Which sampling-variable names the engine accepts for apply and entries.** The reference returns exact zeros
    for `xi_tilde`, `mu_tilde`, `xi_tilde_dot`, `mu_tilde_dot` of those kinds. P9 was to settle the engine's names
    per kind, add a test that the reference and the engine have the same set of names per kind, and bring the
    reference in line; the reviewer advised telling the maintainer which way it went. Source: `P2_HANDOVER.md` §4
    item 3; `P2_REVIEW_r1.md` (a). Schedule: P9. Status: unknown here (P9 is outside this set).
19. **Two of the four multiplier pairings of `SAMPLE_VARIABLES.md` section 8 are probe-only** (`mu_tilde` with
    `nu_L_dot`, `xi_tilde` with `eta_D_dot`); section 8 now says so. The user page must say so, and P9's identity
    tests must not assume them for apply/entries. Source: `P2_HANDOVER.md` §5; `P2_REVIEW_r2.md` "Claude's notes".
    Schedule: P19 (page), P9 (tests).
20. **The corewise call's names** (`nu_dot`, `eta_dot`, `nu_tilde_dot`, `eta_tilde_dot`) were a gap in the plan;
    a table in `SAMPLE_VARIABLES.md` section 9 awaited the maintainer before P8. Whether the reference then gets
    functions of those names or a documented table (rule N17, "one function named exactly as the variable") was
    left open. Source: `P2_REVIEW_r1.md` (b); `P2_REVIEW_r2.md` "Claude's notes". Schedule: P8. Status: the names
    were confirmed by the maintainer per LOG's P3 section (entry 115, outside these records); whether the reference
    got functions for them: unknown (its `__all__` is still the 37 names, checked).
21. **`docs/api_reference.rst` lists the backend modules by hand** and lacks `sampling_definitions`, `jets` and
    `data_preparation`; nothing tests the list. Source: `P2_HANDOVER.md` §5; `P3_HANDOVER.md` §5 item 3. Schedule:
    P19.
22. **Version legs not run locally for P2**: the floor (Python 3.9, numpy 1.x, jax 0.4.30) and CI's current leg.
    One version-dependent line is in a test: `jax_in_double_precision` in `tests/test_sampling_definitions.py`
    chooses between `jax.enable_x64` and `jax.experimental.enable_x64`; only the first was exercised. Source:
    `P2_HANDOVER.md` §5. Schedule: CI. Status: unknown here.
23. **The reference's independence guard misses three contrived roads**: `probing.dense_probe.__globals__[...]`,
    `__builtins__['__imp' + 'ort__'](...)`, and calling `_` after `xnp, _, _ = get_backend(...)`. Optional fix:
    forbid `__globals__`, `__builtins__`, `__code__` and reading `_`. Not acted on (checked: no such names in the
    test). Source: `P2_REVIEW_r2.md` finding 9. Schedule: unscheduled.
24. **Mixed precision in the reference**: float64 cores with a float32 sample give float64 (the nodes follow the
    sample's precision); the reference follows "lowest precision wins" in accuracy, not in dtype. For the engine's
    dtype rule. Source: `P2_REVIEW_r2.md` finding 12. Schedule: P10. Status: unknown.
25. **Reference caveats a user or later slice must respect**: ragged only (a uniform `.data` is also a 4-tuple and
    would be read as four stores, with no error); complex cores unsupported (with jets the imaginary part is dropped
    silently, stated in the docstring); at most 16 sites; no `K`/`C` stacks; not written or tested for `jit`;
    checks nothing numerical; `i` comes before `order` positionally, so `sdef.mu(kind, frame, sample, 3)` means
    bond 3 (still so in the current signature, checked). Source: `P2_HANDOVER.md` §4 choices 6, 9, 11, 12;
    `P2_REVIEW_r1.md` finding 8. Schedule: caveat; P19 for the user page.
26. **Mutation-testing trap**: a same-size mutation written and restored within one second leaves stale bytecode
    valid (247 false failures once). Run with `python -B` and `PYTHONDONTWRITEBYTECODE=1`, or delete
    `__pycache__`. Source: `P2_HANDOVER.md` §5. Schedule: practice for every reviewer.

**From P3**

27. **P14: a backend user holding a packed batch has no checker** (`check_batch` was to be built from the ragged
    checkers); Claude to decide at P14 whether that is wanted. Source: `P3_HANDOVER.md` choice 11;
    `P3_REVIEW_r1.md` "The handover's 15 choices". Schedule: P14. Status: the checkers were moved and renamed by
    K3 (`backend/packing.py`); whether this gap was closed: unknown.
28. **P11: the data-preparation functions are for the ragged type**; `rescale_coordinates` cannot take a packed
    probe array (it divides mode `i`'s data by ragged scales of length `Ni`). Source: `P3_HANDOVER.md` §5 item 1;
    LOG P3 section. Schedule: P11. Status: unknown (the functions were since split per kind).
29. **P19 documentation items from the P3 review (findings 12, 13, 20)**: names re-exported into `t3toolbox.fitting`
    render as plain text (autoapi documents no imported name under the importing module; targets
    `t3toolbox.backend.jets.<name>` and `t3toolbox.backend.data_preparation.<name>` would link); whether the link
    to `t3toolbox.fitting.rescale_coordinates` in the two `unscale_coordinates` docstrings resolves was not looked
    at; a frontend reader has no teaching example that imports only `t3toolbox.fitting` (the examples of the three
    cases, the weight trap, the probe kind and the bad scaling are in backend modules). Source:
    `P3_HANDOVER.md` §5 "For P19"; `P3_REVIEW_r2.md` finding 20. Schedule: P19.
30. **Left as they are** (minor): `fitting.rescale_coordinates` blames `scales` when the sample has the wrong form
    (it reads mode sizes off the sample); a 0-dimensional float32 `length` does not lower the dtype in
    `rescale_direction` (fine if a length counts as a number). Source: `P3_REVIEW_r2.md` findings 18, 19.
    Schedule: unscheduled (candidates for the post-Part-1 fixes).
31. **`PART1_PLAN.md` did not carry two P3 decisions**: `check_coordinate_scales` (plan §2.1, 2.4, 7.1, 11.3) and
    `fitting.rescale_coordinates` being fitting's own function (§2.5 still listed it among re-exports). They were in
    `TARGET_DECISIONS.md`. Source: `P3_REVIEW_r2.md` finding 21. Schedule: unscheduled. Status: unknown.
32. **`check_coordinate_scales` was to be recorded for the maintainer** as a new public name decided by the
    coordinator. No record in these files that he saw it. Source: `P3_HANDOVER.md` §4 "New names". Schedule:
    unscheduled (the pre-release review).
33. **`jets._lowest_precision_dtype` may belong in `common`** once the engine needs it. Source: `P3_HANDOVER.md`
    choice 4. Schedule: P10. Status: unknown.
34. **`CHANGELOG.md` has no entry for the branch's additions** (Part 1 is not released alone). Source:
    `P3_HANDOVER.md` §5 item 5. Schedule: release (P19/P20).
35. **Checker limits stated in docstrings** (caveats): `check_weight` cannot see a probe weight given transposed
    when `d == order + 1`; checkers look at no value (an out-of-range index, a zero scale, a zero weight pass); a
    float32 weight of `1e-22` has a nonzero denormal square, so the divisor check passes and the division overflows
    to `inf` with a numpy warning. Source: `P3_HANDOVER.md` choice 11b; `P3_REVIEW_r2.md` "An observation".
    Schedule: caveat. Status after K3's rewrite of the checkers: unknown.
36. **Sphinx gotcha for writers**: a numpydoc parameter "type" such as `(tucker_supercore, tt_supercore, shape,
    masks)` is parsed as cross-references and fails `-W`; write `x: tuple` and spell the tuple in the text. Source:
    `P3_HANDOVER.md` §5 item 4. Schedule: caveat (P19).

---

## 6. Story material

- **Pace.** The four slices took about 13 hours of wall time: P0 committed 2026-11-16 23:36, P1 2026-11-17
  03:24, P2 09:57, P3 12:51. Each had an implementer, a reviewer (two rounds each), and the coordinator. The
  reviewers' mutation testing grew: P1 66 mutations, P2 53, P3 167 over two rounds.
- **The machine restarted under the first baseline run** (cloud workspace, 2 cores, 8 GB). The evidence said it
  was not memory. The response was to make a gate run identify itself by pid, process start time and boot id, so
  that a lock or log from before a restart is recognised as dead (`P0_BASELINE.md` "One thing that went wrong").
  Sessions were also interrupted in P1, P2 (twice) and P3; nothing was lost.
- **The site group came and went in one night.** Claude's decision C1 added a site group `S` to `jet_contract`;
  it was built, put on hold, reverted, and then the maintainer ruled at 02:23: **"S should go"** (2026-11-17).
  Two whole-gate runs were stopped midway because instructions changed the tree (`P1_HANDOVER.md` §3).
- **A performance finding parked, not lost.** Claude found that numpy contracts the expensive pair first in 16 of
  20 product steps; the maintainer deferred it to Part 2 at 01:51 and asked that it be marked so it is not
  forgotten. The answer was an expected-failure test that turns into a failure the day the order is fixed: a
  reminder that cannot be silently dropped.
- **A mistake in the plan of the reference, caught by review.** The first interpolation (Chebyshev nodes and a
  Vandermonde solve) lost digits with the order (2e-8 at order 16); the reviewer flagged it and the switch to
  roots of unity and a Fourier transform cost three small changes (1e-14 at order 32).
- **A testing trap.** A mutation run left stale Python bytecode, and the next run showed 247 failures that had
  nothing to do with the code (`P2_HANDOVER.md` §5).
- **The `kind` argument, a decision that later reversed.** A silent wrong answer (a packed probe array read as one
  array, modes reversed) led the maintainer to rule at 12:02 on 2026-11-17: **"A kind argument is acceptable and
  sometimes even desirable for functions whose output differs based on kind."** The library later adopted the
  opposite principle (G3, one mathematical operation per function), and these functions now exist once per kind.
- **Orchestrator decisions on reviewer-flagged maintainer calls**: the scanned readout (C2) and the new public
  name `check_coordinate_scales` were both described by the reviewer as the maintainer's, and both were decided by
  Claude.

---

## 7. Doubts

- **P3's sign-off is not in a primary record.** `P3_REVIEW_r2.md` ends `NOT YET` (finding 17, one line, "no new
  round of review" needed). There is no round 3 file. The fix is in the commit (checked), and LOG.md says Claude
  made it and saw the sphinx page return. But no reviewer confirmed it in writing.
- **Who decided C2.** `P1_HANDOVER.md` choice 11 says "decided by Claude in round 1, C2". The reviewer had routed
  it to the maintainer. The records do not show the maintainer being asked.
- **The plan's sentence on readouts.** `P1_REVIEW_r1.md` decision A notes that the plan's "the block readouts are
  the same under both forms" disagreed with the maintainer's notes to row 2.9 (2026-11-15 19:08 and 19:32). C2
  corrected the plan; whether the row text was also aligned is not shown here.
- **`GroupLengths` and row 5.4.** P1 departed from the plan's five-field sketch and row 5.4's wording, and said the
  plan and row were "Claude's to bring in line". The P1 commit touched `PART1_PLAN.md` (29 lines) and
  `TARGET_DECISIONS.md` (7 lines), which suggests this was done; not verified.
- **Stale counts in P1's tests.** The pinned "16 against 4" of `test_on_numpy_what_a_product_step_pairs_first_today`
  and "41 strings" are P1's. The case file now says 29 literal strings. The marker test survived P4a (the
  `1 xfailed` is still in K7's gate), but its current counts were not checked.
- **`P0_BASELINE.md` versus the laptop.** P0's numbers (times, `-n 2`, 8 GB memory rule) are for a cloud
  workspace that is no longer used. `BASELINE_laptop.md` supersedes them, but `P0_BASELINE.md` still holds the only
  write-up of the gate script's known limits.
- **The handover texts say "Nothing is committed"**: they were written before each slice's commit. They are not
  stale in substance.
- **Small count mismatch**: P2's handover gives `sampling_definitions.py` 3,129 lines; the commit stat shows 3,130.
  Immaterial.
